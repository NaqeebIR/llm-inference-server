"""Dynamic batcher: groups concurrent requests into one forward pass.

    request ──► asyncio.Queue ──► [collect up to max_batch_size,
                                   wait at most max_wait_ms] ──► engine thread
                                                                   │
    client ◄── SSE ◄── Sequence.events() ◄── call_soon_threadsafe ◄┘

The model runs on ONE dedicated worker thread: a GPU executes one batch at a
time anyway, and keeping torch off the event loop means the API stays
responsive (health checks, new requests, streaming) while a batch is running.

This is *request-level* dynamic batching: a batch is formed, runs until all of
its rows finish, then the next batch starts. Continuous (iteration-level)
batching, as in vLLM, would also admit new requests mid-batch; see README.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from ..metrics import Metrics
from .base import Backend
from .sequence import Sequence

log = logging.getLogger(__name__)


class QueueFullError(Exception):
    pass


class DynamicBatcher:
    def __init__(self, backend: Backend, metrics: Metrics, max_batch_size: int = 16, max_wait_ms: float = 10.0, max_queue_size: int = 256):
        self.backend = backend
        self.metrics = metrics
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_ms / 1000
        self._queue: asyncio.Queue[Sequence] = asyncio.Queue(maxsize=max_queue_size)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        self._task: asyncio.Task | None = None
        self.batch_sizes: list[int] = []  # recent history, handy for tests and /stats
        self.batches_run = 0

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="batcher")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        while not self._queue.empty():
            self._queue.get_nowait().fail("server shutting down")
        self._executor.shutdown(wait=True, cancel_futures=True)

    # ------------------------------------------------------------------ API
    def submit(self, seq: Sequence) -> None:
        try:
            self._queue.put_nowait(seq)
        except asyncio.QueueFull:
            raise QueueFullError from None
        self.metrics.queue_depth.set(self._queue.qsize())

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------ internals
    async def _collect(self) -> list[Sequence]:
        batch = [await self._queue.get()]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_wait
        while len(batch) < self.max_batch_size:
            # Take whatever is already waiting without sleeping...
            if not self._queue.empty():
                batch.append(self._queue.get_nowait())
                continue
            # ...then wait a little for more company, but never past the deadline.
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except TimeoutError:
                break
        self.metrics.queue_depth.set(self._queue.qsize())
        return [s for s in batch if not s.done]  # drop requests cancelled while queued

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            if not batch:
                continue
            self.batch_sizes = (self.batch_sizes + [len(batch)])[-1000:]
            self.batches_run += 1
            self.metrics.batch_size.observe(len(batch))
            self.metrics.running.set(len(batch))
            t0 = time.perf_counter()
            try:
                await loop.run_in_executor(self._executor, self._run_batch, batch)
            except Exception as e:  # noqa: BLE001 - never let one bad batch kill the server
                log.exception("batch failed")
                for s in batch:
                    s.fail(f"generation failed: {e}")
            finally:
                self.metrics.batch_seconds.observe(time.perf_counter() - t0)
                self.metrics.running.set(0)

    def _run_batch(self, batch: list[Sequence]) -> None:
        """Runs on the engine thread."""
        for step in self.backend.generate(batch):
            for row, token in step:
                batch[row].on_token(token)
        for s in batch:  # safety net: every sequence must get a final event
            s.end("length")
