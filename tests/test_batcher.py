"""The batcher must actually batch, respect max_batch_size, and survive failures."""

import asyncio

import pytest

from llmserve.engine.batcher import DynamicBatcher, QueueFullError
from llmserve.engine.sequence import SamplingParams, Sequence
from llmserve.engine.simulated_backend import SimulatedBackend
from llmserve.metrics import Metrics


def new_seq(backend, max_tokens=5):
    loop = asyncio.get_running_loop()
    return Sequence(backend.encode_chat([{"role": "user", "content": "hi there"}]), SamplingParams(max_tokens=max_tokens),
                    loop, backend.decode, backend.eos_token_ids)


async def drain(seq):
    return [e async for e in seq.events()]


async def run(batcher, seqs):
    await batcher.start()
    try:
        for s in seqs:
            batcher.submit(s)
        return await asyncio.gather(*(drain(s) for s in seqs))
    finally:
        await batcher.stop()


async def test_concurrent_requests_share_a_batch():
    be = SimulatedBackend(step_base_ms=5, step_per_seq_ms=0, prefill_per_token_ms=0)
    b = DynamicBatcher(be, Metrics(), max_batch_size=8, max_wait_ms=50)
    seqs = [new_seq(be) for _ in range(8)]
    results = await run(b, seqs)
    assert b.batch_sizes == [8]
    assert all(r[-1].kind == "done" and r[-1].finish_reason == "length" for r in results)
    assert all(s.completion_tokens == 5 for s in seqs)


async def test_max_batch_size_is_respected():
    be = SimulatedBackend(step_base_ms=1, step_per_seq_ms=0, prefill_per_token_ms=0)
    b = DynamicBatcher(be, Metrics(), max_batch_size=3, max_wait_ms=50)
    await run(b, [new_seq(be) for _ in range(7)])
    assert max(b.batch_sizes) <= 3 and sum(b.batch_sizes) == 7


async def test_batch_size_one_is_naive_mode():
    be = SimulatedBackend(step_base_ms=1, step_per_seq_ms=0, prefill_per_token_ms=0)
    b = DynamicBatcher(be, Metrics(), max_batch_size=1, max_wait_ms=0)
    await run(b, [new_seq(be) for _ in range(4)])
    assert b.batch_sizes == [1, 1, 1, 1]


async def test_batching_beats_naive_throughput():
    """Same 16 requests, GPU-like cost model: batching should be several times faster."""
    import time

    async def timed(max_bs):
        be = SimulatedBackend(step_base_ms=10, step_per_seq_ms=0.5, prefill_per_token_ms=0)
        b = DynamicBatcher(be, Metrics(), max_batch_size=max_bs, max_wait_ms=5)
        t0 = time.perf_counter()
        await run(b, [new_seq(be, max_tokens=10) for _ in range(16)])
        return time.perf_counter() - t0

    naive, batched = await timed(1), await timed(16)
    assert naive / batched > 4, (naive, batched)


async def test_cancelled_while_queued_is_skipped():
    be = SimulatedBackend(step_base_ms=1, step_per_seq_ms=0, prefill_per_token_ms=0)
    b = DynamicBatcher(be, Metrics(), max_batch_size=4, max_wait_ms=30)
    keep, gone = new_seq(be), new_seq(be)
    gone.cancel()
    await b.start()
    try:
        b.submit(keep)
        b.submit(gone)
        await drain(keep)
        assert b.batch_sizes == [1]
    finally:
        await b.stop()


async def test_queue_full_raises():
    be = SimulatedBackend()
    b = DynamicBatcher(be, Metrics(), max_queue_size=2)  # not started: nothing drains the queue
    b.submit(new_seq(be))
    b.submit(new_seq(be))
    with pytest.raises(QueueFullError):
        b.submit(new_seq(be))


async def test_backend_crash_fails_requests_but_not_server():
    class Broken(SimulatedBackend):
        def generate(self, seqs):
            raise RuntimeError("CUDA out of memory")
            yield  # pragma: no cover

    be = Broken()
    b = DynamicBatcher(be, Metrics(), max_batch_size=4, max_wait_ms=1)
    results = await run(b, [new_seq(be), new_seq(be)])
    assert all(r[-1].kind == "error" and "out of memory" in r[-1].text for r in results)
