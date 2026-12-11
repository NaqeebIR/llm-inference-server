"""A single in-flight generation request and its streaming output.

The ``Sequence`` lives on two threads:
  * the asyncio event loop (API handler awaits ``events()``),
  * the single engine worker thread (calls ``on_token`` for every new token).

Only ``_push`` crosses the boundary, via ``loop.call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Literal

FinishReason = Literal["stop", "length", "cancelled", "error"]

_ids = itertools.count()


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)


@dataclass
class Event:
    kind: Literal["delta", "done", "error"]
    text: str = ""
    finish_reason: FinishReason | None = None


class Sequence:
    def __init__(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        loop: asyncio.AbstractEventLoop,
        decode: Callable[[list[int]], str],
        eos_token_ids: set[int],
    ) -> None:
        self.id = next(_ids)
        self.prompt_ids = prompt_ids
        self.params = params
        self._loop = loop
        self._decode = decode
        self._eos = eos_token_ids
        self._queue: asyncio.Queue[Event] = asyncio.Queue()

        self.generated_ids: list[int] = []
        self._text = ""  # full decoded text so far (may include held-back tail)
        self._emitted = 0  # chars of _text already sent to the client
        self.done = False  # read by the engine every step; True => stop sampling this row
        self.finish_reason: FinishReason | None = None

        self.t_submit = time.perf_counter()
        self.t_first_token: float | None = None
        self.t_done: float | None = None

    # ---------------------------------------------------------------- engine side
    def on_token(self, token_id: int) -> None:
        """Called from the engine thread for each sampled token."""
        if self.done:
            return
        if self.t_first_token is None:
            self.t_first_token = time.perf_counter()
        if token_id in self._eos:
            self._finish("stop")
            return

        self.generated_ids.append(token_id)
        self._text = self._decode(self.generated_ids)

        # Stop strings: cut the text at the earliest match and finish.
        stop_at = _find_stop(self._text, self.params.stop, start=max(0, self._emitted - _max_len(self.params.stop)))
        if stop_at is not None:
            self._text = self._text[:stop_at]
            self._flush(self._text)
            self._finish("stop")
            return

        if len(self.generated_ids) >= self.params.max_tokens:
            self._flush(self._text)
            self._finish("length")
            return

        self._flush(_safe_prefix(self._text, self.params.stop))

    def fail(self, message: str) -> None:
        if not self.done:
            self.done = True
            self.finish_reason = "error"
            self.t_done = time.perf_counter()
            self._push(Event("error", text=message, finish_reason="error"))

    def end(self, reason: FinishReason = "length") -> None:
        """Engine ran out of steps without a natural stop (safety net)."""
        if not self.done:
            self._flush(self._text)
            self._finish(reason)

    # ---------------------------------------------------------------- API side
    def cancel(self) -> None:
        """Client went away. The engine drops this row on its next step."""
        if not self.done:
            self.done = True
            self.finish_reason = "cancelled"
            self.t_done = time.perf_counter()

    async def events(self) -> AsyncIterator[Event]:
        while True:
            ev = await self._queue.get()
            yield ev
            if ev.kind in ("done", "error"):
                return

    @property
    def text(self) -> str:
        return self._text[: self._emitted] if not self.done else self._text

    @property
    def completion_tokens(self) -> int:
        return len(self.generated_ids)

    # ---------------------------------------------------------------- internals
    def _flush(self, upto: str) -> None:
        if len(upto) > self._emitted:
            delta = upto[self._emitted :]
            self._emitted = len(upto)
            self._push(Event("delta", text=delta))

    def _finish(self, reason: FinishReason) -> None:
        self.done = True
        self.finish_reason = reason
        self.t_done = time.perf_counter()
        self._push(Event("done", finish_reason=reason))

    def _push(self, ev: Event) -> None:
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, ev)
        except RuntimeError:  # loop closed (shutdown)
            pass


# -------------------------------------------------------------------- helpers
def _max_len(stops: list[str]) -> int:
    return max((len(s) for s in stops), default=0)


def _find_stop(text: str, stops: list[str], start: int = 0) -> int | None:
    best = None
    for s in stops:
        if not s:
            continue
        i = text.find(s, start)
        if i != -1 and (best is None or i < best):
            best = i
    return best


def _safe_prefix(text: str, stops: list[str]) -> str:
    """Part of ``text`` that is safe to stream right now.

    Two things are held back:
      * a trailing U+FFFD: the tokenizer produced half of a multi-byte UTF-8
        character (very common for Bangla, Hindi, emoji...). Wait for the rest.
      * a tail that could be the beginning of a stop string.
    """
    end = len(text)
    while end > 0 and text[end - 1] == "�":
        end -= 1
    for s in stops:
        for k in range(min(len(s) - 1, end), 0, -1):
            if text[end - k : end] == s[:k]:
                end -= k
                break
    return text[:end]
