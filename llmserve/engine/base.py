"""Backend interface. A backend turns a batch of token-id prompts into tokens."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from .sequence import Sequence


class Backend(ABC):
    """Everything model-specific lives behind this interface.

    ``generate`` is a *generator* run on the engine thread. After every decode
    step it yields ``[(row, token_id), ...]`` for rows that are still active.
    The caller feeds those tokens to ``Sequence.on_token`` (which may flip
    ``seq.done``) before resuming the generator, so the backend can check
    ``seq.done`` at the top of the next step and stop sampling for that row.
    """

    name: str
    device: str = "cpu"
    eos_token_ids: set[int]

    @abstractmethod
    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]: ...

    @abstractmethod
    def decode(self, token_ids: list[int]) -> str: ...

    @abstractmethod
    def generate(self, seqs: list[Sequence]) -> Iterator[list[tuple[int, int]]]: ...

    def info(self) -> dict:
        return {"backend": type(self).__name__, "device": self.device}
