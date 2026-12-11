"""A fake model that *behaves* like a GPU-bound LLM, for CPU-only testing and demos.

On a GPU, one decode step for a batch of 16 costs only a little more than a
step for a batch of 1 (the step is memory-bandwidth bound: weights are read
once per step no matter how many rows there are). This backend models that:

    step_time = base_ms + per_seq_ms * batch_size

so the batcher's effect on throughput can be seen and tested without a GPU.
Numbers produced with it are NOT model benchmarks; use the HF backend on a
real GPU for those.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Iterator

from .base import Backend
from .sequence import Sequence

_WORDS = (
    "the server batches requests together so that the gpu reads the model weights once "
    "per step and serves many users at the same time which raises throughput while "
    "latency stays reasonable"
).split()


class SimulatedBackend(Backend):
    EOS = 0

    def __init__(self, step_base_ms: float = 20.0, step_per_seq_ms: float = 1.0, prefill_per_token_ms: float = 0.05):
        self.name = "simulated"
        self.device = "cpu (simulated)"
        self.eos_token_ids = {self.EOS}
        self.step_base = step_base_ms / 1000
        self.step_per_seq = step_per_seq_ms / 1000
        self.prefill_per_token = prefill_per_token_ms / 1000
        self.vocab = ["<eos>"] + _WORDS

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        text = " ".join(m["content"] for m in messages)
        return [1 + zlib.crc32(w.encode()) % (len(self.vocab) - 1) for w in text.split()] or [1]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self.vocab[t] for t in token_ids if 0 < t < len(self.vocab))

    def generate(self, seqs: list[Sequence]) -> Iterator[list[tuple[int, int]]]:
        time.sleep(self.prefill_per_token * sum(len(s.prompt_ids) for s in seqs))
        step = 0
        while True:
            active = [i for i, s in enumerate(seqs) if not s.done]
            if not active:
                return
            time.sleep(self.step_base + self.step_per_seq * len(active))
            # deterministic text: walk the word list starting at a prompt-dependent offset
            yield [(i, 1 + (seqs[i].prompt_ids[0] + step) % (len(self.vocab) - 1)) for i in active]
            step += 1
