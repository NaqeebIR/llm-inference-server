"""Correctness of the hand-written batched decode loop, on a real (tiny) transformer.

The key property: running prompts together in one padded batch must produce
exactly the same greedy tokens as running each prompt alone. If padding,
position ids, the attention mask or KV-cache compaction were wrong, this fails.
"""

import asyncio

import pytest

torch = pytest.importorskip("torch")

from llmserve.engine.hf_backend import HFBackend, sample  # noqa: E402
from llmserve.engine.sequence import SamplingParams, Sequence  # noqa: E402

PROMPTS = [
    "hello world",
    "how does the gpu cache work for a batch of user request in the server",
    "bangla",
    "what is the best model for fast infer on cpu and gpu memory",
]


@pytest.fixture(scope="module")
def backend(tiny_model_dir):
    return HFBackend.load(tiny_model_dir, device="cpu")


def run(backend, prompts, max_tokens):
    loop = asyncio.new_event_loop()
    seqs = [
        Sequence(backend.encode_chat([{"role": "user", "content": p}]), SamplingParams(max_tokens=m, temperature=0),
                 loop, backend.decode, backend.eos_token_ids)
        for p, m in zip(prompts, max_tokens)
    ]
    for step in backend.generate(seqs):
        for row, tok in step:
            seqs[row].on_token(tok)
    loop.close()
    return seqs


@pytest.mark.parametrize("compact", [True, False])
def test_batched_equals_sequential(backend, compact):
    backend.compact = compact
    max_tokens = [6, 20, 3, 12]  # rows finish at different steps -> exercises compaction
    batched = run(backend, PROMPTS, max_tokens)
    alone = [run(backend, [p], [m])[0] for p, m in zip(PROMPTS, max_tokens)]
    for b, a in zip(batched, alone):
        assert b.generated_ids == a.generated_ids
        assert b.finish_reason == a.finish_reason == "length"
    backend.compact = True


def test_chat_template_is_used(backend):
    ids = backend.encode_chat([{"role": "user", "content": "hello"}])
    text = backend.tokenizer.decode(ids)
    assert "<|user|>" in text and text.rstrip().endswith("<|assistant|>")


def test_sampling_greedy_and_top_p():
    logits = torch.tensor([[0.0, 5.0, 1.0], [0.0, 5.0, 1.0]])
    # temperature 0 -> argmax
    assert sample(logits, torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0])).tolist() == [1, 1]
    # tiny top_p keeps only the most likely token even when sampling
    out = sample(logits.repeat(50, 1), torch.ones(100), torch.full((100,), 0.01))
    assert set(out.tolist()) == {1}
    # mixed rows: row 0 greedy, row 1 sampled
    out = sample(torch.tensor([[0.0, 9.0], [9.0, 0.0]]), torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.01]))
    assert out.tolist() == [1, 0]
