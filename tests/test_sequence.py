"""Streaming text logic: stop strings, UTF-8 hold-back, finish reasons."""

import asyncio

from llmserve.engine.sequence import SamplingParams, Sequence, _safe_prefix


def collect(seq: Sequence, loop) -> list:
    async def go():
        return [e async for e in seq.events()]

    return loop.run_until_complete(go())


def make(tokens_to_text: dict, **params):
    loop = asyncio.new_event_loop()
    decode = lambda ids: "".join(tokens_to_text[i] for i in ids)  # noqa: E731
    return Sequence([1], SamplingParams(**params), loop, decode, eos_token_ids={0}), loop


def test_stops_at_stop_string_and_never_streams_it():
    vocab = {1: "Hello", 2: " wor", 3: "ld", 4: " END", 5: " more"}
    seq, loop = make(vocab, max_tokens=50, stop=[" END"])
    for t in (1, 2, 3, 4, 5):
        seq.on_token(t)
    events = collect(seq, loop)
    streamed = "".join(e.text for e in events if e.kind == "delta")
    assert streamed == "Hello world"
    assert events[-1].finish_reason == "stop"
    assert seq.text == "Hello world"


def test_stop_string_split_across_tokens_is_held_back():
    vocab = {1: "ab", 2: "<", 3: "/s>", 4: "x"}
    seq, loop = make(vocab, max_tokens=50, stop=["</s>"])
    seq.on_token(1)
    seq.on_token(2)  # "<" could start "</s>": must not be streamed yet
    assert seq._emitted == 2
    seq.on_token(3)
    events = collect(seq, loop)
    assert "".join(e.text for e in events if e.kind == "delta") == "ab"
    assert seq.finish_reason == "stop"


def test_eos_and_length():
    seq, loop = make({1: "a"}, max_tokens=3)
    seq.on_token(1)
    seq.on_token(0)  # EOS
    assert seq.finish_reason == "stop" and seq.completion_tokens == 1

    seq, loop = make({1: "a"}, max_tokens=3)
    for _ in range(3):
        seq.on_token(1)
    assert seq.finish_reason == "length" and seq.text == "aaa"


def test_incomplete_utf8_is_held_back():
    # Byte-level tokenizers can split one Bangla character across tokens; until the
    # rest arrives, decode() yields U+FFFD, which must not reach the client.
    assert _safe_prefix("আমি�", []) == "আমি"
    assert _safe_prefix("ok", ["STOP"]) == "ok"
    assert _safe_prefix("ok ST", ["STOP"]) == "ok "


def test_cancel_marks_done():
    seq, _ = make({1: "a"}, max_tokens=5)
    seq.cancel()
    seq.on_token(1)
    assert seq.done and seq.finish_reason == "cancelled" and seq.completion_tokens == 0


def test_bangla_streams_cleanly_with_a_byte_level_tokenizer():
    """Real byte-level BPE: Bangla characters are 3 UTF-8 bytes and get split across tokens."""
    tokenizers = __import__("pytest").importorskip("tokenizers")
    tok = tokenizers.ByteLevelBPETokenizer()
    tok.train_from_iterator(["hello world, this is english text only"] * 20, vocab_size=300, min_frequency=1)
    text = "আমি বাংলায় গান গাই 🎵"
    ids = tok.encode(text).ids
    assert len(ids) > len(text)  # characters really are split into several tokens

    loop = asyncio.new_event_loop()
    seq = Sequence([1], SamplingParams(max_tokens=len(ids)), loop, tok.decode, eos_token_ids=set())
    for t in ids:
        seq.on_token(t)
    deltas = [e.text for e in collect(seq, loop) if e.kind == "delta"]
    assert all("�" not in d for d in deltas)
    assert "".join(deltas) == text
