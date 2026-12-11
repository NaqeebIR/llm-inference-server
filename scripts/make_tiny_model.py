"""Build a tiny *random-weight* Llama model + tokenizer on disk.

It produces gibberish, but it runs the exact same code path as a real model
(real attention, real KV cache, real padding). Used for:
  * tests (batched output must equal one-at-a-time output),
  * trying the server on a laptop with no GPU and no model download.

    python scripts/make_tiny_model.py ./tiny-model
    LLMS_MODEL_ID=./tiny-model uvicorn llmserve.main:app
"""

from __future__ import annotations

import sys
from pathlib import Path

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <|end|> {% endfor %}"
    "{% if add_generation_prompt %}<|assistant|> {% endif %}"
)

WORDS = (
    "a an the of to in is are was be it this that for on with as by at from or and not "
    "model server batch token gpu cpu memory cache latency throughput request user queue "
    "fast slow good better best data learn train infer serve stream speed time step "
    "hello world how what why when where who which can will would should could do does "
    "bangla dhaka python code engine run test result number one two three four five"
).split()


def build(out_dir: str, hidden: int = 128, layers: int = 4, seed: int = 0) -> str:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    specials = ["<pad>", "<s>", "</s>", "<unk>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    vocab = {t: i for i, t in enumerate(specials + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece(prefix="##")  # joins words with spaces
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        additional_special_tokens=specials[4:],
    )
    hf_tok.chat_template = CHAT_TEMPLATE

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=len(vocab), hidden_size=hidden, intermediate_size=hidden * 3,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = LlamaForCausalLM(cfg)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    hf_tok.save_pretrained(out_dir)
    return out_dir


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "./tiny-model"
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    print("saved to", build(out, hidden=hidden))
