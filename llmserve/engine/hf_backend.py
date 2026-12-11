"""Hugging Face Transformers backend with a hand-written batched decode loop.

Why not ``model.generate()``? Because we need to:
  * stream tokens for *each row* of the batch as soon as they exist,
  * use per-row sampling settings (temperature / top_p),
  * stop rows independently (EOS, stop string, max_tokens, client disconnect),
  * drop finished rows from the batch so they stop costing compute.

How the batch is built (left padding)::

    row 0:  [pad pad pad  A  B  C ]      attention_mask: 0 0 0 1 1 1
    row 1:  [ D  E  F  G  H  I ]          attention_mask: 1 1 1 1 1 1

Left padding keeps the *last* position of every row aligned, so a single
forward pass gives next-token logits for all rows at ``logits[:, -1]``.
``position_ids`` are computed from the mask so padded rows still start at 0.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Iterator

import torch

from .base import Backend
from .sequence import Sequence

log = logging.getLogger(__name__)


class HFBackend(Backend):
    def __init__(self, model, tokenizer, name: str, device: str) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.name = name
        self.device = device
        self.pad_id = _pad_id(tokenizer)
        self.eos_token_ids = _eos_ids(model, tokenizer)
        self.compact = True  # drop finished rows from the KV cache (falls back if unsupported)
        # transformers renamed the cache argument/output (past_key_values -> cache)
        params = inspect.signature(model.forward).parameters
        self._cache_arg = "cache" if "cache" in params else "past_key_values"
        # Only compute logits for the last position during prefill: with a 150k vocab,
        # full-sequence logits for a batch would otherwise cost gigabytes.
        keep = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self._last_only = {keep: 1} if keep else {}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, model_id: str, device: str = "auto", quantization: str = "none") -> HFBackend:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        on_gpu = device.startswith("cuda")

        kwargs: dict = {}
        if quantization in ("int8", "4bit"):
            if not on_gpu:
                raise ValueError("int8/4bit quantization (bitsandbytes) needs a CUDA GPU")
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_8bit=True)
                if quantization == "int8"
                else BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            )
            kwargs["device_map"] = device
        else:
            dtype = {
                "none": torch.float16 if on_gpu else torch.float32,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
            }[quantization]
            kwargs[_dtype_kwarg()] = dtype

        log.info("loading %s on %s (quantization=%s)", model_id, device, quantization)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if "device_map" not in kwargs:
            model = model.to(device)
        backend = cls(model, tokenizer, name=model_id, device=device)
        backend.warmup()
        return backend

    def warmup(self) -> None:
        """One tiny forward pass so the first real request doesn't pay for CUDA init."""
        with torch.inference_mode():
            ids = torch.tensor([[self.pad_id, self.pad_id]], device=self.device)
            self.model(input_ids=ids)

    # ------------------------------------------------------------------ text
    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:  # base models without a template
            text = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    # ------------------------------------------------------------------ generation
    @torch.inference_mode()
    def generate(self, seqs: list[Sequence]) -> Iterator[list[tuple[int, int]]]:
        dev = self.device
        lens = [len(s.prompt_ids) for s in seqs]
        B, L = len(seqs), max(lens)

        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - lens[i] :] = torch.tensor(s.prompt_ids, dtype=torch.long)
            attn[i, L - lens[i] :] = 1
        ids, attn = ids.to(dev), attn.to(dev)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)

        temps = torch.tensor([s.params.temperature for s in seqs], device=dev, dtype=torch.float32)
        top_ps = torch.tensor([s.params.top_p for s in seqs], device=dev, dtype=torch.float32)
        rows = list(range(B))  # rows[j] = index into `seqs` of current batch row j

        # Prefill: process every prompt token once, build the KV cache.
        out = self.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=True, **self._last_only)
        past = _cache_of(out)
        logits = out.logits[:, -1, :].float()

        for _ in range(max(s.params.max_tokens for s in seqs)):
            next_tok = sample(logits, temps, top_ps)
            toks = next_tok.tolist()
            yield [(rows[j], toks[j]) for j in range(len(rows)) if not seqs[rows[j]].done]

            # The caller has now run on_token(); some rows may be finished.
            keep = [j for j in range(len(rows)) if not seqs[rows[j]].done]
            if not keep:
                break
            if self.compact and len(keep) < len(rows):
                idx = torch.tensor(keep, device=dev)
                new_past = _select_rows(past, idx)
                if new_past is None:
                    self.compact = False
                    log.warning("KV-cache row selection unsupported; finished rows stay in the batch")
                else:
                    past = new_past
                    next_tok, attn, temps, top_ps = next_tok[idx], attn[idx], temps[idx], top_ps[idx]
                    rows = [rows[j] for j in keep]

            # Decode: feed exactly one new token per row, reuse the cache.
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=1)
            pos = attn.sum(-1, keepdim=True) - 1
            out = self.model(
                input_ids=next_tok[:, None],
                attention_mask=attn,
                position_ids=pos,
                use_cache=True,
                **{self._cache_arg: past},
            )
            past = _cache_of(out)
            logits = out.logits[:, -1, :].float()

        for s in seqs:
            s.end("length")

    def info(self) -> dict:
        d = super().info() | {"model": self.name, "dtype": str(next(self.model.parameters()).dtype)}
        if self.device.startswith("cuda"):
            d["gpu"] = torch.cuda.get_device_name(self.device)
            d["gpu_mem_allocated_mb"] = round(torch.cuda.memory_allocated(self.device) / 2**20)
        return d


# ---------------------------------------------------------------------- sampling
def sample(logits: torch.Tensor, temps: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """Per-row temperature + nucleus (top-p) sampling. temperature 0 => greedy."""
    greedy_tok = logits.argmax(-1)
    greedy = temps <= 1e-5
    if bool(greedy.all()):
        return greedy_tok

    probs = torch.softmax(logits / temps.clamp(min=1e-5)[:, None], dim=-1)
    sorted_p, sorted_i = probs.sort(dim=-1, descending=True)
    # Drop tokens once the probability mass *before* them already exceeds top_p.
    cut = (sorted_p.cumsum(-1) - sorted_p) > top_ps[:, None]
    sorted_p = sorted_p.masked_fill(cut, 0.0)
    choice = torch.multinomial(sorted_p, 1)
    sampled = sorted_i.gather(-1, choice).squeeze(-1)
    return torch.where(greedy, greedy_tok, sampled)


# ---------------------------------------------------------------------- helpers
def _select_rows(past, idx: torch.Tensor):
    """Keep only some batch rows of a KV cache. Returns None if not possible."""
    if hasattr(past, "batch_select_indices"):  # transformers DynamicCache
        try:
            past.batch_select_indices(idx)
            return past
        except Exception:  # noqa: BLE001 - some cache types don't support it
            return None
    if isinstance(past, tuple):  # legacy tuple-of-tuples cache
        return tuple(tuple(t[idx] for t in layer) for layer in past)
    return None


def _cache_of(out):
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


def _pad_id(tok) -> int:
    if tok.pad_token_id is not None:
        return tok.pad_token_id
    eos = tok.eos_token_id
    return eos[0] if isinstance(eos, list) else (eos if eos is not None else 0)


def _eos_ids(model, tok) -> set[int]:
    ids: set[int] = set()
    for src in (getattr(model, "generation_config", None), tok):
        e = getattr(src, "eos_token_id", None) if src is not None else None
        if isinstance(e, int):
            ids.add(e)
        elif isinstance(e, (list, tuple)):
            ids.update(int(x) for x in e)
    return ids


def _dtype_kwarg() -> str:
    """transformers >= 4.56 renamed ``torch_dtype`` to ``dtype``."""
    import transformers
    from packaging.version import Version

    return "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
