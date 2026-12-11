"""How much quality does quantization cost? Measure perplexity per precision.

Perplexity = exp(average negative log-likelihood) of a reference text.
Lower is better; the *increase* vs fp16 is the quality cost of quantization.

    python benchmarks/perplexity.py --model Qwen/Qwen2.5-0.5B-Instruct --modes fp16,int8,4bit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch

from llmserve.engine.hf_backend import HFBackend

# Public-domain style reference text (write your own or pass --text-file).
DEFAULT_TEXT = """
A computer program is a sequence of instructions that a computer can execute. Programs are written
in programming languages, which are translated into machine code by compilers or interpreters.
Modern software is usually built from many small modules that communicate through well defined
interfaces. Good engineers test their code, measure its performance, and keep it simple enough
for others to understand. When a system becomes slow, the first step is to measure where the time
is spent, because intuition about performance is often wrong. Memory bandwidth, not raw arithmetic,
is frequently the real limit on how fast a large neural network can produce text.
""".strip()


@torch.inference_mode()
def perplexity(backend: HFBackend, text: str, window: int = 512) -> float:
    ids = backend.tokenizer(text, return_tensors="pt")["input_ids"].to(backend.device)
    nll, count = 0.0, 0
    for start in range(0, ids.shape[1] - 1, window):
        chunk = ids[:, start : start + window + 1]
        out = backend.model(input_ids=chunk[:, :-1])
        logp = torch.log_softmax(out.logits.float(), dim=-1)
        nll -= logp.gather(-1, chunk[:, 1:, None]).sum().item()
        count += chunk.shape[1] - 1
    return math.exp(nll / count)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--modes", default="fp16,int8,4bit")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--out", default="results/perplexity.json")
    a = ap.parse_args()
    text = Path(a.text_file).read_text() if a.text_file else DEFAULT_TEXT

    rows = []
    for mode in a.modes.split(","):
        b = HFBackend.load(a.model, device=a.device, quantization=mode)
        t0 = time.perf_counter()
        ppl = perplexity(b, text)
        mem = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
        rows.append({"mode": mode, "perplexity": round(ppl, 3), "peak_gpu_mb": round(mem) if mem else None,
                     "eval_s": round(time.perf_counter() - t0, 2)})
        print(rows[-1])
        del b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    base = rows[0]["perplexity"]
    print("\n| Precision | Perplexity | Change vs " + rows[0]["mode"] + " | Peak GPU memory |\n|---|---|---|---|")
    for r in rows:
        mem = f"{r['peak_gpu_mb']} MB" if r["peak_gpu_mb"] else "–"
        print(f"| {r['mode']} | {r['perplexity']:.3f} | {100 * (r['perplexity'] / base - 1):+.2f}% | {mem} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"model": a.model, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
