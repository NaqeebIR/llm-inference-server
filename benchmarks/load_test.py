"""Concurrency sweep load test for any OpenAI-compatible server (this one, vLLM, ...).

For each concurrency level C, C workers send streaming requests back-to-back
until N requests are done, measuring per request:
  * TTFT    - time to first content token
  * latency - time to the last token
  * tokens  - completion tokens (from the usage chunk)
and overall throughput = total generated tokens / wall time.

    python benchmarks/load_test.py --url http://localhost:8000 --label batched \
        --concurrency 1,4,8,16,32 --requests 64 --max-tokens 128 --out results/batched.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

PROMPTS = [
    "Explain how a CPU cache works in simple terms.",
    "Write a short story about a robot learning to paint.",
    "What are the main differences between Python lists and tuples?",
    "Give me five tips for writing clean code.",
    "Describe the water cycle to a ten-year-old.",
    "Why is the sky blue?",
    "Summarize the idea behind gradient descent.",
    "What should I pack for a three-day hiking trip?",
    "How does a hash map work?",
    "Explain what an API is with an everyday analogy.",
    "List the planets of the solar system with one fact each.",
    "Translate 'good morning, how are you?' into French, Spanish and Bangla.",
]


async def one_request(client: httpx.AsyncClient, url: str, headers: dict, model: str | None, prompt: str, max_tokens: int, ignore_eos: bool) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.7,
            "stream": True, "stream_options": {"include_usage": True}}
    if model:
        body["model"] = model
    if ignore_eos:  # vLLM extension: forces exactly max_tokens, for apples-to-apples runs
        body["ignore_eos"] = True
    t0 = time.perf_counter()
    ttft, tokens, chunks, err = None, None, 0, None
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=headers) as r:
            if r.status_code != 200:
                return {"ok": False, "error": f"HTTP {r.status_code}: {(await r.aread())[:200]!r}"}
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                msg = json.loads(line[6:])
                if "error" in msg:
                    err = msg["error"].get("message")
                if msg.get("usage"):
                    tokens = msg["usage"]["completion_tokens"]
                for ch in msg.get("choices", []):
                    if ch.get("delta", {}).get("content"):
                        chunks += 1
                        if ttft is None:
                            ttft = time.perf_counter() - t0
    except httpx.HTTPError as e:
        return {"ok": False, "error": repr(e)}
    return {"ok": err is None, "error": err, "ttft": ttft, "latency": time.perf_counter() - t0,
            "tokens": tokens if tokens is not None else chunks}


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def run_level(url, headers, model, concurrency, n_requests, max_tokens, ignore_eos) -> dict:
    results: list[dict] = []
    counter = iter(range(n_requests))
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600), limits=limits) as client:

        async def worker():
            for i in counter:
                results.append(await one_request(client, url, headers, model, PROMPTS[i % len(PROMPTS)], max_tokens, ignore_eos))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    lat = [r["latency"] for r in ok]
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    toks = sum(r["tokens"] for r in ok)
    return {
        "concurrency": concurrency, "requests": len(results), "errors": len(results) - len(ok),
        "wall_s": round(wall, 3),
        "throughput_tok_s": round(toks / wall, 2),
        "requests_per_s": round(len(ok) / wall, 3),
        "latency_p50_s": _r(pct(lat, 50)), "latency_p95_s": _r(pct(lat, 95)),
        "ttft_p50_s": _r(pct(ttft, 50)), "ttft_p95_s": _r(pct(ttft, 95)),
        "avg_tokens": round(toks / len(ok), 1) if ok else 0,
        "per_user_tok_s": _r(statistics.mean(r["tokens"] / r["latency"] for r in ok)) if ok else None,
        "sample_error": next((r["error"] for r in results if not r["ok"]), None),
    }


def _r(x):
    return None if x is None else round(x, 4)


def table(rows: list[dict]) -> str:
    head = "| Concurrency | Throughput (tok/s) | Req/s | p50 latency | p95 latency | p50 TTFT | Per-user tok/s | Errors |"
    sep = "|---|---|---|---|---|---|---|---|"
    f = lambda v, u="s": "–" if v is None else f"{v:.2f} {u}".strip()  # noqa: E731
    lines = [head, sep] + [
        f"| {r['concurrency']} | {r['throughput_tok_s']:.1f} | {r['requests_per_s']:.2f} | {f(r['latency_p50_s'])} | "
        f"{f(r['latency_p95_s'])} | {f(r['ttft_p50_s'])} | {f(r['per_user_tok_s'], '')} | {r['errors']} |"
        for r in rows
    ]
    return "\n".join(lines)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="dev-key-change-me")
    ap.add_argument("--model", default=None, help="model name to send (needed for vLLM)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--concurrency", default="1,4,8,16,32")
    ap.add_argument("--requests", type=int, default=64, help="requests per concurrency level (min: 2x concurrency)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ignore-eos", action="store_true", help="send vLLM's ignore_eos=true")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=None, help="write JSON results here")
    a = ap.parse_args()

    headers = {"Authorization": f"Bearer {a.api_key}"}
    async with httpx.AsyncClient(timeout=30) as c:
        try:
            server = (await c.get(f"{a.url}/health")).json()
        except Exception:  # noqa: BLE001 - other servers may not have /health
            server = {}
    print(f"server: {server}")
    if a.warmup:
        await run_level(a.url, headers, a.model, 1, a.warmup, 16, a.ignore_eos)

    rows = []
    for c in [int(x) for x in a.concurrency.split(",")]:
        n = max(a.requests, 2 * c)
        row = await run_level(a.url, headers, a.model, c, n, a.max_tokens, a.ignore_eos)
        rows.append(row)
        print(f"  C={c:>3}  {row['throughput_tok_s']:>8.1f} tok/s   p95 {row['latency_p95_s']}s   errors {row['errors']}"
              + (f"  ({row['sample_error']})" if row["errors"] else ""))

    print(f"\n### {a.label}\n" + table(rows))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"label": a.label, "server": server, "max_tokens": a.max_tokens, "results": rows}, indent=2))
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    asyncio.run(main())
