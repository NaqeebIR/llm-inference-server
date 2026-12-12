# llmserve: an LLM inference server with dynamic batching

An OpenAI-compatible server for open-source LLMs, built from the decode loop up.
Concurrent requests are grouped into one GPU forward pass, tokens stream back
per user as they are generated, and everything is measured.

![CI](https://github.com/NaqeebIR/llm-inference-server/actions/workflows/ci.yml/badge.svg) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

**What's in it**

- **Hand-written batched decode loop** (no `model.generate()`): left padding, mask-derived position ids, KV cache reuse, per-row sampling, per-row stopping
- **Dynamic batching** on an asyncio queue with a dedicated engine thread
- **KV-cache compaction**: finished rows are dropped from the batch so they stop costing compute
- **Streaming** over Server-Sent Events, in OpenAI's exact chunk format (works with the official `openai` client)
- **Quantization**: fp16 / bf16 / INT8 / 4-bit NF4, with a perplexity script to measure the quality cost
- **Production plumbing**: API keys + short-lived JWTs, Redis rate limiting (in-memory fallback), backpressure (503 + `Retry-After`), timeouts, client-disconnect cancellation, OpenAI-style errors
- **Observability**: Prometheus metrics (throughput, TTFT, latency percentiles, batch size, queue depth) and a provisioned Grafana dashboard
- **Benchmark suite**: concurrency sweep, plots, a Kaggle GPU notebook, ready to run the same load test against vLLM
- **33 tests**, including a check that batched output is *token-for-token identical* to unbatched output on a real transformer

---

## Architecture

```mermaid
flowchart LR
    C[Clients<br/>curl / openai SDK / browser] -->|HTTP + SSE| API
    subgraph Server["llmserve (one process)"]
        API[FastAPI<br/>auth · rate limit · validation] -->|Sequence| Q[(asyncio queue)]
        Q --> B[Dynamic batcher<br/>max_batch_size · max_wait_ms]
        B -->|batch| E[Engine thread<br/>prefill → decode loop]
        E -->|tokens, thread-safe| S[Per-request event queues]
        S -->|SSE chunks| API
    end
    E <--> G[(GPU<br/>weights + KV cache)]
    API <--> R[(Redis<br/>rate limits)]
    P[Prometheus] -->|/metrics| API
    GF[Grafana] --> P
```

**Request life cycle**

1. The API checks auth and the rate limit, applies the chat template and tokenizes. It then puts a `Sequence` on the queue, or returns 503 if the queue is full.
2. The batcher takes the first waiting request and waits up to `max_wait_ms` for more, up to `max_batch_size`.
3. The engine thread runs **prefill** (all prompt tokens in one pass, building the KV cache), then **decode** (one token per row per step, reusing the cache).
4. After every step each row's token is detokenized and checked for EOS, stop strings and `max_tokens`. The text delta is pushed to that request's queue with `loop.call_soon_threadsafe`, and the API streams it out as an SSE chunk.
5. Finished rows are removed from the batch and the KV cache. The batch ends when every row is done.

---

## Quick start

```bash
git clone https://github.com/NaqeebIR/llm-inference-server && cd llm-inference-server
pip install -e ".[model,dev,bench]"
```

**A. Real model** (downloads Qwen2.5-0.5B-Instruct, ~1 GB; runs on CPU, much faster on a GPU)
```bash
uvicorn llmserve.main:app --port 8000
```

**B. No download, any laptop**: a tiny random-weight model (gibberish output, real code path)
```bash
make run-tiny
```

**C. Full stack with monitoring**
```bash
docker compose up --build
# API :8000 (playground at /, docs at /docs) · Grafana :3000 · Prometheus :9090
```

### Use it

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-change-me" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain KV caching in one paragraph."}],"stream":true,"max_tokens":200}'
```

With the official OpenAI SDK, unchanged:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-key-change-me")
for chunk in client.chat.completions.create(
    model="any", stream=True,
    messages=[{"role": "user", "content": "Why is batching faster on a GPU?"}],
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Short-lived tokens for browser and mobile clients:
```bash
curl -X POST localhost:8000/auth/token -H "Content-Type: application/json" -d '{"api_key":"dev-key-change-me"}'
# → {"access_token": "eyJ...", "token_type": "bearer", "expires_in": 3600}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not (`temperature`, `top_p`, `max_tokens`, `stop`, `stream_options.include_usage`) |
| `GET /v1/models` | Served model |
| `POST /auth/token` | API key → JWT |
| `GET /health` | Device, GPU memory, queue depth, average batch size |
| `GET /metrics` | Prometheus |
| `GET /` | Streaming playground in the browser |

All settings are environment variables (`LLMS_*`): see [`.env.example`](.env.example).

---

## Benchmarks

All numbers below were measured on a **free Kaggle Tesla T4** (one GPU) with
**Qwen2.5-0.5B-Instruct**, using [`benchmarks/load_test.py`](benchmarks/load_test.py):
streaming requests, 128 max new tokens, temperature 0.7, 64 requests per
concurrency level (128 at 64 users). Reproduce with
[`notebooks/kaggle_gpu_benchmark.ipynb`](notebooks/kaggle_gpu_benchmark.ipynb).

### Dynamic batching vs. one request at a time

![Naive vs batched on a T4](results/gpu/batching.png)

| Concurrent users | Naive throughput | Batched throughput | Speed-up | Naive p95 latency | Batched p95 latency |
|---|---|---|---|---|---|
| 1 | 33.5 tok/s | 33.1 tok/s | 1.0× | 3.9 s | 3.9 s |
| 4 | 34.0 tok/s | 130.4 tok/s | 3.8× | 15.1 s | 4.5 s |
| 16 | 33.8 tok/s | 286.0 tok/s | 8.5× | 59.8 s | 8.0 s |
| 64 | 32.0 tok/s ⚠️ | **808.4 tok/s** | **25×** | 119.8 s ⚠️ | **10.2 s** |

⚠️ At 64 users the naive server failed 65 of 128 requests with the 120 s timeout. The batched server failed none.

**What this shows:** the naive server is flat at ~33 tok/s. One decode step
reads all model weights from GPU memory for a single token, so extra users
only add waiting time. The batched server reads the weights once per step for
up to 64 rows, so throughput grows with load. The cost is per-user speed:
at 64 users each stream gets ~15 tok/s instead of ~33 tok/s alone.

### Quantization: speed, memory and quality

![fp16 vs INT8 vs 4-bit](results/gpu/quantization.png)

| Precision (batched) | Throughput @ 64 users | p95 latency @ 64 users | Single-user speed | Weights in GPU memory | Perplexity | Quality change |
|---|---|---|---|---|---|---|
| fp16 | **808.4 tok/s** | **10.2 s** | 33.1 tok/s | 959 MB | 19.11 | baseline |
| INT8 (bitsandbytes) | 191.8 tok/s | 42.7 s | 7.6 tok/s | 610 MB (−36%) | 19.75 | +3.3% |
| 4-bit NF4 (bitsandbytes) | 498.0 tok/s | 16.0 s | 21.2 tok/s | 460 MB (−52%) | 22.22 | +16.2% |

**What this shows:** on this setup, quantization **saves memory but costs speed
and quality.** For a 0.5B model the weights already fit easily on a 15 GB T4,
so the extra de-quantization work per step is pure overhead. bitsandbytes INT8
is the slowest, because of its outlier-decomposition matmul. Quantization pays
off when it is the only way a model fits on the GPU, or when the freed memory
is spent on a larger batch, which this server does not do yet.

Caveats: the perplexity text is short, so treat the quality numbers as a rough
signal. The non-quantized layers of the INT8/4-bit models loaded in bfloat16,
which the T4 does not support natively; forcing fp16 there may narrow the gap
(see *Limitations and what I'd build next*).

### Pipeline check (CPU, no GPU)

The same server and load test also run on a laptop with a tiny random-weight
model (`make run-tiny`). On a 2-core CPU, batching still gave 4.1× throughput
at 16 users (105 → 436 tok/s) and cut p95 latency from 3.28 s to 1.05 s.
Details: [`results/cpu-demo/`](results/cpu-demo/).

---

## Design decisions

**Why write the decode loop by hand?** `model.generate()` runs a batch to
completion and returns. A server needs to stream each row as soon as a token
exists, sample each row with its own settings, and stop rows independently
(EOS, stop string, length, or a closed connection). The loop is in
[`hf_backend.py`](llmserve/engine/hf_backend.py).

**Left padding + position ids.** Padding on the left aligns the last token of
every prompt, so `logits[:, -1]` gives the next-token distribution for all rows
at once. Position ids are computed from the attention mask, so a padded row
still starts at position 0. `tests/test_hf_backend.py` proves it: on a real
transformer, a padded batch produces exactly the tokens each prompt produces alone.

**Only the last logits during prefill.** A 150k-token vocabulary × 2,048 prompt
tokens × 16 rows in fp32 is about 20 GB of logits that nobody reads. The server
asks the model for the last position only (`logits_to_keep=1`).

**One engine thread.** A GPU runs one batch at a time anyway. Keeping torch off
the event loop means `/health`, new requests and token streaming stay responsive
while a batch runs. The two threads only meet through `call_soon_threadsafe`.

**Holding back incomplete UTF-8.** Byte-level tokenizers often split one
non-Latin character (Bangla, Hindi, emoji) across several tokens. Until the
rest arrives, decoding yields `U+FFFD`. The server never streams that; it waits
for the full character. It also holds back any tail that might be the start of
a stop string, so the stop string itself never reaches the client.

**Fail-open rate limiting.** If Redis goes down, requests are served and the
error is logged. For an inference API, an outage is worse than a few requests
over the limit.

**Backpressure.** A bounded queue returns `503 Retry-After: 1` instead of
letting latency grow without limit.

### Limitations and what I'd build next

- **vLLM baseline not measured yet.** The load test works against vLLM's
  OpenAI server unchanged; that run is next.
- **Quantized models on T4:** load non-quantized layers in fp16 instead of
  bfloat16 and re-measure INT8/4-bit speed.

- **Continuous batching.** This server uses *request-level* batching: a new
  request waits until the current batch finishes. vLLM and TGI admit new
  requests at every decode step (iteration-level scheduling), which keeps the
  GPU full when output lengths differ a lot. It is the main design difference from vLLM.
- **Paged KV cache** (PagedAttention): allocate KV memory in blocks instead of
  one padded tensor per batch, which allows much larger batches.
- **Speculative decoding**, **prefix caching** for shared system prompts, and
  **tensor parallelism** across GPUs.

---

## Project structure

```
llmserve/
  engine/
    hf_backend.py         batched prefill/decode loop, sampling, KV compaction, quantized loading
    batcher.py            dynamic batching, engine thread
    sequence.py           per-request state, streaming, stop strings, UTF-8 hold-back
    simulated_backend.py  GPU-like cost model for CPU-only tests
  api/                    routes, OpenAI schemas, auth (API key + JWT), rate limiter, errors
  metrics.py              Prometheus metrics
  static/index.html       streaming playground
benchmarks/               load_test.py, plot.py, perplexity.py, locustfile.py
notebooks/                kaggle_gpu_benchmark.ipynb
docker/                   CPU + CUDA images, Prometheus, Grafana dashboard
tests/                    33 tests
```

## Tests

```bash
pytest -q          # ~10 s on a laptop, no GPU or downloads needed
```

The tests cover: batched output == sequential output (with and without KV
compaction), sampling, stop strings split across tokens, UTF-8 hold-back,
batch formation and limits, throughput gain under a GPU cost model,
cancellation, backend crashes, the OpenAI response and stream format, JWT
expiry, Redis and in-memory rate limiting, validation, and overload behavior.

## License

MIT
