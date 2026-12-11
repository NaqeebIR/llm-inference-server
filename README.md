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
- **Benchmark suite**: concurrency sweep, plots, a Kaggle GPU notebook, and a vLLM baseline using the same load test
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

### GPU results

> **TODO:** run [`notebooks/kaggle_gpu_benchmark.ipynb`](notebooks/kaggle_gpu_benchmark.ipynb) on a free Kaggle T4 and paste the tables here.
> It runs every configuration below with the same load test (128 requests per level, 128 max tokens, temperature 0.7).

| Setup (Qwen2.5-0.5B-Instruct, T4) | Throughput @ 32 users | p95 latency @ 32 users | GPU memory |
|---|---|---|---|
| Naive (`max_batch_size=1`), fp16 | | | |
| Dynamic batching, fp16 | | | |
| Dynamic batching, INT8 | | | |
| Dynamic batching, 4-bit NF4 | | | |
| vLLM (baseline) | | | |

| Precision | Perplexity | Change vs fp16 |
|---|---|---|
| fp16 | | |
| INT8 | | |
| 4-bit NF4 | | |

### Pipeline check (CPU)

Before the GPU run, the whole pipeline was tested end to end on a 2-core CPU
with a tiny random-weight Llama (hidden size 512, 4 layers). This exercises the
real server, real torch attention and the real load test. **It is not a model
benchmark**: it only shows that batching works and pays off even without a GPU.

![CPU pipeline check](results/cpu-demo/benchmark.png)

| Concurrent users | Naive throughput | Batched throughput | Naive p95 latency | Batched p95 latency |
|---|---|---|---|---|
| 1 | 107 tok/s | 101 tok/s | 0.29 s | 0.32 s |
| 4 | 113 tok/s | 211 tok/s | 0.93 s | 0.53 s |
| 8 | 117 tok/s | 377 tok/s | 1.75 s | 0.69 s |
| 16 | 105 tok/s | **436 tok/s (4.1×)** | 3.28 s | **1.05 s** |

The naive server is flat. It serves one request at a time, so more users only
means more waiting. The batched server's throughput keeps rising with load
while its tail latency stays low.

Reproduce:
```bash
LLMS_MAX_BATCH_SIZE=1  make run-tiny   # terminal 1, then: make bench-naive
LLMS_MAX_BATCH_SIZE=16 make run-tiny   # terminal 1, then: make bench-batched
make plot
```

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

- **Continuous batching.** This server uses *request-level* batching: a new
  request waits until the current batch finishes. vLLM and TGI admit new
  requests at every decode step (iteration-level scheduling), which keeps the
  GPU full when output lengths differ a lot. That is the main reason vLLM is
  faster in the benchmark above.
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
