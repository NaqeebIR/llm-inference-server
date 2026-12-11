"""End-to-end API tests (simulated backend, so they run in seconds on any CPU)."""

import asyncio
import json

import pytest
from conftest import API_KEY

CHAT = {"messages": [{"role": "user", "content": "hello server"}], "max_tokens": 6}


def sse_events(text: str) -> list:
    out = []
    for block in text.strip().split("\n\n"):
        data = block.removeprefix("data: ")
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


async def test_chat_completion(make_client):
    async with make_client() as c:
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "chat.completion" and body["model"] == "test-model"
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["choices"][0]["message"]["content"]
        assert body["usage"]["completion_tokens"] == 6
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + 6
        assert r.headers["x-ratelimit-limit"] == "1000"


async def test_streaming_matches_openai_format(make_client):
    async with make_client() as c:
        r = await c.post("/v1/chat/completions", json=CHAT | {"stream": True, "stream_options": {"include_usage": True}})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        ev = sse_events(r.text)
        assert ev[-1] == "[DONE]"
        assert ev[0]["choices"][0]["delta"]["role"] == "assistant"
        assert ev[-2]["usage"]["completion_tokens"] == 6 and ev[-2]["choices"] == []
        finals = [e for e in ev[:-2] if e["choices"][0]["finish_reason"]]
        assert len(finals) == 1 and finals[0]["choices"][0]["finish_reason"] == "length"
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-2])
        assert len(text.split()) == 6


async def test_streamed_text_equals_non_streamed(make_client):
    async with make_client() as c:
        plain = (await c.post("/v1/chat/completions", json=CHAT)).json()["choices"][0]["message"]["content"]
        ev = sse_events((await c.post("/v1/chat/completions", json=CHAT | {"stream": True})).text)
        streamed = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1])
        assert streamed == plain


async def test_concurrent_requests_are_batched(make_client):
    async with make_client(max_batch_size=16, max_wait_ms=50) as c:
        rs = await asyncio.gather(*(c.post("/v1/chat/completions", json=CHAT) for _ in range(12)))
        assert all(r.status_code == 200 for r in rs)
        health = (await c.get("/health")).json()
        assert health["avg_batch_size"] > 1


async def test_auth(make_client):
    async with make_client() as c:
        r = await c.post("/v1/chat/completions", json=CHAT, headers={"Authorization": ""})
        assert r.status_code == 401 and r.json()["error"]["code"] == "missing_token"
        r = await c.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer nope"})
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"


async def test_jwt_flow(make_client):
    async with make_client() as c:
        assert (await c.post("/auth/token", json={"api_key": "wrong"})).status_code == 401
        tok = (await c.post("/auth/token", json={"api_key": API_KEY})).json()
        assert tok["token_type"] == "bearer" and tok["expires_in"] == 3600
        r = await c.post("/v1/chat/completions", json=CHAT, headers={"Authorization": f"Bearer {tok['access_token']}"})
        assert r.status_code == 200


async def test_expired_jwt_rejected(make_client):
    async with make_client(jwt_expire_minutes=-1) as c:
        tok = (await c.post("/auth/token", json={"api_key": API_KEY})).json()["access_token"]
        r = await c.post("/v1/chat/completions", json=CHAT, headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 401 and r.json()["error"]["code"] == "token_expired"


async def test_rate_limit_in_memory(make_client):
    async with make_client(rate_limit_per_minute=2) as c:
        codes = [(await c.post("/v1/chat/completions", json=CHAT)).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert "retry-after" in r.headers and r.json()["error"]["type"] == "rate_limit_error"


async def test_rate_limit_redis(make_client):
    fakeredis = pytest.importorskip("fakeredis")
    redis = fakeredis.FakeAsyncRedis()
    async with make_client(rate_limit_per_minute=1, redis_client=redis) as c:
        assert (await c.post("/v1/chat/completions", json=CHAT)).status_code == 200
        assert (await c.post("/v1/chat/completions", json=CHAT)).status_code == 429
        assert (await c.get("/health")).json()["rate_limiter"] == "redis"


@pytest.mark.parametrize(
    "patch,code",
    [
        ({"n": 2}, "unsupported_parameter"),
        ({"max_tokens": 10_000}, "max_tokens_too_large"),
        ({"stop": ["a", "b", "c", "d", "e"]}, "too_many_stops"),
        ({"messages": [{"role": "user", "content": "word " * 50}]}, "context_length_exceeded"),
    ],
)
async def test_validation(make_client, patch, code):
    async with make_client(max_input_tokens=20) as c:
        r = await c.post("/v1/chat/completions", json=CHAT | patch)
        assert r.status_code == 400 and r.json()["error"]["code"] == code


async def test_bad_body_is_openai_style_400(make_client):
    async with make_client() as c:
        r = await c.post("/v1/chat/completions", json={"messages": []})
        assert r.status_code == 400 and "messages" in r.json()["error"]["message"]


async def test_overload_returns_503(make_client):
    from llmserve.engine.simulated_backend import SimulatedBackend

    slow = SimulatedBackend(step_base_ms=50, step_per_seq_ms=0, prefill_per_token_ms=0)
    async with make_client(backend=slow, max_queue_size=1, max_batch_size=1, max_wait_ms=0) as c:
        rs = await asyncio.gather(*(c.post("/v1/chat/completions", json=CHAT) for _ in range(6)))
        codes = sorted(r.status_code for r in rs)
        assert 503 in codes and 200 in codes


async def test_models_health_metrics(make_client):
    async with make_client() as c:
        assert (await c.get("/v1/models")).json()["data"][0]["id"] == "test-model"
        await c.post("/v1/chat/completions", json=CHAT)
        h = (await c.get("/health")).json()
        assert h["status"] == "ok" and h["batches_run"] >= 1
        m = (await c.get("/metrics")).text
        assert 'llms_requests_total{status="ok"} 1.0' in m
        assert "llms_batch_size_bucket" in m and "llms_time_to_first_token_seconds" in m
        assert (await c.get("/")).status_code == 200
