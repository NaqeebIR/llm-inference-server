"""HTTP routes: OpenAI-compatible chat completions + ops endpoints."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from statistics import mean

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..engine.batcher import QueueFullError
from ..engine.sequence import SamplingParams, Sequence
from ..metrics import Metrics
from .auth import authenticate, check_api_key, issue_jwt, key_id
from .errors import APIError
from .schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    TokenRequest,
    TokenResponse,
    Usage,
)

router = APIRouter()


# ------------------------------------------------------------------ chat
@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request, subject: str = Depends(authenticate)):
    st = request.app.state
    settings, metrics = st.settings, st.metrics

    decision = await st.limiter.hit(subject)
    rl_headers = {"X-RateLimit-Limit": str(decision.limit), "X-RateLimit-Remaining": str(decision.remaining)}
    if not decision.allowed:
        metrics.rate_limited.inc()
        raise APIError(429, "Rate limit exceeded. Try again later.", "rate_limit_error", "rate_limit_exceeded",
                       headers=rl_headers | {"Retry-After": str(decision.reset_in)})

    if body.n != 1:
        raise APIError(400, "Only n=1 is supported.", code="unsupported_parameter")
    max_tokens = body.max_completion_tokens or body.max_tokens or settings.default_max_tokens
    if max_tokens > settings.max_tokens_limit:
        raise APIError(400, f"max_tokens must be <= {settings.max_tokens_limit}.", code="max_tokens_too_large")
    stops = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
    if len(stops) > 4:
        raise APIError(400, "At most 4 stop sequences are allowed.", code="too_many_stops")

    backend = st.backend
    prompt_ids = backend.encode_chat([m.model_dump() for m in body.messages])
    if len(prompt_ids) > settings.max_input_tokens:
        raise APIError(400, f"Prompt is {len(prompt_ids)} tokens; the limit is {settings.max_input_tokens}.",
                       code="context_length_exceeded")

    seq = Sequence(
        prompt_ids,
        SamplingParams(max_tokens=max_tokens, temperature=body.temperature, top_p=body.top_p, stop=stops),
        asyncio.get_running_loop(),
        backend.decode,
        backend.eos_token_ids,
    )
    try:
        st.batcher.submit(seq)
    except QueueFullError:
        metrics.requests.labels("overloaded").inc()
        raise APIError(503, "Server is overloaded; please retry.", "server_error", "overloaded", headers={"Retry-After": "1"}) from None
    metrics.prompt_tokens.inc(len(prompt_ids))

    rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = settings.model_name

    if body.stream:
        include_usage = bool(body.stream_options and body.stream_options.include_usage)
        return StreamingResponse(
            _stream(seq, rid, created, model, include_usage, metrics, settings.request_timeout_s),
            media_type="text/event-stream",
            headers=rl_headers | {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    status = "ok"
    try:
        async with asyncio.timeout(settings.request_timeout_s):
            async for ev in seq.events():
                if ev.kind == "error":
                    status = "error"
                    raise APIError(500, ev.text, "server_error", "generation_failed")
    except TimeoutError:
        status = "timeout"
        seq.cancel()
        raise APIError(504, "Generation timed out.", "server_error", "timeout") from None
    except asyncio.CancelledError:  # client hung up while waiting
        status = "cancelled"
        seq.cancel()
        raise
    finally:
        _record(metrics, seq, status)

    resp = ChatCompletionResponse(
        id=rid, created=created, model=model,
        choices=[Choice(message=ChatMessage(role="assistant", content=seq.text), finish_reason=seq.finish_reason)],
        usage=_usage(seq),
    )
    return JSONResponse(resp.model_dump(), headers=rl_headers)


async def _stream(seq: Sequence, rid: str, created: int, model: str, include_usage: bool, metrics: Metrics, timeout: float):
    def sse(obj: dict) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def chunk(delta: dict, finish: str | None = None) -> str:
        return sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    finished, status = False, "ok"
    try:
        yield chunk({"role": "assistant", "content": ""})
        async with asyncio.timeout(timeout):
            async for ev in seq.events():
                if ev.kind == "delta":
                    yield chunk({"content": ev.text})
                elif ev.kind == "done":
                    finished = True
                    yield chunk({}, ev.finish_reason)
                else:
                    finished, status = True, "error"
                    yield sse({"error": {"message": ev.text, "type": "server_error", "code": "generation_failed"}})
        if include_usage:
            yield sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [], "usage": _usage(seq).model_dump()})
        yield "data: [DONE]\n\n"
    except TimeoutError:
        status = "timeout"
        yield sse({"error": {"message": "Generation timed out.", "type": "server_error", "code": "timeout"}})
    finally:
        if not finished:  # timeout or the client disconnected mid-stream
            status = "cancelled" if status == "ok" else status
            seq.cancel()
        _record(metrics, seq, status)


def _usage(seq: Sequence) -> Usage:
    p, c = len(seq.prompt_ids), seq.completion_tokens
    return Usage(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


def _record(metrics: Metrics, seq: Sequence, status: str) -> None:
    metrics.requests.labels(status).inc()
    metrics.completion_tokens.inc(seq.completion_tokens)
    end = seq.t_done or time.perf_counter()
    metrics.latency.observe(end - seq.t_submit)
    if seq.t_first_token is not None:
        metrics.ttft.observe(seq.t_first_token - seq.t_submit)


# ------------------------------------------------------------------ auth
@router.post("/auth/token", response_model=TokenResponse)
async def token(body: TokenRequest, request: Request):
    settings = request.app.state.settings
    if not check_api_key(settings, body.api_key):
        raise APIError(401, "Invalid API key.", "authentication_error", "invalid_api_key")
    tok, ttl = issue_jwt(settings, key_id(body.api_key))
    return TokenResponse(access_token=tok, expires_in=ttl)


# ------------------------------------------------------------------ ops
@router.get("/v1/models")
async def models(request: Request, _: str = Depends(authenticate)):
    name = request.app.state.settings.model_name
    return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "llmserve"}]}


@router.get("/health")
async def health(request: Request):
    st = request.app.state
    sizes = st.batcher.batch_sizes
    return {
        "status": "ok",
        **st.backend.info(),
        "max_batch_size": st.batcher.max_batch_size,
        "queue_depth": st.batcher.queue_depth,
        "batches_run": st.batcher.batches_run,
        "avg_batch_size": round(mean(sizes), 2) if sizes else None,
        "rate_limiter": st.limiter.backend,
    }


@router.get("/metrics")
async def metrics(request: Request):
    return Response(generate_latest(request.app.state.metrics.registry), media_type=CONTENT_TYPE_LATEST)
