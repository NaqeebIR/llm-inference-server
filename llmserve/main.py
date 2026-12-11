"""App factory and entry point.

    uvicorn llmserve.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse

from . import __version__
from .api.errors import APIError, api_error_handler, validation_error_handler
from .api.ratelimit import RateLimiter
from .api.routes import router
from .config import Settings, get_settings
from .engine.base import Backend
from .engine.batcher import DynamicBatcher
from .metrics import Metrics

log = logging.getLogger("llmserve")
STATIC = Path(__file__).parent / "static"


def build_backend(s: Settings) -> Backend:
    if s.backend == "simulated":
        from .engine.simulated_backend import SimulatedBackend

        return SimulatedBackend(s.sim_step_base_ms, s.sim_step_per_seq_ms, s.sim_prefill_per_token_ms)
    from .engine.hf_backend import HFBackend

    return HFBackend.load(s.model_id, device=s.device, quantization=s.quantization)


def create_app(settings: Settings | None = None, backend: Backend | None = None, redis_client=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings = settings
        st.metrics = Metrics()
        st.backend = backend or await asyncio.to_thread(build_backend, settings)
        st.batcher = DynamicBatcher(st.backend, st.metrics, settings.max_batch_size, settings.max_wait_ms, settings.max_queue_size)
        st.limiter = RateLimiter(settings.rate_limit_per_minute, settings.redis_url, redis_client)
        await st.batcher.start()
        log.info("ready: %s | max_batch_size=%d max_wait_ms=%.1f", st.backend.info(), settings.max_batch_size, settings.max_wait_ms)
        if settings.auth_enabled and "dev-key-change-me" in settings.api_keys:
            log.warning("using the default dev API key; set LLMS_API_KEYS in production")
        try:
            yield
        finally:
            await st.batcher.stop()
            await st.limiter.close()

    app = FastAPI(title="llmserve", version=__version__, lifespan=lifespan,
                  description="OpenAI-compatible LLM inference server with dynamic batching.")
    app.add_exception_handler(APIError, api_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def playground():
        return FileResponse(STATIC / "index.html")

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def __getattr__(name: str):
    # `uvicorn llmserve.main:app` builds the app lazily, so importing this module
    # (e.g. in tests) doesn't try to load a model.
    if name == "app":
        return create_app()
    raise AttributeError(name)
