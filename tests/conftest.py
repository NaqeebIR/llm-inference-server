import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmserve.config import Settings  # noqa: E402
from llmserve.engine.simulated_backend import SimulatedBackend  # noqa: E402
from llmserve.main import create_app  # noqa: E402

API_KEY = "test-key"


def make_settings(**kw) -> Settings:
    base = dict(backend="simulated", api_keys=[API_KEY], rate_limit_per_minute=1000, max_batch_size=8,
                max_wait_ms=20, served_model_name="test-model", _env_file=None)
    return Settings(**(base | kw))


def fast_sim() -> SimulatedBackend:
    return SimulatedBackend(step_base_ms=2, step_per_seq_ms=0.1, prefill_per_token_ms=0)


@pytest.fixture
def make_client():
    """Factory: `async with make_client(**settings) as client:` runs the app's lifespan."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _make(backend=None, redis_client=None, **kw):
        app = create_app(make_settings(**kw), backend=backend or fast_sim(), redis_client=redis_client)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test",
                                         headers={"Authorization": f"Bearer {API_KEY}"}) as c:
                c.app = app
                yield c

    return _make


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_tiny_model import build

    return build(str(tmp_path_factory.mktemp("tiny")))
