"""Fixed-window rate limiter: N requests per caller per minute.

Redis is used when LLMS_REDIS_URL is set, so several server replicas share one
budget per caller. Without Redis an in-process dict is used (fine for one
replica). If Redis goes down we *fail open*: serving users matters more than
strict limits, and the error is logged.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Decision:
    allowed: bool
    limit: int
    remaining: int
    reset_in: int  # seconds until the window resets


class RateLimiter:
    def __init__(self, per_minute: int, redis_url: str | None = None, redis_client=None):
        self.limit = per_minute
        self._redis = redis_client
        if self._redis is None and redis_url:
            import redis.asyncio as redis

            self._redis = redis.from_url(redis_url)
        self._local: dict[str, tuple[int, int]] = {}

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    async def hit(self, subject: str) -> Decision:
        if self.limit <= 0:
            return Decision(True, 0, 0, 0)
        now = time.time()
        window = int(now // 60)
        reset_in = 60 - int(now % 60)

        count = None
        if self._redis is not None:
            key = f"rl:{subject}:{window}"
            try:
                pipe = self._redis.pipeline()
                pipe.incr(key)
                pipe.expire(key, 61)
                count = int((await pipe.execute())[0])
            except Exception as e:  # noqa: BLE001
                log.warning("rate limiter: redis unavailable (%s); failing open", e)
                return Decision(True, self.limit, self.limit, reset_in)
        else:
            w, c = self._local.get(subject, (window, 0))
            count = (c if w == window else 0) + 1
            self._local[subject] = (window, count)
            if len(self._local) > 100_000:  # tiny GC for stale callers
                self._local = {k: v for k, v in self._local.items() if v[0] == window}

        return Decision(count <= self.limit, self.limit, max(0, self.limit - count), reset_in)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
