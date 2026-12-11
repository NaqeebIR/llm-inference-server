"""Prometheus metrics. Each app instance gets its own registry (keeps tests isolated)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 120)
_TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("llms_requests_total", "Finished chat requests", ["status"], registry=r)
        self.latency = Histogram("llms_request_latency_seconds", "End-to-end request latency", buckets=_LATENCY_BUCKETS, registry=r)
        self.ttft = Histogram("llms_time_to_first_token_seconds", "Time to first token", buckets=_TTFT_BUCKETS, registry=r)
        self.prompt_tokens = Counter("llms_prompt_tokens_total", "Prompt tokens processed", registry=r)
        self.completion_tokens = Counter("llms_completion_tokens_total", "Tokens generated", registry=r)
        self.batch_size = Histogram("llms_batch_size", "Sequences per engine batch", buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256), registry=r)
        self.batch_seconds = Histogram("llms_batch_duration_seconds", "Wall time of one engine batch", buckets=_LATENCY_BUCKETS, registry=r)
        self.queue_depth = Gauge("llms_queue_depth", "Requests waiting for the engine", registry=r)
        self.running = Gauge("llms_running_sequences", "Sequences in the current batch", registry=r)
        self.rate_limited = Counter("llms_rate_limited_total", "Requests rejected by the rate limiter", registry=r)
