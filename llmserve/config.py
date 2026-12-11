"""Runtime configuration, read from environment variables prefixed with ``LLMS_``."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLMS_", env_file=".env", extra="ignore")

    # --- Model / backend -------------------------------------------------
    backend: Literal["hf", "simulated"] = "hf"
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    served_model_name: str | None = None  # name exposed by the API; defaults to model_id
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:0" ...
    quantization: Literal["none", "fp16", "bf16", "int8", "4bit"] = "none"

    # --- Batching ---------------------------------------------------------
    max_batch_size: int = Field(16, ge=1, le=256)  # 1 == naive, one request at a time
    max_wait_ms: float = Field(10.0, ge=0)  # how long the first request waits for company
    max_queue_size: int = Field(256, ge=1)

    # --- Limits -----------------------------------------------------------
    default_max_tokens: int = 256
    max_tokens_limit: int = 1024
    max_input_tokens: int = 2048
    request_timeout_s: float = 120.0

    # --- Auth -------------------------------------------------------------
    auth_enabled: bool = True
    api_keys: Annotated[list[str], NoDecode] = ["dev-key-change-me"]
    jwt_secret: str = "change-this-secret-in-production-please-32b"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # --- Rate limiting ----------------------------------------------------
    rate_limit_per_minute: int = 120  # 0 disables
    redis_url: str | None = None  # e.g. redis://redis:6379/0 ; in-memory if unset

    # --- Simulated backend (CPU-only demos/tests) -------------------------
    sim_step_base_ms: float = 20.0  # cost of one decode step for batch of 1
    sim_step_per_seq_ms: float = 1.0  # extra cost per sequence in the batch
    sim_prefill_per_token_ms: float = 0.05

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, v):
        if isinstance(v, str):
            return [k.strip() for k in v.split(",") if k.strip()]
        return v

    @property
    def model_name(self) -> str:
        return self.served_model_name or self.model_id


@lru_cache
def get_settings() -> Settings:
    return Settings()
