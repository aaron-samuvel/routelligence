"""Runtime configuration from environment / .env. Invalid values stop the process at startup."""

from __future__ import annotations

from functools import lru_cache
from urllib.parse import urlparse

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SCORERS = ("logprob", "verifier", "consistency")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    upstream_base_url: str = "http://127.0.0.1:11434/v1"  # Ollama's OpenAI-compatible API
    upstream_api_key: str = "ollama"
    upstream_timeout_s: float = 600.0

    cheap_model: str = "qwen2.5:0.5b"
    strong_model: str = "llama3.2:3b"
    routed_model_names: str = "auto,routelligence"  # request model names that trigger routing

    scorer: str = "logprob"  # logprob | verifier | consistency
    consistency_samples: int = 3
    calibration_file: str = "results/calibration.json"
    error_budget: float = 0.02
    default_threshold: float = 0.80  # used when no matching calibration file exists

    # YAML routing policy (optional): per-rule action (cascade | cheap | strong), budget, threshold, models
    policy_file: str = ""

    # Model-down fallback + circuit breaker
    fallback: bool = True  # cheap down -> strong; strong down during escalation -> keep cheap answer
    breaker_failures: int = 3  # consecutive failures before a model is skipped
    breaker_cooldown_s: float = 30.0

    # Optional VeraCache integration: send strong-model calls through a VeraCache proxy so expensive
    # answers are cached (cheap calls stay direct because routing needs their logprobs).
    veracache_url: str = ""  # e.g. http://127.0.0.1:8000/v1 ; empty = off
    veracache_api_key: str = ""
    veracache_tenant: str = "routelligence"

    # Security / limits
    api_keys: str = ""  # "key1:tenant1,key2:tenant2" ; empty = open (bind to localhost!)
    admin_token: str = ""  # empty = admin endpoints only from localhost
    rate_limit_rpm: float = 0.0  # per tenant; 0 = off
    rate_limit_burst: int = 0  # 0 = same as rpm
    max_body_bytes: int = 1_000_000

    # Example prices (USD per 1M tokens) used ONLY for the estimated-cost metric and cost budgets (assumption)
    price_cheap_per_mtok: float = 0.05
    price_strong_per_mtok: float = 0.30

    log_format: str = "json"
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8100

    @field_validator("upstream_base_url", "veracache_url")
    @classmethod
    def _url(cls, v: str, info):
        if v and urlparse(v).scheme not in ("http", "https"):
            raise ValueError(f"{info.field_name.upper()} must be an http(s) URL, got {v!r}")
        return v.rstrip("/")

    @field_validator("scorer")
    @classmethod
    def _scorer(cls, v: str):
        if v not in SCORERS:
            raise ValueError(f"SCORER must be one of {SCORERS}, got {v!r}")
        return v

    @field_validator("error_budget")
    @classmethod
    def _budget(cls, v: float):
        if not 0 < v < 1:
            raise ValueError("ERROR_BUDGET must be between 0 and 1 (e.g. 0.02)")
        return v

    @field_validator("default_threshold")
    @classmethod
    def _thr(cls, v: float):
        if not 0 <= v <= 1:
            raise ValueError("DEFAULT_THRESHOLD must be in [0, 1]")
        return v

    @field_validator("log_format")
    @classmethod
    def _fmt(cls, v: str):
        if v not in ("json", "text"):
            raise ValueError("LOG_FORMAT must be json or text")
        return v

    @field_validator("port")
    @classmethod
    def _port(cls, v: int):
        if not 0 < v < 65536:
            raise ValueError("PORT must be 1-65535")
        return v

    @model_validator(mode="after")
    def _numbers(self):
        for n in ("consistency_samples", "breaker_failures"):
            if getattr(self, n) < 1:
                raise ValueError(f"{n.upper()} must be >= 1")
        for n in (
            "upstream_timeout_s",
            "breaker_cooldown_s",
            "rate_limit_rpm",
            "price_cheap_per_mtok",
            "price_strong_per_mtok",
            "rate_limit_burst",
            "max_body_bytes",
        ):
            if getattr(self, n) < 0:
                raise ValueError(f"{n.upper()} must be >= 0")
        if not self.cheap_model or not self.strong_model:
            raise ValueError("CHEAP_MODEL and STRONG_MODEL are required")
        self.tenant_keys()  # validates API_KEYS
        return self

    @property
    def routed_names(self) -> set[str]:
        return {x.strip() for x in self.routed_model_names.split(",") if x.strip()}

    def tenant_keys(self) -> dict[str, str]:
        out = {}
        for part in filter(None, (p.strip() for p in self.api_keys.split(","))):
            key, _, tenant = part.partition(":")
            if len(key) < 8 or not tenant:
                raise ValueError("API_KEYS entries must look like 'key:tenant' with keys of at least 8 characters")
            out[key] = tenant
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
