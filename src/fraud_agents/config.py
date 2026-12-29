"""All settings come from environment variables, so the same code runs on a laptop, in CI and in Lambda."""

import os
from dataclasses import dataclass, field

# USD per 1M tokens: input, input read from cache, output. Checked December 2026; prices change.
PRICES = {"bedrock": (0.33, 0.0825, 2.75), "gemini": (0.30, 0.03, 2.50)}


def _env(name: str, default: str):
    return field(default_factory=lambda: os.environ.get(name, default))


def _int(name: str, default: int):
    return field(default_factory=lambda: int(os.environ.get(name, default)))


def _flag(name: str):
    return field(default_factory=lambda: os.environ.get(name, "1") != "0")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = _env("LLM_PROVIDER", "scripted")  # scripted | gemini | bedrock
    model_id: str = _env("MODEL_ID", "us.amazon.nova-2-lite-v1:0")
    bedrock_region: str = _env("BEDROCK_REGION", "us-east-1")  # where the model quota is; may differ from the stack
    region: str = _env("AWS_REGION", "ap-south-1")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""), repr=False)
    gemini_rpm: int = _int("GEMINI_RPM", 10)  # the free tier allows only a few requests a minute
    # Guardrail limits
    max_case_tokens: int = _int("MAX_CASE_TOKENS", 60_000)
    max_tool_rounds: int = _int("MAX_TOOL_ROUNDS", 8)
    max_revisions: int = _int("MAX_REVISIONS", 2)
    # Policy: closing an alert above this amount always needs a person
    auto_close_limit_inr: int = _int("AUTO_CLOSE_LIMIT_INR", 100_000)
    auto_close_min_confidence: float = 0.8
    # Speed and cost. Each can be switched off to measure what it adds.
    prompt_cache: bool = _flag("PROMPT_CACHE")  # reuse the start of a growing conversation
    prefetch: bool = _flag("PREFETCH")  # fetch the facts every case needs before the first model call
    scripted_latency_ms: int = _int("SCRIPTED_LATENCY_MS", 0)  # make the stand-in model slow, to practise measuring
    # AWS resources. Empty means "use the in-memory version".
    cases_table: str = _env("CASES_TABLE", "")
    checkpoints_table: str = _env("CHECKPOINTS_TABLE", "")
    memory_table: str = _env("MEMORY_TABLE", "")
    queue_url: str = _env("QUEUE_URL", "")
    # Two keys give two roles: an analyst opens cases, an approver decides them.
    analyst_key: str = _env("ANALYST_KEY", "local-analyst")
    approver_key: str = _env("APPROVER_KEY", "local-approver")

    @property
    def model_name(self) -> str:
        return {"bedrock": self.model_id, "gemini": self.gemini_model}.get(self.llm_provider, "scripted")

    def cost(self, tokens_in: int, cached: int, tokens_out: int) -> float:
        """An estimate at paid prices. Gemini's free tier costs nothing."""
        full, reused, out = PRICES.get(self.llm_provider, PRICES["bedrock"])
        return ((tokens_in - cached) * full + cached * reused + tokens_out * out) / 1e6
