"""Settings from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    act_index: Path = field(default_factory=lambda: Path(_env("ACT_INDEX", "data/act_index.json")))
    max_steps: int = field(default_factory=lambda: int(_env("MAX_STEPS", "8")))
    min_interval: float = field(default_factory=lambda: float(_env("MIN_INTERVAL", "4.5")))  # seconds between LLM calls


DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "gemini": "gemini-3.5-flash-lite",
    "fake": "fake",
}


def get_settings() -> Settings:
    return Settings()
