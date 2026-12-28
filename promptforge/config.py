"""Settings read from environment variables (see .env.example)."""

import os
from dataclasses import dataclass, field

# Monthly limits per plan. Adjust them to match your real LLM costs.
PLANS = {
    "freelancer": {"price_usd": 29, "runs_per_month": 30, "max_population": 100,
                   "max_calls_per_run": 1500, "seats": 1},
    "team": {"price_usd": 99, "runs_per_month": 150, "max_population": 200,
             "max_calls_per_run": 4000, "seats": 10},
}


def _env(name: str, default: str = ""):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    provider: str = _env("PROMPTFORGE_PROVIDER", "mock")  # mock | anthropic | openai
    db_path: str = _env("PROMPTFORGE_DB", "promptforge.db")
    anthropic_key: str = _env("ANTHROPIC_API_KEY")
    openai_key: str = _env("OPENAI_API_KEY")
    openai_base_url: str = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    # model = runs the candidate prompts; meta_model = writes and judges them
    model: str = _env("PROMPTFORGE_MODEL")
    meta_model: str = _env("PROMPTFORGE_META_MODEL")
    concurrency: int = field(
        default_factory=lambda: int(os.getenv("PROMPTFORGE_CONCURRENCY", "16")))
    stripe_secret: str = _env("STRIPE_SECRET_KEY")
    stripe_webhook_secret: str = _env("STRIPE_WEBHOOK_SECRET")
    stripe_price_freelancer: str = _env("STRIPE_PRICE_FREELANCER")
    stripe_price_team: str = _env("STRIPE_PRICE_TEAM")
    public_url: str = _env("PUBLIC_URL", "http://localhost:8000")
