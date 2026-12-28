"""Request and result models shared by the engine, API and CLI."""

from typing import Literal

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    __test__ = False  # not a pytest class

    input: str = Field(min_length=1, max_length=8000)
    expected: str | None = Field(default=None, max_length=8000)


class OptimizeRequest(BaseModel):
    task: str = Field(min_length=10, max_length=4000, description="What the prompt must do")
    test_cases: list[TestCase] = Field(default_factory=list, max_length=50)
    scorer: Literal["judge", "exact", "contains"] = "judge"
    baseline_prompt: str | None = Field(default=None, max_length=8000)
    population: int = Field(default=100, ge=4, le=200)
    generations: int = Field(default=3, ge=0, le=10)
    max_calls: int = Field(default=1500, ge=20, le=4000)
    patience: int = Field(default=2, ge=1, le=10)  # generations without improvement
    seed: int = 0


class PromptResult(BaseModel):
    prompt: str
    origin: str
    train_score: float
    holdout_score: float | None = None
    pass_rate: float | None = None
    avg_latency_ms: float = 0
    avg_input_tokens: float = 0
    avg_output_tokens: float = 0
    lift_vs_baseline: float | None = None
    ci95: tuple[float, float] | None = None
    significant: bool = False


class OptimizeResult(BaseModel):
    top: list[PromptResult]
    baseline: PromptResult
    variants_tested: int
    llm_calls: int
    input_tokens: int = 0
    output_tokens: int = 0
    train_cases: int
    holdout_cases: int
    synthetic_cases: bool
    warnings: list[str]
