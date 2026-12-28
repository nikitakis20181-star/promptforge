import asyncio

import pytest

from promptforge.engine import Optimizer
from promptforge.llm import Completion, LLMError, MockLLM
from promptforge.schemas import OptimizeRequest, TestCase
from promptforge.scoring import extract_json
from promptforge.stats import paired_bootstrap

TASK = "Classify the sentiment of a product review"


def run(llm=None, **kwargs):
    return asyncio.run(Optimizer(llm or MockLLM(), OptimizeRequest(task=TASK, **kwargs)).run())


def cases(n):
    return [TestCase(input=f"review {i}") for i in range(n)]


def test_returns_top3_and_respects_budget():
    result = run(test_cases=cases(15))
    assert len(result.top) == 3
    assert result.variants_tested >= 50
    assert result.llm_calls <= 1500
    assert result.train_cases + result.holdout_cases == 15
    assert result.top[0].holdout_score > result.baseline.holdout_score
    assert result.top[0].significant


def test_small_budget_still_ab_tests():
    result = run(test_cases=cases(10), max_calls=200)
    assert result.llm_calls <= 200
    assert all(r.holdout_score is not None for r in result.top)
    assert any("budget" in w for w in result.warnings)


def test_answer_failure_does_not_consume_judge_budget():
    class Flaky(MockLLM):
        sent = 0

        async def complete(self, system, user, *, meta=False):
            self.sent += 1
            if not meta and self.sent % 7 == 0:
                raise LLMError("HTTP 529")
            return await super().complete(system, user, meta=meta)

    llm = Flaky()
    result = run(llm, test_cases=cases(10), population=20)
    assert result.llm_calls == llm.sent
    assert any("failed" in w for w in result.warnings)


def test_generates_cases_and_warns():
    result = run(population=12, generations=1)
    assert result.synthetic_cases
    assert any("generated" in w for w in result.warnings)


def test_rule_scorer_requires_expected():
    with pytest.raises(ValueError):
        run(test_cases=cases(5), scorer="exact")


def test_total_llm_failure_is_an_error_not_zero_scores():
    class Broken(MockLLM):
        async def complete(self, system, user, *, meta=False):
            raise LLMError("HTTP 401")

    with pytest.raises(ValueError, match="401"):
        run(Broken(), test_cases=cases(5))


def test_bootstrap():
    lift, ci, significant = paired_bootstrap([90] * 8, [50] * 8)
    assert lift == 40 and ci == (40, 40) and significant
    assert not paired_bootstrap([90, 90], [50, 50])[2]  # too few pairs
    assert not paired_bootstrap([60] * 8, [60] * 8)[2]


def test_extract_json_from_fenced_reply():
    assert extract_json('Sure:\n```json\n["a", "b"]\n```') == ["a", "b"]


@pytest.mark.parametrize("max_calls", [40, 100, 300, 1500])
@pytest.mark.parametrize("n", [2, 8, 15, 50])
def test_any_budget_gives_result_or_clear_error(max_calls, n):
    try:
        result = run(test_cases=cases(n), max_calls=max_calls)
    except ValueError as exc:
        assert "max_calls" in str(exc)
    else:
        assert result.llm_calls <= max_calls and result.top


def test_early_stop_and_exact_match_skip_judge():
    class Perfect(MockLLM):
        judged = 0

        async def complete(self, system, user, *, meta=False):
            if "<judge>" in system:
                self.judged += 1
            if not meta:
                return Completion("yes", 1, 1)
            return await super().complete(system, user, meta=meta)

    llm = Perfect()
    result = run(llm, test_cases=[TestCase(input=str(i), expected="Yes") for i in range(10)],
                 population=20)
    assert llm.judged == 0
    assert any("Stopped early" in w for w in result.warnings)
    assert result.output_tokens > 0
