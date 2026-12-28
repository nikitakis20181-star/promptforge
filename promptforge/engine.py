"""The optimiser: generate -> race -> evolve -> A/B test on held-out cases."""

import asyncio
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import fmean

from . import scoring, stats
from .llm import LLMError
from .schemas import OptimizeRequest, OptimizeResult, PromptResult, TestCase

PASS_MARK = 70
FINALISTS = 5
STRATEGIES = [
    "expert role", "step-by-step procedure", "strict output format", "few-shot examples",
    "explicit constraints", "short and direct", "self-verification", "audience-aware",
    "edge-case handling", "checklist",
]


class BudgetExceeded(Exception):
    pass


@dataclass
class Eval:
    score: float
    latency_ms: float
    input_tokens: int
    output_tokens: int


@dataclass
class Candidate:
    prompt: str
    origin: str
    evals: dict[int, Eval] = field(default_factory=dict)  # case index -> result

    def mean(self, cases: list[int]) -> float:
        done = [self.evals[i].score for i in cases if i in self.evals]
        return fmean(done) if done else -1.0


class Optimizer:
    def __init__(self, llm, request: OptimizeRequest, concurrency: int = 5,
                 on_progress: Callable[[str, int], None] | None = None,
                 semaphore: asyncio.Semaphore | None = None):
        self.llm = llm
        self.req = request
        self.rng = random.Random(request.seed)
        # The API passes one shared semaphore so parallel runs share one rate limit.
        self.sem = semaphore or asyncio.Semaphore(concurrency)
        self.input_tokens = 0
        self.output_tokens = 0
        self.on_progress = on_progress or (lambda stage, calls: None)
        self.calls = 0
        self.limit = request.max_calls
        self.errors = 0
        self.last_error = ""
        self.cases: list[TestCase] = []
        self.warnings: list[str] = []

    async def _call(self, system: str, user: str, meta: bool = False):
        if self.calls >= self.limit:
            raise BudgetExceeded
        self.calls += 1
        return await self._send(system, user, meta)

    async def _send(self, system: str, user: str, meta: bool = False):
        async with self.sem:
            reply = await self.llm.complete(system, user, meta=meta)
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        return reply

    async def _evaluate(self, cand: Candidate, index: int) -> None:
        if index in cand.evals:
            return
        case = self.cases[index]
        # Reserve every call of this evaluation up front, so an answer is never
        # paid for without the budget left to judge it.
        cost = 2 if self.req.scorer == "judge" else 1
        if self.calls + cost > self.limit:
            return
        self.calls += cost
        answer = None
        try:
            started = time.perf_counter()
            answer = await self._send(cand.prompt, case.input)
            latency = (time.perf_counter() - started) * 1000
            if self.req.scorer == "judge" and case.expected and scoring.is_exact(answer.text, case):
                score = 100.0
                self.calls -= 1  # identical to the reference: no need to pay a judge
            elif self.req.scorer == "judge":
                verdict = await self._send(
                    scoring.JUDGE_SYSTEM,
                    scoring.judge_payload(self.req.task, case, answer.text), meta=True)
                score = scoring.parse_judge(verdict.text)
            else:
                score = scoring.rule_score(self.req.scorer, answer.text, case)
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            if answer is None:
                self.calls -= cost - 1  # the judge was never called
            # A failed call is "not measured", not a zero score.
            self.errors += 1
            self.last_error = str(exc)[:200]
            return
        cand.evals[index] = Eval(score, latency, answer.input_tokens, answer.output_tokens)

    async def _evaluate_all(self, cands: list[Candidate], cases: list[int]) -> None:
        await asyncio.gather(*(self._evaluate(c, i) for i in cases for c in cands))
        self.on_progress("evaluating", self.calls)

    def _rank(self, cands: list[Candidate], cases: list[int]) -> list[Candidate]:
        # Prefer candidates measured on more cases, then by mean score.
        return sorted(cands, key=lambda c: (sum(i in c.evals for i in cases), c.mean(cases)),
                      reverse=True)

    async def _make_cases(self) -> None:
        system = ('<generate_cases count="8">\nCreate 8 diverse, realistic inputs for the task '
                  'in the user message, including edge cases. Reply with a JSON array of '
                  '{"input": string}.\n</generate_cases>')
        reply = await self._call(system, self.req.task, meta=True)
        raw = scoring.extract_json(reply.text)
        self.cases = [TestCase(input=str(item["input"])[:8000]) for item in raw][:8]

    async def _generate(self, count: int) -> list[str]:
        async def batch(n: int, strategy: str, number: int) -> list[str]:
            system = (f'<generate_prompts count="{n}">\nWrite {n} clearly different system '
                      f'prompts for the task in the user message. Emphasise: {strategy}. '
                      f'Batch {number}. Write them in the language of the task. '
                      'Reply with a JSON array of strings only.\n</generate_prompts>')
            try:
                reply = await self._call(system, self.req.task, meta=True)
                items = scoring.extract_json(reply.text)
                return [p.strip() for p in items if isinstance(p, str) and p.strip()][:n]
            except BudgetExceeded:
                return []
            except (LLMError, ValueError, TypeError) as exc:
                self.errors += 1
                self.last_error = str(exc)[:200]
                return []

        jobs = [batch(min(10, count - start), STRATEGIES[(start // 10) % len(STRATEGIES)],
                      start // 10) for start in range(0, count, 10)]
        return [p for group in await asyncio.gather(*jobs) for p in group]

    async def _breed(self, parents: list[Candidate], number: int) -> str | None:
        system = ('<breed_prompt>\nThe user message is JSON with a task and parent system '
                  'prompts with scores. Combine their strengths (crossover) and make one '
                  f'meaningful change (mutation #{number}). Reply with the new prompt only.\n'
                  '</breed_prompt>')
        user = json.dumps({"task": self.req.task,
                           "parents": [p.prompt for p in parents]}, ensure_ascii=False)
        try:
            return (await self._call(system, user, meta=True)).text.strip() or None
        except BudgetExceeded:
            return None
        except LLMError as exc:
            self.errors += 1
            self.last_error = str(exc)[:200]
            return None

    async def run(self) -> OptimizeResult:
        req = self.req
        self.cases = list(req.test_cases)
        synthetic = not self.cases
        if synthetic:
            if req.scorer != "judge":
                raise ValueError(f"scorer '{req.scorer}' needs test cases with expected values")
            await self._make_cases()
            self.warnings.append("Test cases were generated by the model. Add real examples "
                                 "before trusting the scores.")
        if req.scorer != "judge" and any(not c.expected for c in self.cases):
            raise ValueError(f"scorer '{req.scorer}' needs 'expected' in every test case")
        if len(self.cases) < 2:
            raise ValueError("at least 2 test cases are required")

        if self.llm.model == "mock":
            self.warnings.append("Demo mode: answers and scores are simulated."
                                 + ("" if req.scorer == "judge" else
                                    f" The '{req.scorer}' scorer always gives 0 here."))

        order = list(range(len(self.cases)))
        self.rng.shuffle(order)
        n_holdout = max(1, round(len(order) * 0.4))
        holdout, train = order[:n_holdout], order[n_holdout:]
        if n_holdout < stats.MIN_PAIRS:
            self.warnings.append(
                f"Only {n_holdout} held-out case(s): significance cannot be established. "
                "Provide 13 or more test cases.")

        # Reserve budget so finalists can always be A/B tested on held-out cases.
        per_eval = 2 if req.scorer == "judge" else 1
        reserve = (FINALISTS + 1) * len(holdout) * per_eval
        if reserve >= (req.max_calls - self.calls) // 2:
            raise ValueError(f"max_calls is too small for {len(self.cases)} test cases")
        self.limit = req.max_calls - reserve

        baseline = Candidate(req.baseline_prompt or req.task, "baseline")
        self.on_progress("generating", self.calls)
        pool: dict[str, Candidate] = {baseline.prompt: baseline}
        # Half of the budget at most goes to the first screen (2 cases per prompt).
        affordable = max(3, (self.limit - self.calls) // 2 // (2 * per_eval))
        count = min(req.population - 1, affordable)
        if count < req.population - 1:
            self.warnings.append(f"Call budget allows only {count} of "
                                 f"{req.population - 1} requested variants.")
        for prompt in await self._generate(count):
            pool.setdefault(prompt, Candidate(prompt, "generated"))
        if len(pool) < 2:
            raise ValueError(f"no prompt variants were generated. {self.last_error}")

        # Racing (successive halving): cheap screen for all, more cases for the best.
        survivors = list(pool.values())
        await self._evaluate_all(survivors, train[:2])
        survivors = self._rank(survivors, train[:2])[:25]
        # Use as many training cases as half of the remaining budget can pay for.
        room = (self.limit - self.calls) // 2 // (len(survivors) * per_eval)
        train = train[:max(2, min(len(train), room + 2))]
        await self._evaluate_all(survivors, train)
        survivors = self._rank(survivors, train)[:10]

        # Genetic algorithm with tournament selection and elitism.
        best, stale = survivors[0].mean(train), 0
        for generation in range(1, req.generations + 1):
            if self.calls >= self.limit:
                break
            if best >= 99.5 or stale >= req.patience:
                self.warnings.append(f"Stopped early after {generation - 1} generation(s): "
                                     "no further improvement to gain or found.")
                break
            def pick(group: list[Candidate]) -> Candidate:
                return max(self.rng.sample(group, min(3, len(group))),
                           key=lambda c: c.mean(train))
            pairs = [(pick(survivors), pick(survivors)) for _ in range(8)]
            children = await asyncio.gather(
                *(self._breed(list(p), generation * 100 + i) for i, p in enumerate(pairs)))
            new = []
            for text in children:
                if text and text not in pool:
                    pool[text] = Candidate(text, f"generation {generation}")
                    new.append(pool[text])
            await self._evaluate_all(new, train)
            survivors = self._rank(survivors + new, train)[:10]
            top = survivors[0].mean(train)
            best, stale = (top, 0) if top > best + 0.5 else (best, stale + 1)

        if self.calls >= self.limit:
            self.warnings.append("Call budget reached; the search stopped early.")

        # Final A/B test. Winners are chosen on train data; held-out data only measures them.
        self.limit = req.max_calls
        finalists = [c for c in self._rank(list(pool.values()), train)
                     if c is not baseline and c.evals][:FINALISTS]
        if not finalists:
            raise ValueError(f"no variant could be evaluated. {self.last_error}")
        await self._evaluate_all(finalists + [baseline], holdout)

        results = [self._report(c, train, holdout, baseline) for c in finalists[:3]]
        if self.errors:
            self.warnings.append(f"{self.errors} LLM call(s) failed. Last: {self.last_error}")
        if not any(r.significant for r in results):
            self.warnings.append("No prompt is proven better than the baseline "
                                 "(95% bootstrap interval).")
        tested = sum(1 for c in pool.values() if c.evals and c is not baseline)
        return OptimizeResult(
            top=results, baseline=self._report(baseline, train, holdout, None),
            variants_tested=tested, llm_calls=self.calls,
            input_tokens=self.input_tokens, output_tokens=self.output_tokens,
            train_cases=len(train),
            holdout_cases=len(holdout), synthetic_cases=synthetic, warnings=self.warnings)

    def _report(self, cand: Candidate, train: list[int], holdout: list[int],
                baseline: Candidate | None) -> PromptResult:
        evals = list(cand.evals.values())
        held = [cand.evals[i].score for i in holdout if i in cand.evals]
        out = PromptResult(
            prompt=cand.prompt, origin=cand.origin,
            train_score=round(max(cand.mean(train), 0), 1),
            holdout_score=round(fmean(held), 1) if held else None,
            pass_rate=round(sum(s >= PASS_MARK for s in held) / len(held), 2) if held else None)
        if evals:
            out.avg_latency_ms = round(fmean(e.latency_ms for e in evals), 1)
            out.avg_input_tokens = round(fmean(e.input_tokens for e in evals), 1)
            out.avg_output_tokens = round(fmean(e.output_tokens for e in evals), 1)
        if baseline:
            common = [i for i in holdout if i in cand.evals and i in baseline.evals]
            if common:
                lift, ci, significant = stats.paired_bootstrap(
                    [cand.evals[i].score for i in common],
                    [baseline.evals[i].score for i in common], seed=self.req.seed)
                out.lift_vs_baseline = round(lift, 1)
                out.ci95 = (round(ci[0], 1), round(ci[1], 1))
                out.significant = significant
        return out
