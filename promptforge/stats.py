"""Paired bootstrap for A/B comparison of two prompts on the same test cases."""

import random
from statistics import fmean

MIN_PAIRS = 5  # below this we never claim significance


def paired_bootstrap(candidate: list[float], baseline: list[float], seed: int = 0,
                     samples: int = 5000) -> tuple[float, tuple[float, float], bool]:
    """Return (mean difference, 95% CI, significantly better?)."""
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("score lists must be non-empty and of equal length")
    diffs = [c - b for c, b in zip(candidate, baseline, strict=True)]
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(samples))
    ci = (means[int(samples * 0.025)], means[int(samples * 0.975) - 1])
    return fmean(diffs), ci, len(diffs) >= MIN_PAIRS and ci[0] > 0
