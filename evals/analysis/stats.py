"""Paired bootstrap, exact McNemar, Wilson CI, and MDE simulation helpers (no LLM calls)."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence


def bootstrap_ci(
    values: Sequence[float | int],
    n: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Return `(ci_low, ci_high)` percentile bootstrap CI for the mean of `values`."""
    vals = [float(v) for v in values]
    m = len(vals)
    if m == 0:
        return None
    if m == 1:
        return (vals[0], vals[0])

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n):
        total = 0.0
        for _j in range(m):
            total += vals[rng.randrange(m)]
        means.append(total / m)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * n))
    hi_idx = min(n - 1, int((1.0 - alpha / 2.0) * n) - 1)
    return (round(means[lo_idx], 6), round(means[hi_idx], 6))


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float] | None:
    """Return 95% Wilson score interval `(lo, hi)` for `successes / total`."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def paired_bootstrap_diff(
    a: Sequence[float | int],
    b: Sequence[float | int],
    *,
    n: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI of `mean(b) - mean(a)` resampling question pairs."""
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length ({len(a)} != {len(b)}).")
    m = len(a)
    if m == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "diff": None,
            "ci_low": None,
            "ci_high": None,
            "status": "inconclusive",
        }

    vals_a = [float(x) for x in a]
    vals_b = [float(x) for x in b]
    diffs = [vb - va for va, vb in zip(vals_a, vals_b)]
    obs_diff = sum(diffs) / m

    if m == 1:
        lo, hi = obs_diff, obs_diff
    else:
        rng = random.Random(seed)
        boot: list[float] = []
        for _ in range(n):
            tot = 0.0
            for _j in range(m):
                tot += diffs[rng.randrange(m)]
            boot.append(tot / m)
        boot.sort()
        lo = boot[max(0, int((alpha / 2.0) * n))]
        hi = boot[min(n - 1, int((1.0 - alpha / 2.0) * n) - 1)]

    supported = (lo > 0.0) or (hi < 0.0)
    return {
        "n": m,
        "mean_a": round(sum(vals_a) / m, 6),
        "mean_b": round(sum(vals_b) / m, 6),
        "diff": round(obs_diff, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "status": "supported" if supported else "inconclusive",
    }


def mcnemar_exact(
    a: Sequence[int],
    b: Sequence[int],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes `(a, b)`."""
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length ({len(a)} != {len(b)}).")
    n_01 = sum(1 for x, y in zip(a, b) if int(x) == 0 and int(y) == 1)
    n_10 = sum(1 for x, y in zip(a, b) if int(x) == 1 and int(y) == 0)
    n_disc = n_01 + n_10
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n_01, n_10)
        tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(0, k + 1))
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": len(a),
        "n_10_a_only": n_10,
        "n_01_b_only": n_01,
        "discordant": n_disc,
        "p_value": round(p_val, 6),
    }


def minimum_detectable_effect(
    n_samples: int,
    *,
    baseline_rate: float = 0.50,
    power: float = 0.80,
    n_sim: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate minimum paired accuracy gain (in probability points) detectable at ~80% power."""
    if n_samples <= 0:
        return {"n": 0, "mde_points": None, "summary": "Insufficient sample size."}

    rng = random.Random(seed)
    z_crit = 1.96
    for step_pct in range(5, 96, 5):
        delta = step_pct / 100.0
        p_b = min(0.99, baseline_rate + delta)
        rejects = 0
        for _ in range(n_sim):
            a_vals = [1 if rng.random() < baseline_rate else 0 for _ in range(n_samples)]
            b_vals = [1 if rng.random() < p_b else 0 for _ in range(n_samples)]
            n_10 = sum(1 for x, y in zip(a_vals, b_vals) if x == 1 and y == 0)
            n_01 = sum(1 for x, y in zip(a_vals, b_vals) if x == 0 and y == 1)
            n_disc = n_10 + n_01
            if n_disc > 0:
                stat = abs(n_01 - n_10) / math.sqrt(n_disc)
                if stat >= z_crit:
                    rejects += 1
        if (rejects / n_sim) >= power:
            return {
                "n": n_samples,
                "mde_points": step_pct,
                "summary": f"With n={n_samples}, only differences of about {step_pct} percentage points or larger are detectable at {int(power * 100)}% power.",
            }
    return {
        "n": n_samples,
        "mde_points": 95,
        "summary": f"With n={n_samples}, even large differences (>90 percentage points) are underpowered.",
    }
