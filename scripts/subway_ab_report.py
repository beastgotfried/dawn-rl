"""Compare arms of a live A/B: survival, score (the game's distance measure), and roof decisions.

Usage: subway_ab_report.py NAME=dir1,dir2,... NAME2=dir3,...   (the first arm is the baseline)
The p-value is a two-sided permutation test on the difference of means (20,000 shuffles).
"""
from __future__ import annotations

import json
import statistics
import sys

import numpy as np


def load(dirs: list[str]) -> list[dict]:
    runs: list[dict] = []
    for directory in dirs:
        for line in open(f"{directory}/run.log", encoding="utf-8"):
            if line.startswith('{"episode"'):
                runs.append(json.loads(line))
    return runs


def permutation_p(a: list[float], b: list[float], rng: np.random.Generator) -> float:
    observed = abs(np.mean(a) - np.mean(b))
    pooled = np.asarray(a + b, dtype=float)
    hits = 0
    for _ in range(20000):
        rng.shuffle(pooled)
        hits += abs(pooled[: len(a)].mean() - pooled[len(a) :].mean()) >= observed
    return hits / 20000


def main() -> int:
    rng = np.random.default_rng(0)
    arms = {item.split("=", 1)[0]: load(item.split("=", 1)[1].split(",")) for item in sys.argv[1:]}
    base_name = next(iter(arms))
    for name, runs in arms.items():
        survival = [r["survival_seconds"] for r in runs]
        score = [r["score"] for r in runs if r.get("score") is not None]
        entries = sum(r.get("roof_entries", 0) for r in runs)
        roof_seconds = sum(r.get("roof_seconds", 0.0) for r in runs)
        line = (
            f"{name:10s} n={len(runs):3d} | survival median {statistics.median(survival):5.1f} mean {statistics.mean(survival):5.1f} s"
            f" | score median {statistics.median(score):6.0f} mean {statistics.mean(score):6.0f}"
            f" | roof entries {entries:3d} ({entries / len(runs):.2f}/run), {roof_seconds / max(1, entries):.2f} s per entry,"
            f" swipes on roof {sum(r.get('roof_swipes', 0) for r in runs)}"
        )
        if name != base_name:
            base = arms[base_name]
            p_surv = permutation_p(survival, [r["survival_seconds"] for r in base], rng)
            p_score = permutation_p(score, [r["score"] for r in base if r.get("score") is not None], rng)
            line += f" | vs {base_name}: p(survival) {p_surv:.3f}, p(score) {p_score:.3f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
