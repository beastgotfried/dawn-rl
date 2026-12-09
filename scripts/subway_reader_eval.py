"""Measure consensus label quality on the held-out episodes of a dataset with known actions.

For each action: how many steps got that label, how many of those labels are right (at the
exact step, and within one step), and how many of the true actions got a label at all.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from dawn_rl.subway.reader import load_consensus_reader

NAMES = ["NOOP", "LEFT", "RIGHT", "JUMP", "ROLL"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--readers", nargs="+", required=True)
    parser.add_argument("--min-confidence", type=float, nargs="+", default=[0.9])
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = np.load(args.dataset)
    truth = data["actions"].astype(int)
    steps = [e["steps"] for e in json.load(open(args.dataset.replace(".npz", ".json")))["episodes"]]
    bounds = np.cumsum([0] + steps)
    held = [e for e in range(args.holdout_every - 1, len(steps), args.holdout_every)]
    index = np.concatenate([np.arange(bounds[e], bounds[e + 1]) for e in held])
    screens = data["screens"][index]
    truth = truth[index]
    held_steps = [steps[e] for e in held]
    episode = np.repeat(np.arange(len(held_steps)), held_steps)
    consensus = load_consensus_reader(args.readers, device=args.device)

    def near(array: np.ndarray, i: int, action: int) -> bool:
        return any(0 <= j < len(array) and episode[j] == episode[i] and array[j] == action for j in (i - 1, i, i + 1))

    for threshold in args.min_confidence:
        labels, _ = consensus.read(screens, held_steps, min_confidence=threshold)
        report = {"min_confidence": threshold, "held_out_steps": int(len(truth)), "labelled_share": round(float((labels >= 0).mean()), 3)}
        for action, name in enumerate(NAMES):
            said = np.flatnonzero(labels == action)
            real = np.flatnonzero(truth == action)
            exact = int((truth[said] == action).sum())
            within_one = sum(near(truth, i, action) for i in said)
            found = sum(near(labels, i, action) for i in real)
            report[name] = {
                "labels": int(len(said)), "right_exact": exact, "right_within_1": int(within_one),
                "precision_within_1": round(within_one / max(1, len(said)), 4),
                "true_count": int(len(real)), "true_found_share": round(found / max(1, len(real)), 3),
            }
        wrong_noop = np.flatnonzero((labels == 0) & (truth > 0))
        report["swipes_labelled_as_no_action"] = int(len(wrong_noop))
        print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
