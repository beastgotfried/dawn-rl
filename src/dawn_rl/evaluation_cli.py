"""Offline evaluation-plan preparation and audit; never opens a device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import analyze_evaluation, load_plan, make_identity, make_plan, publish_once, read_json


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan", help="Create a new immutable plan; no inference or device access")
    prepare.add_argument("--candidate", action="append", required=True, metavar="ID=CHECKPOINT")
    prepare.add_argument("--config", required=True, type=Path)
    prepare.add_argument("--calibration", required=True, type=Path)
    prepare.add_argument("--source-file", action="append", required=True, type=Path)
    prepare.add_argument("--course", required=True)
    prepare.add_argument("--vehicle", required=True)
    prepare.add_argument("--settings", required=True, type=Path, help="JSON operating settings, including vehicle upgrades")
    prepare.add_argument("--mode", action="append", choices=("stochastic", "deterministic"))
    prepare.add_argument("--attempts-per-candidate", type=int, default=30)
    prepare.add_argument("--max-seconds", type=float, default=7200)
    prepare.add_argument("--max-episode-seconds", type=float, default=180)
    prepare.add_argument("--max-steps", type=int, default=2048)
    prepare.add_argument("--seed", type=int, default=74021)
    prepare.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("check", help="Check the plan and all source/checkpoint hashes locally")
    check.add_argument("plan", type=Path)
    report = commands.add_parser("report", help="Recompute selection from immutable attempt records")
    report.add_argument("directory", type=Path)
    report.add_argument("--output", type=Path)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "plan":
        candidates = []
        for value in args.candidate:
            if "=" not in value:
                raise ValueError("candidate must be ID=CHECKPOINT")
            name, path = value.split("=", 1)
            candidates.append({"id": name, "checkpoint": path})
        identity = make_identity(configuration=args.config, calibration=args.calibration,
                                 source_files=args.source_file, course=args.course,
                                 vehicle=args.vehicle, settings=read_json(args.settings))
        plan = make_plan(candidates, identity, modes=args.mode or ("stochastic", "deterministic"),
                         attempts_per_candidate=args.attempts_per_candidate, seed=args.seed,
                         max_seconds=args.max_seconds, max_episode_seconds=args.max_episode_seconds,
                         max_steps=args.max_steps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        publish_once(args.output, plan)
        output = {"plan": str(args.output.resolve()), "plan_sha256": plan["plan_sha256"],
                  "planned_attempts":len(plan["schedule"]), "device_contacted":False}
    elif args.command == "check":
        plan = load_plan(args.plan, verify_files=True)
        output = {"valid":True, "plan_sha256":plan["plan_sha256"], "device_contacted":False,
                  "native_readiness":False}
    else:
        output = analyze_evaluation(args.directory)
        if args.output:
            publish_once(args.output, output)
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
