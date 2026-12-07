"""Collect, replay, learn from, and run policies on verified Hermes benchmark trees."""

import argparse
import json
from pathlib import Path
import sys

from agent.exploration_benchmark import ATTEMPT_BUDGETS, BenchmarkRun
from utils import atomic_json_write

from .live import run_benchmark, task_id


def _replay_command(args: argparse.Namespace) -> int:
    from .learn import load_policy, read_json
    from .replay import compare

    run = BenchmarkRun.from_dict(read_json(args.input))
    print(json.dumps(compare(run, load_policy(args.policy)), indent=2))
    return 0


def _learn_command(args: argparse.Namespace) -> int:
    from .learn import learn, read_json

    if args.output.resolve() in (args.train.resolve(), args.holdout.resolve()):
        raise ValueError("The report must use a different path from either input collection.")
    train = BenchmarkRun.from_dict(read_json(args.train))
    holdout = BenchmarkRun.from_dict(read_json(args.holdout))
    atomic_json_write(args.output, learn(train, holdout), mode=0o600)
    return 0


def _run_command(args: argparse.Namespace) -> int:
    from .learn import load_live_policy, read_json

    holdout = BenchmarkRun.from_dict(read_json(args.holdout))
    policy, execution = load_live_policy(args.policy, holdout, args.budget)
    live_ids = {task_id(args.seed, index) for index in range(args.tasks)}
    if any(tree.task_id in live_ids for tree in holdout.trees):
        raise ValueError("Live and holdout task IDs must be disjoint.")
    return run_benchmark(args, policy=policy, execution=execution)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live_options = argparse.ArgumentParser(add_help=False)
    live_options.add_argument("--tasks", type=int, default=1)
    live_options.add_argument("--output", type=Path, required=True, help="New JSON file for the discovery trees")
    live_options.add_argument("--provider", help="Hermes provider override")
    live_options.add_argument("--model", help="Hermes model override")
    collect = commands.add_parser("collect", parents=[live_options], help="Run and verify benchmark attempts")
    collect.add_argument("--seed", type=int, default=0)
    collect.set_defaults(handler=run_benchmark)
    replay = commands.add_parser("replay", help="Compare a policy with the incumbent without model calls")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--policy", type=Path, required=True)
    replay.set_defaults(handler=_replay_command)
    learn = commands.add_parser("learn", help="Generate and evaluate benchmark policy candidates")
    learn.add_argument("--train", type=Path, required=True)
    learn.add_argument("--holdout", type=Path, required=True)
    learn.add_argument("--output", type=Path, required=True)
    learn.set_defaults(handler=_learn_command)
    live = commands.add_parser("run", parents=[live_options], help="Run a holdout-selected policy on synthetic tasks")
    live.add_argument("--policy", type=Path, required=True, help="Learning report containing the selected policy")
    live.add_argument("--holdout", type=Path, required=True)
    live.add_argument("--seed", type=int, required=True)
    live.add_argument("--budget", type=int, choices=ATTEMPT_BUDGETS, default=ATTEMPT_BUDGETS[-1])
    live.set_defaults(handler=_run_command)
    args = parser.parse_args(argv)
    if args.command == "collect" and args.tasks < 1:
        collect.error("--tasks must be positive")
    if args.command == "run" and not 1 <= args.tasks <= 20:
        live.error("--tasks must be between 1 and 20")
    try:
        return args.handler(args)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Dream-RSI {args.command} failed ({exc}).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
