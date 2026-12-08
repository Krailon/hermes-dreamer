"""Collect, replay, learn from, and run policies on verified Hermes benchmark trees."""

import argparse
from functools import partial
import json
from pathlib import Path
import sqlite3
from subprocess import SubprocessError
import sys

from agent.exploration_benchmark import ATTEMPT_BUDGETS, BenchmarkRun
from utils import atomic_json_write

from .live import BenchmarkSetupError, run_benchmark, task_id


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

    if args.workspace is not None:
        from .deployment import run_registered

        return run_registered(args)
    holdout = BenchmarkRun.from_dict(read_json(args.holdout))
    policy, execution = load_live_policy(args.policy, holdout, args.budget or ATTEMPT_BUDGETS[-1])
    live_ids = {task_id(args.seed, index) for index in range(args.tasks)}
    if any(tree.task_id in live_ids for tree in holdout.trees):
        raise ValueError("Live and holdout task IDs must be disjoint.")
    return run_benchmark(args, policy=policy, execution=execution)


def _deployment_commands(commands, routes: argparse.ArgumentParser) -> None:
    from . import deployment
    from .cycle import cycle

    workspace = argparse.ArgumentParser(add_help=False)
    workspace.add_argument("--workspace", type=Path, required=True, help="Private benchmark deployment workspace")
    candidate = argparse.ArgumentParser(add_help=False, parents=[workspace])
    candidate.add_argument("--candidate", required=True, help="Staged policy content hash")
    stage = commands.add_parser("stage", parents=[workspace], help="Validate and stage a benchmark candidate")
    for field in ("policy", "train", "holdout"):
        stage.add_argument(f"--{field}", type=Path, required=True)
    stage.add_argument("--seed", type=int, required=True, help="Fresh seed for the 100-task canary cohort")
    stage.add_argument("--budget", type=int, choices=ATTEMPT_BUDGETS, default=ATTEMPT_BUDGETS[-1])
    stage.set_defaults(handler=partial(deployment.print_result, deployment.stage))
    for name, handler, help_text in (
        ("shadow", deployment.shadow, "Compare decisions on the incumbent's recorded path"),
        ("promote", deployment.promote, "Approve and activate a validated candidate"),
    ):
        commands.add_parser(name, parents=[candidate], help=help_text).set_defaults(handler=partial(deployment.print_result, handler))
    canary = commands.add_parser("canary", parents=[candidate, routes], help="Run or resume the staged live comparison")
    canary.set_defaults(handler=partial(deployment.print_result, deployment.canary))
    improve = commands.add_parser("cycle", parents=[workspace, routes], help="Run or resume an improvement cycle through canary")
    improve.add_argument("--seed", type=int, required=True, help="First of three consecutive cohort seeds")
    improve.add_argument("--budget", type=int, choices=ATTEMPT_BUDGETS, default=ATTEMPT_BUDGETS[-1])
    improve.set_defaults(handler=partial(deployment.print_result, cycle))
    monitor = commands.add_parser("monitor", parents=[workspace, routes], help="Check the active policy against its predecessor")
    monitor.add_argument("--seed", type=int, required=True)
    monitor.add_argument("--tasks", type=int, default=1)
    monitor.set_defaults(handler=partial(deployment.print_result, deployment.monitor))
    configure = commands.add_parser("configure", parents=[workspace], help="Enable or disable registered policies")
    configure.add_argument("--enabled", choices=("on", "off"), required=True)
    configure.set_defaults(handler=partial(deployment.print_result, deployment.configure))
    for name, handler, help_text in (
        ("rollback", deployment.rollback, "Restore the previous registered policy"),
        ("status", deployment.status, "Show registry state, evidence, and audit history"),
    ):
        commands.add_parser(name, parents=[workspace], help=help_text).set_defaults(handler=partial(deployment.print_result, handler))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    routes = argparse.ArgumentParser(add_help=False)
    routes.add_argument("--provider", help="Hermes provider override")
    routes.add_argument("--model", help="Hermes model override")
    live_options = argparse.ArgumentParser(add_help=False, parents=[routes])
    live_options.add_argument("--tasks", type=int, default=1)
    live_options.add_argument("--output", type=Path, required=True, help="New JSON file for the discovery trees")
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
    source = live.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy", type=Path, help="Learning report containing the selected policy")
    source.add_argument("--workspace", type=Path, help="Workspace containing the active registered policy")
    live.add_argument("--holdout", type=Path)
    live.add_argument("--seed", type=int, required=True)
    live.add_argument("--budget", type=int, choices=ATTEMPT_BUDGETS)
    live.set_defaults(handler=_run_command)
    _deployment_commands(commands, routes)
    from .upstream import add_command

    add_command(commands)
    args = parser.parse_args(argv)
    if args.command == "collect" and args.tasks < 1:
        collect.error("--tasks must be positive")
    if args.command in ("run", "monitor") and not 1 <= args.tasks <= 20:
        parser.error(f"{args.command} --tasks must be between 1 and 20")
    if args.command == "run" and (args.policy is None) != (args.holdout is None):
        live.error("--holdout is required with --policy and unavailable with --workspace")
    try:
        return args.handler(args)
    except (OSError, ValueError, RecursionError, sqlite3.Error, SubprocessError, BenchmarkSetupError) as exc:
        print(f"Dream-RSI {args.command} failed ({exc}).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
