"""Inspect, verify, and evaluate opt-in exploration captures."""

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import TYPE_CHECKING

from agent import exploration_store as store
from hermes_constants import get_hermes_home

if TYPE_CHECKING:
    from agent.verify.runner import VerifyResult


def build_exploration_parser(subparsers) -> None:
    parser = subparsers.add_parser("exploration", help="Inspect captures and evaluate runtime retry policies")
    commands = parser.add_subparsers(dest="exploration_command", required=True)
    commands.add_parser("list", help="List captures in the active profile").set_defaults(func=_list)
    show = commands.add_parser("show", help="Show decisions and verification evidence for one capture")
    show.add_argument("run_id")
    show.set_defaults(func=_show)
    replay = commands.add_parser("replay", help="Replay a retry policy over selected captures")
    replay.add_argument("--runs", required=True, type=Path, help="JSON array of run IDs")
    replay.add_argument("--policy", required=True, type=Path, help="Versioned retry policy JSON")
    replay.set_defaults(func=_replay)
    learn = commands.add_parser("learn", help="Nominate a retry policy using captured runs")
    learn.add_argument("--train", required=True, type=Path, help="Training run IDs as a JSON array")
    learn.add_argument("--holdout", required=True, type=Path, help="Holdout run IDs as a JSON array")
    learn.add_argument("--output", required=True, type=Path, help="Write the learning report here")
    learn.set_defaults(func=_learn)
    trial = commands.add_parser("trial", help="Compare a nominated policy to baseline on repository tasks")
    trial.add_argument("--report", required=True, type=Path, help="Learning report JSON")
    trial.add_argument("--tasks", required=True, type=Path, help="Versioned paired-trial task manifest JSON")
    trial.add_argument("--output", required=True, type=Path, help="Write the paired trial report here")
    trial.set_defaults(func=_trial)


def _list(_args) -> None:
    try:
        print(json.dumps({"schema_version": store.SCHEMA_VERSION, "runs": store.list_runs(get_hermes_home().resolve())}, indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Exploration captures unavailable: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _show(args) -> None:
    try:
        print(json.dumps(store.show_run(get_hermes_home().resolve(), args.run_id), indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Exploration capture unavailable: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _replay(args) -> None:
    from agent.exploration_retry_policy import RetryPolicy
    from hermes_cli.exploration_analysis import load_runs, read_json, read_run_ids, replay

    try:
        policy = RetryPolicy.from_json(read_json(args.policy))
        runs = load_runs(get_hermes_home().resolve(), read_run_ids(args.runs))
        print(json.dumps(replay(runs, policy), indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Exploration replay failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _learn(args) -> None:
    from hermes_cli.exploration_analysis import learn, read_run_ids
    from utils import atomic_json_write

    try:
        _distinct_output(args.output, args.train, args.holdout)
        report = learn(get_hermes_home().resolve(), read_run_ids(args.train), read_run_ids(args.holdout))
        atomic_json_write(args.output, report, mode=0o600)
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Exploration learning failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _trial(args) -> None:
    from hermes_cli.exploration_trial import read_candidate, read_manifest, run_trial
    from utils import atomic_json_write

    try:
        _distinct_output(args.output, args.report, args.tasks)
        policy = read_candidate(args.report)
        report = run_trial(read_manifest(args.tasks), policy)
        atomic_json_write(args.output, report, mode=0o600)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Exploration trial failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _distinct_output(output: Path, *inputs: Path) -> None:
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError("The report output path must differ from the input paths.")


@dataclass(frozen=True)
class VerificationTarget:
    home: Path
    run_id: str
    root: Path

    @classmethod
    def resolve(cls, run_id: str, root: Path) -> "VerificationTarget":
        home = get_hermes_home().resolve()
        store.check_workspace(home, run_id, root)
        return cls(home, run_id, root)

    def record(self, result: "VerifyResult | None", *, scope: str) -> None:
        outcome = _verification_outcome(result, scope)
        try:
            store.attach_verification(self.home, self.run_id, self.root, scope=scope, outcome=outcome)
        except (OSError, sqlite3.Error, ValueError):
            print("Could not attach exploration verification evidence.", file=sys.stderr)


def _verification_outcome(result: "VerifyResult | None", scope: str) -> str:
    if result is None or scope != "full" or result.execution_blocked:
        return "unknown"
    if any(phase.timed_out or phase.exit_code in (None, 127, 9009) for phase in result.phases):
        return "unknown"
    if result.readiness is not None and not result.readiness.ready:
        return "unknown"
    if not result.phases and result.readiness is None:
        return "unknown"
    return "pass" if result.ok else "fail"
