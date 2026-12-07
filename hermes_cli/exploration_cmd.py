"""Inspect captured exploration and attach operator-requested verification."""

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
from typing import TYPE_CHECKING

from agent import exploration_store as store
from hermes_constants import get_hermes_home

if TYPE_CHECKING:
    from agent.verify.runner import VerifyResult


def build_exploration_parser(subparsers) -> None:
    parser = subparsers.add_parser("exploration", help="Inspect opt-in exploration captures")
    commands = parser.add_subparsers(dest="exploration_command", required=True)
    commands.add_parser("list", help="List captures in the active profile").set_defaults(func=_list)
    show = commands.add_parser("show", help="Show decisions and verification evidence for one capture")
    show.add_argument("run_id")
    show.set_defaults(func=_show)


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
