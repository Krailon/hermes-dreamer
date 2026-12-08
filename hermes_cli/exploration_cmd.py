"""Inspect, verify, and evaluate opt-in exploration captures."""

from contextlib import redirect_stdout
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
    parser = subparsers.add_parser("exploration", help="Inspect captures and evaluate retry and repository search policies")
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
    tree = commands.add_parser("collect-tree", help="Collect a verified discovery tree on one repository task")
    tree.add_argument("--tasks", required=True, type=Path, help="Trial manifest JSON with one task")
    tree.add_argument("--output", required=True, type=Path, help="Write discovery tree metadata here")
    tree.add_argument("--branches", type=int, choices=range(1, 5), default=2, help="Independent starts (default 2)")
    tree.add_argument("--refinements", type=int, choices=range(3), default=1, help="Refinements per branch (default 1)")
    tree.add_argument("--policy", type=Path, help="Explicit serial action plan JSON")
    tree.set_defaults(func=_collect_tree)
    tree_replay = commands.add_parser("replay-tree", help="Replay recorded repository search without running attempts")
    tree_replay.add_argument("--tree", required=True, type=Path, help="Repository discovery tree JSON")
    tree_replay.add_argument("--policy", type=Path, help="Action plan, search policy, or tree learning report (default: recorded path)")
    tree_replay.add_argument("--budget", type=int, help="Maximum attempts in replay (default: recorded attempt limit)")
    tree_replay.set_defaults(func=_replay_tree)
    tree_learning = commands.add_parser("learn-tree", help="Learn a repository search policy from recorded trees")
    tree_learning.add_argument("--train", required=True, type=Path, help="Training manifest listing discovery tree JSON paths")
    tree_learning.add_argument("--holdout", required=True, type=Path, help="Holdout manifest listing discovery tree JSON paths")
    tree_learning.add_argument("--output", required=True, type=Path, help="Write the private tree learning report here")
    tree_learning.add_argument("--budget", action="append", type=int, help="Attempt budget (repeat for at least two budgets)")
    tree_learning.add_argument("--incumbent", type=Path, help="Search policy or learning report to use as baseline (default: FIFO)")
    tree_learning.set_defaults(func=_learn_tree)
    tree_campaign = commands.add_parser("cycle-tree", help="Run two search-policy improvement rounds and a fresh Docker evaluation")
    tree_campaign.add_argument("--manifest", required=True, type=Path, help="Repository search campaign JSON")
    tree_campaign.add_argument("--workspace", required=True, type=Path, help="New directory for trees, pools, and reports")
    tree_campaign.set_defaults(func=_cycle_tree)
    deploy = commands.add_parser("deploy", help="Stage, activate, and monitor a profile retry policy")
    rollout = deploy.add_subparsers(dest="deployment_command", required=True)
    descriptions = {"stage": "Recheck a learning report against this profile's captures",
                    "canary": "Measure a staged policy on fresh paired repository tasks",
                    "promote": "Activate a policy with a passing canary", "status": "Show deployment state and audit history",
                    "disable": "Return to configured retries", "rollback": "Restore the preceding policy",
                    "monitor": "Compare the active policy with its predecessor on fresh tasks",
                    "cycle": "Learn, stage and verify a retry policy with optional automatic promotion"}
    for name, description in descriptions.items():
        command = rollout.add_parser(name, help=description)
        if name == "stage":
            command.add_argument("--report", required=True, type=Path, help="Learning report JSON")
        if name in {"canary", "promote"}:
            command.add_argument("--candidate", required=True, help="Staged candidate ID")
        if name in {"canary", "monitor"}:
            command.add_argument("--tasks", required=True, type=Path, help="Paired-trial task manifest JSON")
        if name == "cycle":
            command.add_argument("--id", required=True, help="Stable ID for resuming this cycle")
            command.add_argument("--train", required=True, type=Path, help="Training run IDs as a JSON array")
            command.add_argument("--holdout", required=True, type=Path, help="Holdout run IDs as a JSON array")
            command.add_argument("--canary-tasks", required=True, type=Path, help="Canary task manifest JSON")
            command.add_argument("--confirmation-tasks", type=Path, help="Independent confirmation task manifest JSON")
            command.add_argument("--auto-promote", action="store_true", help="Authorize one automatic activation on this invocation")
        command.set_defaults(func=_deploy)
    for lane in ("search", "delegation"):
        _policy_commands(rollout, lane)


def _policy_commands(rollout, lane: str) -> None:
    parser = rollout.add_parser(lane, help=f"Manage the profile's {lane} policy")
    commands = parser.add_subparsers(dest="policy_command", required=True)
    for action in ("stage", "canary", "promote", "monitor", "status", "disable", "rollback"):
        command = commands.add_parser(action)
        if action == "stage":
            if lane == "search":
                for name in ("report", "train", "holdout"):
                    command.add_argument(f"--{name}", required=True, type=Path)
            else:
                command.add_argument("--max-children", required=True, type=int)
        if action in {"canary", "promote"}:
            command.add_argument("--candidate", required=True)
        if action in {"canary", "monitor"}:
            command.add_argument("--tasks", required=True, type=Path)
        command.set_defaults(func=_deploy_policy, policy_lane=lane)


def _deploy_policy(args) -> None:
    from agent.exploration_deployment_store import open_registry
    from hermes_cli import exploration_policy_deploy as rollout
    from hermes_cli.exploration_trial import read_manifest

    command, lane = args.policy_command, args.policy_lane
    handlers = {
        "stage": lambda registry: rollout.stage(registry, lane, args),
        "canary": lambda registry: rollout.canary(registry, lane, args.candidate, read_manifest(args.tasks)),
        "promote": lambda registry: rollout.promote(registry, lane, args.candidate),
        "monitor": lambda registry: rollout.monitor(registry, lane, read_manifest(args.tasks)),
        "disable": lambda registry: rollout.restore(registry, lane, "disabled"),
        "rollback": lambda registry: rollout.restore(registry, lane, "rolled_back"),
        "status": lambda registry: rollout.status(registry, lane),
    }
    try:
        with open_registry(get_hermes_home().resolve(), create=command in {"stage", "disable"}) as registry:
            if registry is None and command != "status":
                raise ValueError("No exploration policy has been staged in this profile.")
            with redirect_stdout(sys.stderr):
                result = handlers[command](registry)
            print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, sqlite3.Error, ValueError, subprocess.SubprocessError) as exc:
        print(f"Exploration deployment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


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


def _collect_tree(args) -> None:
    from hermes_cli.exploration_analysis import read_json
    from hermes_cli.exploration_frontier import ActionPlan
    from hermes_cli.exploration_tree import collect_tree
    from hermes_cli.exploration_trial import read_manifest

    try:
        inputs = [args.tasks] if args.policy is None else [args.tasks, args.policy]
        _distinct_output(args.output, *inputs)
        policy = ActionPlan.from_dict(read_json(args.policy)) if args.policy is not None else None
        with redirect_stdout(sys.stderr):
            collect_tree(read_manifest(args.tasks), args.output, branches=args.branches, refinements=args.refinements, policy=policy)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Repository discovery collection failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _replay_tree(args) -> None:
    from hermes_cli.exploration_analysis import read_json
    from hermes_cli.exploration_frontier import ActionPlan
    from hermes_cli.exploration_search_policy import POLICY_KIND, REPORT_KIND, SearchPolicy
    from hermes_cli.exploration_tree_replay import RecordedTree, replay_tree

    try:
        tree = RecordedTree.from_dict(read_json(args.tree))
        policy = None
        if args.policy is not None:
            value = read_json(args.policy)
            if isinstance(value, dict) and value.get("kind") in (POLICY_KIND, REPORT_KIND):
                policy = SearchPolicy.from_artifact(value)
            else:
                policy = ActionPlan.from_dict(value)
        print(json.dumps(replay_tree(tree, policy, budget=args.budget), indent=2))
    except (OSError, ValueError) as exc:
        print(f"Repository tree replay failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _learn_tree(args) -> None:
    from hermes_cli.exploration_analysis import read_json
    from hermes_cli.exploration_search_policy import SearchPolicy
    from hermes_cli.exploration_tree_learning import Cohort, learn_tree
    from utils import atomic_json_write

    try:
        train, holdout = Cohort.load(args.train), Cohort.load(args.holdout)
        inputs = (args.train, args.holdout, *train.paths, *holdout.paths)
        if args.incumbent is not None:
            inputs += (args.incumbent,)
        _distinct_output(args.output, *inputs)
        incumbent = SearchPolicy.from_artifact(read_json(args.incumbent)) if args.incumbent is not None else SearchPolicy()
        with redirect_stdout(sys.stderr):
            report = learn_tree(train, holdout, incumbent, args.budget)
        atomic_json_write(args.output, report, mode=0o600)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError) as exc:
        print(f"Repository tree learning failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _distinct_output(output: Path, *inputs: Path) -> None:
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError("The report output path must differ from the input paths.")


def _cycle_tree(args) -> None:
    from hermes_cli.exploration_tree_campaign import Campaign, run_campaign

    try:
        with redirect_stdout(sys.stderr):
            report = run_campaign(Campaign.load(args.manifest), args.workspace)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Repository search campaign failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({"status": report["status"], "reason": report["reason"], "report": str(args.workspace / "report.json")}))
    if report["status"] != "completed":
        raise SystemExit(1)


def _deploy(args) -> None:
    from agent.exploration_deployment_store import open_registry
    from hermes_cli import exploration_deploy as rollout
    from hermes_cli.exploration_trial import read_manifest

    home = get_hermes_home().resolve()
    command = args.deployment_command
    handlers = {
        "stage": lambda registry: rollout.stage(registry, home, args.report),
        "canary": lambda registry: rollout.canary(registry, args.candidate, read_manifest(args.tasks)),
        "promote": lambda registry: rollout.promote(registry, args.candidate),
        "status": rollout.status,
        "disable": rollout.disable,
        "rollback": rollout.rollback,
        "monitor": lambda registry: rollout.monitor(registry, read_manifest(args.tasks)),
        "cycle": lambda registry: _cycle(registry, args),
    }
    try:
        with open_registry(home, create=command in {"stage", "disable", "cycle"}) as registry:
            if registry is None and command != "status":
                raise ValueError("No retry policy has been staged in this profile.")
            with redirect_stdout(sys.stderr):
                result = handlers[command](registry)
            print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, sqlite3.Error, ValueError, subprocess.SubprocessError) as exc:
        print(f"Exploration deployment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _cycle(registry, args) -> dict:
    from hermes_cli.exploration_analysis import read_run_ids
    from hermes_cli.exploration_cycle import cycle
    from hermes_cli.exploration_trial import read_manifest

    return cycle(registry, args.id, read_run_ids(args.train), read_run_ids(args.holdout), read_manifest(args.canary_tasks),
                 auto_promote=args.auto_promote,
                 confirmation=read_manifest(args.confirmation_tasks) if args.confirmation_tasks else None)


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
