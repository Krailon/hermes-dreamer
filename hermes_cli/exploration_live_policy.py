"""Paired and interactive drivers for profile search and delegation policies."""

from collections.abc import Callable
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.exploration_interactive import delegation_signature
from hermes_cli.exploration_frontier import STOP, Bounds, Frontier
from hermes_cli.exploration_search_policy import SearchPolicy, fingerprint
from hermes_cli.exploration_tree import collect_tree
from hermes_cli.exploration_tree_replay import RecordedTree, replay_tree
from hermes_cli.exploration_trial import Task, TrialManifest, TrialSetup, _run_agent, _snapshot, _verification, prepare_trial


def guard_signature() -> str:
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly()
    return fingerprint(config.get("approvals", {}))


def guarded_setup(manifest: TrialManifest, *, approval_callback=None,
                  remaining: Callable[[], float] | None = None) -> TrialSetup:
    from agent.exploration_deployment_store import read_active
    from agent.exploration_retry_policy import RetryPolicy
    from hermes_constants import get_hermes_home
    from tools.approval import check_all_command_guards

    context = copy_context()

    def guard(command: str) -> bool:
        decision = context.copy().run(check_all_command_guards, command, "docker", approval_callback=approval_callback)
        return decision["approved"]

    setup = prepare_trial(manifest, deployment=True, remaining=remaining)
    active = read_active(get_hermes_home().resolve())
    if active and setup.identity == active["route"]:
        setup = replace(setup, retry_policy=RetryPolicy.from_json(active["policy"]), retry_policy_id=active["id"])
    return replace(setup, command_guard=guard, remaining=remaining)


def trial_settings(lane: str, manifest: TrialManifest, setup: TrialSetup) -> dict:
    result = {"route": setup.identity, "image": setup.docker.image, "budgets": manifest.budgets,
              "command_permissions": guard_signature(), "retry_policy": setup.retry_policy_id}
    if lane == "delegation":
        result["delegation"] = delegation_signature()
    return result


def delegation_setup(setup: TrialSetup) -> TrialSetup:
    from hermes_cli.config import load_config_readonly
    from tools.delegate_tool_config import _get_max_concurrent_children

    config = load_config_readonly().get("delegation", {})
    if (not isinstance(config, dict) or config.get("backend", "default") != "default"
            or any(config.get(key) for key in ("provider", "model", "base_url", "api_key", "fallback_providers",
                                               "orchestrator_enabled", "worktree_isolation", "backends"))):
        raise ValueError("Delegation policy trials require the default inherited route and leaf children.")
    snapshot = config | {"max_concurrent_children": _get_max_concurrent_children(), "inherit_mcp_toolsets": False}
    return replace(setup, profile_settings=setup.profile_settings | {"delegation": snapshot})


def repository_arm(manifest: TrialManifest, setup: TrialSetup, path: Path, bounds: Bounds, budget: int,
                   policy: SearchPolicy, comparator: SearchPolicy | None = None) -> tuple[dict, dict]:
    raw = collect_tree(manifest, path, branches=bounds.branches, refinements=bounds.refinements,
                       budget=budget, policy=policy, setup=setup)
    tree = RecordedTree.from_dict(raw)
    evidence = replay_tree(tree, policy)
    if (evidence["decisions"] != tree.decisions or len(evidence["attempt_ids"]) != len(tree.attempts)
            or tree.status != "completed" or tree.attempt_limit != budget):
        evidence.update(status="unsupported", outcome="unknown")
    evidence["actions"] = _interventions(tree, comparator) if comparator is not None and evidence["status"] == "completed" else []
    return raw, evidence


def _interventions(tree: RecordedTree, incumbent: SearchPolicy) -> list[str]:
    frontier = Frontier(tree.bounds, tree.attempt_limit)
    outcomes = {}
    actions = set()
    for decision in tree.decisions:
        selected = decision["selected"]
        old = incumbent.select(frontier, outcomes)
        if selected == STOP:
            if old is not None:
                actions.add("stop")
            break
        attempt, = frontier.select((selected["attempt_id"],))
        if old != attempt:
            if attempt.parent_id is not None:
                actions.add("refine")
            elif old is not None and old.parent_id is None:
                actions.add("branch")
        record = tree.attempts[attempt.id]
        outcomes[attempt.id] = record["verification"]["outcome"]
        frontier.complete((attempt,), {attempt.id} if record["output_digest"] else set())
    return sorted(actions)


def repository_pair(manifest: TrialManifest, task: Task, setup: TrialSetup, order: tuple[str, ...],
                    entry: dict, before: dict) -> list[dict]:
    policies = {"baseline": SearchPolicy.from_dict(before), "candidate": SearchPolicy.from_dict(entry["policy"])}
    bounded = replace(manifest, tasks=[task])
    bounds = Bounds(*entry["bounds"])
    rows = []
    with TemporaryDirectory(prefix="hermes-profile-search-") as directory:
        for budget in entry["budgets"]:
            row = {"task_id": task.id, "budget": budget}
            base = set()
            for arm in order:
                path = Path(directory) / f"{budget}-{arm}.json"
                raw, result = repository_arm(bounded, setup, path, bounds, budget, policies[arm], policies["baseline"])
                base.add(raw["base_digest"])
                requests = result["costs"]["root_harness_requests"]
                row[arm] = {"outcome": result["outcome"], "requests": None if requests["missing_attempts"] else requests["known_sum"],
                            "actions": result["actions"], "coverage": result["coverage"], "status": result["status"],
                            "costs": result["costs"], "attempt_ids": result["attempt_ids"]}
            if len(base) != 1:
                raise ValueError("The two search arms used different source snapshots.")
            rows.append(row)
    return rows


def delegation_pair(manifest: TrialManifest, task: Task, setup: TrialSetup, order: tuple[str, ...],
                    entry: dict, before: dict) -> list[dict]:
    policies = {"baseline": before, "candidate": entry["policy"]}
    pair = {"task_id": task.id}
    with TemporaryDirectory(prefix="hermes-delegation-trial-") as directory:
        root = Path(directory)
        archive = root / "base.tar"
        _snapshot(task, archive)
        for arm in order:
            with setup.docker.workspace() as workspace:
                setup.docker.seed(workspace, archive)
                metrics = _run_agent(task, setup, workspace, manifest, None, None, root / arm, delegation=policies[arm])
                result = _check_workspace(task, setup, manifest, workspace)
                pair[arm] = {**metrics, "outcome": result,
                             "requests": metrics["root_harness_requests"] + metrics["child_requests"],
                             "actions": ["delegation"] if metrics["refusals"] else []}
    return [pair]


def _check_workspace(task: Task, setup: TrialSetup, manifest: TrialManifest, workspace: str) -> str:
    if setup.command_guard is not None and not setup.command_guard(task.verifier):
        return "unknown"
    return _verification(setup.docker.run(workspace, task.verifier, timeout=manifest.budgets["verify_seconds"]).exit_code)
