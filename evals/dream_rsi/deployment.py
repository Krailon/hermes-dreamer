"""Controlled rollout of policies inside the synthetic Hermes benchmark."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
import json
from typing import Any

from agent.exploration_benchmark import ATTEMPT_BUDGETS, BenchmarkExecution, BenchmarkRun, BenchmarkTree

from .learn import CYCLE_REPORT_SCHEMA_VERSION, read_json, validate_live_policy
from .live import RunAgent, benchmark_runner, benchmark_tasks, collect_tree, resolve_benchmark_route, run_benchmark, task_id
from .policy import INCUMBENT, fingerprint
from .registry import Registry, State, current_campaign, cycle_at_epoch, cycle_summary, open_registry, registered_policy
from .replay import Pair, compare_budget, compare_pairs, replay_tree
from .search import PathResult


HOLDOUT_PAIRS = 20
CANARY_TASKS = 100
CANARY_PAIRS = 10


def _active(state: State) -> State:
    return state["activations"][state["active"]]


def _require_pairs(evidence: State, minimum: int) -> None:
    paired = evidence["paired"]
    if paired["jointly_scored"] < minimum or paired["jointly_scored"] != len(evidence["tasks"]):
        raise ValueError(f"All compared tasks must be verified, with at least {minimum} pairs.")
    if paired["verified_losses"]:
        raise ValueError("A paired task lost an incumbent pass.")


def _holdout_gate(evidence: State) -> None:
    if evidence["incumbent"]["unsupported_tasks"] or evidence["candidate"]["unsupported_tasks"]:
        raise ValueError("Both policies require full holdout replay support.")
    _require_pairs(evidence, HOLDOUT_PAIRS)
    spent = evidence["incumbent"]["supported_decisions"]
    if not spent or evidence["paired"]["attempts_saved"] * 10 < spent:
        raise ValueError("Holdout replay must save at least 10% of the incumbent's attempts.")


def _canary_gate(evidence: State) -> None:
    _require_pairs(evidence, CANARY_PAIRS)
    if evidence["paired"]["attempts_saved"] < 0:
        raise ValueError("The canary used more attempts than the incumbent.")


def reserved_ids(state: State, *, except_cycle: str | None = None) -> set[str]:
    ids = set(state["monitor_tasks"])
    for key, cycle in state.get("cycles", {}).items():
        if key != except_cycle:
            ids.update(cycle["reserved"])
    for campaign in state["campaigns"]:
        ids.update(campaign["source_tasks"])
        ids.update(task_id(campaign["seed"], index) for index in range(CANARY_TASKS))
    return ids


def stage(args: argparse.Namespace) -> State:
    train = BenchmarkRun.from_dict(read_json(args.train))
    holdout = BenchmarkRun.from_dict(read_json(args.holdout))
    report = read_json(args.policy)
    with open_registry(args.workspace, create=True) as registry:
        return stage_candidate(registry, train, holdout, report, seed=args.seed, budget=args.budget)


def stage_candidate(
    registry: Registry, train: BenchmarkRun, holdout: BenchmarkRun, report: State, *,
    seed: int, budget: int, cycle_id: str | None = None,
) -> State:
    policy, execution = validate_live_policy(report, holdout, budget)
    if report["cohort_fingerprints"].get("train") != fingerprint(train.to_dict()):
        raise ValueError("The training collection fingerprint does not match the learning report.")
    train_ids = {tree.task_id for tree in train.trees}
    holdout_ids = {tree.task_id for tree in holdout.trees}
    if train_ids & holdout_ids:
        raise ValueError("Training and holdout task IDs must be disjoint.")
    candidate = policy.digest
    canary_ids = [task_id(seed, index) for index in range(CANARY_TASKS)]
    slots = sorted(range(CANARY_TASKS), key=lambda index: fingerprint(canary_ids[index]))[:CANARY_PAIRS]
    with registry.change() as state:
        cycle = cycle_at_epoch(state, cycle_id) if cycle_id is not None else None
        if any(row["candidate"] == candidate and row["epoch"] == state["epoch"] for row in state["campaigns"]):
            raise ValueError("This candidate is already staged against the current incumbent.")
        if set(canary_ids) & (train_ids | holdout_ids | reserved_ids(state, except_cycle=cycle_id)):
            raise ValueError("Canary task IDs must be fresh for this workspace and disjoint from training and holdout.")
        incumbent_hash = _active(state)["policy_hash"]
        if report["schema_version"] == CYCLE_REPORT_SCHEMA_VERSION and report["incumbent_hash"] != incumbent_hash:
            raise ValueError("The cycle report was evaluated against a different incumbent.")
        evidence = compare_budget(holdout, policy, budget, incumbent=registered_policy(state, incumbent_hash))
        _holdout_gate(evidence)
        state["policies"].setdefault(candidate, policy.to_dict())
        state["campaigns"].append({
            "candidate": candidate, "incumbent": incumbent_hash, "epoch": state["epoch"], "budget": budget,
            "holdout_fingerprint": execution.holdout_fingerprint, "holdout": holdout.to_dict(),
            "train_fingerprint": report["cohort_fingerprints"]["train"], "source_tasks": sorted(train_ids | holdout_ids),
            "holdout_evidence": evidence, "seed": seed, "candidate_slots": sorted(slots), "cycle": cycle_id,
            "shadow": None, "route": None, "observations": {}, "canary": None,
        })
        if cycle is not None:
            cycle.update(status="staged", candidate=candidate)
        registry.audit("staged", candidate=candidate, incumbent=incumbent_hash, epoch=state["epoch"], seed=seed, cycle=cycle_id)
    return {"candidate": candidate, "incumbent": incumbent_hash, "candidate_slots": sorted(slots)}


def shadow(args: argparse.Namespace, *, epoch: int | None = None) -> State:
    with open_registry(args.workspace) as registry, registry.change() as state:
        campaign = current_campaign(state, args.candidate, epoch=epoch)
        if campaign["shadow"] is not None:
            return campaign["shadow"]
        holdout = BenchmarkRun.from_dict(campaign["holdout"])
        candidate = registered_policy(state, campaign["candidate"])
        incumbent = registered_policy(state, campaign["incumbent"])
        counts: Counter = Counter()

        def observe(remaining, has_pass, available, action):
            choice = candidate.select(remaining=remaining, has_pass=has_pass, available=available)
            counts[(action, choice)] += 1

        for tree in holdout.trees:
            replay_tree(tree, incumbent, campaign["budget"], on_decision=observe)
        agreed = sum(count for (action, choice), count in counts.items() if action == choice)
        campaign["shadow"] = {
            "agreed": agreed, "disagreed": counts.total() - agreed,
            "decisions": [{"incumbent": action, "candidate": choice, "count": count}
                          for (action, choice), count in sorted(counts.items())],
        }
        registry.audit("shadow_completed", candidate=args.candidate, epoch=state["epoch"], **campaign["shadow"])
        return campaign["shadow"]


def _route_digest(route: State) -> str:
    # Credentials are allowed to rotate while a resumed campaign stays on the same route.
    fields = ("provider", "model", "api_mode", "base_url", "command", "args", "request_overrides", "capabilities")
    return fingerprint({key: route.get(key) for key in fields})


def _canary_work(campaign: State) -> list[tuple[str, int]]:
    return ([('incumbent', index) for index in range(CANARY_TASKS)]
            + [('candidate', index) for index in campaign["candidate_slots"]])


def _path(tree: State) -> PathResult:
    return PathResult(BenchmarkTree.from_dict(tree).attempts)


def _canary_evidence(campaign: State) -> State:
    observations = campaign["observations"]
    pairs = [Pair(task_id(campaign["seed"], index), _path(observations[f"incumbent:{index}"]),
                  _path(observations[f"candidate:{index}"])) for index in campaign["candidate_slots"]]
    evidence = compare_pairs(pairs, campaign["budget"])
    try:
        _canary_gate(evidence)
    except ValueError as exc:
        return {"passed": False, "reason": str(exc), "evidence": evidence}
    return {"passed": True, "evidence": evidence}


def canary(args: argparse.Namespace) -> State:
    with open_registry(args.workspace) as registry, registry.execution_lock():
        return run_canary(registry, args)


def run_canary(
    registry: Registry, args: argparse.Namespace, *, route: State | None = None,
    runner: RunAgent | None = None, epoch: int | None = None,
) -> State:
    state = registry.read()
    campaign = current_campaign(state, args.candidate, epoch=epoch)
    if campaign["shadow"] is None:
        raise ValueError("Complete shadow evaluation before canary.")
    if campaign["canary"] is not None:
        return campaign["canary"]
    remaining = [(arm, index) for arm, index in _canary_work(campaign) if f"{arm}:{index}" not in campaign["observations"]]
    if remaining:
        route = route if route is not None else resolve_benchmark_route(args.provider, args.model)
        _execute_canary(args.candidate, registry, campaign, remaining, route, runner)
    with registry.change() as state:
        current = current_campaign(state, args.candidate, epoch=campaign["epoch"])
        current["canary"] = _canary_evidence(current)
        registry.audit("canary_completed", candidate=args.candidate, epoch=state["epoch"], passed=current["canary"]["passed"])
        return current["canary"]


def _execute_canary(
    candidate: str, registry: Registry, campaign: State, remaining: list[tuple[str, int]], route: State, runner: RunAgent | None,
) -> None:
    route_hash = _route_digest(route)
    with registry.change() as state:
        current = current_campaign(state, candidate, epoch=campaign["epoch"])
        cycle_id = current.get("cycle")
        if cycle_id is not None and cycle_at_epoch(state, cycle_id)["route"] != route_hash:
            raise ValueError("Canary requires the provider route pinned by its cycle.")
        if current["route"] not in (None, route_hash):
            raise ValueError("A resumed canary requires the same provider route.")
        if current["route"] is None:
            current["route"] = route_hash
            registry.audit("canary_started", candidate=candidate, epoch=state["epoch"], route=route_hash)
        policies = {arm: registered_policy(state, campaign[arm]) for arm in ("incumbent", "candidate")}
    tasks = list(benchmark_tasks(campaign["seed"], CANARY_TASKS))
    with (benchmark_runner(route) if runner is None else nullcontext(runner)) as run:
        for arm, index in remaining:
            current_campaign(registry.read(), candidate, epoch=campaign["epoch"])
            tree = collect_tree(run, tasks[index], policies[arm], campaign["budget"])
            with registry.change() as state:
                current = current_campaign(state, candidate, epoch=campaign["epoch"])
                current["observations"][f"{arm}:{index}"] = asdict(tree)


def promote(args: argparse.Namespace) -> State:
    with open_registry(args.workspace) as registry, registry.change() as state:
        campaign = current_campaign(state, args.candidate)
        if campaign["shadow"] is None or campaign["canary"] is None:
            raise ValueError("Complete shadow evaluation and canary before promoting.")
        cycle_id = campaign.get("cycle")
        cycle = cycle_at_epoch(state, cycle_id) if cycle_id is not None else None
        if cycle is not None and cycle["status"] != "awaiting_promotion":
            raise ValueError("The cycle has not reached manual approval.")
        _holdout_gate(campaign["holdout_evidence"])
        canary = _canary_evidence(campaign)
        _canary_gate(canary["evidence"])
        registered_policy(state, args.candidate)
        previous = state["active"]
        state["active"] = len(state["activations"])
        state["activations"].append({"policy_hash": args.candidate, "previous": previous,
                                     "campaign": state["campaigns"].index(campaign)})
        state["epoch"] += 1
        if cycle is not None:
            cycle.update(status="promoted", promoted_epoch=state["epoch"])
        registry.audit("promoted", candidate=args.candidate, previous=campaign["incumbent"], epoch=state["epoch"], cycle=cycle_id)
        return {"active": args.candidate, "enabled": state["enabled"]}


def _restore(registry: Registry, state: State, event: str, **details: Any) -> State:
    active = _active(state)
    if active["previous"] is None:
        raise ValueError("There is no previous policy to restore.")
    state["active"] = active["previous"]
    state["epoch"] += 1
    restored = _active(state)["policy_hash"]
    registry.audit(event, rolled_back=active["policy_hash"], restored=restored, epoch=state["epoch"], **details)
    return {"active": restored, "enabled": state["enabled"]}


def rollback(args: argparse.Namespace) -> State:
    with open_registry(args.workspace) as registry, registry.change() as state:
        return _restore(registry, state, "rolled_back")


def configure(args: argparse.Namespace) -> State:
    with open_registry(args.workspace, create=True) as registry, registry.change() as state:
        state["enabled"] = args.enabled == "on"
        registry.audit("configured", enabled=state["enabled"], epoch=state["epoch"])
        return {"active": _active(state)["policy_hash"], "enabled": state["enabled"]}


def _monitor_snapshot(state: State) -> tuple[State, State]:
    active = _active(state)
    if not state["enabled"] or active["previous"] is None:
        raise ValueError("Monitoring requires an enabled workspace with a promoted policy.")
    return active, state["campaigns"][active["campaign"]]


def monitor(args: argparse.Namespace) -> State:
    with open_registry(args.workspace) as registry, registry.execution_lock():
        initial = registry.read()
        active, campaign = _monitor_snapshot(initial)
        epoch = initial["epoch"]
        tasks = list(benchmark_tasks(args.seed, args.tasks))
        task_ids = {task.task_id for task in tasks}
        _require_fresh_monitor_tasks(initial, task_ids)
        route = resolve_benchmark_route(args.provider, args.model)
        with registry.change() as state:
            _require_monitor_epoch(state, epoch)
            _require_fresh_monitor_tasks(state, task_ids)
            state["monitor_tasks"].extend(sorted(task_ids))
            registry.audit("monitor_started", candidate=active["policy_hash"], epoch=epoch,
                           seed=args.seed, tasks=args.tasks, route=_route_digest(route))
        candidate = registered_policy(initial, active["policy_hash"])
        previous = registered_policy(initial, initial["activations"][active["previous"]]["policy_hash"])
        outcomes: Counter = Counter()
        with benchmark_runner(route) as run:
            for task in tasks:
                _require_monitor_epoch(registry.read(), epoch)
                baseline = PathResult(collect_tree(run, task, previous, campaign["budget"]).attempts)
                _require_monitor_epoch(registry.read(), epoch)
                observed = PathResult(collect_tree(run, task, candidate, campaign["budget"]).attempts)
                result = _record_monitor_pair(registry, epoch, Pair(task.task_id, baseline, observed))
                outcomes[result] += 1
                if result == "regression":
                    break
        return {"outcomes": dict(outcomes), "active": _active(registry.read())["policy_hash"]}


def _require_monitor_epoch(state: State, epoch: int) -> None:
    if state["epoch"] != epoch or not state["enabled"]:
        raise ValueError("The monitored policy changed or the workspace was disabled.")


def _require_fresh_monitor_tasks(state: State, task_ids: set[str]) -> None:
    if task_ids & reserved_ids(state):
        raise ValueError("Monitoring task IDs must be fresh for this workspace.")


def _record_monitor_pair(registry: Registry, epoch: int, pair: Pair) -> str:
    regression = pair.incumbent.outcome == "pass" and pair.candidate.outcome == "fail"
    result = "regression" if regression else "inconclusive" if "unknown" in (pair.incumbent.outcome, pair.candidate.outcome) else "verified"
    with registry.change() as state:
        _require_monitor_epoch(state, epoch)
        registry.audit("monitor_observed", epoch=epoch, result=result, **pair.to_dict())
        if regression:
            _restore(registry, state, "automatic_rollback", task_id=pair.task_id)
    return result


def status(args: argparse.Namespace) -> State:
    with open_registry(args.workspace) as registry:
        state = registry.read()
        active = _active(state)
        previous = active["previous"]
        campaigns = [{key: row[key] for key in ("candidate", "incumbent", "epoch", "budget", "shadow", "canary", "candidate_slots")}
                     | {"completed_arms": len(row["observations"]), "holdout_paired": row["holdout_evidence"]["paired"]}
                     for row in state["campaigns"]]
        return {"enabled": state["enabled"], "active": active["policy_hash"], "epoch": state["epoch"],
                "effective": active["policy_hash"] if state["enabled"] else INCUMBENT.digest,
                "previous": state["activations"][previous]["policy_hash"] if previous is not None else None,
                "campaigns": campaigns, "cycles": [cycle_summary(row, epoch=state["epoch"]) for row in state.get("cycles", {}).values()],
                "audit": registry.history()}


def run_registered(args: argparse.Namespace) -> int:
    with open_registry(args.workspace) as registry:
        state = registry.read()
    active = _active(state)
    if not state["enabled"] or active["campaign"] is None:
        return run_benchmark(args, policy=INCUMBENT, budget=args.budget or ATTEMPT_BUDGETS[-1])
    campaign = state["campaigns"][active["campaign"]]
    if args.budget is not None and args.budget != campaign["budget"]:
        raise ValueError("The registered policy requires its approved attempt budget.")
    policy = registered_policy(state, active["policy_hash"])
    execution = BenchmarkExecution(policy.digest, campaign["holdout_fingerprint"], campaign["budget"])
    return run_benchmark(args, policy=policy, execution=execution)


def print_result(handler, args: argparse.Namespace) -> int:
    result = handler(args)
    print(json.dumps(result, indent=2))
    return 0
