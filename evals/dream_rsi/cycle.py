"""Checkpointed benchmark improvement cycles that stop for manual approval."""

import argparse
from dataclasses import asdict

from agent.exploration_benchmark import ATTEMPT_BUDGETS, BenchmarkRun, BenchmarkTree

from . import deployment
from .learn import LearningTarget, learn
from .live import RunAgent, benchmark_runner, benchmark_tasks, collect_tree, resolve_benchmark_route, task_id
from .policy import INCUMBENT
from .registry import Registry, State, cycle_at_epoch, cycle_summary, open_registry, registered_policy


COHORT_SIZE = 20
FINISHED = frozenset({"no_improvement", "rejected", "awaiting_promotion", "promoted"})
RETRYABLE_LEARNING = frozenset({"auxiliary_request_failed", "invalid_proposal_response"})


def _start_or_resume(args: argparse.Namespace, registry: Registry, cycle_id: str) -> State:
    with registry.change() as state:
        cycles = state.setdefault("cycles", {})
        if cycle_id in cycles:
            cycle = cycles[cycle_id]
            if args.budget != cycle["budget"] or [args.provider, args.model] != cycle["route_args"]:
                raise ValueError("Resume requires the cycle's original budget and provider options.")
            if cycle["status"] in FINISHED and cycle["status"] != "awaiting_promotion":
                return cycle
            return cycle_at_epoch(state, cycle_id)
        seeds = {"train": args.seed, "holdout": args.seed + 1, "canary": args.seed + 2}
        reserved = {task_id(seed, index) for cohort, seed in seeds.items()
                    for index in range(deployment.CANARY_TASKS if cohort == "canary" else COHORT_SIZE)}
        if reserved & deployment.reserved_ids(state):
            raise ValueError("Cycle cohorts overlap tasks reserved by earlier workspace evidence.")
        incumbent = state["activations"][state["active"]]["policy_hash"]
        cycle = {
            "seed": args.seed, "budget": args.budget, "seeds": seeds, "reserved": sorted(reserved),
            "epoch": state["epoch"], "incumbent": incumbent, "ordinal": len(cycles), "status": "collecting",
            "train": [], "holdout": [], "history": [], "route": None, "route_args": [args.provider, args.model],
            "report": None, "candidate": None, "reason": None,
        }
        cycles[cycle_id] = cycle
        registry.audit("cycle_started", cycle=cycle_id, incumbent=incumbent, epoch=state["epoch"], seeds=seeds, budget=args.budget)
        return cycle


def _pin_route(registry: Registry, cycle_id: str, route: State) -> State:
    digest = deployment._route_digest(route)
    with registry.change() as state:
        cycle = cycle_at_epoch(state, cycle_id)
        if cycle["route"] is not None:
            if cycle["route"] != digest:
                raise ValueError("A resumed cycle requires the same provider route.")
            return cycle
        previous = sorted(state["cycles"].items(), key=lambda item: item[1]["ordinal"], reverse=True)
        cycle["history"] = [key for key, row in previous if row["ordinal"] < cycle["ordinal"]
                            and row["status"] in FINISHED and row["route"] == digest]
        cycle["route"] = digest
        registry.audit("cycle_route_pinned", cycle=cycle_id, route=digest, history=cycle["history"])
        return cycle


def _collect(registry: Registry, cycle_id: str, run: RunAgent, snapshot: State) -> None:
    for cohort in ("train", "holdout"):
        completed = len(snapshot[cohort])
        tasks = list(benchmark_tasks(snapshot["seeds"][cohort], COHORT_SIZE))
        for task in tasks[completed:]:
            cycle_at_epoch(registry.read(), cycle_id)
            tree = collect_tree(run, task, INCUMBENT, ATTEMPT_BUDGETS[-1])
            with registry.change() as state:
                cycle_at_epoch(state, cycle_id)[cohort].append(asdict(tree))
    with registry.change() as state:
        cycle_at_epoch(state, cycle_id)["status"] = "learning"
        registry.audit("cycle_collected", cycle=cycle_id)


def _cohorts(state: State, cycle_id: str) -> tuple[BenchmarkRun, BenchmarkRun]:
    cycle = cycle_at_epoch(state, cycle_id)
    training = list(cycle["train"])
    for key in cycle["history"]:
        training.extend(state["cycles"][key]["train"])
    train = BenchmarkRun(f"cycle-{cycle_id}-train", cycle["seeds"]["train"], len(training),
                         tuple(BenchmarkTree.from_dict(tree) for tree in training))
    holdout = BenchmarkRun(f"cycle-{cycle_id}-holdout", cycle["seeds"]["holdout"], COHORT_SIZE,
                           tuple(BenchmarkTree.from_dict(tree) for tree in cycle["holdout"]))
    return train, holdout


def _finish(registry: Registry, cycle_id: str, status: str, reason: str | None = None) -> State:
    with registry.change() as state:
        cycle = cycle_at_epoch(state, cycle_id)
        cycle.update(status=status, reason=reason)
        registry.audit("cycle_finished", cycle=cycle_id, status=status, reason=reason, candidate=cycle["candidate"])
        return cycle_summary(cycle)


def _learn(registry: Registry, cycle_id: str) -> State:
    state = registry.read()
    cycle = cycle_at_epoch(state, cycle_id)
    train, holdout = _cohorts(state, cycle_id)
    target = LearningTarget(registered_policy(state, cycle["incumbent"]), cycle["budget"])
    report = learn(train, holdout, target=target)
    reason = report["selection_reason"]
    with registry.change() as current:
        row = cycle_at_epoch(current, cycle_id)
        if reason in RETRYABLE_LEARNING:
            registry.audit("cycle_learning_interrupted", cycle=cycle_id, reason=reason)
        else:
            row.update(status="learned", report=report)
            registry.audit("cycle_learned", cycle=cycle_id, selection=reason)
    if reason in RETRYABLE_LEARNING:
        raise ValueError(f"Candidate generation did not return a usable response ({reason}). Resume the same cycle to retry.")
    return report


def _stage(registry: Registry, cycle_id: str, report: State) -> State:
    state = registry.read()
    snapshot = cycle_at_epoch(state, cycle_id)
    train, holdout = _cohorts(state, cycle_id)
    try:
        return deployment.stage_candidate(registry, train, holdout, report, seed=snapshot["seeds"]["canary"],
                                          budget=snapshot["budget"], cycle_id=cycle_id)
    except ValueError as exc:
        return _finish(registry, cycle_id, "rejected", str(exc))


def cycle(args: argparse.Namespace) -> State:
    cycle_id = str(args.seed)
    with open_registry(args.workspace, create=True) as registry, registry.execution_lock():
        snapshot = _start_or_resume(args, registry, cycle_id)
        if snapshot["status"] in FINISHED:
            return cycle_summary(snapshot)
        route = resolve_benchmark_route(args.provider, args.model)
        snapshot = _pin_route(registry, cycle_id, route)
        with benchmark_runner(route) as run:
            return _advance(args, registry, cycle_id, snapshot, route, run)


def _advance(args: argparse.Namespace, registry: Registry, cycle_id: str, snapshot: State, route: State, run: RunAgent) -> State:
    if snapshot["status"] == "collecting":
        _collect(registry, cycle_id, run, snapshot)
    report = snapshot["report"] if snapshot["report"] is not None else _learn(registry, cycle_id)
    if report["selection_reason"] != "holdout_improvement":
        return _finish(registry, cycle_id, "no_improvement", report["selection_reason"])
    candidate = snapshot["candidate"]
    if candidate is None:
        staged = _stage(registry, cycle_id, report)
        if staged.get("status") == "rejected":
            return staged
        candidate = staged["candidate"]
    rollout = argparse.Namespace(workspace=args.workspace, candidate=candidate)
    deployment.shadow(rollout, epoch=snapshot["epoch"])
    result = deployment.run_canary(registry, rollout, route=route, runner=run, epoch=snapshot["epoch"])
    status = "awaiting_promotion" if result["passed"] else "rejected"
    return _finish(registry, cycle_id, status, result.get("reason"))
