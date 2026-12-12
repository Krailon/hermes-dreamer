"""Evaluate a search plan using only the observations in a repository discovery tree."""

from dataclasses import dataclass
from itertools import chain
import re
from sys import float_info
from typing import TypeGuard

from hermes_cli.exploration_frontier import STOP, ActionPlan, Attempt, Bounds, Frontier, SelectionError
from hermes_cli.exploration_search_policy import SearchPolicy


_DIGEST = re.compile(r"[a-f0-9]{64}")
_OUTCOMES = ("pass", "fail", "unknown")
_COSTS = {"root_harness_requests": "root_harness_requests", "tokens": "tokens", "summed_attempt_elapsed_ms": "elapsed_ms"}


@dataclass(frozen=True)
class RecordedTree:
    run_id: str
    task_id: str
    status: str
    bounds: Bounds
    attempt_limit: int
    attempts: dict[str, dict]
    decisions: list[dict]
    commit: str | None
    verifier_digest: str | None

    @classmethod
    def from_dict(cls, raw: object) -> "RecordedTree":
        if (not isinstance(raw, dict) or type(raw.get("version")) is not int
                or raw["version"] != 1 or raw.get("kind") != "repository-discovery-tree"):
            raise ValueError("Expected a version 1 repository discovery tree.")
        run_id, task_id, status = raw.get("run_id"), raw.get("task_id"), raw.get("status")
        if not isinstance(run_id, str) or not run_id or not isinstance(task_id, str) or not task_id:
            raise ValueError("The tree needs run and task IDs.")
        if status not in ("running", "completed", "interrupted", "failed"):
            raise ValueError("Invalid discovery tree status.")
        bounds, limit = _read_bounds(raw.get("budget"))
        slots = _slots(bounds)
        attempts = _read_attempts(raw.get("attempts"), raw.get("base_digest"), slots)
        if len(attempts) > limit:
            raise ValueError("The tree contains more observations than its recorded attempt limit.")
        decisions = _read_decisions(raw.get("decisions"), slots, status)
        return cls(run_id, task_id, status, bounds, limit, attempts, decisions, raw.get("commit"), raw.get("verifier_digest"))


def _read_bounds(raw: object) -> tuple[Bounds, int]:
    if not isinstance(raw, dict):
        raise ValueError("The tree needs a discovery budget.")
    branches, refinements = raw.get("branches"), raw.get("refinements_per_branch")
    if not isinstance(branches, int) or not isinstance(refinements, int):
        raise ValueError("Choose 1–4 branches and 0–2 refinements per branch.")
    bounds = Bounds(branches, refinements)
    if type(raw.get("max_attempts")) is not int or raw["max_attempts"] != bounds.max_attempts:
        raise ValueError("The tree's attempt budget does not match its branch and refinement limits.")
    limit = raw.get("attempt_limit", bounds.max_attempts)
    if type(limit) is not int or not 1 <= limit <= bounds.max_attempts:
        raise ValueError("The recorded attempt limit must fit the tree budget.")
    return bounds, limit


def _slots(bounds: Bounds) -> dict[str, Attempt]:
    slots = {}
    for branch in range(1, bounds.branches + 1):
        parent_id = None
        for depth in range(bounds.refinements + 1):
            attempt = Attempt(branch, depth, parent_id)
            slots[attempt.id] = attempt
            parent_id = attempt.id
    return slots


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _is_measurement(value: object) -> bool:
    return value is None or (type(value) is int and value >= 0)


def is_score(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= float_info.max


def _validate_observation(record: dict, attempt: Attempt) -> None:
    if (type(record.get("branch_id")) is not int or record["branch_id"] != attempt.branch_id
            or "parent_id" not in record or record["parent_id"] != attempt.parent_id):
        raise ValueError(f"Invalid branch or parent for attempt {attempt.id}.")
    result = record.get("verification")
    if not isinstance(result, dict) or result.get("outcome") not in _OUTCOMES:
        raise ValueError(f"Invalid verification outcome for attempt {attempt.id}.")
    if result.get("exit_code") is not None and type(result["exit_code"]) is not int:
        raise ValueError(f"Invalid verification exit code for attempt {attempt.id}.")
    if "score" in result:
        score = result["score"]
        outcome = result["outcome"]
        if not ((outcome == "unknown" and score is None) or
                (is_score(score) and ((outcome == "pass" and score > 0) or (outcome == "fail" and score == 0)))):
            raise ValueError(f"Invalid verification score for attempt {attempt.id}.")
    output = record.get("output_digest")
    if output is None:
        if result["outcome"] != "unknown":
            raise ValueError(f"Attempt {attempt.id} has a verified outcome without an output snapshot.")
    elif not _is_digest(output):
        raise ValueError(f"Invalid output digest for attempt {attempt.id}.")
    if (not all(_is_measurement(record.get(key)) for key in (*_COSTS.values(), "turn_elapsed_ms"))
            or not _is_measurement(result.get("elapsed_ms"))):
        raise ValueError(f"Invalid recorded measurement for attempt {attempt.id}.")


def _read_attempts(raw: object, base_digest: object, slots: dict[str, Attempt]) -> dict[str, dict]:
    if not isinstance(raw, list) or len(raw) > len(slots) or not _is_digest(base_digest):
        raise ValueError("The tree needs bounded attempt observations and a valid base digest.")
    attempts = {}
    for record in raw:
        attempt_id = record.get("attempt_id") if isinstance(record, dict) else None
        if not isinstance(attempt_id, str) or attempt_id not in slots or attempt_id in attempts:
            raise ValueError("Unknown or duplicate attempt ID in the tree.")
        _validate_observation(record, slots[attempt_id])
        attempts[attempt_id] = record
    for attempt_id, record in attempts.items():
        parent_id = slots[attempt_id].parent_id
        expected = attempts.get(parent_id, {}).get("output_digest") if parent_id is not None else base_digest
        if expected is None or record.get("input_digest") != expected:
            raise ValueError(f"Input digest for attempt {attempt_id} does not match its source snapshot.")
    return attempts


def _valid_action(raw: object, slots: dict[str, Attempt]) -> bool:
    if raw == STOP:
        return True
    if not isinstance(raw, dict) or not isinstance(raw.get("attempt_id"), str) or type(raw.get("branch_id")) is not int:
        return False
    attempt = slots.get(raw["attempt_id"])
    return attempt is not None and raw == attempt.action()


def _read_decisions(raw: object, slots: dict[str, Attempt], status: str) -> list[dict]:
    if not isinstance(raw, list) or len(raw) > len(slots) + 1:
        raise ValueError("The tree needs a bounded recorded decision list.")
    for index, decision in enumerate(raw):
        if not isinstance(decision, dict):
            raise ValueError("Invalid recorded decision in the tree.")
        available, selected = decision.get("available"), decision.get("selected")
        if (not isinstance(available, list) or not all(_valid_action(action, slots) for action in available)
                or not _valid_action(selected, slots) or selected not in available):
            raise ValueError("Invalid recorded decision in the tree.")
        if selected == STOP and index != len(raw) - 1:
            raise ValueError("Recorded decisions continue after stopping.")
    if status == "completed" and (not raw or raw[-1]["selected"] != STOP):
        raise ValueError("A completed tree must have a recorded stop.")
    return raw


def _recorded_groups(tree: RecordedTree) -> tuple[tuple[str, ...], ...]:
    return tuple(() if decision["selected"] == STOP else (decision["selected"]["attempt_id"],)
                 for decision in tree.decisions)


def _selected_action(group: tuple[Attempt, ...]) -> dict:
    if len(group) == 1:
        return group[0].action()
    return {"kind": "group", "attempt_ids": [attempt.id for attempt in group]}


def _observe(tree: RecordedTree, frontier: Frontier, ids: tuple[str, ...]) -> tuple[dict, list[dict]]:
    group = frontier.select(ids)
    missing = tuple(attempt.id for attempt in group if attempt.id not in tree.attempts)
    if missing:
        raise SelectionError("attempt_not_recorded", missing, f"No observation was recorded for attempt {missing[0]}.")
    records = [tree.attempts[attempt.id] for attempt in group]
    frontier.complete(group, {record["attempt_id"] for record in records if record.get("output_digest") is not None})
    return _selected_action(group), records


def _outcome(counts: dict[str, int]) -> str:
    if counts["pass"]:
        return "pass"
    if counts["fail"] and not counts["unknown"]:
        return "fail"
    return "unknown"


def _report(tree: RecordedTree, budget: int, decisions: list[dict], observed: list[dict],
            requested: int, status: str, failure: dict | None) -> dict:
    outcomes = [record["verification"]["outcome"] for record in observed]
    counts = {outcome: outcomes.count(outcome) for outcome in _OUTCOMES}
    costs = {}
    for name, field in _COSTS.items():
        known = [record[field] for record in observed if record.get(field) is not None]
        costs[name] = {"known_sum": sum(known), "missing_attempts": len(observed) - len(known)}
    prefix_outcome = _outcome(counts)
    report = {"version": 1, "kind": "repository-tree-replay", "run_id": tree.run_id, "task_id": tree.task_id,
            "source_status": tree.status, "budget": budget, "status": status,
            "outcome": prefix_outcome if status == "completed" else "unknown", "prefix_outcome": prefix_outcome,
            "decisions": decisions, "attempt_ids": [record["attempt_id"] for record in observed],
            "coverage": {"requested_attempts": requested, "replayed_attempts": len(observed),
                         "fraction": len(observed) / requested if requested else None},
            "verifier_outcomes": counts, "costs": costs, "failure": failure}
    if any("score" in record["verification"] for record in tree.attempts.values()):
        known_scores = [record["verification"]["score"] for record in observed
                        if record["verification"].get("score") is not None]
        report["scores"] = {"prefix_best": max(known_scores, default=None),
                            "missing_attempts": len(observed) - len(known_scores)}
    return report


def replay_live_path(raw: dict, policy: SearchPolicy, budget: int) -> dict:
    tree = RecordedTree.from_dict(raw)
    result = replay_tree(tree, policy, budget=budget)
    if (tree.status != "completed" or tree.attempt_limit != budget or result["decisions"] != tree.decisions
            or result["coverage"]["replayed_attempts"] != len(tree.attempts)):
        result.update(status="unsupported", outcome="unknown", failure={"code": "live_path_mismatch"})
    return result


def replay_tree(tree: RecordedTree, plan: ActionPlan | SearchPolicy | None = None, *, budget: int | None = None) -> dict:
    frontier = Frontier(tree.bounds, tree.attempt_limit if budget is None else budget)
    limit = frontier.remaining
    decisions = []
    observed = []
    outcomes: dict[str, str] = {}
    if isinstance(plan, SearchPolicy):
        groups = chain(plan.groups(frontier, outcomes), ((),))
    else:
        groups = _recorded_groups(tree) if plan is None else (*plan.groups, ())
    requested = 0
    status = "incomplete"
    failure = {"code": "recording_incomplete"}
    for index, ids in enumerate(groups):
        available = frontier.actions()
        if plan is None and limit == tree.attempt_limit and available != tree.decisions[index]["available"]:
            raise ValueError(f"Recorded frontier does not match the tree at decision {index + 1}.")
        if not ids:
            decisions.append({"available": available, "selected": STOP})
            status, failure = "completed", None
            break
        requested += len(ids)
        try:
            selected, records = _observe(tree, frontier, ids)
        except SelectionError as exc:
            status = "budget_exceeded" if exc.code == "budget_exceeded" else "unsupported"
            failure = {"code": exc.code, "step": index + 1, "attempt_ids": list(exc.attempt_ids)}
            decisions.append({"available": available, "selected": {"kind": "run", "attempt_ids": list(ids)}})
            break
        decisions.append({"available": available, "selected": selected})
        observed.extend(records)
        outcomes.update((record["attempt_id"], record["verification"]["outcome"]) for record in records)
    return _report(tree, limit, decisions, observed, requested, status, failure)
