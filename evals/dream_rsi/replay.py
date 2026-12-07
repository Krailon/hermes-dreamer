"""Offline evaluation over the attempts reached by a benchmark policy."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from agent.exploration_benchmark import AttemptKind, BenchmarkAttempt, BenchmarkRun, BenchmarkTree, Outcome

from .policy import INCUMBENT, Policy


BUDGETS = (1, 2, 3, 4)


@dataclass(frozen=True)
class Probe:
    kind: AttemptKind
    observation: BenchmarkAttempt | None


@dataclass(frozen=True)
class PathResult:
    visited: tuple[BenchmarkAttempt, ...]
    missing_kind: AttemptKind | None = None

    @property
    def outcome(self) -> Outcome | None:
        if self.missing_kind is not None:
            return None
        if any(attempt.outcome == "pass" for attempt in self.visited):
            return "pass"
        if self.visited and all(attempt.outcome == "fail" for attempt in self.visited):
            return "fail"
        return "unknown"


def replay_tree(tree: BenchmarkTree, policy: Policy, budget: int) -> PathResult:
    starts = [Probe("start", attempt) for attempt in tree.attempts if attempt.kind == "start"]
    starts.extend(Probe("start", None) for _ in range(2 - len(starts)))
    refinements = {attempt.parent_id: attempt for attempt in tree.attempts if attempt.kind == "refine"}
    frontier = starts
    visited = []
    has_pass = False
    for remaining in range(budget, 0, -1):
        action = policy.select(remaining=remaining, has_pass=has_pass, available=tuple(probe.kind for probe in frontier))
        if action == "stop":
            break
        index = next(i for i, probe in enumerate(frontier) if probe.kind == action)
        observation = frontier.pop(index).observation
        if observation is None:
            return PathResult(tuple(visited), action)
        visited.append(observation)
        has_pass = has_pass or observation.outcome == "pass"
        child = refinements.get(observation.attempt_id)
        if observation.refinable is True or child is not None:
            frontier.append(Probe("refine", child))
    return PathResult(tuple(visited))


def _metrics(paths: list[PathResult]) -> dict[str, Any]:
    outcomes = Counter(path.outcome for path in paths)
    observed = [attempt for path in paths for attempt in path.visited]
    unsupported = outcomes[None]
    requested = len(observed) + unsupported
    metrics = {
        "supported_tasks": len(paths) - unsupported,
        "unsupported_tasks": unsupported,
        "task_coverage": (len(paths) - unsupported) / len(paths),
        "supported_decisions": len(observed),
        "unsupported_decisions": unsupported,
        "decision_coverage": len(observed) / requested if requested else None,
        "outcomes": {outcome: outcomes[outcome] for outcome in ("pass", "fail", "unknown")},
        "success_rate_bounds": [outcomes["pass"] / len(paths), 1 - outcomes["fail"] / len(paths)],
        "summed_attempt_elapsed_ms": sum(attempt.elapsed_ms for attempt in observed),
    }
    for name in ("api_calls", "total_tokens"):
        values = [getattr(attempt, name) for attempt in observed]
        known = [value for value in values if value is not None]
        metrics[name] = {"known_sum": sum(known), "missing_attempts": len(values) - len(known)}
    return metrics


@dataclass(frozen=True)
class Pair:
    task_id: str
    incumbent: PathResult
    candidate: PathResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "incumbent_outcome": self.incumbent.outcome,
            "candidate_outcome": self.candidate.outcome,
            "incumbent_attempts": [attempt.attempt_id for attempt in self.incumbent.visited],
            "candidate_attempts": [attempt.attempt_id for attempt in self.candidate.visited],
            "incumbent_missing_kind": self.incumbent.missing_kind,
            "candidate_missing_kind": self.candidate.missing_kind,
        }


def _paired_metrics(pairs: list[Pair]) -> dict[str, int]:
    scored = {"pass", "fail"}
    jointly_scored = [pair for pair in pairs if pair.incumbent.outcome in scored and pair.candidate.outcome in scored]
    return {
        "jointly_scored": len(jointly_scored),
        "verified_wins": sum(pair.incumbent.outcome == "fail" and pair.candidate.outcome == "pass" for pair in jointly_scored),
        "verified_losses": sum(pair.incumbent.outcome == "pass" and pair.candidate.outcome == "fail" for pair in jointly_scored),
        "newly_unscored": sum(pair.incumbent.outcome in scored and pair.candidate.outcome not in scored for pair in pairs),
        "attempts_saved": sum(len(pair.incumbent.visited) - len(pair.candidate.visited) for pair in jointly_scored),
    }


def compare(run: BenchmarkRun, policy: Policy) -> dict[str, Any]:
    budgets = []
    for budget in BUDGETS:
        pairs = [Pair(tree.task_id, replay_tree(tree, INCUMBENT, budget), replay_tree(tree, policy, budget))
                 for tree in run.trees]
        budgets.append({
            "budget": budget,
            "incumbent": _metrics([pair.incumbent for pair in pairs]),
            "candidate": _metrics([pair.candidate for pair in pairs]),
            "paired": _paired_metrics(pairs),
            "tasks": [pair.to_dict() for pair in pairs],
        })
    summary = {name: sum(row["paired"][name] for row in budgets) for name in budgets[0]["paired"]}
    return {"incumbent_hash": INCUMBENT.digest, "candidate_hash": policy.digest, "budgets": budgets, "paired": summary}
