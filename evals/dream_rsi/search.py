"""Bounded search over the same attempt frontier in live execution and replay."""

from collections.abc import Callable
from dataclasses import dataclass

from agent.exploration_benchmark import ATTEMPT_BUDGETS, START_SLOTS, AttemptKind, BenchmarkAttempt, Outcome

from .policy import Action, Policy


DecisionObserver = Callable[[int, bool, tuple[AttemptKind, ...], Action], None]


@dataclass(frozen=True)
class Probe:
    branch: int
    parent_id: str | None = None

    @property
    def kind(self) -> AttemptKind:
        return "start" if self.parent_id is None else "refine"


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


def search(
    policy: Policy, budget: int, observe: Callable[[Probe], BenchmarkAttempt | None], *,
    on_decision: DecisionObserver | None = None,
) -> PathResult:
    if type(budget) is not int or budget not in ATTEMPT_BUDGETS:
        raise ValueError("Benchmark attempt budget must be between 1 and 4.")
    frontier = [Probe(branch) for branch in range(START_SLOTS)]
    visited = []
    has_pass = False
    for remaining in range(budget, 0, -1):
        if not frontier:
            break
        available = tuple(probe.kind for probe in frontier)
        action = policy.select(remaining=remaining, has_pass=has_pass, available=available)
        if on_decision is not None:
            on_decision(remaining, has_pass, available, action)
        if action == "stop":
            break
        index = next(i for i, probe in enumerate(frontier) if probe.kind == action)
        probe = frontier.pop(index)
        observation = observe(probe)
        if observation is None:
            return PathResult(tuple(visited), probe.kind)
        visited.append(observation)
        has_pass = has_pass or observation.outcome == "pass"
        if probe.parent_id is None and observation.refinable:
            frontier.append(Probe(probe.branch, observation.attempt_id))
    return PathResult(tuple(visited))
