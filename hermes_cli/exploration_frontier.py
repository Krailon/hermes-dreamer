"""Bounded decisions shared by live repository collection and offline replay."""

from dataclasses import dataclass


STOP = {"kind": "stop"}


@dataclass(frozen=True)
class Bounds:
    branches: int
    refinements: int

    def __post_init__(self) -> None:
        if (type(self.branches) is not int or not 1 <= self.branches <= 4
                or type(self.refinements) is not int or not 0 <= self.refinements <= 2):
            raise ValueError("Choose 1–4 branches and 0–2 refinements per branch.")

    @property
    def max_attempts(self) -> int:
        return self.branches * (self.refinements + 1)


@dataclass(frozen=True)
class Attempt:
    branch_id: int
    depth: int = 0
    parent_id: str | None = None

    @property
    def id(self) -> str:
        return f"branch-{self.branch_id}-attempt-{self.depth}"

    def action(self) -> dict:
        return {"kind": "start" if self.parent_id is None else "refine", "attempt_id": self.id,
                "branch_id": self.branch_id, "parent_id": self.parent_id}


class SelectionError(ValueError):
    def __init__(self, code: str, attempt_ids: tuple[str, ...], message: str) -> None:
        super().__init__(message)
        self.code = code
        self.attempt_ids = attempt_ids


class Frontier:
    def __init__(self, bounds: Bounds, budget: int | None = None) -> None:
        limit = bounds.max_attempts if budget is None else budget
        if type(limit) is not int or not 1 <= limit <= bounds.max_attempts:
            raise ValueError(f"Attempt budget must be between 1 and {bounds.max_attempts} for this tree.")
        self.remaining = limit
        self.max_refinements = bounds.refinements
        roots = (Attempt(branch) for branch in range(1, bounds.branches + 1))
        self._pending = {attempt.id: attempt for attempt in roots}

    @property
    def available(self) -> tuple[Attempt, ...]:
        return tuple(self._pending.values()) if self.remaining else ()

    def actions(self) -> list[dict]:
        return [attempt.action() for attempt in self.available] + [STOP]

    def select(self, attempt_ids: tuple[str, ...]) -> tuple[Attempt, ...]:
        if len(set(attempt_ids)) != len(attempt_ids):
            raise SelectionError("duplicate_attempt", attempt_ids, "A group cannot select an attempt twice.")
        if len(attempt_ids) > self.remaining:
            raise SelectionError("budget_exceeded", attempt_ids, "The selection exceeds the remaining attempt budget.")
        unavailable = tuple(attempt_id for attempt_id in attempt_ids if attempt_id not in self._pending)
        if unavailable:
            raise SelectionError("attempt_unavailable", unavailable, f"Attempt {unavailable[0]} is outside the current frontier.")
        return tuple(self._pending[attempt_id] for attempt_id in attempt_ids)

    def complete(self, attempts: tuple[Attempt, ...], refinable: set[str]) -> None:
        self.remaining -= len(attempts)
        for attempt in attempts:
            del self._pending[attempt.id]
            if attempt.id in refinable and attempt.depth < self.max_refinements:
                child = Attempt(attempt.branch_id, attempt.depth + 1, attempt.id)
                self._pending[child.id] = child


@dataclass(frozen=True)
class ActionPlan:
    groups: tuple[tuple[str, ...], ...]

    @classmethod
    def from_dict(cls, value: object) -> "ActionPlan":
        if (not isinstance(value, dict) or set(value) != {"version", "steps"}
                or type(value["version"]) is not int or value["version"] != 1
                or not isinstance(value["steps"], list) or len(value["steps"]) > 13):
            raise ValueError("Expected a version 1 action plan with a bounded steps list.")
        groups = []
        for index, step in enumerate(value["steps"]):
            if step == STOP and index == len(value["steps"]) - 1:
                break
            groups.append(_run_step(step))
        return cls(tuple(groups))


def _run_step(step: object) -> tuple[str, ...]:
    if not isinstance(step, dict) or set(step) != {"kind", "attempt_ids"} or step["kind"] != "run":
        raise ValueError("Expected a run step or a final stop step.")
    ids = step["attempt_ids"]
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 4
            or any(not isinstance(attempt_id, str) or not attempt_id or len(attempt_id) > 128 for attempt_id in ids)):
        raise ValueError("A run step must specify one to four attempt IDs.")
    return tuple(ids)
