"""Metadata-only discovery trees collected by the opt-in Dream-RSI benchmark."""

from dataclasses import asdict, dataclass
from typing import Any, Literal


BENCHMARK_SCHEMA_VERSION = 1
START_SLOTS = 2
ATTEMPT_BUDGETS = (1, 2, 3, 4)

Outcome = Literal["pass", "fail", "unknown"]
AttemptKind = Literal["start", "refine"]


@dataclass(frozen=True)
class BenchmarkAttempt:
    attempt_id: str
    parent_id: str | None
    kind: AttemptKind
    outcome: Outcome
    elapsed_ms: int
    api_calls: int | None
    total_tokens: int | None
    refinable: bool | None = None


@dataclass(frozen=True)
class BenchmarkTree:
    task_id: str
    verifier_version: str
    attempts: tuple[BenchmarkAttempt, ...]

    @classmethod
    def from_dict(cls, data: Any) -> "BenchmarkTree":
        return _parse_tree(data)


@dataclass(frozen=True)
class BenchmarkExecution:
    policy_hash: str
    holdout_fingerprint: str
    budget: int

    @classmethod
    def from_dict(cls, data: Any) -> "BenchmarkExecution":
        if not isinstance(data, dict):
            raise ValueError("Expected a benchmark execution object.")
        policy_hash = _digest(data.get("policy_hash"), "policy_hash")
        holdout = _digest(data.get("holdout_fingerprint"), "holdout_fingerprint")
        budget = _count(data.get("budget"), "budget")
        if budget not in ATTEMPT_BUDGETS:
            raise ValueError("Invalid benchmark execution budget.")
        return cls(policy_hash, holdout, budget)


@dataclass(frozen=True)
class BenchmarkRun:
    run_id: str
    seed: int
    requested_tasks: int
    trees: tuple[BenchmarkTree, ...]
    execution: BenchmarkExecution | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {"schema_version": BENCHMARK_SCHEMA_VERSION, **asdict(self)}
        if self.execution is None:
            # Keep previously fingerprinted collection records byte-for-byte canonicalizable.
            del data["execution"]
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "BenchmarkRun":
        if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
            raise ValueError("Expected a versioned benchmark collection.")
        if data["schema_version"] != BENCHMARK_SCHEMA_VERSION:
            raise ValueError("Unsupported benchmark collection schema version.")
        requested = _count(data.get("requested_tasks"), "requested_tasks")
        trees = data.get("trees")
        if not isinstance(trees, list) or not 0 < len(trees) <= requested:
            raise ValueError("A collection must contain completed task trees within its requested task count.")
        if type(data.get("seed")) is not int:
            raise ValueError("Benchmark seed must be an integer.")
        parsed = tuple(_parse_tree(tree) for tree in trees)
        if len({tree.task_id for tree in parsed}) != len(parsed):
            raise ValueError("Duplicate benchmark task IDs.")
        execution = BenchmarkExecution.from_dict(data["execution"]) if "execution" in data else None
        if execution is not None and any(len(tree.attempts) > execution.budget for tree in parsed):
            raise ValueError("A task tree exceeds its recorded execution budget.")
        return cls(_identifier(data.get("run_id"), "run_id"), data["seed"], requested, parsed, execution)


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Benchmark {field} must be a nonempty string.")
    return value


def _digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Benchmark {field} must be a lowercase SHA-256 digest.")
    return value


def _count(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Benchmark {field} must be a nonnegative integer.")
    return value


def _optional_count(data: dict[str, Any], field: str) -> int | None:
    value = data.get(field)
    return None if value is None else _count(value, field)


def _parse_attempt(data: Any) -> BenchmarkAttempt:
    if not isinstance(data, dict):
        raise ValueError("Expected a benchmark attempt object.")
    kind, outcome = data.get("kind"), data.get("outcome")
    parent, refinable = data.get("parent_id"), data.get("refinable")
    if kind not in ("start", "refine") or outcome not in ("pass", "fail", "unknown"):
        raise ValueError("Unknown benchmark attempt kind or outcome.")
    if kind == "start":
        if parent is not None or (refinable is not None and type(refinable) is not bool):
            raise ValueError("A start can declare refinement eligibility and has no parent.")
    else:
        parent = _identifier(parent, "parent_id")
        if refinable is not None:
            raise ValueError("A refinement cannot have another refinement.")
    return BenchmarkAttempt(
        _identifier(data.get("attempt_id"), "attempt_id"), parent, kind, outcome,
        _count(data.get("elapsed_ms"), "elapsed_ms"), _optional_count(data, "api_calls"),
        _optional_count(data, "total_tokens"), refinable,
    )


def _parse_tree(data: Any) -> BenchmarkTree:
    if not isinstance(data, dict) or not isinstance(data.get("attempts"), list) or len(data["attempts"]) > ATTEMPT_BUDGETS[-1]:
        raise ValueError("Expected a benchmark tree with up to four recorded attempts.")
    attempts = tuple(_parse_attempt(attempt) for attempt in data["attempts"])
    starts = {attempt.attempt_id: attempt for attempt in attempts if attempt.kind == "start"}
    if len(starts) > START_SLOTS or len({attempt.attempt_id for attempt in attempts}) != len(attempts):
        raise ValueError("A benchmark tree allows two starts and requires unique attempt IDs.")
    parents = set()
    for attempt in attempts:
        if attempt.kind == "refine":
            parent = starts.get(attempt.parent_id)
            if parent is None or parent.refinable is False or parent.attempt_id in parents:
                raise ValueError("Each refinement must link to a different eligible start.")
            parents.add(parent.attempt_id)
    return BenchmarkTree(_identifier(data.get("task_id"), "task_id"),
                         _identifier(data.get("verifier_version"), "verifier_version"), attempts)
