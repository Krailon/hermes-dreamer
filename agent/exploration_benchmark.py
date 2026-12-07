"""Metadata-only discovery trees collected by the opt-in Dream-RSI benchmark."""

from dataclasses import asdict, dataclass
from typing import Any, Literal


BENCHMARK_SCHEMA_VERSION = 1

Outcome = Literal["pass", "fail", "unknown"]


@dataclass(frozen=True)
class BenchmarkAttempt:
    attempt_id: str
    parent_id: str | None
    kind: Literal["start", "refine"]
    outcome: Outcome
    elapsed_ms: int
    api_calls: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class BenchmarkTree:
    task_id: str
    verifier_version: str
    attempts: tuple[BenchmarkAttempt, ...]


@dataclass(frozen=True)
class BenchmarkRun:
    run_id: str
    seed: int
    requested_tasks: int
    trees: tuple[BenchmarkTree, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": BENCHMARK_SCHEMA_VERSION, **asdict(self)}
