"""Run synthetic benchmark tasks through isolated Hermes sessions."""

import argparse
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from uuid import uuid4

from agent.exploration_benchmark import (
    ATTEMPT_BUDGETS, BenchmarkAttempt, BenchmarkExecution, BenchmarkRun, BenchmarkTree, Outcome,
)
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from utils import atomic_json_write

from .policy import INCUMBENT, Policy
from .search import Probe, search


_VERIFIER_VERSION = "exact-integer-v1"
_INTEGER = re.compile(r"[+-]?[0-9]+")
RunAgent = Callable[[str], dict[str, Any]]


class BenchmarkSetupError(RuntimeError):
    """The requested benchmark cannot run with the required agent settings."""


@dataclass(frozen=True)
class ArithmeticTask:
    task_id: str
    left: int
    right: int
    offset: int

    @property
    def expected(self) -> int:
        return self.left * self.right + self.offset

    @property
    def prompt(self) -> str:
        return (
            f"Evaluate ({self.left}) * ({self.right}) + ({self.offset}). "
            "Reply with only the signed decimal integer."
        )


def _verify(task: ArithmeticTask, result: dict[str, Any]) -> tuple[Outcome, str | None]:
    if not result.get("completed") or any(result.get(key) for key in ("failed", "interrupted", "partial")):
        return "unknown", None
    response = result.get("final_response")
    if not isinstance(response, str) or not _INTEGER.fullmatch(response.strip()):
        return "fail", None
    answer = response.strip()
    try:
        return ("pass" if int(answer) == task.expected else "fail"), answer
    except ValueError:
        return "unknown", None


def _measure_attempt(
    run_agent: RunAgent, task: ArithmeticTask, prompt: str, parent_id: str | None = None,
) -> tuple[BenchmarkAttempt, str | None]:
    started = monotonic()
    try:
        result = run_agent(prompt)
    except BenchmarkSetupError:
        raise
    except Exception:  # health: allow BLE001 -- agent/provider failures are observations and may contain secrets
        result = {}
    elapsed_ms = round((monotonic() - started) * 1000)
    outcome, answer = _verify(task, result)
    total_tokens = result.get("total_tokens")
    return BenchmarkAttempt(
        attempt_id=uuid4().hex,
        parent_id=parent_id,
        kind="start" if parent_id is None else "refine",
        outcome=outcome,
        elapsed_ms=elapsed_ms,
        api_calls=result.get("api_calls"),
        total_tokens=total_tokens or None,
        refinable=(answer is not None) if parent_id is None else None,
    ), answer


def collect_tree(run_agent: RunAgent, task: ArithmeticTask, policy: Policy, budget: int) -> BenchmarkTree:
    answers: dict[str, str] = {}

    def observe(probe: Probe) -> BenchmarkAttempt:
        prompt = task.prompt
        if probe.parent_id is not None:
            answer = answers.pop(probe.parent_id)
            prompt += f"\nIndependently check the previous attempt's answer ({answer}) and correct it if needed."
        attempt, answer = _measure_attempt(run_agent, task, prompt, probe.parent_id)
        if attempt.refinable and answer is not None:
            answers[attempt.attempt_id] = answer
        return attempt

    return BenchmarkTree(task.task_id, _VERIFIER_VERSION, search(policy, budget, observe).visited)


def task_id(seed: int, index: int) -> str:
    return f"integer-arithmetic-v1/{seed}/{index}"


def benchmark_tasks(seed: int, count: int) -> Iterator[ArithmeticTask]:
    rng = random.Random(seed)
    for index in range(count):
        yield ArithmeticTask(task_id(seed, index), rng.randint(-99, 99), rng.randint(-99, 99), rng.randint(-999, 999))


def write_collection(
    run_agent: RunAgent, seed: int, task_count: int, output: Path, *,
    policy: Policy = INCUMBENT, execution: BenchmarkExecution | None = None, budget: int = ATTEMPT_BUDGETS[-1],
) -> None:
    run_id = uuid4().hex
    trees: list[BenchmarkTree] = []
    if execution is not None:
        budget = execution.budget
    atomic_json_write(output, BenchmarkRun(run_id, seed, task_count, (), execution).to_dict(), mode=0o600)
    for task in benchmark_tasks(seed, task_count):
        trees.append(collect_tree(run_agent, task, policy, budget))
        run = BenchmarkRun(run_id, seed, task_count, tuple(trees), execution)
        atomic_json_write(output, run.to_dict(), mode=0o600)


def _agent_route(provider: str | None, model: str | None) -> dict[str, Any]:
    from hermes_cli.env_loader import load_hermes_dotenv

    load_hermes_dotenv()
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider import resolve_runtime_provider

    model_config = load_config_readonly().get("model")
    configured_model = model_config.get("default") if isinstance(model_config, dict) else model_config
    target_model = model or configured_model
    route = resolve_runtime_provider(requested=provider, target_model=target_model)
    model_name = model or route.get("model") or configured_model
    if not isinstance(model_name, str) or not model_name.strip():
        raise BenchmarkSetupError("Choose a model with --model or configure a default Hermes model.")
    return {
        "model": model_name.strip(),
        "provider": route["provider"],
        "api_mode": route.get("api_mode"),
        "base_url": route.get("base_url"),
        "api_key": route.get("api_key"),
        "command": route.get("command"),
        "args": route.get("args"),
        "request_overrides": route.get("request_overrides"),
        "capabilities": route.get("capabilities"),
    }


@contextmanager
def benchmark_runner(route: dict[str, Any]) -> Iterator[RunAgent]:
    from hermes_logging import drain_log_queue

    with TemporaryDirectory(prefix="hermes-dream-rsi-") as home:
        def run(prompt: str) -> dict[str, Any]:
            token = set_hermes_home_override(home)
            try:
                from run_agent import AIAgent

                with closing(AIAgent(
                    **route,
                    enabled_toolsets=[], disabled_toolsets=["kanban"], save_trajectories=False, skip_context_files=True,
                    skip_memory=True, skip_background_review=True, quiet_mode=True,
                    tool_progress_mode="off", max_iterations=2, max_tokens=256,
                    run_budget_seconds=60, cwd=home,
                )) as agent:
                    if agent.tools:
                        raise BenchmarkSetupError("The benchmark requires an empty Hermes tool surface.")
                    return agent.run_conversation(prompt)
            finally:
                reset_hermes_home_override(token)

        try:
            yield run
        finally:
            # The CLI is exiting. Close its log files before removing the temporary home on Windows.
            drain_log_queue()
            logging.shutdown()


def resolve_benchmark_route(provider: str | None, model: str | None) -> dict[str, Any]:
    try:
        return _agent_route(provider, model)
    except BenchmarkSetupError:
        raise
    except Exception as exc:  # health: allow BLE001 -- report setup failure without leaking credential or endpoint details
        raise BenchmarkSetupError(
            f"Could not resolve the Hermes benchmark model ({type(exc).__name__}). Check your model and provider settings."
        ) from None


def run_benchmark(
    args: argparse.Namespace, *, policy: Policy = INCUMBENT, execution: BenchmarkExecution | None = None,
    budget: int = ATTEMPT_BUDGETS[-1],
) -> int:
    try:
        route = resolve_benchmark_route(args.provider, args.model)
        # Reserve the output before spending inference. Concurrent collectors need separate files.
        args.output.touch(mode=0o600, exist_ok=False)
        with benchmark_runner(route) as run:
            write_collection(run, args.seed, args.tasks, args.output, policy=policy, execution=execution, budget=budget)
    except BenchmarkSetupError as exc:
        print(exc, file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Could not write benchmark output at {args.output} ({exc.strerror or type(exc).__name__}).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"Saved {args.tasks} Dream-RSI task trees to {args.output}")
    return 0
