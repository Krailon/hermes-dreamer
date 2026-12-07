"""Collect, replay, and learn from verified Hermes benchmark trees."""

import argparse
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from uuid import uuid4

from agent.exploration_benchmark import BenchmarkAttempt, BenchmarkRun, BenchmarkTree, Outcome
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from utils import atomic_json_write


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


def _collect_tree(run_agent: RunAgent, task: ArithmeticTask) -> BenchmarkTree:
    starts = [_measure_attempt(run_agent, task, task.prompt) for _ in range(2)]
    attempts = [attempt for attempt, _ in starts]
    for parent, answer in starts:
        if answer is not None:
            prompt = f"{task.prompt}\nIndependently check the previous attempt's answer ({answer}) and correct it if needed."
            refinement, _ = _measure_attempt(run_agent, task, prompt, parent.attempt_id)
            attempts.append(refinement)
    return BenchmarkTree(task.task_id, _VERIFIER_VERSION, tuple(attempts))


def _collect(run_agent: RunAgent, seed: int, task_count: int, output: Path) -> None:
    run_id = uuid4().hex
    trees: list[BenchmarkTree] = []
    rng = random.Random(seed)
    atomic_json_write(output, BenchmarkRun(run_id, seed, task_count, ()).to_dict(), mode=0o600)
    for index in range(task_count):
        task = ArithmeticTask(
            f"integer-arithmetic-v1/{seed}/{index}",
            rng.randint(-99, 99), rng.randint(-99, 99), rng.randint(-999, 999),
        )
        trees.append(_collect_tree(run_agent, task))
        run = BenchmarkRun(run_id, seed, task_count, tuple(trees))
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


def _collect_with_hermes(args: argparse.Namespace, route: dict[str, Any]) -> None:
    from hermes_logging import drain_log_queue

    with TemporaryDirectory(prefix="hermes-dream-rsi-") as home:
        token = set_hermes_home_override(home)
        try:
            from run_agent import AIAgent

            def run(prompt: str) -> dict[str, Any]:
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

            _collect(run, args.seed, args.tasks, args.output)
        finally:
            reset_hermes_home_override(token)
            # The CLI is exiting. Close its log files before removing the temporary home on Windows.
            drain_log_queue()
            logging.shutdown()


def _collect_command(args: argparse.Namespace) -> int:
    try:
        route = _agent_route(args.provider, args.model)
    except BenchmarkSetupError as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:  # health: allow BLE001 -- report setup failure without leaking credential or endpoint details
        print(f"Could not resolve the Hermes benchmark model ({type(exc).__name__}). Check your model and provider settings.",
              file=sys.stderr)
        return 1
    try:
        # Reserve the output before spending inference. Concurrent collectors need separate files.
        args.output.touch(mode=0o600, exist_ok=False)
        _collect_with_hermes(args, route)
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


def _replay_command(args: argparse.Namespace) -> int:
    from .learn import load_policy, read_json
    from .replay import compare

    run = BenchmarkRun.from_dict(read_json(args.input))
    print(json.dumps(compare(run, load_policy(args.policy)), indent=2))
    return 0


def _learn_command(args: argparse.Namespace) -> int:
    from .learn import learn, read_json

    if args.output.resolve() in (args.train.resolve(), args.holdout.resolve()):
        raise ValueError("The report must use a different path from either input collection.")
    train = BenchmarkRun.from_dict(read_json(args.train))
    holdout = BenchmarkRun.from_dict(read_json(args.holdout))
    atomic_json_write(args.output, learn(train, holdout), mode=0o600)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="Run and verify benchmark attempts")
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--tasks", type=int, default=1)
    collect.add_argument("--output", type=Path, required=True, help="New JSON file for the discovery trees")
    collect.add_argument("--provider", help="Hermes provider override")
    collect.add_argument("--model", help="Hermes model override")
    collect.set_defaults(handler=_collect_command)
    replay = commands.add_parser("replay", help="Compare a policy with the incumbent without model calls")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--policy", type=Path, required=True)
    replay.set_defaults(handler=_replay_command)
    learn = commands.add_parser("learn", help="Generate and evaluate benchmark policy candidates")
    learn.add_argument("--train", type=Path, required=True)
    learn.add_argument("--holdout", type=Path, required=True)
    learn.add_argument("--output", type=Path, required=True)
    learn.set_defaults(handler=_learn_command)
    args = parser.parse_args(argv)
    if args.command == "collect" and args.tasks < 1:
        collect.error("--tasks must be positive")
    try:
        return args.handler(args)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Dream-RSI {args.command} failed ({exc}).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
