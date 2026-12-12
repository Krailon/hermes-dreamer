"""Authorize a single pinned repository search from a local CLI turn."""

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
import sqlite3
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from threading import Lock
from time import time
from typing import Protocol

from agent.exploration_deployment_store import read_active_lane
from agent.exploration_interactive import eligible, reachable_tools, settings
from agent.exploration_retry_policy import agent_route_identity
from agent.iteration_budget import IterationBudget
from hermes_cli.exploration_frontier import Bounds
from hermes_cli.exploration_live_policy import guarded_setup, repository_arm, trial_settings
from hermes_cli.exploration_search_policy import SearchPolicy
from hermes_cli.exploration_trial import read_manifest
from hermes_constants import get_hermes_home


TOOL = "verified_repository_search"
_TASK_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")


class TaskRequest(str):
    """A CLI input bearing the trusted slash handler's task selection."""

    task_id: str

    def __new__(cls, task_id: str):
        if _TASK_ID.fullmatch(task_id) is None:
            raise ValueError("Use /explore-task <task-id> with a task ID from the profile manifest.")
        request = super().__new__(cls, f"Run verified repository task {task_id}")
        request.task_id = task_id
        return request


class _GrantAgent(Protocol):
    session_id: str
    iteration_budget: IterationBudget


@dataclass
class Grant:
    agent: _GrantAgent
    task_id: str
    home: Path
    used: bool = False
    lock: Lock = field(default_factory=Lock)


_grant: ContextVar[Grant | None] = ContextVar("repository_task_grant", default=None)


def register_verified_repository_tool(ctx) -> None:
    """Register the CLI-authorized repository task tool in the plugin's scope."""
    ctx.register_tool(
        name=TOOL,
        toolset="verified_repository",
        handler=run_granted,
        check_fn=available,
        schema={
            "name": TOOL,
            "description": "Run the pinned repository task selected by the user through /explore-task.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    )


def available() -> bool:
    from terminal_backends.docker import find_docker

    profile = settings("search")
    return profile.get("enabled") is True and bool(profile.get("tasks_manifest")) and bool(find_docker())


def prelude(agent, request: TaskRequest):
    from tools.tool_search_catalog import TOOL_CALL_NAME

    visible = agent.valid_tool_names
    name, args = TOOL, {}
    if TOOL not in visible:
        if TOOL_CALL_NAME not in visible or TOOL not in reachable_tools(agent):
            agent._emit_diagnostic_status("Verified repository search is unavailable in this session.")
            return
        name, args = TOOL_CALL_NAME, {"calls": [{"name": TOOL, "arguments": {}}]}
    token = _grant.set(Grant(agent, request.task_id, get_hermes_home().resolve()))
    try:
        yield "Running the selected verified repository task.", name, args
    finally:
        _grant.reset(token)


def run_granted(args: dict, *, session_id: str | None = None, **_kwargs) -> str:
    grant = _grant.get()
    if (args or grant is None or not eligible(grant.agent) or session_id != grant.agent.session_id
            or grant.home != get_hermes_home().resolve()):
        return json.dumps({"error": "Select a verified repository task with /explore-task."})
    with grant.lock:
        if grant.used:
            return json.dumps({"error": "The verified repository task authorization has been used."})
        grant.used = True
    try:
        return json.dumps(_run(grant))
    except KeyboardInterrupt:
        return json.dumps({"error": "The verified repository task was interrupted."})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    except (OSError, RuntimeError, sqlite3.Error, SubprocessError):
        return json.dumps({"error": "The verified repository task could not complete."})


def _task_manifest(grant: Grant):
    from hermes_cli.config import load_config_readonly
    from terminal_backends.terminal_scope import terminal_env

    profile = settings("search")
    path = profile.get("tasks_manifest")
    terminal = load_config_readonly().get("terminal", {})
    if (profile.get("enabled") is not True or not isinstance(path, str) or not path
            or not isinstance(terminal, dict) or terminal.get("backend") != "docker"
            or terminal_env("TERMINAL_ENV") != "docker" or not {TOOL, "terminal"} <= reachable_tools(grant.agent)):
        raise ValueError("Verified tasks require profile opt-in, the Docker terminal, and both enabled tools.")
    manifest = read_manifest(grant.home / path)
    task = next((item for item in manifest.tasks if item.id == grant.task_id), None)
    if task is None:
        raise ValueError("The selected task is outside the profile task manifest.")
    return replace(manifest, tasks=[task])


def _remaining(agent) -> float:
    if agent._interrupt_requested:
        raise KeyboardInterrupt
    started = agent._run_budget_started_at
    return started + agent.run_budget_seconds - time() if started is not None else float("inf")


def _run(grant: Grant) -> dict:
    agent = grant.agent
    manifest = _task_manifest(grant)
    active = read_active_lane(grant.home, "search")
    bounds = Bounds(*active["bounds"]) if active else Bounds(2, 1)
    budget = max(active["budgets"]) if active else bounds.max_attempts
    policy = SearchPolicy.from_dict(active["policy"]) if active else SearchPolicy()
    # The child loop retains its standard toolless grace call.
    reserve = budget * (manifest.budgets["max_iterations"] + 1)
    if _remaining(agent) <= 0 or not agent.iteration_budget.reserve(reserve, keep=1):
        raise ValueError("The verified task does not fit the remaining turn budget.")
    setup = guarded_setup(manifest, remaining=lambda: _remaining(agent))
    if agent_route_identity(agent) != setup.identity or (active and active["settings"] != trial_settings("search", manifest, setup)):
        raise ValueError("The selected task's route or settings differ from the verified policy.")
    with TemporaryDirectory(prefix="hermes-interactive-search-") as directory:
        _, result = repository_arm(manifest, replace(setup, parent=agent), Path(directory) / "tree.json",
                                   bounds, budget, policy)
    return {key: result[key] for key in ("task_id", "status", "outcome", "attempt_ids", "coverage", "costs")} | {
        "policy_id": active["id"] if active else None,
    }
