"""Profile and turn scope for the opt-in interactive exploration gates."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import logging
import sqlite3
from threading import Lock

from agent.exploration_deployment_store import canonical_json, read_active, read_active_lane
from agent.exploration_retry_policy import agent_route_identity
from hermes_constants import get_hermes_home


logger = logging.getLogger(__name__)
_interactive: ContextVar[object | None] = ContextVar("interactive_exploration_agent", default=None)


def settings(lane: str) -> dict:
    from hermes_cli.config import load_config_readonly

    exploration = load_config_readonly().get("exploration")
    section = exploration.get(lane) if isinstance(exploration, dict) else None
    return section if isinstance(section, dict) else {}


def delegation_signature() -> str:
    from hermes_cli.config import load_config_readonly
    from tools.delegate_tool_config import _get_max_concurrent_children

    config = load_config_readonly().get("delegation")
    settings = {key: value for key, value in config.items() if key != "api_key"} if isinstance(config, dict) else {}
    return sha256(canonical_json([settings, _get_max_concurrent_children()]).encode()).hexdigest()


def cap(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 4:
        raise ValueError("The delegation policy ceiling must be an integer from 1 to 4.")
    return value


def reachable_tools(agent) -> frozenset[str]:
    from tools.tool_search_catalog import TOOL_CALL_NAME

    visible = frozenset(getattr(agent, "valid_tool_names", ()))
    if TOOL_CALL_NAME in visible:
        from agent.tool_executor import _tool_search_scoped_names

        return visible | _tool_search_scoped_names(agent)
    return visible


@contextmanager
def interactive_cli(agent) -> Iterator[None]:
    token = _interactive.set(agent)
    try:
        yield
    finally:
        _interactive.reset(token)


def eligible(agent) -> bool:
    from agent.delegation_context import is_delegated_child_process_context
    from agent.safe_worker_policy import safe_worker_enabled

    return (agent is not None and _interactive.get() is agent and getattr(agent, "platform", None) == "cli"
            and not getattr(agent, "side_agent", False) and not getattr(agent, "_delegate_depth", 0)
            and not is_delegated_child_process_context() and not safe_worker_enabled())


@dataclass
class ChildBudget:
    owner: object
    limit: int | None
    route: dict | None = None
    policy_id: str | None = None
    used: int = 0
    refusals: int = 0
    child_requests: int = 0
    children: set = field(default_factory=set)
    lock: Lock = field(default_factory=Lock)

    def reserve(self, count: int) -> bool:
        with self.lock:
            if self.limit is not None and self.used + count > self.limit:
                self.refusals += 1
                return False
            self.used += count
            return True

    def release(self, count: int) -> None:
        with self.lock:
            self.used -= count


_budget: ContextVar[ChildBudget | None] = ContextVar("exploration_child_budget", default=None)
_meter: ContextVar[ChildBudget | None] = ContextVar("exploration_child_meter", default=None)


@contextmanager
def trial_children(agent, limit: int | None) -> Iterator[ChildBudget]:
    budget = ChildBudget(agent, limit)
    policy_token = _budget.set(budget)
    meter_token = _meter.set(budget)
    try:
        yield budget
    finally:
        _meter.reset(meter_token)
        _budget.reset(policy_token)


def _deployed_budget(agent) -> ChildBudget | None:
    if not eligible(agent):
        return None
    try:
        if settings("delegation").get("enabled") is not True:
            return None
        if "delegate_task" not in reachable_tools(agent):
            return None
        route = agent_route_identity(agent)
        home = get_hermes_home().resolve()
        record = read_active_lane(home, "delegation")
        if (record and route is not None and route == record["settings"]["route"]
                and delegation_signature() == record["settings"]["delegation"]):
            retry = read_active(home)
            retry_id = retry["id"] if retry and retry["route"] == route else None
            if retry_id == record["settings"].get("retry_policy"):
                return ChildBudget(agent, cap(record["policy"]["max_children"]), route, record["id"])
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        logger.debug("Delegation policy unavailable", exc_info=True)
    return None


@contextmanager
def delegation_turn(agent) -> Iterator[None]:
    current = _budget.get()
    token = _budget.set(current if current is not None and current.owner is agent else _deployed_budget(agent))
    try:
        yield
    finally:
        _budget.reset(token)


def child_budget(agent) -> ChildBudget | None:
    budget = _budget.get()
    if (budget is not None and budget.owner is agent
            and (budget.route is None or agent_route_identity(agent) == budget.route)):
        return budget
    return None


def meter_children(children) -> None:
    meter = _meter.get()
    if meter is not None:
        with meter.lock:
            meter.children.update(id(child) for _, _, child in children)


def record_child_request(agent) -> None:
    meter = _meter.get()
    if meter is not None:
        with meter.lock:
            if id(agent) in meter.children:
                meter.child_requests += 1
