"""Bounded policies for the ordinary transient API retry budget gate."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import logging
import sqlite3
from urllib.parse import urlsplit


POLICY_VERSION = 1
ATTEMPT_CEILINGS = (1, 2)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or self.max_attempts not in ATTEMPT_CEILINGS:
            raise ValueError("Retry policy max_attempts must be 1 or 2.")

    @classmethod
    def from_json(cls, value: object) -> "RetryPolicy":
        if (not isinstance(value, dict) or set(value) != {"version", "max_attempts"}
                or type(value["version"]) is not int or value["version"] != POLICY_VERSION):
            raise ValueError("Expected a version 1 retry policy with max_attempts.")
        return cls(value["max_attempts"])

    def as_json(self) -> dict:
        return {"version": POLICY_VERSION, "max_attempts": self.max_attempts}

    def limit(self, configured_limit: int) -> int:
        return min(self.max_attempts, configured_limit)


def retry_settings(config: dict) -> tuple[int, int]:
    """Normalize the profile settings shared by ordinary turns and paired trials."""
    values = []
    for key, default, minimum in (("api_max_retries", 3, 1), ("auto_recovery_cycles", 5, 0)):
        try:
            values.append(max(int(config.get(key, default)), minimum))
        except (TypeError, ValueError):
            values.append(default)
    return values[0], values[1]


def route_identity(provider, model, api_mode, base_url, *, streaming, attempts, recovery) -> dict | None:
    if api_mode != "chat_completions" or not isinstance(provider, str) or not isinstance(model, str):
        return None
    endpoint = str(base_url or "").rstrip("/")
    try:
        url = urlsplit(endpoint)
    except ValueError:
        return None
    if url.scheme not in {"http", "https"} or not url.hostname:
        return None
    return {"provider": provider, "model": model, "transport": api_mode, "streaming": streaming,
            "endpoint": sha256(endpoint.encode()).hexdigest(), "attempts": attempts, "recovery": recovery}


def agent_route_identity(agent, configured_limit: int | None = None) -> dict | None:
    if getattr(agent, "_fallback_chain", None) or getattr(agent, "_fallback_activated", False):
        return None
    return route_identity(getattr(agent, "provider", None), getattr(agent, "model", None),
                          getattr(agent, "api_mode", None), getattr(agent, "base_url", None),
                          streaming=not getattr(agent, "_disable_streaming", False),
                          attempts=configured_limit if configured_limit is not None else getattr(agent, "_api_max_retries", 3),
                          recovery=getattr(agent, "_auto_recovery_cycles", 5))


@dataclass
class TrialTurn:
    agent: object
    policy: RetryPolicy | None
    comparator: RetryPolicy | None
    route: dict | None
    requests: int = 0
    interventions: int = 0


_trial: ContextVar[TrialTurn | None] = ContextVar("exploration_trial_turn", default=None)


@dataclass(frozen=True)
class ActiveTurn:
    agent: object
    policy: RetryPolicy
    policy_id: str
    route: dict


_active: ContextVar[ActiveTurn | None] = ContextVar("exploration_policy_turn", default=None)


@contextmanager
def trial_turn(agent, policy: RetryPolicy | None, comparator: RetryPolicy | None = None, *, route: dict | None = None):
    turn = TrialTurn(agent, policy, comparator, route)
    token = _trial.set(turn)
    try:
        yield turn
    finally:
        _trial.reset(token)


def trial_record_request(agent) -> None:
    turn = _trial.get()
    if turn is not None and turn.agent is agent:
        turn.requests += 1


def _deployment_for(agent) -> ActiveTurn | None:
    from agent.delegation_context import is_delegated_child_process_context
    from agent.safe_worker_policy import safe_worker_enabled
    from hermes_constants import get_hermes_home

    if (_trial.get() is not None or getattr(agent, "side_agent", False) or getattr(agent, "is_subagent", False)
            or getattr(agent, "_delegate_depth", 0)
            or getattr(agent, "platform", None) in {"cron", "subagent"} or is_delegated_child_process_context()
            or safe_worker_enabled()):
        return None
    try:
        from agent.exploration_deployment_store import read_active

        record = read_active(get_hermes_home())
        if record is not None and agent_route_identity(agent) == record["route"]:
            return ActiveTurn(agent, RetryPolicy.from_json(record["policy"]), record["id"], record["route"])
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        logger.debug("Exploration deployment unavailable for this turn", exc_info=True)
    return None


@contextmanager
def deployment_turn(agent):
    token = _active.set(_deployment_for(agent))
    try:
        yield
    finally:
        _active.reset(token)


def retry_gate(agent, attempt: int, configured_limit: int) -> tuple[int, str | None]:
    turn = _trial.get()
    if turn is not None and turn.agent is agent:
        if turn.route is not None and agent_route_identity(agent, configured_limit) != turn.route:
            return configured_limit, None
        limit = turn.policy.limit(configured_limit) if turn.policy else configured_limit
        comparison = turn.comparator.limit(configured_limit) if turn.comparator else configured_limit
        if (attempt >= limit) != (attempt >= comparison):
            turn.interventions += 1
        return limit, None
    active = _active.get()
    if active is not None and active.agent is agent and agent_route_identity(agent, configured_limit) == active.route:
        return active.policy.limit(configured_limit), active.policy_id
    return configured_limit, None
