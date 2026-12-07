"""Trial-local policy for the ordinary transient API retry budget gate."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


POLICY_VERSION = 1
ATTEMPT_CEILINGS = (1, 2)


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


@dataclass
class TrialTurn:
    agent: object
    policy: RetryPolicy | None
    requests: int = 0
    interventions: int = 0


_trial: ContextVar[TrialTurn | None] = ContextVar("exploration_trial_turn", default=None)


@contextmanager
def trial_turn(agent, policy: RetryPolicy | None):
    turn = TrialTurn(agent, policy)
    token = _trial.set(turn)
    try:
        yield turn
    finally:
        _trial.reset(token)


def trial_record_request(agent) -> None:
    turn = _trial.get()
    if turn is not None and turn.agent is agent:
        turn.requests += 1


def retry_limit(agent, attempt: int, configured_limit: int) -> int:
    turn = _trial.get()
    if turn is None or turn.agent is not agent or turn.policy is None:
        return configured_limit
    limit = turn.policy.limit(configured_limit)
    if limit <= attempt < configured_limit:
        turn.interventions += 1
    return limit
