"""Declarative exploration rules evaluated against the current decision only."""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Literal

from agent.exploration_benchmark import AttemptKind


POLICY_SCHEMA_VERSION = 1
MAX_RULES = 16
MAX_POLICY_BYTES = 4096
Action = Literal["start", "refine", "stop"]


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(data: Any) -> str:
    return sha256(canonical_json(data).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Rule:
    action: Action
    remaining_at_most: int | None = None
    has_pass: bool | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "Rule":
        if not isinstance(data, dict) or data.keys() - {"action", "remaining_at_most", "has_pass"}:
            raise ValueError("Each rule must contain only action and optional remaining_at_most and has_pass fields.")
        action = data.get("action")
        remaining = data.get("remaining_at_most")
        win = data.get("has_pass")
        if action not in ("start", "refine", "stop"):
            raise ValueError("Policy rule action must be start, refine, or stop.")
        if "remaining_at_most" in data and (type(remaining) is not int or not 1 <= remaining <= 4):
            raise ValueError("remaining_at_most must be an integer from 1 through 4.")
        if "has_pass" in data and type(win) is not bool:
            raise ValueError("has_pass must be a boolean.")
        return cls(action, remaining, win)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"action": self.action}
        if self.remaining_at_most is not None:
            data["remaining_at_most"] = self.remaining_at_most
        if self.has_pass is not None:
            data["has_pass"] = self.has_pass
        return data


@dataclass(frozen=True)
class Policy:
    rules: tuple[Rule, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "Policy":
        if not isinstance(data, dict) or data.keys() != {"schema_version", "rules"}:
            raise ValueError("Expected a policy with schema_version and rules.")
        if type(data["schema_version"]) is not int or data["schema_version"] != POLICY_SCHEMA_VERSION:
            raise ValueError("Unsupported policy schema version.")
        rules = data["rules"]
        if not isinstance(rules, list) or len(rules) > MAX_RULES:
            raise ValueError(f"A policy must contain at most {MAX_RULES} rules.")
        if len(canonical_json(data).encode("utf-8")) > MAX_POLICY_BYTES:
            raise ValueError(f"A policy must fit in {MAX_POLICY_BYTES} bytes.")
        return cls(tuple(Rule.from_dict(rule) for rule in rules))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": POLICY_SCHEMA_VERSION, "rules": [rule.to_dict() for rule in self.rules]}

    @property
    def digest(self) -> str:
        return fingerprint(self.to_dict())

    def select(self, *, remaining: int, has_pass: bool, available: tuple[AttemptKind, ...]) -> Action:
        for rule in self.rules:
            if rule.action != "stop" and rule.action not in available:
                continue
            if rule.remaining_at_most is not None and remaining > rule.remaining_at_most:
                continue
            if rule.has_pass is None or rule.has_pass == has_pass:
                return rule.action
        # The replay environment presents starts first, then refinements in branch order.
        return available[0] if available else "stop"


INCUMBENT = Policy()
