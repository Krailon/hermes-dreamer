"""Reusable serial search rules over the current replay frontier."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
import hashlib
import json

from hermes_cli.exploration_frontier import Attempt, Frontier


POLICY_KIND = "repository-search-policy"
REPORT_KIND = "repository-tree-learning-report"
MAX_RULES = 12


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class SearchRule:
    action: str
    has_pass: bool | None = None
    remaining_at_most: int | None = None
    parent_outcome: str | None = None
    order: str | None = None

    @classmethod
    def from_dict(cls, value: object) -> "SearchRule":
        if not isinstance(value, dict) or value.get("action") not in ("start", "refine", "stop"):
            raise ValueError("Expected a start, refine, or stop rule.")
        action = value["action"]
        allowed = {"action", "has_pass", "remaining_at_most"}
        if action != "stop":
            allowed.add("order")
        if action == "refine":
            allowed.add("parent_outcome")
        if value.keys() - allowed:
            raise ValueError("Unexpected field for this search rule action.")
        if "has_pass" in value and type(value["has_pass"]) is not bool:
            raise ValueError("has_pass must be a boolean.")
        if "remaining_at_most" in value and (
            type(value["remaining_at_most"]) is not int or not 1 <= value["remaining_at_most"] <= 12
        ):
            raise ValueError("remaining_at_most must be an integer from 1 to 12.")
        if "parent_outcome" in value and value["parent_outcome"] not in ("pass", "fail", "unknown"):
            raise ValueError("Invalid parent_outcome.")
        if "order" in value and value["order"] not in ("lowest_branch", "highest_branch"):
            raise ValueError("Invalid search rule branch order.")
        fields = dict(value)
        if fields.get("order") == "lowest_branch":
            fields.pop("order")
        return cls(**fields)

    def matches(self, has_pass: bool, remaining: int) -> bool:
        return ((self.has_pass is None or self.has_pass == has_pass)
                and (self.remaining_at_most is None or remaining <= self.remaining_at_most))

    def select(self, available: tuple[Attempt, ...], outcomes: dict[str, str]) -> Attempt | None:
        eligible = (
            attempt for attempt in available
            if (attempt.parent_id is None) == (self.action == "start")
            and (self.parent_outcome is None
                 or (attempt.parent_id is not None and outcomes[attempt.parent_id] == self.parent_outcome))
        )
        choose = max if self.order == "highest_branch" else min
        return choose(eligible, key=lambda attempt: attempt.branch_id, default=None)


@dataclass(frozen=True)
class SearchPolicy:
    rules: tuple[SearchRule, ...] = ()

    @classmethod
    def from_dict(cls, value: object) -> "SearchPolicy":
        if (not isinstance(value, dict) or set(value) != {"version", "kind", "rules"}
                or type(value["version"]) is not int or value["version"] != 1 or value["kind"] != POLICY_KIND
                or not isinstance(value["rules"], list) or len(value["rules"]) > MAX_RULES):
            raise ValueError("Expected a version 1 repository search policy with a bounded rules list.")
        return cls(tuple(SearchRule.from_dict(rule) for rule in value["rules"]))

    @classmethod
    def from_artifact(cls, value: object) -> "SearchPolicy":
        if not isinstance(value, dict) or value.get("kind") != REPORT_KIND:
            return cls.from_dict(value)
        if type(value.get("version")) is not int or value["version"] != 1:
            raise ValueError("Expected a version 1 repository tree learning report.")
        selected = cls.from_dict(value.get("selected_policy"))
        if selected.digest != value.get("selected_policy_hash"):
            raise ValueError("Selected policy hash does not match the learning report.")
        return selected

    def to_dict(self) -> dict:
        return {"version": 1, "kind": POLICY_KIND, "rules": [
            {key: value for key, value in asdict(rule).items() if value is not None} for rule in self.rules
        ]}

    @property
    def digest(self) -> str:
        return fingerprint(self.to_dict())

    def select(self, frontier: Frontier, outcomes: dict[str, str]) -> Attempt | None:
        available = frontier.available
        if not available:
            return None
        has_pass = "pass" in outcomes.values()
        for rule in self.rules:
            if rule.matches(has_pass, frontier.remaining):
                if rule.action == "stop":
                    return None
                attempt = rule.select(available, outcomes)
                if attempt is not None:
                    return attempt
        return available[0]

    def groups(self, frontier: Frontier, outcomes: dict[str, str]) -> Iterator[tuple[str, ...]]:
        while (attempt := self.select(frontier, outcomes)) is not None:
            yield (attempt.id,)
