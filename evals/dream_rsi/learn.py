"""Propose benchmark policies using training evidence and select on a separate holdout."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

from agent.exploration_benchmark import ATTEMPT_BUDGETS, BenchmarkExecution, BenchmarkRun

from .policy import INCUMBENT, MAX_RULES, POLICY_SCHEMA_VERSION, Policy, fingerprint
from .replay import compare, compare_budget


LEARNING_REPORT_SCHEMA_VERSION = 1
CYCLE_REPORT_SCHEMA_VERSION = 2
MAX_PROPOSALS = 3
MAX_TRAINING_EXAMPLES = 32
MAX_RESPONSE_CHARS = 16384


@dataclass(frozen=True)
class LearningTarget:
    incumbent: Policy
    budget: int

    def __post_init__(self) -> None:
        if type(self.budget) is not int or self.budget not in ATTEMPT_BUDGETS:
            raise ValueError("Invalid learning report attempt budget.")

    @classmethod
    def from_report(cls, report: dict[str, Any]) -> "LearningTarget | None":
        if report["schema_version"] == LEARNING_REPORT_SCHEMA_VERSION:
            return None
        incumbent = Policy.from_dict(report.get("incumbent_policy"))
        if incumbent.digest != report.get("incumbent_hash"):
            raise ValueError("Incumbent policy hash does not match the learning report.")
        budget = report.get("budget")
        if not isinstance(budget, int):
            raise ValueError("Invalid learning report attempt budget.")
        return cls(incumbent, budget)

    def evaluate(self, run: BenchmarkRun, candidate: Policy) -> dict[str, Any]:
        return compare_budget(run, candidate, self.budget, incumbent=self.incumbent)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_policy(path: Path) -> Policy:
    data = read_json(path)
    if isinstance(data, dict) and data.get("kind") == "dream-rsi-learning-report":
        return _report_policy(data)
    return Policy.from_dict(data)


def _report_policy(data: dict[str, Any]) -> Policy:
    if type(data.get("schema_version")) is not int or data["schema_version"] not in (
        LEARNING_REPORT_SCHEMA_VERSION, CYCLE_REPORT_SCHEMA_VERSION,
    ):
        raise ValueError("Unsupported learning report schema version.")
    LearningTarget.from_report(data)
    policy = Policy.from_dict(data.get("selected_policy"))
    if policy.digest != data.get("selected_policy_hash"):
        raise ValueError("Selected policy hash does not match the learning report.")
    return policy


def load_live_policy(path: Path, holdout: BenchmarkRun, budget: int) -> tuple[Policy, BenchmarkExecution]:
    return validate_live_policy(read_json(path), holdout, budget)


def validate_live_policy(report: Any, holdout: BenchmarkRun, budget: int) -> tuple[Policy, BenchmarkExecution]:
    if not isinstance(report, dict) or report.get("kind") != "dream-rsi-learning-report":
        raise ValueError("Live benchmark execution requires a learning report.")
    policy = _report_policy(report)
    target = LearningTarget.from_report(report)
    incumbent = target.incumbent if target is not None else INCUMBENT
    if policy == incumbent or report.get("selection_reason") != "holdout_improvement":
        raise ValueError("The learning report must select an improved candidate.")
    if target is not None and target.budget != budget:
        raise ValueError("The requested budget must match the cycle learning report.")
    holdout_hash = fingerprint(holdout.to_dict())
    fingerprints = report.get("cohort_fingerprints")
    if not isinstance(fingerprints, dict) or fingerprints.get("holdout") != holdout_hash:
        raise ValueError("The holdout collection fingerprint does not match the learning report.")
    evidence = target.evaluate(holdout, policy) if target is not None else compare(holdout, policy)
    if _holdout_reason(evidence) != "holdout_improvement" or report.get("holdout") != evidence:
        raise ValueError("Recomputed holdout evidence does not confirm the reported improvement.")
    budget_evidence = evidence if target is not None else next(row for row in evidence["budgets"] if row["budget"] == budget)
    if budget_evidence["incumbent"]["unsupported_tasks"] or budget_evidence["candidate"]["unsupported_tasks"]:
        raise ValueError("The candidate and incumbent need full holdout replay support at the requested budget.")
    return policy, BenchmarkExecution(policy.digest, holdout_hash, budget)


def _training_sample(train: BenchmarkRun) -> list[list[dict[str, Any]]]:
    sample = []
    for tree in train.trees[:MAX_TRAINING_EXAMPLES]:
        indexes = {attempt.attempt_id: index for index, attempt in enumerate(tree.attempts)}
        children = {attempt.parent_id for attempt in tree.attempts if attempt.kind == "refine"}
        sample.append([
            {"kind": attempt.kind, "parent_index": indexes.get(attempt.parent_id), "outcome": attempt.outcome,
             "refinable": attempt.refinable is True or attempt.attempt_id in children}
            for attempt in tree.attempts
        ])
    return sample


def _ask_auxiliary(train: BenchmarkRun, *, target: LearningTarget | None = None) -> str:
    from hermes_cli.env_loader import load_hermes_dotenv

    load_hermes_dotenv()
    from agent.auxiliary_client import call_llm

    instructions = (
        f"Return a JSON array of up to {MAX_PROPOSALS} exploration policies. Each policy is an object with "
        f'schema_version {POLICY_SCHEMA_VERSION} and a rules array of at most {MAX_RULES} objects. '
        "A rule requires action: start, refine, or stop. Its optional conditions are has_pass (boolean) and "
        "remaining_at_most (integer 1 through 4). First eligible matching rule wins. Without a matching rule, "
        "take the next start, then the next eligible refinement. A refinement can only follow its parent. "
        "The policy sees a verified outcome only after an attempt. Preserve incumbent passes and scored outcomes. "
        "Seek additional verified wins, then fewer attempts. "
        "The input contains only recorded training attempts. Unknown is unscored. Return only JSON."
    )
    sample = _training_sample(train)
    context: Any = sample
    if target is not None:
        context = {"incumbent": target.incumbent.to_dict(), "budget": target.budget, "training": sample}
    else:
        instructions += " Evaluate budgets from one through four."
    response = call_llm(
        task="dream_rsi", messages=[{"role": "system", "content": instructions},
                                    {"role": "user", "content": json.dumps(context)}],
        tools=None, timeout=60, max_tokens=1024,
    )
    return response.choices[0].message.content


def _generate(train: BenchmarkRun, target: LearningTarget | None) -> tuple[list[Any], str | None]:
    try:
        response = _ask_auxiliary(train) if target is None else _ask_auxiliary(train, target=target)
    except Exception:  # health: allow BLE001 -- preserve the incumbent and keep raw provider errors out of reports
        return [], "auxiliary_request_failed"
    if not isinstance(response, str) or len(response) > MAX_RESPONSE_CHARS:
        return [], "invalid_proposal_response"
    try:
        proposals = json.loads(response)
    except (ValueError, RecursionError):
        return [], "invalid_proposal_response"
    if not isinstance(proposals, list) or len(proposals) > MAX_PROPOSALS:
        return [], "invalid_proposal_response"
    return proposals, None


def _rank(evidence: dict[str, Any]) -> tuple[int, int]:
    return evidence["paired"]["verified_wins"], evidence["paired"]["attempts_saved"]


def _regresses(evidence: dict[str, Any]) -> bool:
    return bool(evidence["paired"]["verified_losses"] or evidence["paired"]["newly_unscored"])


def _holdout_reason(evidence: dict[str, Any]) -> str:
    if _regresses(evidence):
        return "holdout_regression"
    return "holdout_improvement" if _rank(evidence) > (0, 0) else "no_holdout_improvement"


def _rank_proposals(
    proposals: list[Any], train: BenchmarkRun, target: LearningTarget | None,
) -> tuple[Policy, list[dict[str, Any]]]:
    winner = target.incumbent if target is not None else INCUMBENT
    best_rank = (0, 0)
    seen = {winner.digest}
    results = []
    for index, proposal in enumerate(proposals, start=1):
        row: dict[str, Any] = {"proposal": index}
        results.append(row)
        try:
            policy = Policy.from_dict(proposal)
        except ValueError as exc:
            row.update(status="invalid_policy", reason=str(exc))
            continue
        except RecursionError:
            row.update(status="invalid_policy", reason="Policy nesting is too deep.")
            continue
        row["policy_hash"] = policy.digest
        if policy.digest in seen:
            row["status"] = "duplicate_policy"
            continue
        seen.add(policy.digest)
        evidence = target.evaluate(train, policy) if target is not None else compare(train, policy)
        row.update(policy=policy.to_dict(), training=evidence, status="training_regression" if _regresses(evidence) else "evaluated")
        rank = _rank(evidence)
        if row["status"] == "evaluated" and rank > best_rank:
            winner, best_rank = policy, rank
    return winner, results


def learn(train: BenchmarkRun, holdout: BenchmarkRun, *, target: LearningTarget | None = None) -> dict[str, Any]:
    if {tree.task_id for tree in train.trees} & {tree.task_id for tree in holdout.trees}:
        raise ValueError("Training and holdout task IDs must be disjoint.")
    cohorts = {"train": fingerprint(train.to_dict()), "holdout": fingerprint(holdout.to_dict())}
    proposals, generation_error = _generate(train, target)
    incumbent = INCUMBENT if target is None else target.incumbent
    winner, results = _rank_proposals(proposals, train, target)
    evidence = target.evaluate(holdout, winner) if target is not None else compare(holdout, winner)
    if winner == incumbent:
        reason = generation_error or "incumbent_won_training"
    else:
        reason = _holdout_reason(evidence)
    selected = winner if reason == "holdout_improvement" else incumbent
    report = {
        "kind": "dream-rsi-learning-report",
        "schema_version": LEARNING_REPORT_SCHEMA_VERSION,
        "cohort_fingerprints": cohorts,
        "proposals": results,
        "holdout": evidence,
        "selection_reason": reason,
        "selected_policy": selected.to_dict(),
        "selected_policy_hash": selected.digest,
    }
    if target is not None:
        report.update(schema_version=CYCLE_REPORT_SCHEMA_VERSION, incumbent_policy=incumbent.to_dict(),
                      incumbent_hash=incumbent.digest, budget=target.budget)
    return report
