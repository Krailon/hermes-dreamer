"""Offline evidence and candidate selection for profile-local Hermes captures."""

from itertools import groupby, pairwise
import json
from pathlib import Path

from agent import exploration_store as store
from agent.exploration_retry_policy import ATTEMPT_CEILINGS, RetryPolicy


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_run_ids(path: Path) -> list[str]:
    return parse_run_ids(read_json(path))


def parse_run_ids(value: object) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= store.MAX_RUNS or any(
        not isinstance(run_id, str) or not run_id for run_id in value
    ) or len(set(value)) != len(value):
        raise ValueError("Expected a nonempty JSON array of distinct exploration run IDs.")
    return value


def _root_events(run: dict) -> list[dict]:
    events = run["events"]
    if not events or events[0]["parent_id"] is not None:
        return []
    branch = events[0]["branch_id"]
    return [event for event in events if event["branch_id"] == branch]


def _trace_complete(run: dict, root: list[dict]) -> bool:
    if run["status"] == "running" or run["truncated"] or not root or root[-1]["action"] != "stop":
        return False
    return all(before["id"] == after["parent_id"] for before, after in pairwise(root))


def _observed_outcome(run: dict) -> str:
    receipts = run["verifications"]
    if receipts and receipts[-1]["scope"] == "full" and receipts[-1]["outcome"] in {"pass", "fail"}:
        return receipts[-1]["outcome"]
    return "unknown"


def _gate_coverage(run: dict, root: list[dict], complete: bool) -> str:
    if not complete:
        return "incomplete"
    decisions = run["retry_decisions"]
    if run["retry_decision_count"] is None:
        return "legacy"
    request_positions = {event["id"]: index for index, event in enumerate(root)
                         if event["action"] in {"continue", "retry"}}
    positions = [request_positions.get(decision["event_id"], -1) for decision in decisions]
    if len(decisions) != run["retry_decision_count"] or positions != sorted(set(positions)) or -1 in positions:
        return "incomplete"
    return "complete"


def evaluate_run(run: dict, policy: RetryPolicy) -> dict:
    root = _root_events(run)
    complete = _trace_complete(run, root)
    coverage = _gate_coverage(run, root, complete)
    outcome = _observed_outcome(run)
    requests = sum(event["action"] in {"continue", "retry"} for event in root)
    decisions = run["retry_decisions"]
    divergence = None
    matching = 0
    legacy_signal = False
    if coverage == "complete":
        for index, decision in enumerate(decisions):
            candidate = "exhaust" if decision["attempt"] >= policy.limit(decision["configured_limit"]) else "retry"
            if candidate != decision["action"]:
                divergence = {"decision_index": index, **decision, "candidate_action": candidate}
                break
            matching += 1
    elif coverage == "legacy":
        actions = (event["action"] for event in root if event["action"] in {"continue", "retry"})
        legacy_signal = any(action == "retry" and sum(1 for _ in streak) >= policy.max_attempts
                            for action, streak in groupby(actions))
    supported = coverage == "complete" and divergence is None
    return {
        "run_id": run["id"], "coverage": coverage, "recorded_decisions": len(decisions),
        "matching_prefix_decisions": matching, "first_divergence": divergence, "legacy_retry_signal": legacy_signal,
        "observed": {"outcome": outcome, "root_harness_requests": requests if complete else None,
                     "tokens": run["tokens"], "elapsed_ms": run["elapsed_ms"]},
        "candidate": {"outcome": outcome if supported else "unknown",
                      "root_harness_requests": requests if supported else None,
                      "tokens": run["tokens"] if supported else None,
                      "elapsed_ms": run["elapsed_ms"] if supported else None},
    }


def replay(runs: list[dict], policy: RetryPolicy) -> dict:
    return {"version": 1, "policy": policy.as_json(), "runs": [evaluate_run(run, policy) for run in runs]}


def load_runs(home: Path, ids: list[str]) -> list[dict]:
    return [store.show_run(home, run_id) for run_id in ids]


def _training_score(runs: list[dict], policy: RetryPolicy) -> dict:
    flagged = [row["observed"]["outcome"] for row in replay(runs, policy)["runs"]
               if row["first_divergence"] is not None or row["legacy_retry_signal"]]
    return {"policy": policy.as_json(), "flagged_passes": flagged.count("pass"),
            "flagged_failures": flagged.count("fail"), "flagged_unknown": flagged.count("unknown")}


def learn(home: Path, train_ids: list[str], holdout_ids: list[str]) -> dict:
    if set(train_ids) & set(holdout_ids):
        raise ValueError("Training and holdout run IDs must be disjoint.")
    training, holdout = load_runs(home, train_ids), load_runs(home, holdout_ids)
    scores = [_training_score(training, RetryPolicy(limit)) for limit in ATTEMPT_CEILINGS]
    eligible = [score for score in scores if score["flagged_failures"]]
    report = {"version": 1, "kind": "runtime-retry-learning", "candidate": None, "train_ids": train_ids,
              "training_scores": scores, "holdout_ids": holdout_ids, "holdout_replay": None,
              "holdout_pass_divergences": []}
    if eligible:
        best = min(eligible, key=lambda score: (score["flagged_passes"], -score["flagged_failures"],
                                                -score["policy"]["max_attempts"]))
        candidate = RetryPolicy.from_json(best["policy"])
        evaluation = replay(holdout, candidate)
        report.update(candidate=candidate.as_json(), holdout_replay=evaluation, holdout_pass_divergences=[
            row["run_id"] for row in evaluation["runs"]
            if row["first_divergence"] is not None and row["observed"]["outcome"] == "pass"
        ])
    return report
