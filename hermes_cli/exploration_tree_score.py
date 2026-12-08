"""Paired evidence and selection gates for offline repository search."""

from hermes_cli.exploration_search_policy import SearchPolicy
from hermes_cli.exploration_tree_replay import RecordedTree, replay_tree


_REQUESTS = "root_harness_requests"
_OUTCOMES = ("pass", "fail", "unknown")


def score(trees: tuple[RecordedTree, ...], policy: SearchPolicy, budgets: tuple[int, ...]) -> dict[int, list[dict]]:
    return {budget: [replay_tree(tree, policy, budget=budget) for tree in trees] for budget in budgets}


def _summary(results: list[dict]) -> dict:
    costs = {
        name: {key: sum(result["costs"][name][key] for result in results) for key in cost}
        for name, cost in results[0]["costs"].items()
    }
    requested = sum(row["coverage"]["requested_attempts"] for row in results)
    replayed = sum(row["coverage"]["replayed_attempts"] for row in results)
    return {
        "outcomes": {outcome: sum(row["outcome"] == outcome for row in results) for outcome in _OUTCOMES},
        "supported_trees": sum(row["status"] == "completed" for row in results),
        "trees": len(results),
        "coverage": {"requested_attempts": requested, "replayed_attempts": replayed,
                     "fraction": replayed / requested if requested else None},
        "costs": costs,
    }


def _comparison_row(budget: int, before: list[dict], after: list[dict]) -> dict:
    incumbent, candidate = _summary(before), _summary(after)
    paired = {"supported_pairs": 0, "changed_decisions": 0, "verified_wins": 0, "verified_losses": 0,
              "newly_unknown": 0, "requests_saved": None}
    runs = []
    fields = ("status", "outcome", "prefix_outcome", "attempt_ids", "coverage", "costs", "failure", "scores")
    for old, new in zip(before, after, strict=True):
        runs.append({"run_id": old["run_id"], "task_id": old["task_id"],
                     "incumbent": {key: old[key] for key in fields if key in old},
                     "candidate": {key: new[key] for key in fields if key in new}})
        if old["status"] != "completed" or new["status"] != "completed":
            continue
        paired["supported_pairs"] += 1
        paired["changed_decisions"] += old["attempt_ids"] != new["attempt_ids"]
        paired["verified_wins"] += old["outcome"] != "pass" and new["outcome"] == "pass"
        paired["verified_losses"] += old["outcome"] == "pass" and new["outcome"] != "pass"
        paired["newly_unknown"] += old["outcome"] == "fail" and new["outcome"] == "unknown"
    old_requests, new_requests = incumbent["costs"][_REQUESTS], candidate["costs"][_REQUESTS]
    if paired["supported_pairs"] == len(before) and not (old_requests["missing_attempts"] or new_requests["missing_attempts"]):
        paired["requests_saved"] = old_requests["known_sum"] - new_requests["known_sum"]
    return {"budget": budget, "incumbent": incumbent, "candidate": candidate, "paired": paired, "runs": runs}


def _gate(rows: list[dict], paired: dict) -> str:
    if any(row["paired"]["supported_pairs"] != row["incumbent"]["trees"] for row in rows):
        return "unsupported_replay"
    if paired["verified_losses"]:
        return "verified_pass_lost"
    if paired["newly_unknown"]:
        return "newly_unknown"
    if paired["requests_saved"] is None:
        return "missing_request_measurements"
    if not paired["changed_decisions"]:
        return "no_changed_decision"
    if paired["requests_saved"] <= 0:
        return "no_request_savings"
    return "improvement"


def _scored_gate(rows: list[dict], paired: dict) -> str:
    paired.update(score_wins=0, score_losses=0, unscored_pairs=0)
    if any(row["paired"]["supported_pairs"] != row["incumbent"]["trees"] for row in rows):
        return "unsupported_replay"
    for row in rows:
        for run in row["runs"]:
            old, new = (run[arm].get("scores") for arm in ("incumbent", "candidate"))
            if any(not item or item["missing_attempts"] or item["prefix_best"] is None for item in (old, new)):
                paired["unscored_pairs"] += 1
                continue
            paired["score_wins"] += new["prefix_best"] > old["prefix_best"]
            paired["score_losses"] += new["prefix_best"] < old["prefix_best"]
    if paired["unscored_pairs"]:
        return "missing_score_measurements"
    if paired["score_losses"]:
        return "score_regression"
    if paired["requests_saved"] is None:
        return "missing_request_measurements"
    if not paired["changed_decisions"]:
        return "no_changed_decision"
    if paired["requests_saved"] < 0:
        return "increased_requests"
    if not (paired["requests_saved"] or paired["score_wins"]):
        return "no_score_or_request_gain"
    return "improvement"


def compare(before: dict[int, list[dict]], after: dict[int, list[dict]], *, scored: bool = False) -> dict:
    rows = [_comparison_row(budget, baseline, after[budget]) for budget, baseline in before.items()]
    paired = {key: sum(row["paired"][key] for row in rows) for key in rows[0]["paired"] if key != "requests_saved"}
    savings = [row["paired"]["requests_saved"] for row in rows]
    paired["requests_saved"] = sum(savings) if None not in savings else None
    gate = _scored_gate(rows, paired) if scored else _gate(rows, paired)
    return {"budgets": rows, "paired": paired, "gate": gate}
