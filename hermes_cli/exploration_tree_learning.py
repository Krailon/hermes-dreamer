"""Propose repository search rules on training trees and test one nomination on holdout."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

from hermes_cli.exploration_analysis import read_json
from hermes_cli.exploration_search_policy import MAX_RULES, POLICY_KIND, REPORT_KIND, SearchPolicy, fingerprint
from hermes_cli.exploration_tree_replay import RecordedTree
from hermes_cli.exploration_tree_score import compare, score


MAX_TREES = 64
MAX_SAMPLE = 16
MAX_PROPOSALS = 3
MAX_RESPONSE_CHARS = 16_384

_INSTRUCTIONS = (
    f"Return a JSON array with up to {MAX_PROPOSALS} policies. Each object has version 1, kind "
    f'"{POLICY_KIND}", and rules, an array with up to {MAX_RULES} rule objects. '
    "Each rule needs action (start, refine, or stop). Optional conditions are has_pass (boolean) and "
    "remaining_at_most (integer 1 through 12). A refine rule may require parent_outcome (pass, fail, or unknown). "
    "Start and refine may specify order (lowest_branch or highest_branch, default lowest_branch). "
    "The first matching rule with an eligible action wins. Otherwise take the first available attempt in FIFO "
    "order. Each attempt consumes one unit of budget. A refinement becomes available only after its parent "
    "produces a snapshot. A policy sees outcomes only after it selects an attempt. "
    "Require fully recorded paths and complete request measurements. "
)
_VERDICT_OBJECTIVE = ("Train across the given budgets. Preserve every incumbent pass and keep scored outcomes known. "
                      "Change a supported decision and reduce total root harness requests across the budgets.")
_SCORE_OBJECTIVE = ("Train across the given budgets. Each attempt includes the evaluator's score when available. "
                    "A tree's quality is its best observed score. Preserve every incumbent tree's quality, "
                    "keep scores known, and change a supported decision. Improve a score without increasing "
                    "total root harness requests, or keep the scores and reduce requests.")


@dataclass(frozen=True)
class Cohort:
    trees: tuple[RecordedTree, ...]
    paths: tuple[Path, ...]
    digest: str

    @classmethod
    def load(cls, manifest: Path) -> "Cohort":
        entries = read_json(manifest)
        if (not isinstance(entries, list) or not 1 <= len(entries) <= MAX_TREES
                or any(not isinstance(entry, str) or not entry or "\x00" in entry for entry in entries)):
            raise ValueError(f"Expected a manifest with 1–{MAX_TREES} discovery tree paths.")
        paths = tuple((manifest.parent / entry).resolve() for entry in entries)
        trees, digests = [], []
        for path in paths:
            raw = read_json(path)
            trees.append(RecordedTree.from_dict(raw))
            digests.append(fingerprint(raw))
        return cls(tuple(trees), paths, fingerprint(digests))


def _budgets(trees: tuple[RecordedTree, ...], requested: list[int] | None) -> tuple[int, ...]:
    maximum = min(tree.bounds.max_attempts for tree in trees)
    budgets = (1, maximum) if requested is None else tuple(requested)
    if (len(budgets) < 2 or any(type(budget) is not int or not 1 <= budget <= maximum for budget in budgets)
            or len(set(budgets)) != len(budgets)):
        raise ValueError(f"Choose at least two distinct budgets supported by every tree (maximum {maximum}).")
    return tuple(sorted(budgets))


def _training_sample(train: Cohort, scored: bool) -> list[dict]:
    sample = []
    for tree in train.trees[:MAX_SAMPLE]:
        indexes = {attempt_id: index for index, attempt_id in enumerate(tree.attempts)}
        sample.append({
            "branches": tree.bounds.branches,
            "refinements_per_branch": tree.bounds.refinements,
            "attempts": [
                {"branch": record["branch_id"], "parent_index": indexes.get(record["parent_id"]),
                 "outcome": record["verification"]["outcome"], "has_snapshot": record.get("output_digest") is not None,
                 "root_harness_requests": record.get("root_harness_requests"),
                 **({"score": record["verification"].get("score")} if scored else {})}
                for record in tree.attempts.values()
            ],
        })
    return sample


def _ask(context: dict, *, objective: str, route: dict | None) -> str:
    from agent.auxiliary_client import call_llm
    from hermes_cli.env_loader import load_hermes_dotenv

    load_hermes_dotenv()
    response = call_llm(
        task="dream_rsi" if route is None else None, tools=None, timeout=60, max_tokens=2048,
        messages=[{"role": "system", "content": _INSTRUCTIONS + objective + " Return only JSON."},
                  {"role": "user", "content": json.dumps(context)}],
        **(route or {}),
    )
    return response.choices[0].message.content


def _propose(context: dict, ask) -> tuple[list, str]:
    try:
        response = ask(context)
    except Exception:  # health: allow BLE001 -- keep provider errors and private details out of the report
        return [], "auxiliary_request_failed"
    if not isinstance(response, str) or len(response) > MAX_RESPONSE_CHARS:
        return [], "invalid_proposal_response"
    try:
        proposals = json.loads(response)
    except (ValueError, RecursionError):
        return [], "invalid_proposal_response"
    if not isinstance(proposals, list) or len(proposals) > MAX_PROPOSALS:
        return [], "invalid_proposal_response"
    return proposals, "received" if proposals else "no_proposals"


def _score_proposal(proposal: object, seen: set[str], trees: tuple[RecordedTree, ...], baseline: dict, compare_runs) -> dict:
    try:
        policy = SearchPolicy.from_dict(proposal)
    except ValueError:
        return {"status": "invalid_policy"}
    digest = policy.digest
    if digest in seen:
        return {"status": "duplicate_policy", "policy_hash": digest}
    seen.add(digest)
    evidence = compare_runs(baseline, score(trees, policy, tuple(baseline)))
    return {"status": "evaluated", "policy_hash": digest, "policy": policy.to_dict(), "training": evidence}


def _feedback(proposals: list[dict]) -> list[dict]:
    feedback = []
    for row in proposals:
        item = {"status": row["status"]}
        if row["status"] == "evaluated":
            evidence = row["training"]
            item.update(policy=row["policy"], gate=evidence["gate"], paired=evidence["paired"],
                        budgets=[{key: result[key] for key in ("budget", "incumbent", "candidate", "paired")}
                                 for result in evidence["budgets"]])
            if "score_wins" in evidence["paired"]:
                for entry, result in zip(item["budgets"], evidence["budgets"], strict=True):
                    entry["scores"] = [
                        {arm: run[arm].get("scores") for arm in ("incumbent", "candidate")} for run in result["runs"]
                    ]
        feedback.append(item)
    return feedback


def _training_rounds(train: Cohort, incumbent: SearchPolicy, baseline: dict, *, scored: bool,
                     proposal_route: dict | None) -> tuple[list, list]:
    context = {"incumbent": incumbent.to_dict(), "budgets": list(baseline), "training_sample": _training_sample(train, scored)}
    compare_runs = partial(compare, scored=scored)
    ask = partial(_ask, objective=_SCORE_OBJECTIVE if scored else _VERDICT_OBJECTIVE, route=proposal_route)
    seen = {incumbent.digest}
    rounds, results = [], []
    for number in (1, 2):
        proposals, status = _propose(context, ask)
        evaluated = [_score_proposal(proposal, seen, train.trees, baseline, compare_runs) for proposal in proposals]
        rounds.append({"round": number, "status": status, "proposals": evaluated})
        results.extend(evaluated)
        context = {**context, "training_feedback": {"request_status": status, "proposals": _feedback(evaluated)}}
    return rounds, results


def _training_winner(proposals: list[dict]) -> SearchPolicy | None:
    eligible = (row for row in proposals if row["status"] == "evaluated" and row["training"]["gate"] == "improvement")

    def rank(row: dict) -> tuple[int, int]:
        paired = row["training"]["paired"]
        return paired["requests_saved"], paired.get("score_wins", paired["verified_wins"])

    winner = max(eligible, key=rank, default=None)
    return SearchPolicy.from_dict(winner["policy"]) if winner is not None else None


def learn_tree(train: Cohort, holdout: Cohort, incumbent: SearchPolicy, requested: list[int] | None = None,
               *, scored: bool = False, proposal_route: dict | None = None) -> dict:
    trees = train.trees + holdout.trees
    if len({tree.run_id for tree in trees}) != len(trees):
        raise ValueError("Run IDs must be unique across the two cohorts.")
    if {tree.task_id for tree in train.trees} & {tree.task_id for tree in holdout.trees}:
        raise ValueError("Training and holdout task IDs must be disjoint.")
    budgets = _budgets(trees, requested)
    baseline = score(train.trees, incumbent, budgets)
    training_incumbent = compare(baseline, baseline, scored=scored)
    selected = incumbent
    rounds = []
    nominee = None
    reason = "incumbent_won_training"
    if training_incumbent["gate"] == "no_changed_decision":
        rounds, proposals = _training_rounds(train, incumbent, baseline, scored=scored, proposal_route=proposal_route)
        nominee = _training_winner(proposals)
    else:
        reason = "training_incumbent_" + training_incumbent["gate"]

    holdout_baseline = score(holdout.trees, incumbent, budgets)
    holdout_candidate = holdout_baseline if nominee is None else score(holdout.trees, nominee, budgets)
    holdout_evidence = compare(holdout_baseline, holdout_candidate, scored=scored)
    if nominee is not None:
        reason = "holdout_" + holdout_evidence["gate"]
        if holdout_evidence["gate"] == "improvement":
            selected = nominee

    return {
        "version": 1, "kind": "scored-repository-search-learning" if scored else REPORT_KIND,
        "cohort_fingerprints": {"train": train.digest, "holdout": holdout.digest},
        "budgets": list(budgets), "incumbent_policy": incumbent.to_dict(), "incumbent_policy_hash": incumbent.digest,
        "training_incumbent": training_incumbent, "rounds": rounds,
        "nominee_policy_hash": nominee.digest if nominee is not None else None,
        "holdout": holdout_evidence, "selection_reason": reason,
        "selected_policy": selected.to_dict(), "selected_policy_hash": selected.digest,
    }
