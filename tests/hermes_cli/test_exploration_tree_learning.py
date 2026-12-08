"""Train reusable search rules and verify one nomination on disjoint repository trees."""

import json
import os
import stat
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.hermes_cli.test_exploration_runtime_learning import _command, _json
from tests.hermes_cli.test_exploration_tree_replay import _tree


_STOP_PASS = {"action": "stop", "has_pass": True}
_REVERSE = {"action": "start", "order": "highest_branch"}


def _policy(*rules):
    return {"kind": "repository-search-policy", "version": 1, "rules": list(rules)}


def _script(monkeypatch, *responses):
    calls = []

    def call_llm(**kwargs):
        calls.append(kwargs)
        response = responses[len(calls) - 1]
        if isinstance(response, Exception):
            raise response
        content = response if isinstance(response, str) else json.dumps(response)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    return calls


def _passes(run, task):
    tree = _tree()
    tree.update(run_id=run, task_id=task, prompt="private-prompt", verifier="private-verifier", api_key="private-key")
    for record, requests in zip(tree["attempts"][:2], (3, 1), strict=True):
        record.update(verification={"outcome": "pass"}, root_harness_requests=requests)
    return tree


def _manifest(folder, *trees):
    folder.mkdir()
    for index, tree in enumerate(trees):
        _json(folder / f"{index}.json", tree)
    return _json(folder / "manifest.json", [f"{index}.json" for index in range(len(trees))])


def _cohorts(tmp_path, holdout=None):
    return (
        _manifest(tmp_path / "private-training-path", _passes("train-run-a", "train-task"), _passes("train-run-b", "train-task")),
        _manifest(tmp_path / "private-holdout-path", _passes("holdout-run", "holdout-task") if holdout is None else holdout),
    )


def _learn(output, train, holdout, *args):
    _command("learn-tree", "--train", train, "--holdout", holdout, "--output", output, *args)
    return json.loads(output.read_text(encoding="utf-8"))


def test_second_round_uses_anonymized_training_and_selects_with_measured_holdout(tmp_path, monkeypatch, capsys):
    train, holdout = _cohorts(tmp_path)
    first = _policy(_STOP_PASS)
    best = _policy(_STOP_PASS, _REVERSE)
    monkeypatch.setenv("DREAM_RSI_TEST_API_KEY", "private-proposer-key")
    output = tmp_path / "learning.json"
    responses = iter([Text(json.dumps([first])), Text(json.dumps([best, best]))])
    with FakeLLMServer(aux=lambda _request: next(responses), api_key="private-proposer-key") as server:
        (get_hermes_home() / "config.yaml").write_text(
            "auxiliary:\n  dream_rsi:\n    provider: custom\n    model: tree-proposer\n"
            f"    base_url: {server.base_url}\n    key_env: DREAM_RSI_TEST_API_KEY\n",
            encoding="utf-8",
        )
        report = _learn(output, train, holdout, "--budget", 4, "--budget", 1)

    assert report["budgets"] == [1, 4]
    assert report["selection_reason"] == "holdout_improvement" and report["selected_policy"] == best
    if os.name == "posix":
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert report["cohort_fingerprints"]["train"] != report["cohort_fingerprints"]["holdout"]
    rows = report["holdout"]["budgets"]
    assert [row["paired"]["requests_saved"] for row in rows] == [2, 7]
    assert [row["candidate"]["outcomes"]["pass"] for row in rows] == [1, 1]
    assert all(row["candidate"]["coverage"]["fraction"] == 1 for row in rows)
    assert rows[1]["candidate"]["costs"]["tokens"] == {"known_sum": 0, "missing_attempts": 1}
    assert rows[1]["candidate"]["costs"]["summed_attempt_elapsed_ms"]["known_sum"] == 15
    assert report["rounds"][1]["proposals"][1]["status"] == "duplicate_policy"

    calls = [request["body"] for request in server.requests]
    assert len(calls) == 2
    for call in calls:
        assert call["model"] == "tree-proposer" and not call.get("tools")
        assert all(secret not in str(call["messages"]) for secret in (
            "train-run", "train-task", "holdout-run", "holdout-task", "private-", str(tmp_path),
        ))
    initial, refined = (json.loads(call["messages"][1]["content"]) for call in calls)
    assert "training_feedback" not in initial and len(initial["training_sample"]) == 2
    assert refined["training_sample"] == initial["training_sample"]
    feedback = refined["training_feedback"]["proposals"][0]
    assert feedback["paired"]["requests_saved"] == 10
    assert [row["budget"] for row in feedback["budgets"]] == [1, 4]

    for artifact in (_json(tmp_path / "rules.json", best), output):
        _command("replay-tree", "--tree", holdout.parent / "0.json", "--budget", 4, "--policy", artifact)
        replay = json.loads(capsys.readouterr().out)
        assert replay["attempt_ids"] == ["branch-2-attempt-0"] and replay["outcome"] == "pass"
        assert replay["costs"] == rows[1]["runs"][0]["candidate"]["costs"]
    report["selected_policy"] = first
    _json(output, report)
    with pytest.raises(SystemExit, match="1"):
        _command("replay-tree", "--tree", holdout.parent / "0.json", "--policy", output)
    assert "hash does not match" in capsys.readouterr().err
    assert len(server.requests) == 2


def test_refinement_conditions_depend_on_observed_parent_and_remaining_budget(tmp_path, capsys):
    tree = _json(tmp_path / "tree.json", _tree())
    policy = _json(tmp_path / "rules.json", _policy(
        _STOP_PASS,
        {"action": "refine", "parent_outcome": "pass", "has_pass": False},
        {"action": "refine", "parent_outcome": "fail", "remaining_at_most": 1},
    ))
    for budget, expected in ((2, [0, 2]), (3, [0, 1, 2]), (4, [0, 1, 2])):
        _command("replay-tree", "--tree", tree, "--policy", policy, "--budget", budget)
        replay = json.loads(capsys.readouterr().out)
        assert replay["attempt_ids"] == [_tree()["attempts"][index]["attempt_id"] for index in expected]
        assert replay["outcome"] == "pass"


@pytest.mark.parametrize(("gate", "custom_incumbent"), [
    ("verified_pass_lost", False),
    ("newly_unknown", False),
    ("unsupported_replay", True),
    ("missing_request_measurements", True),
    ("no_request_savings", True),
])
def test_holdout_rejects_training_winner_and_retains_fixed_incumbent(tmp_path, monkeypatch, gate, custom_incumbent):
    tree = _passes("holdout-run", "holdout-task")
    first, second = tree["attempts"][:2]
    updates = {
        "verified_pass_lost": [(second, {"verification": {"outcome": "fail"}})],
        "newly_unknown": [(first, {"verification": {"outcome": "fail"}}), (second, {"verification": {"outcome": "unknown"}})],
        "unsupported_replay": [(tree, {"status": "interrupted", "attempts": [first], "decisions": tree["decisions"][:1]})],
        "missing_request_measurements": [(second, {"root_harness_requests": None})],
        "no_request_savings": [(second, {"root_harness_requests": first["root_harness_requests"]})],
    }
    for record, changes in updates[gate]:
        record.update(changes)
    train, holdout = _cohorts(tmp_path, tree)
    incumbent = _policy(_STOP_PASS) if custom_incumbent else _policy()
    fallback = _policy(_STOP_PASS)
    _script(monkeypatch, [fallback, _policy(_STOP_PASS, _REVERSE)], [])

    report = _learn(tmp_path / "learning.json", train, holdout,
                    "--incumbent", _json(tmp_path / "incumbent.json", incumbent))
    assert report["holdout"]["gate"] == gate
    assert report["selection_reason"] == f"holdout_{gate}"
    assert report["selected_policy"] == report["incumbent_policy"] == incumbent
    assert report["nominee_policy_hash"] != report["selected_policy_hash"]
    assert report["holdout"]["budgets"][0]["runs"][0]["candidate"]["attempt_ids"] != (
        report["holdout"]["budgets"][0]["runs"][0]["incumbent"]["attempt_ids"]
    )


@pytest.mark.parametrize(("responses", "status"), [
    (("private-invalid-response", [{"invalid": "private-invalid-policy"}]), "invalid_proposal_response"),
    ((RuntimeError("private-provider-error"), "[]"), "auxiliary_request_failed"),
    (([{}, {}, {}, {}], []), "invalid_proposal_response"),
])
def test_unusable_proposals_preserve_incumbent_and_omit_raw_content(tmp_path, monkeypatch, responses, status):
    train, holdout = _cohorts(tmp_path)
    calls = _script(monkeypatch, *responses)
    output = tmp_path / "learning.json"
    report = _learn(output, train, holdout)
    assert len(calls) == 2 and report["rounds"][0]["status"] == status
    assert report["selection_reason"] == "incumbent_won_training"
    assert report["selected_policy"] == _policy() and "private-" not in output.read_text(encoding="utf-8")


def test_failed_refinement_can_keep_first_nomination(tmp_path, monkeypatch):
    train, holdout = _cohorts(tmp_path)
    candidate = _policy(_STOP_PASS)
    _script(monkeypatch, [candidate], RuntimeError("private-provider-error"))
    report = _learn(tmp_path / "learning.json", train, holdout)
    assert report["selection_reason"] == "holdout_improvement" and report["selected_policy"] == candidate
    assert report["rounds"][1]["status"] == "auxiliary_request_failed"


@pytest.mark.parametrize("gate", ["unsupported_replay", "missing_request_measurements"])
def test_insufficient_incumbent_training_evidence_skips_proposals(tmp_path, monkeypatch, gate):
    tree = _passes("train-run", "train-task")
    if gate == "unsupported_replay":
        tree.update(status="interrupted", attempts=tree["attempts"][:1], decisions=tree["decisions"][:1])
    else:
        tree["attempts"][0]["root_harness_requests"] = None
    train = _manifest(tmp_path / "train", tree)
    holdout = _manifest(tmp_path / "holdout", _passes("holdout-run", "holdout-task"))
    calls = _script(monkeypatch)

    report = _learn(tmp_path / "learning.json", train, holdout)
    assert report["selection_reason"] == f"training_incumbent_{gate}"
    assert report["selected_policy"] == _policy() and not report["rounds"]
    assert not calls


@pytest.mark.parametrize(("failure", "message"), [
    ("run", "Run IDs must be unique"),
    ("task", "task IDs must be disjoint"),
    ("manifest", "1–64 discovery tree paths"),
    ("no_shared_budgets", "at least two distinct budgets"),
    ("one_budget", "at least two distinct budgets"),
    ("duplicate_budget", "at least two distinct budgets"),
    ("unsupported_budget", "at least two distinct budgets"),
    ("aliased_output", "output path must differ"),
])
def test_invalid_inputs_are_rejected_before_proposals(tmp_path, monkeypatch, capsys, failure, message):
    tree = _passes("holdout-run", "holdout-task")
    if failure == "run":
        tree["run_id"] = "train-run-a"
    if failure == "task":
        tree["task_id"] = "train-task"
    if failure == "no_shared_budgets":
        tree.update(budget={"branches": 1, "refinements_per_branch": 0, "max_attempts": 1},
                    status="interrupted", attempts=tree["attempts"][:1], decisions=[])
    train, holdout = _cohorts(tmp_path, tree)
    if failure == "manifest":
        _json(holdout, ["0.json"] * 65)
    output = holdout.parent / "0.json" if failure == "aliased_output" else tmp_path / "learning.json"
    original = output.read_bytes() if output.exists() else None
    budgets = {
        "one_budget": ("--budget", 1),
        "duplicate_budget": ("--budget", 2, "--budget", 2),
        "unsupported_budget": ("--budget", 1, "--budget", 5),
    }
    calls = _script(monkeypatch)
    with pytest.raises(SystemExit, match="1"):
        _learn(output, train, holdout, *budgets.get(failure, ()))
    assert message in capsys.readouterr().err
    assert not calls and (output.read_bytes() if output.exists() else None) == original
