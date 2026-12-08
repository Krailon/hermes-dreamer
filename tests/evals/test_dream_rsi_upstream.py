"""Exercise numeric replay and the upstream benchmark CLI with a real Docker worker."""

import json
import os
from pathlib import Path

import pytest

from evals.dream_rsi.__main__ import main
from evals.dream_rsi.upstream_scoring import _eval_score
from evals.dream_rsi.upstream_worker import RESULT_PREFIX
from hermes_cli.exploration_frontier import ActionPlan
from hermes_cli.exploration_search_policy import SearchPolicy
from hermes_cli.exploration_tree_replay import RecordedTree, replay_live_path, replay_tree
from hermes_cli.exploration_tree_score import compare, score
from hermes_cli.exploration_trial_sandbox import CommandResult
from hermes_constants import get_hermes_home
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.hermes_cli.test_exploration_tree_replay import _tree


_IMAGE = os.getenv("HERMES_TEST_DOCKER_IMAGE")
_STOP = SearchPolicy.from_dict({
    "version": 1, "kind": "repository-search-policy", "rules": [{"action": "stop", "has_pass": True}],
})
_FIXTURE_SCORER = """
def evaluate(_path):
    candidate = run_with_timeout(_path)
    first = candidate["solution"][0]
    score = first[0] if isinstance(first, list) else first
    if score <= 0:
        return {"combined_score": 0, "error": "invalid"}
    return {"combined_score": score}
"""


@pytest.mark.parametrize(("exit_code", "value", "expected"), [
    (0, '{"score": 1.25, "valid": true}', 1.25),
    (0, '{"score": 0, "valid": false}', 0),
    (0, '{"score": true, "valid": true}', None),
    (0, '{"score": -1.25, "valid": false}', None),
    (0, '{"score": 1e999, "valid": true}', None),
    (0, '{"score": 1.25, "valid": false}', None),
    (None, '{"score": 1.25, "valid": true}', None),
])
def test_score_protocol_keeps_rejected_and_unavailable_distinct(exit_code, value, expected):
    assert _eval_score(CommandResult(exit_code, RESULT_PREFIX + value + "\n")) == expected


def test_replay_recovers_numeric_path_and_rejects_savings_with_lower_quality():
    raw = _tree()
    expected_scores = []
    for record in raw["attempts"]:
        outcome = record["verification"]["outcome"]
        value = 2.0 if outcome == "pass" else 0 if outcome == "fail" else None
        record["verification"]["score"] = value
        expected_scores.append(value)
    report = replay_live_path(raw, SearchPolicy(), 4)
    assert report["decisions"] == raw["decisions"]
    assert report["scores"] == {"prefix_best": max(v for v in expected_scores if v is not None),
                                "missing_attempts": expected_scores.count(None)}
    assert report["coverage"]["fraction"] == 1

    for record, value in zip(raw["attempts"], (1, 2, 3, 4), strict=True):
        record["verification"].update(outcome="pass", score=value)
    trees = (RecordedTree.from_dict(raw),)
    evidence = compare(score(trees, SearchPolicy(), (2, 4)), score(trees, _STOP, (2, 4)), scored=True)
    assert evidence["paired"]["requests_saved"] > 0
    assert evidence["gate"] == "score_regression"

    reverse = SearchPolicy.from_dict({
        "version": 1, "kind": "repository-search-policy",
        "rules": [{"action": "start", "order": "highest_branch"}],
    })
    evidence = compare(score(trees, SearchPolicy(), (1, 4)), score(trees, reverse, (1, 4)), scored=True)
    assert evidence["gate"] == "improvement"
    assert evidence["paired"]["requests_saved"] == 0 and evidence["paired"]["score_wins"] == 1

    raw["status"] = "interrupted"
    raw["attempts"].pop()
    raw["decisions"] = raw["decisions"][:3]
    partial = replay_tree(RecordedTree.from_dict(raw), ActionPlan((("branch-1-attempt-0",),
                                                                 ("branch-2-attempt-0",),
                                                                 ("branch-2-attempt-1",))), budget=4)
    assert partial["status"] == "unsupported" and partial["scores"]["prefix_best"] == 2


def _asset(relative):
    if relative.endswith("/evaluator.py"):
        return _FIXTURE_SCORER.encode()
    if relative.endswith("/init_program.py"):
        if "/circle_packing/" in relative:
            return b"def run_code(): return ([[2, 0, 0]], None)\n"
        return b"def run_code(): return ([2], None)\n"
    return b"Upstream numeric benchmark fixture.\n"


def _answer(request):
    if any(message["role"] == "tool" for message in request["body"]["messages"]):
        return Text("Saved the candidate.")
    return ToolCall("exploration_terminal", {"command": "sed -i 's/2/7/' program.py"})


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.skipif(not _IMAGE, reason="requires a pinned local CPU benchmark Docker image")
def test_scripted_docker_pilot_collects_scores_and_compares_fresh_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr("evals.dream_rsi.upstream_assets._fetch", _asset)
    output = tmp_path / "run"
    assert main(["upstream", "prepare", "--workspace", str(tmp_path)]) == 0
    key = "fixture-key"
    requests = []

    def propose(request):
        if "Return a JSON array" in request["body"]["messages"][0]["content"]:
            requests.append(json.loads(request["body"]["messages"][1]["content"]))
            return Text(json.dumps([_STOP.to_dict()]))
        return Text("Fixture summary.")

    with FakeLLMServer(_answer, aux=propose) as provider:
        monkeypatch.setenv("OPENAI_API_KEY", key)
        write_hermes_home(get_hermes_home(), provider.base_url, api_key=key)
        assert main(["upstream", "compare", "--workspace", str(tmp_path), "--output", str(output),
                     "--image", _IMAGE, "--provider", "custom", "--model", MODEL_ID]) == 0

    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "completed" and report["final"]["gate"] == "improvement"
    assert len(requests) == 2 and requests[0]["training_sample"][0]["attempts"][0]["score"] == 7
    assert report["final"]["paired"]["requests_saved"] == 16
    assert len(report["pairs"]) == 4
    for pair in report["pairs"]:
        for arm in pair["arms"].values():
            assert arm["replay"]["scores"] == {"prefix_best": 7, "missing_attempts": 0}
            assert arm["replay"]["coverage"]["fraction"] == 1


@pytest.mark.live
@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.skipif(not _IMAGE, reason="requires a pinned local CPU benchmark Docker image")
def test_lasso_smoke_with_hosted_model(tmp_path, monkeypatch):
    spec_path = os.getenv("HERMES_TEST_DREAM_RSI_LIVE_SPEC")
    if not spec_path:
        pytest.skip("Set HERMES_TEST_DREAM_RSI_LIVE_SPEC to opt into the paid smoke.")
    from dotenv import dotenv_values

    spec = json.loads(Path(spec_path).read_text())
    credential = dotenv_values(spec["credential_file"]).get(spec["credential_env"])
    if not credential:
        pytest.fail("The opt-in credential file does not provide the specified provider key.")
    monkeypatch.setenv(spec["credential_env"], credential)
    assert main(["upstream", "smoke", "--workspace", spec["workspace"], "--output", str(tmp_path / "smoke"),
                 "--image", _IMAGE, "--provider", spec["provider"], "--model", spec["model"]]) == 0
