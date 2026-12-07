"""Behavior contracts for benchmark replay and held-out policy selection."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from agent.exploration_benchmark import BenchmarkRun
from evals.dream_rsi.__main__ import main
from evals.dream_rsi.learn import learn
from evals.dream_rsi.policy import INCUMBENT, Policy
from evals.dream_rsi.replay import compare, replay_tree
from hermes_constants import get_hermes_home


def _attempt(attempt_id, outcome, *, parent=None, tokens=5, **extra):
    return {
        "attempt_id": attempt_id, "parent_id": parent, "kind": "refine" if parent else "start",
        "outcome": outcome, "elapsed_ms": 3, "api_calls": 1, "total_tokens": tokens, **extra,
    }


def _collection(task_id, *attempts):
    return {
        "schema_version": 1, "run_id": f"run-{task_id}", "seed": 0, "requested_tasks": 1,
        "trees": [{"task_id": task_id, "verifier_version": "exact-integer-v1", "attempts": list(attempts)}],
    }


def _policy(*rules):
    return {"schema_version": 1, "rules": list(rules)}


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _script_auxiliary(monkeypatch, proposals):
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(proposals)))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", complete)
    return requests


@pytest.fixture
def auxiliary_endpoint():
    requests = []
    proposal = _policy({"action": "stop", "has_pass": True})

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            body = json.dumps({
                "id": "benchmark-proposal", "created": 1, "model": request["model"], "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps([proposal, {"raw": "private-rejected-text"}, proposal]),
                }}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        (get_hermes_home() / "config.yaml").write_text(
            "auxiliary:\n  dream_rsi:\n    provider: custom\n    model: scripted-proposer\n"
            f"    base_url: http://127.0.0.1:{server.server_port}/v1\n",
            encoding="utf-8",
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield requests
        finally:
            server.shutdown()
            thread.join()


def test_replay_follows_revealed_parent_and_counts_cost_once():
    run = BenchmarkRun.from_dict(_collection(
        "legacy", _attempt("first", "fail"), _attempt("second", "pass"),
        _attempt("first-child", "fail", parent="first", tokens=None),
        _attempt("second-child", "pass", parent="second"),
    ))
    policy = Policy.from_dict(_policy({"action": "stop", "has_pass": True}, {"action": "refine"}))
    report = compare(run, policy)
    _, budget_two, budget_three, _ = report["budgets"]
    pair, = budget_two["tasks"]
    assert pair["candidate_attempts"] == ["first", "first-child"]
    assert pair["candidate_outcome"] == "fail"
    assert pair["incumbent_outcome"] == "pass"
    assert budget_two["candidate"]["api_calls"] == {"known_sum": 2, "missing_attempts": 0}
    assert budget_two["candidate"]["total_tokens"] == {"known_sum": 5, "missing_attempts": 1}
    assert budget_two["candidate"]["summed_attempt_elapsed_ms"] == 6
    assert budget_three["tasks"][0]["candidate_attempts"] == ["first", "first-child", "second"]


def test_unknown_and_missing_support_remain_distinct():
    run = BenchmarkRun.from_dict(_collection(
        "sparse", _attempt("first", "unknown", refinable=False), _attempt("second", "fail", refinable=True),
    ))
    tree, = run.trees
    assert replay_tree(tree, INCUMBENT, 2).outcome == "unknown"
    report = compare(run, INCUMBENT)["budgets"][2]
    assert report["candidate"]["task_coverage"] == 0
    assert report["candidate"]["decision_coverage"] == pytest.approx(2 / 3)
    assert report["candidate"]["outcomes"] == {"pass": 0, "fail": 0, "unknown": 0}
    assert report["candidate"]["unsupported_tasks"] == 1
    assert report["tasks"][0]["candidate_missing_kind"] == "refine"
    assert report["candidate"]["api_calls"]["known_sum"] == 2


def test_cli_learns_and_replays_selected_policy(tmp_path, auxiliary_endpoint, capsys):
    proposal = _policy({"action": "stop", "has_pass": True})
    train = _write(tmp_path / "train.json", _collection("train-private-id", _attempt("first", "pass"), _attempt("second", "pass")))
    holdout = _write(tmp_path / "holdout.json", _collection("holdout-private-id", _attempt("third", "pass"), _attempt("fourth", "fail")))
    output = tmp_path / "report.json"
    assert main(["learn", "--train", train, "--holdout", holdout, "--output", str(output)]) == 0
    serialized = output.read_text(encoding="utf-8")
    report = json.loads(serialized)
    assert report["selected_policy"] == proposal
    assert report["selection_reason"] == "holdout_improvement"
    assert report["holdout"]["paired"]["attempts_saved"] == 3
    assert report["holdout"]["paired"]["verified_losses"] == 0
    assert [row["status"] for row in report["proposals"]] == ["evaluated", "invalid_policy", "duplicate_policy"]
    assert "private-rejected-text" not in serialized
    assert report["cohort_fingerprints"]["train"] != report["cohort_fingerprints"]["holdout"]
    (path, request), = auxiliary_endpoint
    assert path == "/v1/chat/completions"
    assert request["model"] == "scripted-proposer"
    assert not request.get("tools")
    assert "holdout-private-id" not in json.dumps(request)
    assert "train-private-id" not in json.dumps(request)
    examples = json.loads(request["messages"][1]["content"])
    assert [[attempt["outcome"] for attempt in tree] for tree in examples] == [["pass", "pass"]]
    assert main(["replay", "--input", holdout, "--policy", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == report["holdout"]
    assert len(auxiliary_endpoint) == 1


def test_training_winner_with_holdout_regression_is_rejected(monkeypatch):
    _script_auxiliary(monkeypatch, [_policy({"action": "refine"})])
    train = BenchmarkRun.from_dict(_collection(
        "train", _attempt("a", "fail"), _attempt("b", "fail"), _attempt("child", "pass", parent="a"),
    ))
    holdout = BenchmarkRun.from_dict(_collection(
        "holdout", _attempt("a", "fail"), _attempt("b", "pass"), _attempt("child", "fail", parent="a"),
    ))
    report = learn(train, holdout)
    assert report["proposals"][0]["training"]["paired"]["verified_wins"] == 1
    assert report["holdout"]["paired"]["verified_losses"] == 1
    assert report["selected_policy_hash"] == INCUMBENT.digest
    assert report["selection_reason"] == "holdout_regression"


def test_invalid_proposals_keep_the_incumbent(monkeypatch):
    _script_auxiliary(monkeypatch, [_policy({"action": "unexpected"})])
    train = BenchmarkRun.from_dict(_collection("train", _attempt("a", "pass"), _attempt("b", "pass")))
    holdout = BenchmarkRun.from_dict(_collection("holdout", _attempt("a", "pass"), _attempt("b", "fail")))
    report = learn(train, holdout)
    proposal, = report["proposals"]
    assert proposal["status"] == "invalid_policy"
    assert "action must be" in proposal["reason"]
    assert report["selected_policy_hash"] == INCUMBENT.digest


def test_invalid_collections_cannot_trigger_generation(tmp_path, monkeypatch):
    requests = _script_auxiliary(monkeypatch, [])
    data = _collection("overlap", _attempt("a", "pass"))
    train = _write(tmp_path / "train.json", data)
    holdout = _write(tmp_path / "holdout.json", data)
    output = tmp_path / "report.json"
    args = ["learn", "--train", train, "--holdout", holdout, "--output", str(output)]
    assert main(args) == 1
    data["requested_tasks"] = 2
    data["trees"].append(data["trees"][0])
    _write(tmp_path / "holdout.json", data)
    assert main(args) == 1
    assert not requests
    assert not output.exists()
