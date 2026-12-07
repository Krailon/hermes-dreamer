"""Verify the discovery-tree collector through a local OpenAI-compatible provider."""

import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from agent.exploration_benchmark import BenchmarkAttempt, BenchmarkExecution, BenchmarkRun, BenchmarkTree
from evals.dream_rsi.__main__ import main
from evals.dream_rsi.learn import learn
from evals.dream_rsi.policy import Policy
from evals.dream_rsi.replay import compare
from hermes_constants import get_hermes_home


@pytest.fixture
def scripted_provider():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            prompt = next(message["content"] for message in reversed(payload["messages"]) if message["role"] == "user")
            requests.append((prompt, payload))
            if len(requests) == 4:
                self._reply(400, {"error": {"message": "private-provider-error", "type": "invalid_request_error"}})
                return
            match = re.search(r"\((-?\d+)\) \* \((-?\d+)\) \+ \((-?\d+)\)", prompt)
            if match:
                left, right, offset = map(int, match.groups())
                answer = str(left * right + offset + (len(requests) == 2))
            else:
                answer = "ordinary Hermes response"
            choice = {"index": 0, "finish_reason": "stop"}
            chunk = {"id": "benchmark-1", "created": 1, "model": payload["model"], "choices": [choice],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            message = {"role": "assistant", "content": answer}
            if payload.get("stream"):
                choice["delta"] = message
                chunk["object"] = "chat.completion.chunk"
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                self._send(200, "text/event-stream", body)
            else:
                choice["message"] = message
                chunk["object"] = "chat.completion"
                self._reply(200, chunk)

        def _reply(self, status, payload):
            self._send(status, "application/json", json.dumps(payload).encode())

        def _send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def test_collect_records_verified_attempts_and_links(tmp_path, scripted_provider):
    base_url, requests = scripted_provider
    home = get_hermes_home()
    (home / "config.yaml").write_text(
        f'model:\n  provider: custom\n  default: benchmark-model\n  base_url: "{base_url}"\n', encoding="utf-8",
    )
    output = tmp_path / "trees.json"
    command = [sys.executable, "-m", "evals.dream_rsi", "collect", "--seed", "5", "--output", str(output)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert process.returncode == 0, process.stdout + process.stderr
    original = output.read_text(encoding="utf-8")
    record = json.loads(original)
    assert set(record) == {"schema_version", "run_id", "seed", "requested_tasks", "trees"}
    assert record["schema_version"] == 1
    assert record["seed"] == 5
    tree, = record["trees"]
    assert set(tree) == {"task_id", "verifier_version", "attempts"}
    assert tree["verifier_version"] == "exact-integer-v1"
    first, second, first_refinement, second_refinement = tree["attempts"]
    assert [row["kind"] for row in tree["attempts"]] == ["start", "start", "refine", "refine"]
    assert [row["outcome"] for row in tree["attempts"]] == ["pass", "fail", "pass", "unknown"]
    assert [row["parent_id"] for row in tree["attempts"]] == [None, None, first["attempt_id"], second["attempt_id"]]
    assert len({row["attempt_id"] for row in tree["attempts"]}) == 4
    assert [row["refinable"] for row in tree["attempts"]] == [True, True, None, None]
    for row in tree["attempts"]:
        assert set(row) == {"attempt_id", "parent_id", "kind", "outcome", "elapsed_ms", "api_calls", "total_tokens", "refinable"}
        assert row["elapsed_ms"] >= 0
    assert first_refinement["total_tokens"] == 15
    assert first_refinement["api_calls"] == 1
    assert second_refinement["total_tokens"] is None
    assert "private-provider-error" not in original
    assert all(payload["model"] == "benchmark-model" and not payload.get("tools") for _, payload in requests)
    assert len(requests) == 4
    assert requests[0][0] == requests[1][0]
    assert all("previous attempt's answer" in prompt for prompt, _ in requests[2:])
    assert not any(path.is_file() for path in (home / "sessions").rglob("*"))

    repeated = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert repeated.returncode != 0
    assert output.read_text(encoding="utf-8") == original
    assert len(requests) == 4

    ordinary = subprocess.run(
        [sys.executable, "-c", "from contextlib import closing\nfrom run_agent import AIAgent\n"
         "import sys\nwith closing(AIAgent(provider='custom', model='benchmark-model', api_key='dummy', "
         "base_url=sys.argv[1], enabled_toolsets=[], quiet_mode=True, skip_background_review=True, "
         "skip_memory=True)) as agent:\n"
         "    assert agent.run_conversation('Ordinary test prompt')['completed']\n", base_url],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
    assert [path.name for path in tmp_path.glob("*.json")] == ["trees.json"]


def test_unusable_starts_are_scored_and_have_no_refinements(tmp_path):
    from evals.dream_rsi.live import write_collection

    replies = iter([
        {"completed": True, "final_response": "The answer is 42."},
        {"completed": True, "interrupted": True, "final_response": "42"},
    ])
    output = tmp_path / "trees.json"
    write_collection(lambda _: next(replies), 7, 1, output)
    attempts = json.loads(output.read_text(encoding="utf-8"))["trees"][0]["attempts"]
    assert [(row["kind"], row["outcome"]) for row in attempts] == [("start", "fail"), ("start", "unknown")]
    assert [row["refinable"] for row in attempts] == [False, False]


def _fixture_tree(seed, index=0):
    return BenchmarkTree(f"integer-arithmetic-v1/{seed}/{index}", "exact-integer-v1", (
        BenchmarkAttempt("a", None, "start", "pass", 2, 1, 15),
        BenchmarkAttempt("b", None, "start", "fail", 2, 1, 15),
        BenchmarkAttempt("c", "a", "refine", "pass", 2, 1, 15),
        BenchmarkAttempt("d", "b", "refine", "fail", 2, 1, 15),
    ))


def _save_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def live_inputs(tmp_path, monkeypatch):
    policy = {"schema_version": 1, "rules": [
        {"action": "stop", "has_pass": True}, {"action": "refine"},
    ]}
    monkeypatch.setattr("evals.dream_rsi.learn._ask_auxiliary", lambda _: json.dumps([policy]))
    report_file = tmp_path / "learning.json"
    holdout_file = tmp_path / "holdout.json"
    train = BenchmarkRun("train", 0, 1, (_fixture_tree(0),))
    holdout = BenchmarkRun("holdout", 1, 1, (_fixture_tree(1),))
    report = learn(train, holdout)
    assert report["selected_policy"] == policy
    _save_json(report_file, report)
    _save_json(holdout_file, holdout.to_dict())
    return report_file, holdout_file, tmp_path / "live.json"


def _live_args(files, *, seed=2, tasks=1, budget=4):
    report, holdout, output = files
    return ["run", "--policy", str(report), "--holdout", str(holdout), "--output", str(output),
            "--seed", str(seed), "--tasks", str(tasks), "--budget", str(budget)]


def test_live_policy_stops_and_refines_then_replays_offline(live_inputs, scripted_provider):
    base_url, requests = scripted_provider
    (get_hermes_home() / "config.yaml").write_text(
        f'model:\n  provider: custom\n  default: benchmark-model\n  base_url: "{base_url}"\n', encoding="utf-8",
    )
    report_path, _, output = live_inputs
    cli = [sys.executable, "-m", "evals.dream_rsi"]
    result = subprocess.run([*cli, *_live_args(live_inputs, tasks=2)], capture_output=True, text=True, timeout=45, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = output.read_text(encoding="utf-8")
    run = BenchmarkRun.from_dict(json.loads(recorded))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert run.execution is not None
    assert run.execution.budget == 4
    assert run.execution.policy_hash == report["selected_policy_hash"]
    assert run.execution.holdout_fingerprint == report["cohort_fingerprints"]["holdout"]

    early, refined = run.trees
    start, = early.attempts
    failed, refinement = refined.attempts
    assert (start.outcome, failed.outcome, refinement.outcome) == ("pass", "fail", "pass")
    assert refinement.parent_id == failed.attempt_id
    assert len(requests) == 3
    assert all(not request.get("tools") for _, request in requests)
    root_prompt, _ = requests[1]
    left, right, offset = map(int, re.findall(r"\((-?\d+)\)", root_prompt))
    previous_answer = f"previous attempt's answer ({left * right + offset + 1})"
    assert previous_answer in requests[2][0]
    assert root_prompt not in recorded
    assert previous_answer not in recorded

    result = subprocess.run([*cli, "replay", "--input", str(output), "--policy", str(report_path)],
                            capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode == 0, result.stderr
    budget = json.loads(result.stdout)["budgets"][-1]
    assert len(requests) == 3
    assert [pair["candidate_attempts"] for pair in budget["tasks"]] == [
        [start.attempt_id], [failed.attempt_id, refinement.attempt_id],
    ]
    assert budget["candidate"]["outcomes"] == {"pass": 2, "fail": 0, "unknown": 0}
    assert budget["candidate"]["api_calls"] == {"known_sum": 3, "missing_attempts": 0}
    assert budget["candidate"]["total_tokens"] == {"known_sum": 45, "missing_attempts": 0}
    assert budget["candidate"]["summed_attempt_elapsed_ms"] == sum(
        attempt.elapsed_ms for tree in run.trees for attempt in tree.attempts
    )


@pytest.fixture
def no_route(monkeypatch):
    def reject(*_args):
        pytest.fail("Invalid benchmark input reached provider resolution")

    monkeypatch.setattr("evals.dream_rsi.live._agent_route", reject)


@pytest.mark.parametrize(("damage", "reason"), [
    ("policy", "Policy rule action must be"),
    ("policy hash", "Selected policy hash does not match"),
    ("holdout", "holdout collection fingerprint does not match"),
    ("evidence", "Recomputed holdout evidence does not confirm"),
])
def test_live_gate_rejects_inconsistent_reports(live_inputs, no_route, damage, reason, capsys):
    report_path, holdout_path, output = live_inputs
    report = json.loads(report_path.read_text(encoding="utf-8"))
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    record, field, changed = {
        "policy": (report["selected_policy"]["rules"][0], "action", "terminal"),
        "policy hash": (report, "selected_policy_hash", "0" * 64),
        "holdout": (holdout["trees"][0]["attempts"][0], "elapsed_ms", 999),
        "evidence": (report["holdout"]["paired"], "attempts_saved", 999),
    }[damage]
    record[field] = changed
    _save_json(report_path, report)
    _save_json(holdout_path, holdout)
    assert main(_live_args(live_inputs)) == 1
    assert reason in capsys.readouterr().err
    assert not output.exists()


def test_live_gate_rejects_policy_without_recomputed_improvement(live_inputs, no_route, capsys):
    report_path, holdout_path, output = live_inputs
    report = json.loads(report_path.read_text(encoding="utf-8"))
    holdout = BenchmarkRun.from_dict(json.loads(holdout_path.read_text(encoding="utf-8")))
    policy = Policy.from_dict({"schema_version": 1, "rules": [{"action": "start"}]})
    report.update(selected_policy=policy.to_dict(), selected_policy_hash=policy.digest, holdout=compare(holdout, policy))
    _save_json(report_path, report)
    assert main(_live_args(live_inputs)) == 1
    assert "Recomputed holdout evidence does not confirm" in capsys.readouterr().err
    assert not output.exists()


def test_live_gate_rejects_overlapping_tasks_and_invalid_limits(live_inputs, no_route, capsys):
    assert main(_live_args(live_inputs, seed=1)) == 1
    assert "task IDs must be disjoint" in capsys.readouterr().err
    for arguments in (_live_args(live_inputs, budget=0), _live_args(live_inputs, budget=5), _live_args(live_inputs, tasks=21)):
        with pytest.raises(SystemExit, match="2"):
            main(arguments)
    assert not live_inputs[-1].exists()


def test_live_gate_requires_support_at_requested_budget(live_inputs, no_route, capsys):
    report_path, holdout_path, output = live_inputs
    train = BenchmarkRun("train", 0, 1, (_fixture_tree(0),))
    sparse = BenchmarkTree("integer-arithmetic-v1/1/1", "exact-integer-v1", (
        BenchmarkAttempt("sparse", None, "start", "fail", 2, 1, 15, refinable=False),
    ))
    holdout = BenchmarkRun("holdout", 1, 2, (_fixture_tree(1), sparse))
    report = learn(train, holdout)
    assert report["selection_reason"] == "holdout_improvement"
    _save_json(report_path, report)
    _save_json(holdout_path, holdout.to_dict())
    assert main(_live_args(live_inputs, budget=2)) == 1
    assert "full holdout replay support" in capsys.readouterr().err
    assert not output.exists()


def test_live_attempt_budget_counts_unknown_and_stops(tmp_path):
    from evals.dream_rsi.live import write_collection
    from evals.dream_rsi.replay import replay_tree

    prompts = []

    def run(prompt):
        prompts.append(prompt)
        return {"completed": False, "interrupted": True, "final_response": "17"}

    policy = Policy.from_dict({"schema_version": 1, "rules": [{"action": "refine"}]})
    output = tmp_path / "live.json"
    write_collection(run, 2, 1, output, policy=policy, execution=BenchmarkExecution(policy.digest, "1" * 64, 1))
    record = BenchmarkRun.from_dict(json.loads(output.read_text(encoding="utf-8")))
    assert len(prompts) == 1
    path = replay_tree(record.trees[0], policy, 1)
    assert path.outcome == "unknown"
    assert len(path.visited) == 1
    assert path.visited[0].refinable is False
