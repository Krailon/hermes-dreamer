"""Verified captures feed replay, candidate nomination, and paired Hermes turns."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import json
import os
import sqlite3
import subprocess
import tarfile

import httpx
from openai import APIStatusError
import pytest

from agent import exploration_store as store
from agent.exploration_retry_policy import RetryPolicy
from hermes_cli.exploration_analysis import evaluate_run
from hermes_cli.exploration_cmd import build_exploration_parser
from hermes_cli.exploration_trial import Task, _snapshot
from hermes_cli.exploration_trial_sandbox import CommandResult, TrialDocker
from hermes_constants import get_hermes_home
from tests.agent.test_exploration_capture import _agent
from tests.agent.test_run_agent import _mock_response, _mock_tool_call


def _command(*arguments):
    parser = argparse.ArgumentParser()
    build_exploration_parser(parser.add_subparsers())
    args = parser.parse_args(["exploration", *(str(arg) for arg in arguments)])
    args.func(args)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _provider_error():
    request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    return APIStatusError("scripted outage", response=httpx.Response(503, request=request), body=None)


class _WorkspaceDouble:
    """In-memory sandbox double. Git snapshots and Hermes turns use their normal paths."""

    def __init__(self, image):
        self.image = image

    @contextmanager
    def workspace(self):
        yield set()

    def seed(self, workspace, archive):
        with tarfile.open(archive) as snapshot:
            assert snapshot.extractfile("initial.txt").read() == b"committed\n"
            assert "dirty.txt" not in snapshot.getnames()
            assert "done" not in workspace

    def run(self, workspace, command, **_kwargs):
        if command == "touch done":
            workspace.add("done")
            return CommandResult(0)
        assert command == "test -f done"
        return CommandResult(0 if "done" in workspace else 1)


def _fixture_commit(repository):
    subprocess.run(["git", "init", "-q", str(repository)], check=True, capture_output=True)
    (repository / "initial.txt").write_bytes(b"committed\n")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repository), *args], text=True).strip()
    git("add", "initial.txt")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "fixture")
    (repository / "dirty.txt").write_text("outside the snapshot", encoding="utf-8")
    return git("rev-parse", "HEAD")


def test_capture_learn_replay_and_trial(tmp_path, monkeypatch, capsys):
    home = get_hermes_home()
    (home / "config.yaml").write_text(
        "exploration: {capture: true}\nmodel: {streaming: false}\nagent: {auto_recovery_cycles: 0}\n",
        encoding="utf-8",
    )
    calls = Counter()

    def scripted(agent, request):
        name = next(msg["content"] for msg in request["messages"] if msg["role"] == "user")
        calls[agent.session_id] += 1
        count = calls[agent.session_id]
        if name == "holdout":
            return _mock_response(content="Done")
        if (name, count) in {("saves", 1), ("regresses", 3)}:
            return _mock_response(finish_reason="tool_calls", tool_calls=[
                _mock_tool_call("exploration_terminal", json.dumps({"command": "touch done"})),
            ])
        if (name, count) == ("regresses", 4):
            return _mock_response(content="Done")
        raise _provider_error()

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", lambda *_args, **_kwargs: None)
    ids = {}
    for name, outcome in [("training", "fail"), ("holdout", "pass")]:
        with closing(_agent(tmp_path)) as agent:
            agent.run_conversation(name)
        ids[name] = store.list_runs(home)[0]["id"]
        store.attach_verification(home, ids[name], tmp_path, scope="full", outcome=outcome)

    training = _json(tmp_path / "train.json", [ids["training"]])
    holdout = _json(tmp_path / "holdout.json", [ids["holdout"]])
    learning_report = tmp_path / "learn.json"
    _command("learn", "--train", training, "--holdout", holdout, "--output", learning_report)
    learning = json.loads(learning_report.read_text(encoding="utf-8"))
    assert learning["candidate"] == {"version": 1, "max_attempts": 2}
    assert learning["holdout_replay"]["runs"][0]["candidate"]["outcome"] == "pass"

    capsys.readouterr()
    policy_file = _json(tmp_path / "policy.json", learning["candidate"])
    _command("replay", "--runs", training, "--policy", policy_file)
    replay = json.loads(capsys.readouterr().out)["runs"][0]
    assert replay["first_divergence"]["attempt"] == 2
    assert replay["observed"]["outcome"] == "fail"
    assert replay["candidate"]["outcome"] == "unknown"
    assert replay["candidate"]["root_harness_requests"] is None

    repository = tmp_path / "repo"
    commit = _fixture_commit(repository)
    monkeypatch.setattr("hermes_cli.exploration_trial.TrialDocker", _WorkspaceDouble)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_kwargs: {
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_mode": "chat_completions",
        "api_key": "private-trial-key",
    })
    for names in [("saves",), ("saves", "regresses")]:
        manifest = _json(tmp_path / "tasks.json", {
            "version": 1, "provider": "custom", "model": "scripted-model", "image": "sha256:" + "a" * 64,
            "tasks": [{"id": name, "repository": "repo", "commit": commit, "prompt": name,
                       "verifier": "test -f done"} for name in names],
        })
        output = tmp_path / "trial.json"
        _command("trial", "--report", learning_report, "--tasks", manifest, "--output", output)
        report = json.loads(output.read_text(encoding="utf-8"))
        saved = report["pairs"][0]
        assert saved["candidate"]["outcome"] == saved["baseline"]["outcome"] == "pass"
        assert saved["candidate"]["root_harness_requests"] < saved["baseline"]["root_harness_requests"]
        assert "private-trial-key" not in output.read_text(encoding="utf-8")
        assert report["recommendation"]["recommend"] is (len(names) == 1)
        if len(names) == 2:
            assert report["pairs"][1]["order"] == ["candidate", "baseline"]
            assert report["recommendation"]["pass_regressions"] == ["regresses"]
    assert {run["id"] for run in store.list_runs(home)} == set(ids.values())


def test_legacy_capture_stays_readable_and_incomplete_gates_never_score(tmp_path):
    import time

    with closing(sqlite3.connect(tmp_path / "exploration.sqlite3")) as conn, conn:
        for statement in store._SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version=1")
        conn.execute("INSERT INTO settings VALUES(1, ?)", (b"local-key",))
        conn.execute("INSERT INTO runs(id,task_id,started,status) VALUES('legacy','task',?,'failed')", (int(time.time()),))
        conn.executemany("INSERT INTO events(id,run_id,branch_id,parent_id,action) VALUES(?,'legacy','root',?,?)",
                         [("a", None, "continue"), ("b", "a", "retry"), ("c", "b", "stop")])
        conn.execute("INSERT INTO verifications(run_id,recorded,scope,outcome) VALUES('legacy',1,'full','fail')")

    legacy = evaluate_run(store.show_run(tmp_path, "legacy"), RetryPolicy(1))
    assert legacy["coverage"] == "legacy"
    assert legacy["legacy_retry_signal"] is True
    assert legacy["candidate"]["outcome"] == "unknown"

    run_id = store.create_run(tmp_path, None)
    assert store.show_run(tmp_path, "legacy")["schema_version"] == store.SCHEMA_VERSION
    assert evaluate_run(store.show_run(tmp_path, "legacy"), RetryPolicy(1)) == legacy
    store.append_event(tmp_path, run_id, "request", "root", None, "continue")
    store.append_event(tmp_path, run_id, "stop", "root", "request", "stop")
    store.finish_run(tmp_path, run_id, "completed", elapsed_ms=5, api_calls=1, tokens=2,
                     retry_decision_count=1, trace_incomplete=False)
    incomplete = evaluate_run(store.show_run(tmp_path, run_id), RetryPolicy(1))
    assert incomplete["coverage"] == "incomplete"
    assert incomplete["candidate"]["root_harness_requests"] is None


def test_v2_retry_decisions_survive_deployment_metadata_migration(tmp_path):
    import time

    with closing(sqlite3.connect(tmp_path / "exploration.sqlite3")) as conn, conn:
        for statement in (*store._SCHEMA, *store._RETRY_SCHEMA):
            conn.execute(statement)
        conn.execute("PRAGMA user_version=2")
        conn.execute("INSERT INTO settings VALUES(1, ?)", (b"local-key",))
        conn.execute("INSERT INTO runs(id,task_id,started,status,retry_decision_count) VALUES('v2','task',?,'failed',1)",
                     (int(time.time()),))
        conn.executemany("INSERT INTO events(id,run_id,branch_id,parent_id,action) VALUES(?,'v2','root',?,?)",
                         [("request", None, "continue"), ("stop", "request", "stop")])
        conn.execute("INSERT INTO retry_decisions(run_id,event_id,attempt,configured_limit,action) "
                     "VALUES('v2','request',1,3,'retry')")

    before = store.show_run(tmp_path, "v2")
    assert before["schema_version"] == 2
    store.create_run(tmp_path, None)
    after = store.show_run(tmp_path, "v2")
    assert after["schema_version"] == store.SCHEMA_VERSION
    assert before["retry_decisions"] == after["retry_decisions"]
    assert evaluate_run(after, RetryPolicy(1))["first_divergence"]["attempt"] == 1


@pytest.mark.skipif(not os.environ.get("HERMES_TEST_DOCKER_IMAGE"), reason="requires a real Docker daemon and local image")
def test_trial_docker_workspace_persists_only_within_an_arm(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAL_PRIVATE_TEST_SECRET", "should-stay-in-host")
    docker = TrialDocker(os.environ["HERMES_TEST_DOCKER_IMAGE"])
    repository = tmp_path / "repo"
    task = Task("fixture", repository, _fixture_commit(repository), "Edit the fixture", "test -f artifact")
    archive = tmp_path / "source.tar"
    _snapshot(task, archive)
    with docker.workspace() as first, docker.workspace() as second:
        docker.seed(first, archive)
        docker.seed(second, archive)
        result = docker.run(first, 'test -z "$TRIAL_PRIVATE_TEST_SECRET" && test -f initial.txt && echo data > artifact',
                            timeout=15)
        assert result.exit_code == 0
        assert docker.run(first, 'test "$(cat artifact)" = data', timeout=15).exit_code == 0
        assert docker.run(second, "test -f initial.txt && test ! -e artifact && test ! -e dirty.txt", timeout=15).exit_code == 0
        assert docker._control("volume", "inspect", first).returncode == 0
    assert docker._control("volume", "inspect", first).returncode != 0
