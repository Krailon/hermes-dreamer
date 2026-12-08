"""A profile's staged evidence controls ordinary Hermes turns and rollback."""

from collections import Counter
from contextlib import closing
import json

import pytest

from agent import exploration_store as captures
from agent.exploration_deployment_store import open_registry
from hermes_cli import exploration_deploy as rollout
from hermes_cli.exploration_trial_sandbox import CommandResult
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tests.agent.test_exploration_capture import _agent
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tests.hermes_cli.test_exploration_runtime_learning import (
    _WorkspaceDouble, _command, _fixture_commit, _json, _provider_error,
)


class _DeploymentWorkspace(_WorkspaceDouble):
    def run(self, workspace, command, **kwargs):
        if command == "unavailable-verifier":
            return CommandResult(None)
        return super().run(workspace, command, **kwargs)


@pytest.fixture
def deployment_fixture(tmp_path, monkeypatch):
    home = get_hermes_home()
    (home / "config.yaml").write_text(
        "exploration: {capture: true}\nmodel: {streaming: false}\nagent: {auto_recovery_cycles: 0}\n",
        encoding="utf-8",
    )
    per_session = Counter()
    calls = Counter()

    def scripted(agent, request):
        prompt = next(message["content"] for message in request["messages"] if message["role"] == "user")
        per_session[agent.session_id] += 1
        calls[prompt] += 1
        count = per_session[agent.session_id]
        if prompt == "holdout" or (prompt.startswith("regression") and count == 4) or (prompt == "flat" and count == 2):
            return _mock_response(content="Done")
        if ((prompt.startswith("save") or prompt == "flat") and count == 1) or (prompt.startswith("regression") and count == 3):
            return _mock_response(finish_reason="tool_calls", tool_calls=[
                _mock_tool_call("exploration_terminal", json.dumps({"command": "touch done"})),
            ])
        if prompt == "disable-mid-turn" and count == 1:
            with open_registry(home) as registry:
                rollout.disable(registry)
        if prompt == "switch-route" and count == 1:
            agent.model = "different-model"
        raise _provider_error()

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("hermes_cli.exploration_trial.TrialDocker", _DeploymentWorkspace)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_kwargs: {
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_mode": "chat_completions",
        "api_key": "private-rollout-key",
    })
    captures_by_name = {}
    for prompt, outcome in [("training", "fail"), ("holdout", "pass")]:
        with closing(_agent(tmp_path)) as agent:
            agent.run_conversation(prompt)
        run_id = captures.list_runs(home)[0]["id"]
        captures.attach_verification(home, run_id, tmp_path, scope="full", outcome=outcome)
        captures_by_name[prompt] = run_id

    train = _json(tmp_path / "train.json", [captures_by_name["training"]])
    holdout = _json(tmp_path / "holdout.json", [captures_by_name["holdout"]])
    report = tmp_path / "learn.json"
    _command("learn", "--train", train, "--holdout", holdout, "--output", report)
    commit = _fixture_commit(tmp_path / "repo")

    def manifest(*prompts, verifier="test -f done", filename="tasks.json"):
        return _json(tmp_path / filename, {"version": 1, "provider": "custom", "model": "scripted-model",
                     "image": "sha256:" + "a" * 64, "tasks": [
                         {"id": name, "prompt": name, "repository": "repo", "commit": commit, "verifier": verifier}
                         for name in prompts
                     ]})

    return report, manifest, calls


def _deploy(capsys, *args):
    capsys.readouterr()
    _command("deploy", *args)
    return json.loads(capsys.readouterr().out)


def test_certified_policy_applies_to_ordinary_root_turns_and_disables_on_next_turn(
    tmp_path, monkeypatch, capsys, deployment_fixture,
):
    report, manifest, calls = deployment_fixture
    home = get_hermes_home()
    assert _deploy(capsys, "status")["active"] is None
    tampered = json.loads(report.read_text(encoding="utf-8"))
    tampered["candidate"]["max_attempts"] = 1
    fake = _json(tmp_path / "tampered.json", tampered)
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "stage", "--report", fake)
    assert "does not match" in capsys.readouterr().err

    stage_id = _deploy(capsys, "stage", "--report", report)["id"]
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "promote", "--candidate", stage_id)
    assert "requires a completed canary" in capsys.readouterr().err

    run_trial = rollout.run_trial

    def interrupt_after_pair(*args, on_pair, **kwargs):
        def checkpoint(pair):
            on_pair(pair)
            raise KeyboardInterrupt
        return run_trial(*args, **kwargs, on_pair=checkpoint)

    tasks = manifest("save-first", "save-second")
    with monkeypatch.context() as scoped:
        scoped.setattr(rollout, "run_trial", interrupt_after_pair)
        with pytest.raises(SystemExit, match="130"):
            _deploy(capsys, "canary", "--candidate", stage_id, "--tasks", tasks)
    saved_calls = calls["save-first"]
    assert saved_calls > 0 and calls["save-second"] == 0
    partial = _deploy(capsys, "status")["staged"][0]["canary"]
    assert partial["completed_pairs"] == 1 and not partial["recommend"]
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "canary", "--candidate", stage_id, "--tasks", manifest("save-third"))
    assert "original tasks" in capsys.readouterr().err
    evidence = _deploy(capsys, "canary", "--candidate", stage_id, "--tasks", manifest("save-first", "save-second"))
    assert evidence["recommend"] and evidence["completed_pairs"] == 2 and calls["save-first"] == saved_calls
    assert _deploy(capsys, "status")["active"] is None
    assert _deploy(capsys, "promote", "--candidate", stage_id)["active"]["id"] == stage_id

    for prompt, platform in [("ordinary-cli", "cli"), ("ordinary-tui", "tui"), ("ordinary-gateway", "telegram")]:
        with closing(_agent(tmp_path, platform=platform)) as agent:
            agent.run_conversation(prompt)
        assert calls[prompt] == 2
        record = captures.show_run(home, captures.list_runs(home)[0]["id"])
        decision = record["retry_decisions"][-1]
        assert (decision["configured_limit"], decision["effective_limit"], decision["policy_id"]) == (3, 2, stage_id)

    for prompt, change in [("delegated", {"_delegate_depth": 1}), ("auxiliary", {"side_agent": True}),
                           ("different-endpoint", {"base_url": "http://127.0.0.1:8/v1"}), ("switch-route", {}),
                           ("different-retry-limit", {"_api_max_retries": 4})]:
        with closing(_agent(tmp_path)) as agent:
            for field, value in change.items():
                setattr(agent, field, value)
            agent.run_conversation(prompt)
        assert calls[prompt] == change.get("_api_max_retries", 3)

    other = tmp_path / "other-home"
    other.mkdir()
    (other / "config.yaml").write_bytes((home / "config.yaml").read_bytes())
    token = set_hermes_home_override(other)
    try:
        with closing(_agent(tmp_path)) as agent:
            agent.run_conversation("another-profile")
        assert _deploy(capsys, "status")["active"] is None
        (other / "exploration-deployment.sqlite3").write_bytes(b"unreadable rollout state")
        with closing(_agent(tmp_path)) as agent:
            agent.run_conversation("unavailable-registry")
    finally:
        reset_hermes_home_override(token)
    assert calls["another-profile"] == 3
    assert calls["unavailable-registry"] == 3

    with closing(_agent(tmp_path)) as agent:
        agent.run_conversation("disable-mid-turn")
        agent.run_conversation("after-disable")
    assert calls["disable-mid-turn"] == 2
    assert calls["after-disable"] == 3
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "promote", "--candidate", stage_id)
    assert "different incumbent revision" in capsys.readouterr().err


def test_monitor_marks_unknown_and_rolls_back_only_on_a_lost_pass(tmp_path, capsys, deployment_fixture):
    report, manifest, calls = deployment_fixture
    stage_id = _deploy(capsys, "stage", "--report", report)["id"]
    rejected = _deploy(capsys, "canary", "--candidate", stage_id, "--tasks", manifest("regression-canary"))
    assert rejected["recommend"] is False and rejected["pass_regressions"] == ["regression-canary"]
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "promote", "--candidate", stage_id)

    for prompt in ("save-manual", "save-monitored"):
        stage_id = _deploy(capsys, "stage", "--report", report)["id"]
        evidence = _deploy(capsys, "canary", "--candidate", stage_id, "--tasks", manifest(prompt))
        assert evidence["recommend"]
        _deploy(capsys, "promote", "--candidate", stage_id)
        if prompt == "save-manual":
            assert _deploy(capsys, "rollback")["active"] is None

    unknown = _deploy(capsys, "monitor", "--tasks", manifest("unknown", verifier="unavailable-verifier"))
    assert unknown["unknown_pairs"] == ["unknown"] and unknown["active"]["id"] == stage_id
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "monitor", "--tasks", manifest("save-monitored"))
    assert "must be fresh" in capsys.readouterr().err

    result = _deploy(capsys, "monitor", "--tasks", manifest("regression-monitor", "save-unneeded"))
    assert result["rolled_back"] and result["active"] is None and calls["save-unneeded"] == 0
    with closing(_agent(tmp_path)) as agent:
        agent.run_conversation("after-rollback")
    assert calls["after-rollback"] == 3
    audit = _deploy(capsys, "status")["audit"]
    assert any(event["details"].get("result") == "inconclusive" for event in audit)
    assert [entry["event"] for entry in audit][-2:] == ["monitor_observed", "automatic_rollback"]
