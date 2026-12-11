"""Tests for the ``hermes verify`` CLI command implementation."""

import argparse
import json
import sys

import pytest

from hermes_cli.verify_cmd import run_verify_command


def make_args(path, **overrides):
    defaults = dict(
        path=str(path),
        detect_only=False,
        save=False,
        skip_start=False,
        phase=None,
        port=None,
        timeout=60.0,
        ready_timeout=5.0,
        json=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_detect_only_json(tmp_path, capsys):
    (tmp_path / "go.mod").write_text("module x\n", encoding="utf-8")
    code = run_verify_command(make_args(tmp_path, detect_only=True, json=True))
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["source"] == "detected"
    assert payload["recipe"]["kind"] == "go"
    assert payload["recipe"]["build"] == ["go build ./..."]


def test_no_recipe_found(tmp_path, capsys):
    code = run_verify_command(make_args(tmp_path, detect_only=True))
    assert code == 1
    assert "No recognizable project" in capsys.readouterr().err


def test_save_writes_manifest(tmp_path):
    (tmp_path / "go.mod").write_text("module x\n", encoding="utf-8")
    code = run_verify_command(make_args(tmp_path, detect_only=True, save=True, json=True))
    assert code == 0
    manifest = tmp_path / ".hermes" / "environment.json"
    assert manifest.exists()
    payload = json.loads(manifest.read_text())
    assert payload["version"] == 1
    assert payload["recipe"]["kind"] == "go"


def test_run_phases_json(tmp_path, capsys):
    manifest = tmp_path / ".hermes"
    manifest.mkdir()
    (manifest / "environment.json").write_text(
        json.dumps({"recipe": {"name": "Fake", "test": ["echo ok"]}}),
        encoding="utf-8",
    )
    code = run_verify_command(make_args(tmp_path, json=True, skip_start=True))
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["source"] == "manifest"
    assert payload["phases"][0]["command"] == "echo ok"


def test_failing_phase_exit_code(tmp_path, capsys):
    manifest = tmp_path / ".hermes"
    manifest.mkdir()
    (manifest / "environment.json").write_text(
        json.dumps({"recipe": {"name": "Fake", "test": ["false"]}}),
        encoding="utf-8",
    )
    code = run_verify_command(make_args(tmp_path, json=True))
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False




def test_bad_path(tmp_path, capsys):
    code = run_verify_command(make_args(tmp_path / "nope"))
    assert code == 2


@pytest.mark.parametrize(("exit_code", "partial", "outcome"), [(0, False, "pass"), (4, False, "fail"), (0, True, "unknown")])
def test_verification_attaches_only_classified_results(tmp_path, capsys, exit_code, partial, outcome):
    from agent import exploration_store as store
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    run_id = store.create_run(home, tmp_path)
    store.finish_run(home, run_id, "completed", elapsed_ms=1, api_calls=1, tokens=None,
                     retry_decision_count=0, trace_incomplete=False)
    manifest = tmp_path / ".hermes"
    manifest.mkdir()
    command = f'"{sys.executable}" -c "raise SystemExit({exit_code})"'
    (manifest / "environment.json").write_text(json.dumps({"recipe": {"name": "Private recipe", "test": [command]}}),
                                               encoding="utf-8")
    actual = run_verify_command(make_args(tmp_path, exploration_run=run_id, skip_start=partial, json=True))
    assert actual == int(bool(exit_code))
    assert json.loads(capsys.readouterr().out)["ok"] == (exit_code == 0)
    record = store.show_run(home, run_id)
    assert record["outcome"] == outcome
    result, = record["verifications"]
    assert result["scope"] == ("partial" if partial else "full")
    assert "Private recipe" not in json.dumps(result)


def test_verification_requires_the_owning_workspace_and_profile(tmp_path, capsys):
    from agent import exploration_store as store
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    home = get_hermes_home()
    run_id = store.create_run(home, tmp_path)
    store.finish_run(home, run_id, "completed", elapsed_ms=1, api_calls=1, tokens=None,
                     retry_decision_count=0, trace_incomplete=False)
    other = tmp_path / "other"
    other.mkdir()
    assert run_verify_command(make_args(other, exploration_run=run_id)) == 2
    assert "workspace does not match" in capsys.readouterr().err
    token = set_hermes_home_override(other)
    try:
        assert run_verify_command(make_args(tmp_path, exploration_run=run_id)) == 2
        assert "No capture with that ID in this profile" in capsys.readouterr().err
    finally:
        reset_hermes_home_override(token)
    assert store.show_run(home, run_id)["verifications"] == []
    assert run_verify_command(make_args(tmp_path, exploration_run=run_id, json=True)) == 1
    record = store.show_run(home, run_id)
    assert record["outcome"] == "unknown"
    assert record["verifications"][0]["scope"] == "unavailable"


def test_full_verification_timeout_remains_unknown(tmp_path, monkeypatch, capsys):
    from agent import exploration_store as store
    from agent.verify.runner import PhaseResult, VerifyResult
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    run_id = store.create_run(home, tmp_path)
    store.finish_run(home, run_id, "completed", elapsed_ms=1, api_calls=1, tokens=None,
                     retry_decision_count=0, trace_incomplete=False)
    (tmp_path / "go.mod").write_text("module example\n", encoding="utf-8")
    timed_out = VerifyResult("tests", [PhaseResult("test", "private command", None, 1, "private output", timed_out=True)])
    monkeypatch.setattr("agent.verify.run_verify", lambda *_args, **_kwargs: timed_out)
    assert run_verify_command(make_args(tmp_path, exploration_run=run_id, json=True)) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    result, = store.show_run(home, run_id)["verifications"]
    assert result["scope"] == "full"
    assert result["outcome"] == "unknown"
