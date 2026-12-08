"""Ordinary retry promotion requires explicit authorization and paired evidence."""

from contextlib import closing
import json

import pytest

from agent import exploration_store as captures
from hermes_cli import exploration_deploy as rollout
from hermes_constants import get_hermes_home
from tests.agent.test_exploration_capture import _agent
from tests.hermes_cli.test_exploration_runtime_deployment import _deploy, deployment_fixture
from tests.hermes_cli.test_exploration_runtime_learning import _json


__all__ = ["deployment_fixture"]  # fixture imported from the deployment tests


def _cycle_args(tmp_path, cycle_id, primary, *, train=None, holdout=None):
    return ["cycle", "--id", cycle_id, "--train", train or tmp_path / "train.json",
            "--holdout", holdout or tmp_path / "holdout.json", "--canary-tasks", primary]


def _fresh_capture(tmp_path, prompt, outcome):
    with closing(_agent(tmp_path)) as agent:
        agent.run_conversation(prompt)
    home = get_hermes_home()
    run_id = captures.list_runs(home)[0]["id"]
    captures.attach_verification(home, run_id, tmp_path, scope="full", outcome=outcome)
    return run_id


def test_two_cycles_promote_and_resume_only_with_fresh_authorization(tmp_path, monkeypatch, capsys, deployment_fixture):
    _, manifest, calls = deployment_fixture
    args = _cycle_args(tmp_path, "first", manifest("save-canary", filename="canary.json"))
    confirm = manifest("save-confirm-a", "save-confirm-b", filename="confirmation.json")
    auto_args = ["--auto-promote", "--confirmation-tasks", confirm]
    waiting = _deploy(capsys, *args)
    assert waiting["status"] == "awaiting_promotion" and waiting["confirmation"] is None
    assert _deploy(capsys, "status")["active"] is None

    mismatched = json.loads(confirm.read_text(encoding="utf-8"))
    mismatched["budgets"] = {"verify_seconds": 10}
    wrong_budget = _json(tmp_path / "wrong-budget.json", mismatched)
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", wrong_budget)
    assert "canary's route, image and budgets" in capsys.readouterr().err
    assert calls["save-confirm-a"] == 0

    run_trial = rollout.run_trial

    def interrupt_after_pair(*call_args, on_pair, **kwargs):
        def checkpoint(pair):
            on_pair(pair)
            raise KeyboardInterrupt
        return run_trial(*call_args, **kwargs, on_pair=checkpoint)

    with monkeypatch.context() as scoped:
        scoped.setattr(rollout, "run_trial", interrupt_after_pair)
        with pytest.raises(SystemExit, match="130"):
            _deploy(capsys, *args, *auto_args)

    saved_calls = calls.copy()
    assert saved_calls["save-confirm-a"] > 0 and saved_calls["save-confirm-b"] == 0
    waiting = _deploy(capsys, *args)
    assert waiting["status"] == "awaiting_promotion" and waiting["confirmation"]["completed_pairs"] == 1
    assert _deploy(capsys, "status")["active"] is None and calls == saved_calls
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *args, "--auto-promote")
    assert "for this invocation" in capsys.readouterr().err

    promoted = _deploy(capsys, *args, *auto_args)
    assert (promoted["status"], promoted["promotion"]) == ("promoted", "automatic")
    assert calls["save-confirm-a"] == saved_calls["save-confirm-a"] and calls["save-confirm-b"] > 0
    saved_calls = calls.copy()
    assert _deploy(capsys, *args) == promoted and calls == saved_calls

    newer = _fresh_capture(tmp_path, "ordinary-after-first", "fail")
    assert calls["ordinary-after-first"] == 2
    training = _json(tmp_path / "current-training.json", [newer])
    args = _cycle_args(tmp_path, "second", manifest("save-second-canary", filename="second-canary.json"), train=training)
    confirm = manifest("save-second-confirmation", filename="second-confirmation.json")
    second = _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", confirm)
    assert second["status"] == "promoted" and second["incumbent"] == promoted["candidate"]
    status = _deploy(capsys, "status")
    assert status["active"]["policy"]["max_attempts"] == 1
    assert [entry["event"] for entry in status["audit"]].count("automatically_promoted") == 2
    assert {item["id"] for item in status["cycles"]} == {"first", "second"}
    _fresh_capture(tmp_path, "ordinary-after-second", "fail")
    assert calls["ordinary-after-second"] == 1
    restored = _deploy(capsys, "rollback")
    assert restored["active"]["id"] == promoted["candidate"]


@pytest.mark.parametrize(("prompt", "verifier", "reason"), [
    ("regression-confirmation", "test -f done", "verified_pass_regression"),
    ("unknown-confirmation", "unavailable-verifier", "confirmation_failed"),
    ("flat", "test -f done", "confirmation_failed"),
])
def test_confirmation_requires_verified_savings(tmp_path, capsys, deployment_fixture, prompt, verifier, reason):
    _, manifest, _ = deployment_fixture
    args = _cycle_args(tmp_path, "gated", manifest("save-primary", filename="primary.json"))
    confirmation = manifest(prompt, verifier=verifier, filename="confirmation.json")
    result = _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", confirmation)
    assert result["reason"] == reason
    assert _deploy(capsys, "status")["active"] is None
    if reason == "verified_pass_regression":
        assert result["status"] == "rejected"
        with pytest.raises(SystemExit, match="1"):
            _deploy(capsys, "promote", "--candidate", result["candidate"])
        assert "lost a verified incumbent pass" in capsys.readouterr().err
    else:
        assert result["status"] == "awaiting_promotion"
        if verifier == "unavailable-verifier":
            assert result["confirmation"]["unknown_pairs"] == [prompt]
        else:
            assert result["confirmation"]["candidate_requests"] == result["confirmation"]["baseline_requests"]
        _deploy(capsys, "promote", "--candidate", result["candidate"])
        assert _deploy(capsys, *args)["promotion"] == "manual"


def test_cycle_rejects_reuse_and_changed_incumbent(tmp_path, capsys, deployment_fixture):
    _, manifest, calls = deployment_fixture
    primary = manifest("save-original", filename="primary.json")
    args = _cycle_args(tmp_path, "pinned", primary)
    renamed = json.loads(primary.read_text(encoding="utf-8"))
    renamed["tasks"][0]["id"] = "same-task-renamed"
    duplicate = _json(tmp_path / "renamed.json", renamed)
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", duplicate)
    assert "must be disjoint" in capsys.readouterr().err and calls["save-original"] == 0

    _deploy(capsys, *args)
    original_calls = calls.copy()
    reused = _cycle_args(tmp_path, "reused", duplicate)
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *reused)
    assert "must be fresh" in capsys.readouterr().err and calls == original_calls
    changed = _cycle_args(tmp_path, "pinned", manifest("save-other", filename="changed.json"))
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *changed)
    assert "original capture cohorts and trial manifests" in capsys.readouterr().err

    _deploy(capsys, "disable")
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, *args)
    assert "incumbent revision changed" in capsys.readouterr().err and calls == original_calls


def test_auto_gate_checks_holdout_passes_and_one_attempt_reduction(tmp_path, capsys, deployment_fixture):
    _, manifest, calls = deployment_fixture
    divergent = _fresh_capture(tmp_path, "verified-retry", "pass")
    ids = json.loads((tmp_path / "holdout.json").read_text(encoding="utf-8"))
    review = _json(tmp_path / "review-holdout.json", [*ids, divergent])
    args = _cycle_args(tmp_path, "holdout-review", manifest("save-holdout-canary", filename="holdout-canary.json"), holdout=review)
    confirmation = manifest("save-unused", filename="confirmation.json")
    result = _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", confirmation)
    assert result["reason"] == "holdout_requires_supported_unchanged_verified_passes"
    assert calls["save-unused"] == 0

    (get_hermes_home() / "config.yaml").write_text(
        "model: {streaming: false}\nagent: {api_max_retries: 4, auto_recovery_cycles: 0}\n", encoding="utf-8",
    )
    args = _cycle_args(tmp_path, "wide-reduction", manifest("save-wide-canary", filename="wide-canary.json"))
    result = _deploy(capsys, *args, "--auto-promote", "--confirmation-tasks", confirmation)
    assert result["reason"] == "retry_ceiling_must_drop_by_one"
    assert _deploy(capsys, "status")["active"] is None and calls["save-unused"] == 0
