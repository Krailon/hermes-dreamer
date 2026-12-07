"""Behavior contracts for controlled Dream-RSI benchmark rollout."""

from contextlib import contextmanager
import json
import re

import pytest

from agent.exploration_benchmark import BenchmarkAttempt, BenchmarkRun, BenchmarkTree
from evals.dream_rsi.__main__ import main
from evals.dream_rsi.learn import learn
from evals.dream_rsi.policy import INCUMBENT, fingerprint
from evals.dream_rsi.registry import open_registry


@pytest.fixture
def workspace(tmp_path, capsys):
    root = tmp_path / "registry"

    def command(name, *options, code=0):
        result = main([name, "--workspace", str(root), *map(str, options)])
        captured = capsys.readouterr()
        assert result == code, captured.err
        if code:
            return captured.err
        return captured.out if name == "run" else json.loads(captured.out)

    return root, command


def _trees(seed, count):
    return tuple(BenchmarkTree(f"integer-arithmetic-v1/{seed}/{index}", "exact-integer-v1", (
        BenchmarkAttempt("a", None, "start", "pass", 2, 1, 15, refinable=False),
        BenchmarkAttempt("b", None, "start", "fail", 2, 1, 15, refinable=False),
    )) for index in range(count))


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    def create(*, count=20, alternate=False):
        rules = [{"action": "stop", "has_pass": True}]
        if alternate:
            rules.append({"action": "start"})
        policy = {"schema_version": 1, "rules": rules}
        monkeypatch.setattr("evals.dream_rsi.learn._ask_auxiliary", lambda _: json.dumps([policy]))
        train = BenchmarkRun("train", 1, count, _trees(1, count))
        holdout = BenchmarkRun("holdout", 2, count, _trees(2, count))
        report = learn(train, holdout)
        for name, data in (("train", train.to_dict()), ("holdout", holdout.to_dict()), ("report", report)):
            (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        args = ["--policy", tmp_path / "report.json", "--train", tmp_path / "train.json",
                "--holdout", tmp_path / "holdout.json"]
        return report["selected_policy_hash"], args

    return create


class ScriptedProvider:
    def __init__(self):
        self.calls = []
        self.resolutions = []
        self.interrupt_at = None
        self.fail_after = None
        self.unknown_after = None
        self.on_attempt = None

    def resolve(self, provider, model):
        self.resolutions.append((provider, model))
        return {"provider": provider or "scripted", "model": model or "test", "api_key": "private-provider-key"}

    @contextmanager
    def runner(self, route):
        assert route["api_key"] == "private-provider-key"
        yield self.attempt

    def attempt(self, prompt):
        count = len(self.calls)
        if count == self.interrupt_at:
            raise KeyboardInterrupt
        self.calls.append(prompt)
        if self.on_attempt is not None:
            self.on_attempt()
        left, right, offset, *_ = map(int, re.findall(r"\((-?\d+)\)", prompt))
        if self.unknown_after is not None and count >= self.unknown_after:
            return {"completed": False, "final_response": "private-unverified-answer"}
        wrong = self.fail_after is not None and count >= self.fail_after
        return {"completed": True, "final_response": str(left * right + offset + wrong), "api_calls": 1, "total_tokens": 15}


@pytest.fixture
def provider(monkeypatch):
    scripted = ScriptedProvider()
    for module in ("live", "deployment"):
        monkeypatch.setattr(f"evals.dream_rsi.{module}.resolve_benchmark_route", scripted.resolve)
        monkeypatch.setattr(f"evals.dream_rsi.{module}.benchmark_runner", scripted.runner)
    return scripted


def _stage(command, artifacts, *, seed=3, alternate=False):
    candidate, args = artifacts(alternate=alternate)
    summary = command("stage", *args, "--seed", seed)
    assert summary["candidate"] == candidate
    return candidate, summary["candidate_slots"]


def _promoted(command, artifacts):
    candidate, _ = _stage(command, artifacts)
    command("shadow", "--candidate", candidate)
    assert command("canary", "--candidate", candidate)["passed"]
    command("promote", "--candidate", candidate)
    command("configure", "--enabled", "on")
    return candidate


def test_rollout_resumes_and_disables_then_rolls_back_on_verified_loss(workspace, artifacts, provider, tmp_path):
    root, command = workspace
    candidate, slots = _stage(command, artifacts)
    expected_slots = sorted(sorted(range(100), key=lambda index: fingerprint(f"integer-arithmetic-v1/3/{index}"))[:10])
    assert slots == expected_slots
    assert command("status")["effective"] == INCUMBENT.digest
    assert "before promoting" in command("promote", "--candidate", candidate, code=1)
    assert "before canary" in command("canary", "--candidate", candidate, code=1)
    shadow = command("shadow", "--candidate", candidate)
    assert shadow["agreed"] == shadow["disagreed"] == 20
    assert provider.resolutions == []

    provider.interrupt_at = 4
    command("canary", "--candidate", candidate, code=130)
    assert command("status")["campaigns"][0]["completed_arms"] == 1
    provider.interrupt_at = None
    assert "same provider route" in command("canary", "--candidate", candidate, "--model", "other", code=1)
    assert len(provider.calls) == 4
    canary = command("canary", "--candidate", candidate)
    assert canary["passed"]
    assert canary["evidence"]["paired"]["jointly_scored"] == 10
    assert len(provider.calls) == 410
    assert command("status")["campaigns"][0]["completed_arms"] == 110
    assert command("canary", "--candidate", candidate) == canary
    assert len(provider.calls) == 410
    assert b"private-provider-key" not in (root / "registry.sqlite3").read_bytes()

    assert command("promote", "--candidate", candidate) == {"active": candidate, "enabled": False}
    command("configure", "--enabled", "on")
    active = tmp_path / "active.json"
    command("run", "--seed", 4, "--output", active)
    live = json.loads(active.read_text(encoding="utf-8"))
    assert live["execution"]["policy_hash"] == candidate
    assert len(live["trees"][0]["attempts"]) == 1
    command("configure", "--enabled", "off")
    disabled = tmp_path / "disabled.json"
    command("run", "--seed", 4, "--budget", 2, "--output", disabled)
    baseline = json.loads(disabled.read_text(encoding="utf-8"))
    assert "execution" not in baseline
    assert len(baseline["trees"][0]["attempts"]) == 2

    command("configure", "--enabled", "on")
    provider.unknown_after = len(provider.calls) + 4
    assert command("monitor", "--seed", 5)["outcomes"] == {"inconclusive": 1}
    assert command("status")["active"] == candidate
    provider.unknown_after = None
    provider.fail_after = len(provider.calls) + 4
    monitor = command("monitor", "--seed", 6, "--tasks", 2)
    assert monitor == {"outcomes": {"regression": 1}, "active": INCUMBENT.digest}
    status = command("status")
    assert status["previous"] is None
    assert status["audit"][-1]["event"] == "automatic_rollback"


def test_unknown_canary_evidence_blocks_promotion(workspace, artifacts, provider):
    _, command = workspace
    candidate, _ = _stage(command, artifacts)
    command("shadow", "--candidate", candidate)
    provider.unknown_after = 400
    assert command("canary", "--candidate", candidate)["passed"] is False
    assert "at least 10 pairs" in command("promote", "--candidate", candidate, code=1)
    assert command("status")["active"] == INCUMBENT.digest


def test_stale_promotion_and_monitoring_evidence_cannot_change_activation(workspace, artifacts, provider):
    root, command = workspace
    alternate, _ = _stage(command, artifacts, seed=7, alternate=True)
    candidate = _promoted(command, artifacts)
    assert "current incumbent" in command("promote", "--candidate", alternate, code=1)

    def roll_back():
        provider.on_attempt = None
        assert command("rollback")["active"] == INCUMBENT.digest

    provider.on_attempt = roll_back
    assert "monitored policy changed" in command("monitor", "--seed", 9, code=1)
    final = command("status")
    assert final["active"] == INCUMBENT.digest
    assert final["audit"][-1]["event"] == "rolled_back"
    assert final["audit"][-1]["details"]["rolled_back"] == candidate
    with open_registry(root) as first, open_registry(root) as second, first.execution_lock():
        with pytest.raises(ValueError, match="already owns"):
            with second.execution_lock():
                pytest.fail("Acquired an occupied benchmark lock")


def test_staging_rejects_altered_overlapping_and_insufficient_evidence(workspace, artifacts, provider):
    _, command = workspace
    _, args = artifacts(count=19)
    assert "at least 20 pairs" in command("stage", *args, "--seed", 3, code=1)
    _, args = artifacts()
    assert "disjoint from training and holdout" in command("stage", *args, "--seed", 1, code=1)
    train = args[3]
    altered = json.loads(train.read_text(encoding="utf-8"))
    altered["trees"][0]["attempts"][0]["elapsed_ms"] += 1
    train.write_text(json.dumps(altered), encoding="utf-8")
    assert "training collection fingerprint" in command("stage", *args, "--seed", 3, code=1)
    assert not provider.resolutions
