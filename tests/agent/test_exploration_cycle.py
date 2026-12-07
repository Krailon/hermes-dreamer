"""Run the benchmark improvement loop with independently verified scripted attempts."""

from contextlib import contextmanager
import json
import re

import pytest

from evals.dream_rsi.__main__ import main
from evals.dream_rsi.policy import INCUMBENT
from evals.dream_rsi.registry import open_registry


STOP_ON_PASS = {"action": "stop", "has_pass": True}
REFINE = {"action": "refine"}


class CycleProvider:
    def __init__(self):
        self.calls = 0
        self.interrupt_at = None
        self.fail_after = None
        self.route_model = "arithmetic-model"
        self.fail_starts = False
        self.proposal = [STOP_ON_PASS]
        self.learning_calls = []
        self.resolutions = 0
        self.bad_auxiliary = False

    def resolve(self, _provider, _model):
        self.resolutions += 1
        return {"provider": "scripted", "model": self.route_model, "api_key": "private-cycle-key"}

    @contextmanager
    def runner(self, route):
        assert route["api_key"] == "private-cycle-key"
        yield self.attempt

    def attempt(self, prompt):
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        self.calls += 1
        left, right, offset, *_ = map(int, re.findall(r"\((-?\d+)\)", prompt))
        fail = (self.fail_starts and "previous attempt's answer" not in prompt) or (
            self.fail_after is not None and self.calls > self.fail_after
        )
        return {"completed": True, "final_response": str(left * right + offset + fail), "api_calls": 1, "total_tokens": 5}

    def learn(self, train, *, target):
        self.learning_calls.append((target, [tree.task_id for tree in train.trees]))
        if self.bad_auxiliary:
            return "invalid auxiliary response"
        return json.dumps([{"schema_version": 1, "rules": self.proposal}])


@pytest.fixture
def bench(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    provider = CycleProvider()
    monkeypatch.setattr("evals.dream_rsi.cycle.resolve_benchmark_route", provider.resolve)
    monkeypatch.setattr("evals.dream_rsi.cycle.benchmark_runner", provider.runner)
    monkeypatch.setattr("evals.dream_rsi.learn._ask_auxiliary", provider.learn)

    def call(command, *args, code=0):
        actual = main([command, "--workspace", str(workspace), *map(str, args)])
        captured = capsys.readouterr()
        assert actual == code, captured.err
        return captured.err if code else json.loads(captured.out)

    return workspace, provider, call


def test_two_cycles_resume_and_learn_against_the_manually_promoted_policy(bench):
    workspace, provider, call = bench
    provider.interrupt_at = 4
    call("cycle", "--seed", 40, code=130)
    assert call("status")["cycles"][0]["train_completed"] == 1
    assert "original budget" in call("cycle", "--seed", 40, "--budget", 3, code=1)
    resolutions = provider.resolutions
    assert "overlap" in call("cycle", "--seed", 41, code=1)
    assert provider.resolutions == resolutions
    provider.route_model = "different"
    assert "same provider route" in call("cycle", "--seed", 40, code=1)
    assert provider.calls == 4
    provider.route_model = "arithmetic-model"

    provider.interrupt_at = 164
    call("cycle", "--seed", 40, code=130)
    status = call("status")
    assert status["cycles"][0]["status"] == "staged"
    assert status["campaigns"][0]["completed_arms"] == 1
    provider.interrupt_at = None
    first = call("cycle", "--seed", 40)
    assert first["status"] == "awaiting_promotion"
    status = call("status")
    assert status["active"] == INCUMBENT.digest
    assert status["campaigns"][0]["holdout_paired"]["attempts_saved"] == 60
    assert status["campaigns"][0]["canary"]["evidence"]["paired"]["attempts_saved"] == 30
    assert status["campaigns"][0]["canary"]["evidence"]["paired"]["verified_losses"] == 0
    assert provider.calls == 570
    assert len(provider.learning_calls) == 1
    assert call("cycle", "--seed", 40) == first
    assert provider.calls == 570

    provider.interrupt_at = 570
    call("cycle", "--seed", 43, code=130)
    call("promote", "--candidate", first["candidate"])
    assert call("cycle", "--seed", 40)["status"] == "promoted"
    assert "incumbent changed" in call("cycle", "--seed", 43, code=1)
    provider.interrupt_at = None
    provider.proposal = [STOP_ON_PASS, REFINE]
    provider.fail_starts = True

    second = call("cycle", "--seed", 46)
    assert second["status"] == "awaiting_promotion"
    assert second["incumbent"] == first["candidate"]
    assert second["history_cycles"] == ["40"]
    target, task_ids = provider.learning_calls[-1]
    assert target.incumbent.digest == first["candidate"]
    assert target.budget == 4
    assert task_ids == [f"integer-arithmetic-v1/{seed}/{index}" for seed in (46, 40) for index in range(20)]
    status = call("status")
    assert status["active"] == first["candidate"]
    assert status["campaigns"][1]["holdout_paired"]["attempts_saved"] == 20
    assert status["campaigns"][1]["canary"]["evidence"]["paired"]["attempts_saved"] == 10
    assert provider.calls == 1050
    with open_registry(workspace) as registry:
        report = registry.read()["cycles"]["46"]["report"]
    assert report["schema_version"] == 2
    assert report["incumbent_hash"] == first["candidate"]
    assert b"private-cycle-key" not in (workspace / "registry.sqlite3").read_bytes()
    call("promote", "--candidate", second["candidate"])
    assert call("cycle", "--seed", 46)["status"] == "promoted"


def test_auxiliary_failure_resumes_then_no_improvement_finishes_without_canary(bench):
    _, provider, call = bench
    provider.bad_auxiliary = True
    assert "Resume the same cycle" in call("cycle", "--seed", 40, code=1)
    assert call("status")["cycles"][0]["status"] == "learning"
    assert provider.calls == 160
    provider.bad_auxiliary = False
    provider.proposal = []
    assert call("cycle", "--seed", 40)["status"] == "no_improvement"
    assert call("status")["campaigns"] == []
    assert provider.calls == 160


def test_verified_canary_regression_rejects_cycle(bench):
    _, provider, call = bench
    provider.fail_after = 560
    result = call("cycle", "--seed", 40)
    assert result["status"] == "rejected"
    assert "lost an incumbent pass" in result["reason"]
    assert "manual approval" in call("promote", "--candidate", result["candidate"], code=1)
    assert call("status")["active"] == INCUMBENT.digest
