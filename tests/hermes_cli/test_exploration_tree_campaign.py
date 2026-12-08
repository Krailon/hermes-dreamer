"""Repository campaigns redeploy verified policies and reuse their live discoveries."""

import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from hermes_cli.env_loader import load_hermes_dotenv
from hermes_cli.exploration_tree_replay import RecordedTree, replay_tree
from hermes_constants import get_hermes_home
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.hermes_cli.test_exploration_runtime_learning import _command, _json
from tests.hermes_cli.test_exploration_tree_learning import _STOP_PASS, _policy, _script
from tests.hermes_cli.test_exploration_tree_replay import _tree


_IMAGE = os.getenv("HERMES_TEST_DOCKER_IMAGE")
_FIRST = _policy(_STOP_PASS)
_SECOND = _policy(_STOP_PASS, {"action": "refine", "parent_outcome": "fail"})
_COHORTS = {"train": [1], "holdout-1": [2], "trial-1": [3], "holdout-2": [4], "trial-2": [5], "final": [6, 7]}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _campaign(folder, *, pinned_repo=False):
    if pinned_repo:
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
    manifests = {}
    for cohort, tasks in _COHORTS.items():
        records = []
        for index in tasks:
            commit = f"{index:040x}"
            if pinned_repo:
                commit = _commit(folder, index)
            records.append({"id": f"task-{index}", "repository": ".", "commit": commit,
                            "prompt": "Write the correct answer to answer.txt.",
                            "verifier": f'test "$(cat answer.txt)" = expected-{index}'})
        manifests[cohort] = _json(folder / f"{cohort}.json", {
            "version": 1, "provider": "custom", "model": MODEL_ID,
            "image": _IMAGE or "sha256:" + "a" * 64, "tasks": records,
        }).name
    return _json(folder / "campaign.json", {
        "version": 1, "branches": 2, "refinements": 1, "budgets": [2, 4],
        "train": manifests["train"], "final": manifests["final"], "rounds": [
            {"holdout": manifests[f"holdout-{index}"], "trial": manifests[f"trial-{index}"]} for index in (1, 2)
        ],
    })


def _commit(folder, index):
    (folder / "seed.txt").write_text(f"expected-{index}\n", encoding="utf-8")
    git = ["git", "-C", str(folder)]
    subprocess.run([*git, "add", "seed.txt"], check=True)
    subprocess.run([*git, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "commit", "-qm", f"Task {index}"], check=True)
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def _cycle(manifest, workspace):
    _command("cycle-tree", "--manifest", manifest, "--workspace", workspace)
    return _read(workspace / "report.json")


def _answer(request):
    if any(message["role"] == "tool" for message in request["body"]["messages"]):
        return Text("Fixture attempt finished.")
    return ToolCall("exploration_terminal", {"command": (
        "if test -f draft; then cat seed.txt > answer.txt; "
        "else touch draft && echo wrong > answer.txt; fi"
    )})


@pytest.mark.skipif(not _IMAGE, reason="requires a local pinned Docker image and live daemon")
def test_cycle_tree_redeploys_twice_and_evaluates_fresh_tasks_in_docker(tmp_path, monkeypatch):
    manifest = _campaign(tmp_path, pinned_repo=True)
    workspace = tmp_path / "run"
    responses = iter(Text(json.dumps(policies)) for policies in ([_FIRST], [], [_SECOND], []))
    key = "fixture-loopback-key"
    with FakeLLMServer(_answer) as runner, FakeLLMServer(
        aux=lambda _request: next(responses), api_key=key,
    ) as proposer:
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setenv("DREAM_RSI_CAMPAIGN_TEST_API_KEY", key)
        write_hermes_home(get_hermes_home(), runner.base_url, api_key=key, extra_config=(
            "auxiliary:\n  dream_rsi:\n    provider: custom\n    model: repo-search-proposer\n"
            f"    base_url: {proposer.base_url}\n    key_env: DREAM_RSI_CAMPAIGN_TEST_API_KEY\n"
        ))
        load_hermes_dotenv()
        report = _cycle(manifest, workspace)

    assert report["status"] == "completed" and report["active_policy"] == _SECOND
    assert len(runner.requests) == 104 and len(proposer.requests) == 4
    first, second = report["rounds"]
    assert second["incumbent_hash"] == first["selected_hash"] != first["incumbent_hash"]
    assert report["active_policy_hash"] == second["selected_hash"]
    for round_, expected in ((first, (12, 10)), (second, (10, 8))):
        assert _request_totals(round_["live"]) == expected
        assert round_["live"]["unknown_arms"] == 0

    next_training = _read(workspace / second["training_pool"])
    assert len(next_training) == 3 and set(first["added_trees"]) <= set(next_training)
    learning = _read(workspace / second["learning_report"])
    assert learning["cohort_fingerprints"]["train"] == first["next_pool_fingerprint"]
    paths = _read(workspace / report["replay_pool"])
    assert len(paths) == 5 and set(second["added_trees"]) <= set(paths)
    assert {_read(workspace / path)["task_id"] for path in paths} == {"task-1", "task-3", "task-5"}
    proposal_inputs = [request["body"]["messages"] for request in proposer.requests]
    assert [len(json.loads(messages[1]["content"])["training_sample"]) for messages in proposal_inputs] == [1, 1, 3, 3]
    assert all("task-" not in str(messages) and "expected-" not in str(messages) for messages in proposal_inputs)

    final = report["final"]
    assert _request_totals(final) == (24, 16)
    assert final["unknown_arms"] == 0
    assert final["paired"]["verified_losses"] == 0 and final["paired"]["verified_wins"] == 2
    assert {pair["task_id"] for pair in final["pairs"]} == {"task-6", "task-7"}
    assert {pair["order"][0] for pair in final["pairs"]} == {"incumbent", "candidate"}
    for row in final["budgets"]:
        for arm in ("incumbent", "candidate"):
            assert row[arm]["coverage"]["fraction"] == 1
            assert row[arm]["costs"]["summed_attempt_elapsed_ms"]["known_sum"] > 0
    with pytest.raises(SystemExit, match="1"):
        _cycle(manifest, workspace)
    assert _read(workspace / "report.json") == report


def _request_totals(evidence):
    return tuple(sum(row[arm]["costs"]["root_harness_requests"]["known_sum"] for row in evidence["budgets"])
                 for arm in ("incumbent", "candidate"))


@pytest.mark.parametrize(("field", "message"), [
    ("task_id", "must be disjoint"),
    ("same_task", "must be disjoint"),
    ("model", "must share"),
    ("one_final", "at least two final"),
    ("budgets", "including the maximum"),
])
def test_campaign_rejects_invalid_cohorts_before_opening_docker(tmp_path, monkeypatch, capsys, field, message):
    manifest = _campaign(tmp_path)
    final_path = tmp_path / "final.json"
    final = _read(final_path)
    task = final["tasks"][0]
    seed = _read(tmp_path / "train.json")["tasks"][0]
    changes = {
        "task_id": (task, {"id": seed["id"]}),
        "same_task": (task, {key: seed[key] for key in ("commit", "verifier")}),
        "model": (final, {"model": "another-model"}),
        "one_final": (final, {"tasks": [task]}),
    }
    if field == "budgets":
        _json(manifest, {**_read(manifest), "budgets": [1, 2]})
    else:
        target, update = changes[field]
        target.update(update)
        _json(final_path, final)
    monkeypatch.setattr("hermes_cli.exploration_tree_campaign.prepare_trial",
                        lambda _manifest: pytest.fail("Invalid campaign reached Docker."))
    workspace = tmp_path / "run"
    with pytest.raises(SystemExit, match="1"):
        _cycle(manifest, workspace)
    assert message in capsys.readouterr().err
    assert not workspace.exists()


def _record_collection(manifest, output, *, budget, policy, gate, **_kwargs):
    tree = _tree()
    tree.update(run_id=output.stem, task_id=manifest.tasks[0].id)
    first, second, child, _ = tree["attempts"]
    second["verification"]["outcome"] = "fail"
    changes = {
        "verified_pass_lost": (child["verification"], {"outcome": "fail"}),
        "unsupported_replay": (tree, {"status": "interrupted"}),
        "missing_request_measurements": (first, {"root_harness_requests": None}),
        "no_request_savings": (first, {"root_harness_requests": 4}),
    }
    if output.stem.startswith("round-1-2") and gate == "unknown_live_outcome":
        second["verification"]["outcome"] = "unknown"
    if output.stem == "round-1-4-1-candidate" and gate in changes:
        record, update = changes[gate]
        record.update(update)
    result = replay_tree(RecordedTree.from_dict(tree), policy, budget=budget)
    tree["budget"]["attempt_limit"] = budget
    tree["decisions"] = result["decisions"]
    tree["attempts"] = [attempt for attempt in tree["attempts"] if attempt["attempt_id"] in result["attempt_ids"]]
    _json(output, tree)
    return tree


@pytest.mark.parametrize("gate", ["verified_pass_lost", "unknown_live_outcome", "unsupported_replay",
                                 "missing_request_measurements", "no_request_savings"])
def test_failed_live_gate_keeps_incumbent_and_archives_trial(tmp_path, monkeypatch, gate):
    manifest = _campaign(tmp_path)
    workspace = tmp_path / "run"
    setup = SimpleNamespace(docker=SimpleNamespace(image="fixture"), identity={"provider": "custom"})
    monkeypatch.setattr("hermes_cli.exploration_tree_campaign.prepare_trial", lambda _manifest: setup)
    monkeypatch.setattr("hermes_cli.exploration_tree_campaign.collect_tree",
                        lambda *args, **kwargs: _record_collection(*args, gate=gate, **kwargs))
    calls = _script(monkeypatch, [_FIRST], [])

    with pytest.raises(SystemExit, match="1"):
        _cycle(manifest, workspace)
    report = _read(workspace / "report.json")
    assert report["status"] == "rejected" and report["reason"] == gate
    assert report["active_policy"] == _policy() and report["replay_pool"] == "pool-0.json"
    assert len(report["rounds"]) == 1 and len(calls) == 2 and "final" not in report
    assert (workspace / Path("round-1-4-1-candidate.json")).exists()
