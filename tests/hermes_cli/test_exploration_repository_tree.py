"""Repository discovery records isolated branches, refinements, and verifier outcomes."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import io
import json
import os

import pytest

from hermes_cli.exploration_trial_sandbox import CommandResult, SnapshotUnavailable, TrialDocker
from hermes_cli.exploration_trial import TrialSetup
from hermes_constants import get_hermes_home
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tests.hermes_cli.test_exploration_runtime_learning import _command, _fixture_commit, _json
from tests.hermes_cli.test_exploration_tree_learning import _STOP_PASS, _policy, _script


_IMAGE = os.getenv("HERMES_TEST_DOCKER_IMAGE")
_PROMPT = "Write the fixture's expected answer to answer.txt."
_VERIFIER = ("touch verifier-scratch; if test -f missing-prerequisite; then exec /missing-fixture-helper; fi; "
             "test -f answer.txt && test \"$(cat answer.txt)\" = expected")


def _manifest(tmp_path, image=None):
    commit = _fixture_commit(tmp_path / "repo")
    return _json(tmp_path / "tasks.json", {"version": 1, "provider": "custom", "model": "scripted-tree-model",
                 "image": image or "sha256:" + "a" * 64, "tasks": [{"id": "tree-fixture", "repository": "repo",
                 "commit": commit, "prompt": _PROMPT, "verifier": _VERIFIER}]}), commit


class _WorkspaceDouble:
    image = "sha256:" + "b" * 64

    def __init__(self, oversized=False):
        self.oversized = oversized
        self.open_count = 0
        self.exports = 0
        self.scratch = None

    @contextmanager
    def workspace(self):
        self.open_count += 1
        try:
            yield {}
        finally:
            self.open_count -= 1

    def seed(self, workspace, archive):
        self.scratch = archive.parent
        workspace["source"] = archive.read_bytes()

    def snapshot(self, _workspace, archive):
        self.exports += 1
        data = f"snapshot-{self.exports}".encode()
        archive.write_bytes(data)
        if self.oversized and self.exports == 1:
            raise SnapshotUnavailable("too large", reason="snapshot_too_large")
        return sha256(data).hexdigest()

    def run(self, _workspace, command, **_kwargs):
        assert command == _VERIFIER
        return CommandResult(0)


def _patch_runner(monkeypatch, docker, *, interrupt_at=None):
    calls = []

    def run_agent(task, _setup, _workspace, _manifest, _policy, _comparator, home):
        calls.append(task.prompt)
        if len(calls) == interrupt_at:
            raise KeyboardInterrupt
        return {"root_harness_requests": 2, "tokens": 100, "turn_elapsed_ms": 8}

    monkeypatch.setattr("hermes_cli.exploration_tree._run_agent", run_agent)
    monkeypatch.setattr("hermes_cli.exploration_tree.prepare_trial",
                        lambda _manifest: TrialSetup(docker, {}, {"provider": "custom"}, {}, False))
    return calls


def test_snapshot_failure_retires_only_its_own_branch(tmp_path, monkeypatch):
    manifest, commit = _manifest(tmp_path)
    output = tmp_path / "tree.json"
    docker = _WorkspaceDouble(oversized=True)
    calls = _patch_runner(monkeypatch, docker)

    _command("collect-tree", "--tasks", manifest, "--output", output)

    tree = json.loads(output.read_text(encoding="utf-8"))
    assert tree["version"] == 1 and tree["kind"] == "repository-discovery-tree"
    assert tree["status"] == "completed" and tree["commit"] == commit
    assert tree["budget"]["max_attempts"] == 4
    first, second, child = tree["attempts"]
    assert first["artifact_error"] == "snapshot_too_large" and first["output_digest"] is None
    assert first["verification"] == {"outcome": "unknown", "exit_code": None, "elapsed_ms": None}
    assert first["input_digest"] == second["input_digest"] == tree["base_digest"]
    assert child["parent_id"] == second["attempt_id"] and child["input_digest"] == second["output_digest"]
    assert child["root_harness_requests"] == 2 and child["tokens"] == 100 and child["turn_elapsed_ms"] == 8
    assert [decision["selected"]["kind"] for decision in tree["decisions"]] == ["start", "start", "refine", "stop"]
    assert all(decision["selected"] in decision["available"] for decision in tree["decisions"])
    assert calls[:2] == [_PROMPT, _PROMPT] and "verifier outcome was pass" in calls[2]
    assert docker.open_count == 0 and not docker.scratch.exists()


def test_interrupted_collection_checkpoints_completed_attempts(tmp_path, monkeypatch):
    manifest, _ = _manifest(tmp_path)
    output = tmp_path / "tree.json"
    docker = _WorkspaceDouble()
    _patch_runner(monkeypatch, docker, interrupt_at=2)

    with pytest.raises(SystemExit, match="130"):
        _command("collect-tree", "--tasks", manifest, "--output", output, "--branches", 2, "--refinements", 0)

    tree = json.loads(output.read_text(encoding="utf-8"))
    assert tree["status"] == "interrupted" and tree["budget"]["max_attempts"] == 2
    first, = tree["attempts"]
    assert first["verification"]["outcome"] == "pass"
    assert [decision["selected"]["kind"] for decision in tree["decisions"]] == ["start", "start"]
    assert docker.open_count == 0 and not docker.scratch.exists()


def test_collection_branch_and_refinement_bounds(tmp_path, monkeypatch):
    manifest, _ = _manifest(tmp_path)
    output = tmp_path / "tree.json"
    docker = _WorkspaceDouble()
    calls = _patch_runner(monkeypatch, docker)
    with pytest.raises(SystemExit, match="2"):
        _command("collect-tree", "--tasks", manifest, "--output", output, "--branches", 5)
    with pytest.raises(SystemExit, match="2"):
        _command("collect-tree", "--tasks", manifest, "--output", output, "--refinements", -1)
    assert not calls and not output.exists()

    _command("collect-tree", "--tasks", manifest, "--output", output, "--branches", 4, "--refinements", 2)
    tree = json.loads(output.read_text(encoding="utf-8"))
    assert tree["budget"]["max_attempts"] == len(tree["attempts"]) == len(calls) == 12
    assert [attempt["branch_id"] for attempt in tree["attempts"]] == [1, 2, 3, 4] * 3


def test_serial_plan_controls_collection_and_offline_replay(tmp_path, monkeypatch, capsys):
    manifest, _ = _manifest(tmp_path)
    output = tmp_path / "tree.json"
    docker = _WorkspaceDouble()
    calls = _patch_runner(monkeypatch, docker)
    start, child = "branch-2-attempt-0", "branch-2-attempt-1"
    parallel = _json(tmp_path / "parallel.json", {"version": 1, "steps": [
        {"kind": "run", "attempt_ids": [start, "branch-1-attempt-0"]},
    ]})
    with pytest.raises(SystemExit, match="1"):
        _command("collect-tree", "--tasks", manifest, "--output", output, "--policy", parallel)
    assert "one attempt per step" in capsys.readouterr().err
    assert not calls and docker.scratch is None and not output.exists()

    serial = _json(tmp_path / "serial.json", {"version": 1, "steps": [
        {"kind": "run", "attempt_ids": [start]}, {"kind": "run", "attempt_ids": [child]}, {"kind": "stop"},
    ]})
    _command("collect-tree", "--tasks", manifest, "--output", output, "--policy", serial)
    tree = json.loads(output.read_text(encoding="utf-8"))
    assert [attempt["attempt_id"] for attempt in tree["attempts"]] == [start, child]
    assert tree["decisions"][-1]["available"][0]["attempt_id"] == "branch-1-attempt-0"
    for args in ([], ["--policy", serial]):
        _command("replay-tree", "--tree", output, *args)
        replay = json.loads(capsys.readouterr().out)
        assert replay["status"] == "completed" and replay["attempt_ids"] == [start, child]
        assert replay["decisions"] == tree["decisions"]
    assert len(calls) == 2


def test_snapshot_byte_limit_cuts_off_the_export(tmp_path, monkeypatch):
    class Process:
        stdout = io.BytesIO(b"a\0\xffcdefgh\0ijk")
        returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.stdout.close()

        def poll(self):
            return self.returncode

        def wait(self, *, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    process = Process()
    monkeypatch.setattr("hermes_cli.exploration_trial_sandbox.MAX_SNAPSHOT_BYTES", 10)
    monkeypatch.setattr("hermes_cli.exploration_trial_sandbox.subprocess.Popen", lambda *_a, **_kw: process)
    docker = TrialDocker.__new__(TrialDocker)
    docker.executable = "docker"
    archive = tmp_path / "excess.tar"
    with pytest.raises(SnapshotUnavailable, match="limit") as exc:
        docker._stream_snapshot("ignored", archive)
    assert exc.value.reason == "snapshot_too_large" and process.returncode == -9
    assert archive.stat().st_size <= 10


@pytest.mark.skipif(not _IMAGE, reason="requires a real Docker daemon and local image")
def test_collect_tree_verifies_isolated_repository_branches_in_docker(tmp_path, monkeypatch, capsys):
    manifest, _ = _manifest(tmp_path, _IMAGE)
    output = tmp_path / "tree.json"
    (get_hermes_home() / "config.yaml").write_text("model: {streaming: false}\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_kwargs: {
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_mode": "chat_completions",
        "api_key": "private-tree-key",
    })
    binary = sha256(b"\0\xff\n").hexdigest()
    commands = [
        "test -f initial.txt && test ! -e dirty.txt && test ! -e parent.bin && "
        "printf '\\000\\377\\n' > parent.bin && printf 'wrong\\n' > answer.txt",
        "test -f initial.txt && test ! -e parent.bin && test ! -e answer.txt && touch missing-prerequisite",
        f"test ! -e verifier-scratch && test ! -e missing-prerequisite && "
        f"echo '{binary}  parent.bin' | sha256sum -c && printf 'expected\\n' > answer.txt",
        "test ! -e verifier-scratch && test -f missing-prerequisite && test ! -e parent.bin && "
        "rm missing-prerequisite && printf 'wrong\\n' > answer.txt",
    ]
    prompts = []
    tool_exits = []
    counts = Counter()

    def scripted(agent, request):
        counts[agent.session_id] += 1
        if counts[agent.session_id] == 1:
            prompts.append(next(message["content"] for message in request["messages"] if message["role"] == "user"))
            return _mock_response(finish_reason="tool_calls", tool_calls=[
                _mock_tool_call("exploration_terminal", json.dumps({"command": commands[len(prompts) - 1]})),
            ])
        tool_exits.append(json.loads(next(message["content"] for message in reversed(request["messages"])
                                          if message["role"] == "tool")))
        return _mock_response(content="Fixture attempt finished.")

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    _command("collect-tree", "--tasks", manifest, "--output", output)

    assert len(tool_exits) == 4 and [result.get("returncode") for result in tool_exits] == [0, 0, 0, 0], tool_exits
    assert len(counts) == 4 and prompts[:2] == [_PROMPT, _PROMPT]
    assert "verifier outcome was fail" in prompts[2] and "verifier outcome was unknown" in prompts[3]
    raw = output.read_text(encoding="utf-8")
    assert all(secret not in raw for secret in ("private-tree-key", _PROMPT, _VERIFIER, str(tmp_path)))
    tree = json.loads(raw)
    roots, children = tree["attempts"][:2], tree["attempts"][2:]
    assert tree["status"] == "completed"
    assert tree["verifier_digest"] == sha256(_VERIFIER.encode()).hexdigest()
    assert [item["verification"]["outcome"] for item in tree["attempts"]] == ["fail", "unknown", "pass", "fail"]
    assert [item["verification"]["exit_code"] for item in tree["attempts"]] == [1, 127, 0, 1]
    assert [item["input_digest"] for item in roots] == [tree["base_digest"]] * 2
    assert roots[0]["output_digest"] != roots[1]["output_digest"]
    assert [item["parent_id"] for item in children] == [item["attempt_id"] for item in roots]
    assert [item["input_digest"] for item in children] == [item["output_digest"] for item in roots]
    assert [item["root_harness_requests"] for item in tree["attempts"]] == [2, 2, 2, 2]

    def forbid_execution(*_args, **_kwargs):
        pytest.fail("Offline replay attempted to launch a model, container, or verifier.")

    monkeypatch.setattr(TrialDocker, "_control", forbid_execution)
    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", forbid_execution)
    capsys.readouterr()
    _command("replay-tree", "--tree", output)
    recorded = json.loads(capsys.readouterr().out)
    assert recorded["decisions"] == tree["decisions"] and recorded["outcome"] == "pass"

    reordered = [roots[1]["attempt_id"], roots[0]["attempt_id"], children[0]["attempt_id"]]
    policy = _json(tmp_path / "grouped.json", {"version": 1, "steps": [
        {"kind": "run", "attempt_ids": reordered[:2]}, {"kind": "run", "attempt_ids": reordered[2:]}, {"kind": "stop"},
    ]})
    _command("replay-tree", "--tree", output, "--policy", policy, "--budget", 3)
    alternative = json.loads(capsys.readouterr().out)
    assert alternative["attempt_ids"] == reordered and alternative["outcome"] == "pass"
    assert alternative["costs"]["root_harness_requests"] == {"known_sum": 6, "missing_attempts": 0}


@pytest.mark.skipif(not _IMAGE, reason="requires a real Docker daemon and local image")
def test_learn_tree_improves_search_on_separate_docker_verified_tasks(tmp_path, monkeypatch):
    (get_hermes_home() / "config.yaml").write_text("model: {streaming: false}\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_kwargs: {
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_mode": "chat_completions",
        "api_key": "fixture-key",
    })
    counts = Counter()
    commands = iter(
        f"printf '%s\\n' '{answer}' > answer.txt"
        for target in ("training-answer", "evaluation-answer")
        for answer in ("wrong", "wrong", target, "wrong")
    )

    def scripted(agent, _request):
        counts[agent.session_id] += 1
        if counts[agent.session_id] == 1:
            return _mock_response(finish_reason="tool_calls", tool_calls=[
                _mock_tool_call("exploration_terminal", json.dumps({"command": next(commands)})),
            ])
        return _mock_response(content="Fixture attempt finished.")

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    manifests = []
    for cohort, target in (("train", "training-answer"), ("holdout", "evaluation-answer")):
        folder = tmp_path / cohort
        folder.mkdir()
        tasks, _ = _manifest(folder, _IMAGE)
        manifest = json.loads(tasks.read_text(encoding="utf-8"))
        manifest["tasks"][0].update(id=f"docker-{cohort}", prompt=f"Write {target} to answer.txt.",
                                     verifier=f'test "$(cat answer.txt)" = {target}')
        _json(tasks, manifest)
        _command("collect-tree", "--tasks", tasks, "--output", folder / "tree.json")
        manifests.append(_json(folder / "manifest.json", ["tree.json"]))
    assert list(counts.values()) == [2] * 8

    def forbid_execution(*_args, **_kwargs):
        pytest.fail("Offline learning attempted to rerun a recorded attempt or its verifier.")

    monkeypatch.setattr(TrialDocker, "_control", forbid_execution)
    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", forbid_execution)
    candidate = _policy(_STOP_PASS, {"action": "refine", "parent_outcome": "fail"})
    calls = _script(monkeypatch, [_policy(_STOP_PASS)], [candidate])
    output = tmp_path / "learning.json"
    _command("learn-tree", "--train", manifests[0], "--holdout", manifests[1], "--output", output,
             "--budget", 1, "--budget", 2, "--budget", 4)

    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert report["selected_policy"] == candidate and report["selection_reason"] == "holdout_improvement"
    evidence = report["holdout"]
    assert evidence["paired"] == {"supported_pairs": 3, "changed_decisions": 2, "verified_wins": 1,
                                  "verified_losses": 0, "newly_unknown": 0, "requests_saved": 4}
    rows = evidence["budgets"]
    assert [row["candidate"]["outcomes"]["pass"] for row in rows] == [0, 1, 1]
    assert all(row["candidate"]["coverage"]["fraction"] == 1 for row in rows)
