"""Profile search policies advance only after independent live evidence."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from agent.exploration_deployment_store import open_registry, read_active, read_active_lane
from agent.exploration_interactive import ChildBudget
from agent.iteration_budget import IterationBudget
from gateway.session_cli_turn import admit_cli_turn
from hermes_cli.env_loader import load_hermes_dotenv
from hermes_cli.exploration_task_turn import TaskRequest, run_granted
from hermes_cli.exploration_trial import TrialSetup
from persistence.core.errors import AuthorityRefusal
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.hermes_cli.test_exploration_runtime_learning import _command, _json
from tests.hermes_cli.test_exploration_tree_campaign import _commit
from tests.hermes_cli.test_exploration_tree_learning import _REVERSE, _STOP_PASS, _policy, _script
from tests.hermes_cli.test_exploration_tree_replay import _tree


_IMAGE = os.getenv("HERMES_TEST_DOCKER_IMAGE")
_REFINE = {"action": "refine", "parent_outcome": "fail"}
_FIRST = _policy(_STOP_PASS, _REFINE)
_BRANCH = _policy(_STOP_PASS, _REFINE, _REVERSE)


def test_cli_task_admission_is_bound_to_exact_user_input():
    text = str(TaskRequest("example"))
    fields = {"text": text, "exploration_cli": True, "verified_task": "example"}
    assert admit_cli_turn(fields)["cli_turn_v1"]["verified_task"] == "example"
    for changed in ({"text": "other"}, {"exploration_cli": False}, {"finite": True}, {"attachments": [{}]}):
        with pytest.raises(AuthorityRefusal, match="invalid_params"):
            admit_cli_turn(fields | changed)
    assert "error" in json.loads(run_granted({}, session_id="example"))


def test_child_budget_reserves_across_concurrent_batches():
    budget = ChildBudget(object(), 3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(budget.reserve, [2, 2])) == [False, True]
    assert budget.used == 2 and budget.refusals == 1
    budget.release(2)
    assert budget.reserve(3)


def test_verified_task_refuses_work_that_would_exhaust_the_owning_turn(tmp_path, monkeypatch):
    from hermes_cli import exploration_task_turn as search

    budget = IterationBudget(12)
    agent = SimpleNamespace(_interrupt_requested=False, _run_budget_started_at=None, iteration_budget=budget)
    grant = search.Grant(agent, "sample", tmp_path)
    monkeypatch.setattr(search, "_task_manifest", lambda _grant: SimpleNamespace(budgets={"max_iterations": 3}))
    monkeypatch.setattr(search, "guarded_setup", lambda *_args, **_kwargs: pytest.fail("The task reached Docker."))
    with pytest.raises(ValueError, match="remaining turn budget"):
        search._run(grant)
    assert budget.used == 0


def test_verified_command_uses_the_owning_profiles_denials(tmp_path, monkeypatch):
    from hermes_cli import exploration_live_policy as live
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _json(first / "config.yaml", {"approvals": {"deny": ["echo forbidden"]}})
    _json(second / "config.yaml", {"approvals": {"deny": []}})
    monkeypatch.setattr(live, "prepare_trial", lambda *_a, **_kw: TrialSetup(None, {}, {}, {}, True))
    token = set_hermes_home_override(first)
    try:
        owner = live.guarded_setup(None)
    finally:
        reset_hermes_home_override(token)
    token = set_hermes_home_override(second)
    try:
        unblocked = live.guarded_setup(None)
        assert not owner.command_guard("echo forbidden")
        assert owner.command_guard("echo ordinary")
        assert unblocked.command_guard("echo forbidden")
    finally:
        reset_hermes_home_override(token)


def test_deployment_lanes_keep_existing_retry_state(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    retry = {"id": "previous-retry", "policy": {"version": 1, "max_attempts": 2}}
    with open_registry(tmp_path, create=True) as registry, registry.change() as state:
        state["active"] = retry["id"]
        state["activations"][retry["id"]] = retry
    entry = _deploy(capsys, "delegation", "stage", "--max-children", 1)
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "delegation", "promote", "--candidate", entry["id"])
    assert "passing paired canary" in capsys.readouterr().err
    _deploy(capsys, "search", "disable")
    assert read_active(tmp_path) == retry
    assert read_active_lane(tmp_path, "delegation") is None
    assert _deploy(capsys, "delegation", "status")["staged"][0]["id"] == entry["id"]


def _deploy(capsys, lane, action, *args):
    _command("deploy", lane, action, *args)
    return json.loads(capsys.readouterr().out)


def _manifest(root, name, index):
    verifier = f'test "$(cat answer.txt)" = expected-{index}'
    task = {"id": name, "repository": ".", "commit": _commit(root, index),
            "prompt": f"fixture-{name}", "verifier": verifier}
    path = _json(root / f"{name}.json", {"version": 1, "provider": "custom", "model": MODEL_ID,
                                       "image": _IMAGE or "sha256:" + "a" * 64, "tasks": [task],
                                       "budgets": {"max_iterations": 6, "turn_seconds": 60}})
    return path, task


def test_inconclusive_canary_and_route_drift_cannot_advance_policy(tmp_path, monkeypatch, capsys):
    from hermes_cli import exploration_policy_deploy as rollout

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    inconclusive, _ = _manifest(tmp_path, "inconclusive", 1)
    known, _ = _manifest(tmp_path, "known", 2)
    monitor, _ = _manifest(tmp_path, "monitor", 3)
    setup = TrialSetup(SimpleNamespace(image="fixture"), {}, {"model": "fixture"}, {}, True)
    monkeypatch.setattr(rollout, "_trial_setup", lambda *_args: setup)
    calls = []

    def pair(_manifest, task, *_args):
        calls.append(task.id)
        return [{"task_id": task.id,
                 "baseline": {"outcome": "pass", "requests": 6, "actions": []},
                 "candidate": {"outcome": "unknown" if task.id == "inconclusive" else "pass",
                               "requests": 5, "actions": ["delegation"]}}]

    monkeypatch.setitem(rollout._RUN_PAIR, "delegation", pair)
    rejected = _deploy(capsys, "delegation", "stage", "--max-children", 1)
    evidence = _deploy(capsys, "delegation", "canary", "--candidate", rejected["id"], "--tasks", inconclusive)
    assert not evidence["recommend"] and evidence["unknown_pairs"] == ["inconclusive"]
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "delegation", "promote", "--candidate", rejected["id"])
    candidate = _deploy(capsys, "delegation", "stage", "--max-children", 1)
    assert _deploy(capsys, "delegation", "canary", "--candidate", candidate["id"], "--tasks", known)["recommend"]
    _deploy(capsys, "delegation", "promote", "--candidate", candidate["id"])
    setup.identity["model"] = "different"
    with pytest.raises(SystemExit, match="1"):
        _deploy(capsys, "delegation", "monitor", "--tasks", monitor)
    assert "must match" in capsys.readouterr().err
    assert calls == ["inconclusive", "known"]
    assert read_active_lane(tmp_path, "delegation")["id"] == candidate["id"]


def _learning(root, label, incumbent, candidate, *, branch, monkeypatch):
    paths = []
    for cohort in ("train", "holdout"):
        suffix = f"{label}-{cohort}"
        tree = _tree()
        tree.update(task_id=suffix, run_id=suffix, commit=sha256(suffix.encode()).hexdigest()[:40],
                    verifier_digest=sha256(suffix.encode()).hexdigest())
        tree["attempts"][1]["verification"]["outcome"] = "pass" if branch else "fail"
        _json(root / f"{suffix}-tree.json", tree)
        paths.append(_json(root / f"{suffix}.json", [f"{suffix}-tree.json"]))
    _script(monkeypatch, [candidate], [])
    report = root / f"{label}-learning.json"
    _command("learn-tree", "--train", paths[0], "--holdout", paths[1], "--output", report,
             "--incumbent", _json(root / f"{label}-incumbent.json", incumbent), "--budget", 2, "--budget", 4)
    return ("--report", report, "--train", paths[0], "--holdout", paths[1])


def _search_responder():
    counts = Counter()

    def answer(request):
        messages = request["body"]["messages"]
        users = [msg["content"] for msg in messages if msg["role"] == "user"]
        prompt = str(users[-1]) if users else ""
        if "Run verified repository task" in prompt:
            result = _tool_receipt(messages)
            if not result.get("attempt_ids"):
                return Text("Verified task failed: " + result.get("error", "no receipt"))
            selected = result["attempt_ids"][0]
            return Text(f"Verified receipt {selected} after {len(result['attempt_ids'])} attempts.")
        if any(msg["role"] == "tool" for msg in messages):
            return Text("Repository attempt submitted.")
        key = prompt.splitlines()[0]
        count = counts[key]
        counts[key] += 1
        command = "if test -f draft; then cat seed.txt > answer.txt; else touch draft; fi"
        if key == "fixture-branch-canary":
            command = "cat seed.txt > answer.txt" if count % 3 else "touch draft"
        if key == "fixture-monitor":
            command = "cat seed.txt > answer.txt" if count in {1, 6} else "touch draft"
        return ToolCall("exploration_terminal", {"command": command})

    return answer


def _tool_receipt(messages):
    for message in reversed(messages):
        if message["role"] == "user":
            break
        if message["role"] == "tool":
            try:
                return json.loads(message["content"])
            except (TypeError, ValueError):
                return {"error": str(message.get("content"))[:300]}
    return {}


def _wait_for_search(term, expected):
    from tests.e2e.core.terminal._pty import canon, poll

    poll(lambda: canon(expected) in term.text() or canon("Verified task failed") in term.text() or term.proc.poll() is not None,
         timeout=70, what=expected)
    assert canon(expected) in term.text(), term.dump()


def _write_profile(home, llm, extra, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    write_hermes_home(home, llm.base_url, api_key="fixture-key", extra_config=(
        "updates:\n  check: false\nmodels_dev:\n  url: http://127.0.0.1:9/api.json\n"
        "terminal:\n  backend: docker\n"
        + extra
    ))
    load_hermes_dotenv()


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.skipif(not _IMAGE, reason="requires a pinned local Docker image and a live daemon")
def test_interactive_cli_search_promotion_disable_and_monitor_rollback(tmp_path, monkeypatch, capsys):
    from tests.e2e.core.terminal._pty import PtyHermes

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    stop_tasks, _ = _manifest(tmp_path, "first-canary", 1)
    branch_tasks, _ = _manifest(tmp_path, "branch-canary", 2)
    monitor_tasks, _ = _manifest(tmp_path, "monitor", 3)
    runtime_tasks, _ = _manifest(tmp_path, "ordinary", 4)
    home = tmp_path / "home" / ".hermes"
    with FakeLLMServer(_search_responder()) as llm:
        _write_profile(home, llm, (
            "plugins:\n  enabled: [verified-repository]\nexploration:\n  search:\n    enabled: true\n"
            f"    tasks_manifest: {runtime_tasks}\n"
        ), monkeypatch)
        first = _promote_search(capsys, stop_tasks, _learning(tmp_path, "first", _policy(), _FIRST,
                                                           branch=False, monkeypatch=monkeypatch), {"stop", "refine"})
        branch = _promote_search(capsys, branch_tasks, _learning(tmp_path, "branch", _FIRST, _BRANCH,
                                                               branch=True, monkeypatch=monkeypatch), {"branch"})
        term = PtyHermes(tmp_path, ["chat", "-t", "terminal,verified_repository"], None, rows=43, cols=106)
        try:
            term.wait_ready()
            term.submit("/explore-task ordinary")
            _wait_for_search(term, "Verified receipt branch-2-attempt-0 after 2 attempts.")
            observed = _deploy(capsys, "search", "monitor", "--tasks", monitor_tasks)
            assert observed["rolled_back"] and observed["active"]["id"] == first["id"]
            term.submit("/explore-task ordinary")
            _wait_for_search(term, "Verified receipt branch-1-attempt-0 after 2 attempts.")
            assert _deploy(capsys, "search", "status")["active"]["id"] != branch["id"]
            _deploy(capsys, "search", "disable")
            term.submit("/explore-task ordinary")
            _wait_for_search(term, "Verified receipt branch-1-attempt-0 after 4 attempts.")
            assert term.exit() == 0
        finally:
            term.close()


def _promote_search(capsys, tasks, learning_args, actions):
    capsys.readouterr()
    stage = _deploy(capsys, "search", "stage", *learning_args)
    evidence = _deploy(capsys, "search", "canary", "--candidate", stage["id"], "--tasks", tasks)
    assert evidence["recommend"] and actions <= set(evidence["actions"]), evidence
    return _deploy(capsys, "search", "promote", "--candidate", stage["id"])["active"]


def _delegation_responder(request):
    messages = request["body"]["messages"]
    current = max(index for index, message in enumerate(messages) if message["role"] == "user")
    prompt = messages[current]["content"]
    if prompt.startswith("worker-"):
        return Text("Child finished.")
    if not prompt.startswith(("fixture-", "Test ")):
        return Text("Child results received.")
    messages = messages[current:]
    called = [call["function"]["name"] for msg in messages for call in (msg.get("tool_calls") or ())]
    if called.count("delegate_task") < 2:
        return ToolCall("delegate_task", {"goal": f"worker-{len(called)}"})
    if prompt.startswith("fixture-") and "exploration_terminal" not in called:
        return ToolCall("exploration_terminal", {"command": "cat seed.txt > answer.txt"})
    denied = any("delegated child ceiling" in msg.get("content", "") for msg in messages if msg["role"] == "tool")
    return Text("Delegation ceiling observed." if denied else "Delegation batches admitted.")


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.skipif(not _IMAGE, reason="requires a pinned local Docker image and a live daemon")
def test_delegation_policy_saves_child_requests_and_caps_ordinary_turn(tmp_path, monkeypatch, capsys):
    from tests.e2e.core.terminal._pty import PtyHermes

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tasks, _ = _manifest(tmp_path, "delegation-canary", 1)
    home = tmp_path / "home" / ".hermes"
    with FakeLLMServer(_delegation_responder) as llm:
        _write_profile(home, llm, (
            "delegation:\n  orchestrator_enabled: false\n  max_iterations: 6\n"
            "exploration:\n  delegation:\n    enabled: true\n"
        ), monkeypatch)
        stage = _deploy(capsys, "delegation", "stage", "--max-children", 1)
        evidence = _deploy(capsys, "delegation", "canary", "--candidate", stage["id"], "--tasks", tasks)
        assert evidence["recommend"] and evidence["actions"] == ["delegation"], evidence
        row, = evidence["pairs"]
        assert row["baseline"]["child_requests"] == 2 and row["candidate"]["child_requests"] == 1
        _deploy(capsys, "delegation", "promote", "--candidate", stage["id"])
        term = PtyHermes(tmp_path, ["chat", "-t", "delegation"], None, rows=43, cols=106)
        try:
            term.wait_ready()
            term.submit("Test two delegation batches")
            term.wait_for_text("Delegation ceiling observed.", timeout=35)
            _deploy(capsys, "delegation", "rollback")
            term.submit("Test another two delegation batches")
            term.wait_for_text("Delegation batches admitted.", timeout=35)
            assert term.exit() == 0
        finally:
            term.close()
