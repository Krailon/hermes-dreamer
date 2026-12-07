"""Metadata capture through live turn and delegation entry points."""

from contextlib import closing
import json
from threading import Event

import pytest

from agent import exploration_store as store
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tests.waiting import wait_until


def _configure(*, capture=True, nested=False):
    import hermes_yaml as yaml

    home = get_hermes_home()
    (home / "config.yaml").write_text(yaml.safe_dump({
        **({"exploration": {"capture": True}} if capture else {}), "model": {"streaming": False},
        "delegation": {"orchestrator_enabled": nested, "max_spawn_depth": 2},
    }), encoding="utf-8")
    return home


def _agent(cwd, *, tools=None, platform="cli"):
    from run_agent import AIAgent

    return AIAgent(provider="custom", base_url="http://127.0.0.1:9/v1", model="scripted-model",
                   api_key="private-capture-key", cwd=str(cwd), enabled_toolsets=tools or [], platform=platform,
                   quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_turn_captures_discard_and_executed_retry_only_when_enabled(tmp_path, monkeypatch, enabled):
    home = _configure(capture=enabled)
    replies = iter([_mock_response(content="<REASONING_SCRATCHPAD>private discarded text"),
                    _mock_response(content="private final answer")])
    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", lambda *_args, **_kwargs: next(replies))
    with closing(_agent(tmp_path)) as agent:
        result = agent.run_conversation("private request")
    assert result["final_response"] == "private final answer"
    if not enabled:
        assert store.list_runs(home) == []
        assert not (home / "exploration.sqlite3").exists()
        return
    run, = store.list_runs(home)
    record = store.show_run(home, run["id"])
    events = record["events"]
    assert [event["action"] for event in events] == ["continue", "backtrack", "retry", "stop"]
    assert events[1]["parent_id"] == events[0]["id"]
    assert events[2]["parent_id"] == events[1]["id"]
    assert record["status"] == "completed"
    assert record["outcome"] == "unknown"
    data = (home / "exploration.sqlite3").read_bytes()
    assert b"private" not in data and str(tmp_path).encode() not in data


@pytest.mark.parametrize(("status", "actions"), [(503, ["continue", "retry", "stop"]), (400, ["continue", "stop"])])
def test_api_error_records_retry_only_if_another_request_runs(tmp_path, monkeypatch, status, actions):
    import httpx
    from openai import APIStatusError

    home = _configure()
    response = httpx.Response(status, request=httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions"))
    replies = iter([APIStatusError("provider error", response=response, body=None), _mock_response(content="Recovered")])

    def scripted(*_args, **_kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", lambda *_args, **_kwargs: None)
    with closing(_agent(tmp_path)) as agent:
        agent.run_conversation("retry test")
    run, = store.list_runs(home)
    assert [event["action"] for event in store.show_run(home, run["id"])["events"]] == actions


def _delegation(goal, *, background=False):
    return _mock_response(tool_calls=[_mock_tool_call(
        "delegate_task", json.dumps({"goal": goal, "background": background}),
    )], finish_reason="tool_calls")


@pytest.mark.parametrize("background", [False, True])
def test_delegated_children_attach_to_the_origin_run(tmp_path, monkeypatch, background):
    from gateway.session_context import clear_session_vars, set_session_vars

    home = _configure(nested=not background)
    release_child = Event()

    def scripted(agent, request):
        messages = request["messages"]
        if messages[-1]["role"] == "tool":
            return _mock_response(content="completed after delegation")
        if agent._delegate_depth == 0:
            if messages[-1].get("content") == "second turn":
                return _mock_response(content="second answer")
            return _delegation("private child goal", background=background)
        if background:
            assert release_child.wait(timeout=10)
        elif agent._delegate_depth == 1:
            return _delegation("private grandchild goal")
        return _mock_response(content="private child result")

    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", scripted)
    platform = "api_server" if background else "cli"
    tokens = set_session_vars(platform=platform, chat_id="captured-session", session_id="captured-session",
                              session_key="captured-session", session_history_delivery="1", async_delivery=False)
    agent = _agent(tmp_path, tools=["delegation"], platform=platform)
    try:
        result = agent.run_conversation("private parent request")
        assert result["final_response"] == "completed after delegation"
        root, = store.list_runs(home)
        run_id = root["id"]
        if background:
            assert not any(event["action"] == "branch_result" for event in store.show_run(home, run_id)["events"])
            assert agent.run_conversation("second turn")["final_response"] == "second answer"
            release_child.set()
            assert wait_until(lambda: any(event["action"] == "branch_result" for event in store.show_run(home, run_id)["events"]))
        events = store.show_run(home, run_id)["events"]
        by_id = {event["id"]: event for event in events}
        branches = [event for event in events if event["action"] == "branch"]
        outcomes = [event for event in events if event["action"] == "branch_result"]
        assert len(outcomes) == len(branches) == (1 if background else 2)
        assert all(event["mode"] == ("background" if background else "sync") for event in outcomes)
        assert all(by_id[event["parent_id"]]["action"] == "branch" for event in outcomes)
        assert all(by_id[event["parent_id"]]["action"] == "delegate" for event in branches)
        assert any(event["action"] == "continue" and event["branch_id"] == branches[0]["branch_id"] for event in events)
        assert "private" not in json.dumps(events)
        if background:
            second = next(run for run in store.list_runs(home) if run["id"] != run_id)
            assert not any(event["action"] == "branch_result" for event in store.show_run(home, second["id"])["events"])
    finally:
        release_child.set()
        agent.close()
        clear_session_vars(tokens)


def test_cross_profile_child_records_only_in_its_own_profile(tmp_path):
    from types import SimpleNamespace
    from agent.exploration_capture import exploration_turn, finish_turn, open_delegation, record_child_result, record_request

    parent_home = _configure()
    child_home = tmp_path / "child-profile"
    child_home.mkdir()
    child = SimpleNamespace(_delegate_profile_home=child_home)
    with exploration_turn(SimpleNamespace(), tmp_path) as parent:
        branches = open_delegation([(0, {}, child)], [])
        token = set_hermes_home_override(child_home)
        try:
            _configure()
            with exploration_turn(child, tmp_path) as capture:
                record_request("unpersisted-provider-id")
                finish_turn(capture, {"completed": True, "total_tokens": 19})
        finally:
            reset_hermes_home_override(token)
        record_child_result(branches[0], {"status": "completed", "tokens": {"input": 11, "output": 8}}, background=True)
        finish_turn(parent, {"completed": True})
    parent_run, = store.list_runs(parent_home)
    child_run, = store.list_runs(child_home)
    assert child_run["tokens"] == 19
    events = store.show_run(parent_home, parent_run["id"])["events"]
    assert [event["action"] for event in events] == ["delegate", "branch", "branch_result", "stop"]
    assert all(event["tokens"] is None for event in events)
    assert child_run["id"] not in json.dumps(events)


def test_recorder_failure_leaves_turn_result_intact(tmp_path, monkeypatch):
    home = _configure()
    (home / "exploration.sqlite3").write_bytes(b"invalid sqlite store")
    monkeypatch.setattr("run_agent.AIAgent._interruptible_api_call", lambda *_args, **_kwargs: _mock_response(content="ok"))
    with closing(_agent(tmp_path)) as agent:
        assert agent.run_conversation("hello")["final_response"] == "ok"


def test_event_cap_and_retention_bound_late_writes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    now = 2_000_000_000
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(store, "MAX_EVENTS", 1)
    run = store.create_run(tmp_path, tmp_path)
    assert store.append_event(tmp_path, run, "a", "branch", None, "continue")
    assert not store.append_event(tmp_path, run, "b", "branch", "a", "retry")
    assert store.show_run(tmp_path, run)["truncated"] == 1
    now += store.RETENTION_SECONDS + 1
    assert not store.append_event(tmp_path, run, "c", "branch", "a", "stop")
    assert store.list_runs(tmp_path) == []
    new_run = store.create_run(tmp_path, tmp_path)
    assert [row["id"] for row in store.list_runs(tmp_path)] == [new_run]
