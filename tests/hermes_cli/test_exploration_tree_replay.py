"""Offline policies replay recorded repository attempts without running them again."""

import json

import pytest

from hermes_cli.exploration_tree_replay import RecordedTree
from tests.hermes_cli.test_exploration_runtime_learning import _command, _json


_ROOT_1 = {"kind": "start", "attempt_id": "branch-1-attempt-0", "branch_id": 1, "parent_id": None}
_ROOT_2 = {"kind": "start", "attempt_id": "branch-2-attempt-0", "branch_id": 2, "parent_id": None}
_CHILD_1 = {"kind": "refine", "attempt_id": "branch-1-attempt-1", "branch_id": 1, "parent_id": _ROOT_1["attempt_id"]}
_CHILD_2 = {"kind": "refine", "attempt_id": "branch-2-attempt-1", "branch_id": 2, "parent_id": _ROOT_2["attempt_id"]}
_STOP = {"kind": "stop"}


def _record(action, incoming, outgoing, outcome, *, tokens=12):
    return {"attempt_id": action["attempt_id"], "branch_id": action["branch_id"], "parent_id": action["parent_id"],
            "input_digest": incoming * 64, "output_digest": outgoing * 64,
            "verification": {"outcome": outcome, "elapsed_ms": 2}, "elapsed_ms": 15,
            "turn_elapsed_ms": 10, "root_harness_requests": 2, "tokens": tokens}


def _tree():
    return {"version": 1, "kind": "repository-discovery-tree", "run_id": "example", "task_id": "fixture",
            "status": "completed", "base_digest": "a" * 64,
            "budget": {"branches": 2, "refinements_per_branch": 1, "max_attempts": 4},
            "attempts": [_record(_ROOT_1, "a", "b", "fail"), _record(_ROOT_2, "a", "c", "unknown", tokens=None),
                         _record(_CHILD_1, "b", "d", "pass"), _record(_CHILD_2, "c", "e", "fail")],
            "decisions": [{"available": [_ROOT_1, _ROOT_2, _STOP], "selected": _ROOT_1},
                          {"available": [_ROOT_2, _CHILD_1, _STOP], "selected": _ROOT_2},
                          {"available": [_CHILD_1, _CHILD_2, _STOP], "selected": _CHILD_1},
                          {"available": [_CHILD_2, _STOP], "selected": _CHILD_2},
                          {"available": [_STOP], "selected": _STOP}]}


def _run(*actions):
    return {"kind": "run", "attempt_ids": [action["attempt_id"] for action in actions]}


def _replay(tmp_path, capsys, tree, steps=None, *, budget=None):
    args = ["replay-tree", "--tree", _json(tmp_path / "tree.json", tree)]
    if steps is not None:
        args += ["--policy", _json(tmp_path / "policy.json", {"version": 1, "steps": steps})]
    if budget is not None:
        args += ["--budget", budget]
    _command(*args)
    return json.loads(capsys.readouterr().out)


def test_default_path_and_reordered_parallel_groups(tmp_path, capsys):
    tree = _tree()
    recorded = _replay(tmp_path, capsys, tree)
    assert recorded["status"] == "completed" and recorded["outcome"] == "pass"
    assert recorded["decisions"] == tree["decisions"]
    assert recorded["costs"]["root_harness_requests"] == {"known_sum": 8, "missing_attempts": 0}
    assert recorded["costs"]["summed_attempt_elapsed_ms"] == {"known_sum": 60, "missing_attempts": 0}

    alternative = _replay(tmp_path, capsys, tree, [_run(_ROOT_2, _ROOT_1), _run(_CHILD_1), _STOP], budget=3)
    assert alternative["status"] == "completed" and alternative["outcome"] == "pass"
    assert alternative["attempt_ids"] == [_ROOT_2["attempt_id"], _ROOT_1["attempt_id"], _CHILD_1["attempt_id"]]
    assert alternative["decisions"][0]["selected"] == {"kind": "group", "attempt_ids": alternative["attempt_ids"][:2]}
    assert alternative["decisions"][1]["available"] == [_CHILD_2, _CHILD_1, _STOP]
    assert alternative["verifier_outcomes"] == {"pass": 1, "fail": 1, "unknown": 1}
    assert alternative["costs"]["tokens"] == {"known_sum": 24, "missing_attempts": 1}
    assert alternative["coverage"] == {"requested_attempts": 3, "replayed_attempts": 3, "fraction": 1.0}

    unknown = _replay(tmp_path, capsys, tree, [_run(_ROOT_2)])
    assert unknown["outcome"] == "unknown" and unknown["decisions"][-1]["selected"] == _STOP
    assert _replay(tmp_path, capsys, tree, [_run(_ROOT_1)])["outcome"] == "fail"
    assert _replay(tmp_path, capsys, tree, [_STOP])["outcome"] == "unknown"


def test_capped_recording_replays_its_frontier_and_leaves_longer_paths_unsupported(tmp_path, capsys):
    tree = _tree()
    tree["budget"]["attempt_limit"] = 2
    tree["attempts"] = tree["attempts"][:2]
    tree["decisions"] = tree["decisions"][:2] + [{"available": [_STOP], "selected": _STOP}]

    replay = _replay(tmp_path, capsys, tree)
    assert replay["status"] == "completed" and replay["budget"] == 2
    assert replay["decisions"] == tree["decisions"]

    tree_path = _json(tmp_path / "tree.json", tree)
    policy = _json(tmp_path / "fifo.json", {"version": 1, "kind": "repository-search-policy", "rules": []})
    _command("replay-tree", "--tree", tree_path, "--policy", policy, "--budget", 4)
    replay = json.loads(capsys.readouterr().out)
    assert replay["status"] == "unsupported"
    assert replay["failure"]["attempt_ids"] == [_CHILD_1["attempt_id"]]


@pytest.mark.parametrize(("steps", "budget", "status", "reason"), [
    ([_run(_ROOT_1, _ROOT_1)], None, "unsupported", "duplicate_attempt"),
    ([_run(_ROOT_1, _CHILD_1)], None, "unsupported", "attempt_unavailable"),
    ([_run(_ROOT_1, _ROOT_2)], 1, "budget_exceeded", "budget_exceeded"),
])
def test_invalid_group_never_partially_replays(tmp_path, capsys, steps, budget, status, reason):
    report = _replay(tmp_path, capsys, _tree(), steps, budget=budget)
    assert report["status"] == status and report["failure"]["code"] == reason
    assert report["outcome"] == "unknown" and report["attempt_ids"] == []
    assert report["coverage"] == {"requested_attempts": 2, "replayed_attempts": 0, "fraction": 0.0}


def test_interrupted_tree_preserves_prefix_but_leaves_missing_group_unscored(tmp_path, capsys):
    tree = _tree()
    tree.update(status="interrupted", attempts=tree["attempts"][:1], decisions=tree["decisions"][:2])
    report = _replay(tmp_path, capsys, tree)
    assert report["failure"] == {"code": "attempt_not_recorded", "step": 2, "attempt_ids": [_ROOT_2["attempt_id"]]}
    assert report["outcome"] == "unknown" and report["prefix_outcome"] == "fail"
    assert report["attempt_ids"] == [_ROOT_1["attempt_id"]]

    grouped = _replay(tmp_path, capsys, tree, [_run(_ROOT_1, _ROOT_2)])
    assert grouped["failure"]["code"] == "attempt_not_recorded" and grouped["attempt_ids"] == []
    tree["decisions"].pop()
    incomplete = _replay(tmp_path, capsys, tree)
    assert incomplete["status"] == "incomplete" and incomplete["failure"]["code"] == "recording_incomplete"


def test_attempt_with_no_output_cannot_make_a_refinement_eligible(tmp_path, capsys):
    tree = _tree()
    tree["attempts"] = tree["attempts"][:2]
    tree["attempts"][0].update(output_digest=None, verification={"outcome": "unknown"})
    tree.update(status="interrupted", decisions=tree["decisions"][:1])
    report = _replay(tmp_path, capsys, tree, [_run(_ROOT_1), _run(_CHILD_1)])
    assert report["attempt_ids"] == [_ROOT_1["attempt_id"]]
    assert report["failure"]["code"] == "attempt_unavailable"


@pytest.mark.parametrize(("index", "changes", "message"), [
    (1, {"attempt_id": _ROOT_1["attempt_id"]}, "duplicate attempt"),
    (2, {"input_digest": "c" * 64}, "source snapshot"),
    (2, {"parent_id": _ROOT_2["attempt_id"]}, "Invalid branch or parent"),
    (1, {"tokens": -1}, "Invalid recorded measurement"),
    (0, {"verification": {"outcome": "great"}}, "Invalid verification outcome"),
    (0, {"verification": {"outcome": "fail", "exit_code": "1"}}, "Invalid verification exit code"),
])
def test_import_rejects_corrupt_attempts(index, changes, message):
    tree = _tree()
    tree["attempts"][index].update(changes)
    with pytest.raises(ValueError, match=message):
        RecordedTree.from_dict(tree)
