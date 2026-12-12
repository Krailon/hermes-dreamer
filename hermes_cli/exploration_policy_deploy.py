"""Stage and verify independently deployed repository and delegation policies."""

from hashlib import sha256
from uuid import uuid4

from agent.exploration_interactive import cap
from hermes_cli.exploration_analysis import read_json
from hermes_cli.exploration_deploy import _batch, _reserve
from hermes_cli.exploration_live_policy import delegation_pair, delegation_setup, guarded_setup, repository_pair, trial_settings
from hermes_cli.exploration_search_policy import REPORT_KIND, SearchPolicy, fingerprint
from hermes_cli.exploration_tree_learning import Cohort, _budgets
from hermes_cli.exploration_tree_score import compare, score


_BASELINES = {"search": SearchPolicy().to_dict(), "delegation": {"max_children": None}}
_RUN_PAIR = {"search": repository_pair, "delegation": delegation_pair}


def _lane(state: dict, lane: str) -> dict:
    return state.setdefault("lanes", {}).setdefault(lane, {
        "epoch": 0, "active": None, "stages": {}, "activations": {}, "monitor": {},
    })


def _policy(lane: str, active: dict | None) -> dict:
    return active["policy"] if active else _BASELINES[lane]


def _search_candidate(report: dict, train: Cohort, holdout: Cohort) -> dict:
    if not isinstance(report, dict) or report.get("kind") != REPORT_KIND:
        raise ValueError("Search staging requires a repository tree learning report.")
    candidate = SearchPolicy.from_artifact(report)
    incumbent = SearchPolicy.from_dict(report.get("incumbent_policy"))
    if (report.get("selection_reason") != "holdout_improvement" or candidate == incumbent
            or report.get("incumbent_policy_hash") != incumbent.digest or report.get("nominee_policy_hash") != candidate.digest):
        raise ValueError("The report must nominate a different search policy on holdout.")
    if report.get("cohort_fingerprints") != {"train": train.digest, "holdout": holdout.digest}:
        raise ValueError("The learning report does not match the supplied cohorts.")
    trees = train.trees + holdout.trees
    if (len({tree.run_id for tree in trees}) != len(trees)
            or {tree.task_id for tree in train.trees} & {tree.task_id for tree in holdout.trees}):
        raise ValueError("Training and holdout must have distinct runs and disjoint tasks.")
    bounds = trees[0].bounds
    if any(tree.bounds != bounds for tree in trees) or not isinstance(report.get("budgets"), list):
        raise ValueError("Deployment evidence needs shared tree bounds and explicit attempt budgets.")
    budgets = _budgets(trees, report["budgets"])
    training = compare(score(train.trees, incumbent, budgets), score(train.trees, candidate, budgets))
    held = compare(score(holdout.trees, incumbent, budgets), score(holdout.trees, candidate, budgets))
    if training["gate"] != "improvement" or held["gate"] != "improvement" or held != report.get("holdout"):
        raise ValueError("Recalculated training and holdout evidence must both pass.")
    train_tasks, holdout_tasks = _cohort_tasks(train), _cohort_tasks(holdout)
    if train_tasks & holdout_tasks:
        raise ValueError("Training and holdout must use disjoint pinned commit/verifier pairs.")
    return {"policy": candidate.to_dict(), "expected_incumbent": incumbent.to_dict(),
            "bounds": [bounds.branches, bounds.refinements], "budgets": list(budgets),
            "learning_ids": sorted({tree.task_id for tree in trees}),
            "learning_tasks": [list(key) for key in sorted(train_tasks | holdout_tasks)]}


def _cohort_tasks(cohort: Cohort) -> set[tuple[str, str]]:
    tasks = set()
    for tree in cohort.trees:
        if not isinstance(tree.commit, str) or not isinstance(tree.verifier_digest, str):
            raise ValueError("Deployment trees need a pinned commit and verifier digest.")
        tasks.add((tree.commit, tree.verifier_digest))
    return tasks


def _required_actions(lane: str, policy: dict, before: dict, active: dict | None) -> list[str]:
    if lane == "delegation":
        if active and policy["max_children"] >= before["max_children"]:
            raise ValueError("A new delegation ceiling must reduce the current ceiling.")
        return ["delegation"]
    old, new = SearchPolicy.from_dict(before), SearchPolicy.from_dict(policy)
    actions = {rule.action for index, rule in enumerate(new.rules)
               if index >= len(old.rules) or rule != old.rules[index]}
    if not active:
        if actions != {"stop", "refine"}:
            raise ValueError("First promote a verified stopping and refinement policy.")
    if "start" in actions and (not active or not {"stop", "refine"} <= set(active["verified_actions"])):
        raise ValueError("Branch selection requires a promoted stopping and refinement policy.")
    if not actions:
        raise ValueError("The candidate must offer a rule whose effect can be verified in a live canary.")
    return sorted("branch" if action == "start" else action for action in actions)


def stage(registry, lane: str, args) -> dict:
    if lane == "search":
        entry = _search_candidate(read_json(args.report), Cohort.load(args.train), Cohort.load(args.holdout))
    else:
        entry = {"policy": {"max_children": cap(args.max_children)}}
    with registry.change() as state:
        data = _lane(state, lane)
        incumbent = data["active"]
        before = _policy(lane, incumbent)
        if entry.get("expected_incumbent", before) != before or entry["policy"] == before:
            raise ValueError("The candidate is unchanged or was selected against a different incumbent.")
        actions = _required_actions(lane, entry["policy"], before, incumbent)
        stage_id = uuid4().hex
        entry.update(id=stage_id, epoch=data["epoch"], required_actions=actions, canary=None)
        data["stages"][stage_id] = entry
        registry.audit("policy_staged", lane=lane, candidate=stage_id, epoch=data["epoch"])
        return entry


def _staged(data: dict, stage_id: str) -> dict:
    entry = data["stages"].get(stage_id)
    if entry is None or entry["epoch"] != data["epoch"]:
        raise ValueError("The candidate is missing or was staged against a different revision.")
    return entry


def _summary(batch: dict) -> dict:
    pairs = [pair for rows in batch["pairs"].values() for pair in rows]
    measured = all(type(pair[arm]["requests"]) is int for pair in pairs for arm in ("baseline", "candidate"))
    totals = {arm: sum(pair[arm]["requests"] for pair in pairs) if measured else None for arm in ("baseline", "candidate")}
    actions = sorted({action for pair in pairs for action in pair["candidate"]["actions"]})
    unknown = sorted({pair["task_id"] for pair in pairs if any(pair[arm]["outcome"] == "unknown" for arm in totals)})
    losses = sorted({pair["task_id"] for pair in pairs
                     if pair["baseline"]["outcome"] == "pass" and pair["candidate"]["outcome"] == "fail"})
    completed = len(batch["pairs"]) == len(batch["task_ids"])
    baseline, candidate = totals["baseline"], totals["candidate"]
    return {"recommend": completed and not unknown and not losses and baseline is not None and candidate is not None
                         and candidate < baseline
                         and set(batch["required_actions"]) <= set(actions),
            "actions": actions, "requests": totals, "unknown_pairs": unknown, "pass_regressions": losses,
            "completed_tasks": len(batch["pairs"]), "total_tasks": len(batch["task_ids"]), "pairs": pairs}


def _fresh(state: dict, entry: dict, manifest) -> None:
    ids = set(entry.get("learning_ids", ()))
    keys = {tuple(item) for item in entry.get("learning_tasks", ())}
    for task in manifest.tasks:
        if task.id in ids or (task.commit, sha256(task.verifier.encode()).hexdigest()) in keys:
            raise ValueError("Live trials must use tasks disjoint from policy learning.")
    identities = set(state.setdefault("policy_trial_commits", []))
    task_keys = {task.commit + ":" + sha256(task.verifier.encode()).hexdigest() for task in manifest.tasks}
    if len(task_keys) != len(manifest.tasks) or task_keys & identities:
        raise ValueError("Live paired tasks must use fresh commit/verifier pairs.")
    state["policy_trial_commits"].extend(sorted(task_keys))


def _batch_for(state: dict, lane: str, manifest, setup, entry: dict, previous: dict | None, settings: dict) -> dict:
    if previous is None:
        _fresh(state, entry, manifest)
    batch = _batch(state, manifest, setup)
    batch["signature"] = fingerprint([batch["signature"], settings])
    batch.update(settings=settings, required_actions=entry.get("required_actions", []))
    return _reserve(state, batch, previous)


def _trial_setup(lane: str, manifest):
    setup = guarded_setup(manifest)
    return delegation_setup(setup) if lane == "delegation" else setup


def canary(registry, lane: str, stage_id: str, manifest) -> dict:
    with registry.execution_lock():
        return _run_canary(registry, lane, stage_id, manifest)


def _run_canary(registry, lane: str, stage_id: str, manifest) -> dict:
    _staged(_lane(registry.read(), lane), stage_id)
    setup = _trial_setup(lane, manifest)
    settings = trial_settings(lane, manifest, setup)
    with registry.change() as state:
        data = _lane(state, lane)
        entry = _staged(data, stage_id)
        active = data["active"]
        if active and (active["settings"] != settings or active.get("bounds") != entry.get("bounds")
                       or active.get("budgets") != entry.get("budgets")):
            raise ValueError("The canary must match the incumbent's validated settings and search budgets.")
        batch = entry["canary"] = _batch_for(state, lane, manifest, setup, entry, entry["canary"], settings)
    for index, task in enumerate(manifest.tasks):
        if task.id in batch["pairs"]:
            continue
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        rows = _RUN_PAIR[lane](manifest, task, setup, order, entry, _policy(lane, active))
        with registry.change() as state:
            current = _staged(_lane(state, lane), stage_id)["canary"]
            current["pairs"][task.id] = rows
            registry.audit("policy_canary_observed", lane=lane, candidate=stage_id, task_id=task.id)
    return _summary(_staged(_lane(registry.read(), lane), stage_id)["canary"])


def promote(registry, lane: str, stage_id: str) -> dict:
    with registry.change() as state:
        data = _lane(state, lane)
        entry = _staged(data, stage_id)
        batch = entry["canary"]
        if batch is None or not _summary(batch)["recommend"]:
            raise ValueError("Promotion requires a passing paired canary with verified actions and fewer requests.")
        previous = data["active"]
        active = {key: entry[key] for key in ("id", "policy", "bounds", "budgets", "learning_ids", "learning_tasks") if key in entry}
        active.update(settings=batch["settings"], previous=previous["id"] if previous else None,
                      verified_actions=sorted(set(entry["required_actions"]) | set(previous["verified_actions"] if previous else ())))
        data["activations"][stage_id] = data["active"] = active
        data["epoch"] += 1
        registry.audit("policy_promoted", lane=lane, candidate=stage_id, epoch=data["epoch"])
        return {"active": active, "epoch": data["epoch"]}


def _change_active(registry, lane: str, data: dict, action: str) -> dict:
    active = data["active"]
    if action != "disabled" and active is None:
        raise ValueError("No policy is active in this deployment lane.")
    previous = data["activations"].get(active["previous"]) if action != "disabled" else None
    data["active"] = previous
    data["epoch"] += 1
    registry.audit("policy_" + action, lane=lane, replaced=active["id"] if active else None,
                   restored=previous["id"] if previous else None, epoch=data["epoch"])
    return {"active": previous, "epoch": data["epoch"]}


def restore(registry, lane: str, action: str) -> dict:
    with registry.change() as state:
        return _change_active(registry, lane, _lane(state, lane), action)


def _monitored(data: dict, epoch: int) -> dict:
    if epoch != data["epoch"] or not data["active"]:
        raise ValueError("The monitored policy changed or was disabled.")
    return data["active"]


def monitor(registry, lane: str, manifest) -> dict:
    with registry.execution_lock():
        return _run_monitor(registry, lane, manifest)


def _run_monitor(registry, lane: str, manifest) -> dict:
    setup = _trial_setup(lane, manifest)
    settings = trial_settings(lane, manifest, setup)
    with registry.change() as state:
        data = _lane(state, lane)
        epoch = data["epoch"]
        active = _monitored(data, epoch)
        if settings != active["settings"]:
            raise ValueError("Monitoring must match the deployed policy's settings.")
        proposed = _batch(state, manifest, setup)
        key = f"{epoch}:{proposed['signature']}"
        batch = data["monitor"][key] = _batch_for(state, lane, manifest, setup, active, data["monitor"].get(key), settings)
        previous = data["activations"].get(active["previous"])
    for index, task in enumerate(manifest.tasks):
        if task.id in batch["pairs"]:
            continue
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        rows = _RUN_PAIR[lane](manifest, task, setup, order, active, _policy(lane, previous))
        with registry.change() as state:
            data = _lane(state, lane)
            _monitored(data, epoch)
            current = data["monitor"][key]
            current["pairs"][task.id] = rows
            summary = _summary(current)
            registry.audit("policy_monitor_observed", lane=lane, task_id=task.id, epoch=epoch,
                           regression=bool(summary["pass_regressions"]), unknown=task.id in summary["unknown_pairs"])
            if summary["pass_regressions"]:
                return {**_change_active(registry, lane, data, "automatic_rollback"), "rolled_back": True, **summary}
    data = _lane(registry.read(), lane)
    return {"active": _monitored(data, epoch), "epoch": epoch, "rolled_back": False, **_summary(data["monitor"][key])}


def status(registry, lane: str) -> dict:
    data, audit = _lane({}, lane), []
    if registry is not None:
        with registry.connection:
            registry.connection.execute("BEGIN")
            data = _lane(registry.read(), lane)
            audit = [event for event in registry.history() if event["details"].get("lane") == lane]
    return {"active": data["active"], "epoch": data["epoch"],
            "staged": [{**entry, "canary": _summary(entry["canary"]) if entry["canary"] else None}
                       for entry in data["stages"].values()],
            "audit": audit}
