"""Operator-controlled deployment of the bounded runtime retry policy."""

from hashlib import sha256
import hmac
from pathlib import Path
from uuid import uuid4

from agent.exploration_deployment_store import Registry, canonical_json
from agent.exploration_retry_policy import RetryPolicy
from hermes_cli.exploration_analysis import learn, parse_run_ids, read_json
from hermes_cli.exploration_trial import (
    TrialManifest, TrialSetup, learning_candidate, prepare_trial, run_trial, trial_recommendation,
)


def _active(state: dict) -> dict | None:
    return state["activations"].get(state["active"])


def _policy(record: dict | None) -> RetryPolicy | None:
    return RetryPolicy.from_json(record["policy"]) if record is not None else None


def stage(registry: Registry, home: Path, report_path: Path) -> dict:
    report = read_json(report_path)
    candidate = learning_candidate(report)
    verified = learn(home, parse_run_ids(report.get("train_ids")), parse_run_ids(report.get("holdout_ids")))
    if verified["candidate"] != candidate.as_json():
        raise ValueError("The learning report's candidate does not match the active profile's capture evidence.")
    stage_id = uuid4().hex
    with registry.change() as state:
        if candidate == _policy(_active(state)):
            raise ValueError("This retry policy already matches the incumbent.")
        entry = {"id": stage_id, "policy": candidate.as_json(), "epoch": state["epoch"], "incumbent": state["active"],
                 "holdout_pass_divergences": verified["holdout_pass_divergences"], "train_ids": verified["train_ids"],
                 "holdout_ids": verified["holdout_ids"], "training_scores": verified["training_scores"], "canary": None}
        state["stages"][stage_id] = entry
        registry.audit("staged", candidate=stage_id, incumbent=state["active"], epoch=state["epoch"],
                       holdout_pass_divergences=entry["holdout_pass_divergences"])
        return entry


def _staged(state: dict, stage_id: str) -> dict:
    entry = state["stages"].get(stage_id)
    if entry is None or entry["epoch"] != state["epoch"] or entry["incumbent"] != state["active"]:
        raise ValueError("The candidate is missing or was staged against a different incumbent revision.")
    return entry


def _batch(state: dict, manifest: TrialManifest, setup: TrialSetup) -> dict:
    key = bytes.fromhex(state["task_key"])
    tasks = []
    for task in manifest.tasks:
        # Exclude operator labels and checkout paths from the reuse check. Renaming
        # a task or pointing to a second checkout cannot make its evidence fresh.
        digest = hmac.digest(key, canonical_json([task.commit, task.prompt, task.verifier]).encode(), sha256).hex()
        tasks.append((task.id, digest, str(task.repository)))
    if len({digest for _, digest, _ in tasks}) != len(tasks):
        raise ValueError("Paired deployment tasks must be distinct.")
    settings = {"route": setup.identity, "image": setup.docker.image, "budgets": manifest.budgets}
    signature = hmac.digest(key, canonical_json([settings, tasks]).encode(), sha256).hex()
    return {**settings, "signature": signature, "task_ids": [task_id for task_id, _, _ in tasks],
            "fingerprints": [digest for _, digest, _ in tasks], "pairs": {}}


def _reserve(state: dict, proposed: dict, existing: dict | None) -> dict:
    if existing is not None:
        if existing["signature"] != proposed["signature"]:
            raise ValueError("Resume the paired deployment run with its original tasks, route, image and budgets.")
        return existing
    if set(proposed["fingerprints"]) & set(state["used_tasks"]):
        raise ValueError("Paired deployment tasks must be fresh for this profile.")
    state["used_tasks"].extend(proposed["fingerprints"])
    return proposed


def _summary(batch: dict) -> dict:
    pairs = [batch["pairs"][task_id] for task_id in batch["task_ids"] if task_id in batch["pairs"]]
    summary = trial_recommendation(pairs)
    total = len(batch["task_ids"])
    summary["recommend"] = summary["recommend"] and len(pairs) == total
    return {**summary, "completed_pairs": len(pairs), "total_pairs": total}


def canary(registry: Registry, stage_id: str, manifest: TrialManifest) -> dict:
    with registry.execution_lock():
        initial = registry.read()
        _staged(initial, stage_id)
        setup = prepare_trial(manifest, deployment=True)
        with registry.change() as state:
            entry = _staged(state, stage_id)
            incumbent = _active(state)
            if incumbent is not None and incumbent["route"] != setup.identity:
                raise ValueError("The canary route differs from the active policy's route. Disable it before staging a new route.")
            proposed = _batch(state, manifest, setup)
            first = entry["canary"] is None
            batch = entry["canary"] = _reserve(state, proposed, entry["canary"])
            if first:
                registry.audit("canary_started", candidate=stage_id, epoch=state["epoch"], tasks=len(batch["task_ids"]))

        def checkpoint(pair: dict) -> bool:
            with registry.change() as state:
                current = _staged(state, stage_id)["canary"]
                current["pairs"][pair["task_id"]] = pair
                if len(current["pairs"]) == len(current["task_ids"]):
                    registry.audit("canary_completed", candidate=stage_id, epoch=state["epoch"], evidence=_summary(current))
            return True

        summary = _summary(batch)
        if summary["completed_pairs"] < summary["total_pairs"]:
            run_trial(manifest, RetryPolicy.from_json(entry["policy"]), baseline=_policy(incumbent), setup=setup,
                      completed=batch["pairs"], on_pair=checkpoint)
        current = _staged(registry.read(), stage_id)["canary"]
        return {"candidate": stage_id, **_summary(current)}


def promote(registry: Registry, stage_id: str) -> dict:
    with registry.change() as state:
        entry = _staged(state, stage_id)
        batch = entry["canary"]
        if batch is None or not _summary(batch)["recommend"]:
            raise ValueError("Promotion requires a completed canary with known outcomes, zero lost passes, "
                             "a differing retry decision and fewer requests.")
        previous = state["active"]
        active = {"id": stage_id, "policy": entry["policy"], "route": batch["route"], "image": batch["image"],
                  "budgets": batch["budgets"], "previous": previous}
        state["activations"][stage_id] = active
        state["active"] = stage_id
        state["epoch"] += 1
        registry.audit("promoted", active=stage_id, previous=previous, epoch=state["epoch"])
        return {"active": active, "epoch": state["epoch"]}


def _restore(registry: Registry, state: dict, event: str, *, task_id: str | None = None) -> dict:
    active = _active(state)
    if active is None:
        raise ValueError("No deployed retry policy is active.")
    state["active"] = active["previous"]
    state["epoch"] += 1
    registry.audit(event, restored=state["active"], replaced=active["id"], epoch=state["epoch"], task_id=task_id)
    return {"active": _active(state), "epoch": state["epoch"]}


def rollback(registry: Registry) -> dict:
    with registry.change() as state:
        return _restore(registry, state, "rolled_back")


def disable(registry: Registry) -> dict:
    with registry.change() as state:
        previous = state["active"]
        state["active"] = None
        state["epoch"] += 1
        registry.audit("disabled", replaced=previous, epoch=state["epoch"])
        return {"active": None, "epoch": state["epoch"]}


def _monitor_epoch(state: dict, epoch: int) -> dict:
    active = _active(state)
    if state["epoch"] != epoch or active is None:
        raise ValueError("The monitored policy changed or was disabled.")
    return active


def _monitor_batch(registry: Registry, epoch: int, manifest: TrialManifest, setup: TrialSetup) -> tuple[str, dict]:
    with registry.change() as state:
        active = _monitor_epoch(state, epoch)
        proposed = _batch(state, manifest, setup)
        if any(proposed[key] != active[key] for key in ("route", "image", "budgets")):
            raise ValueError("Monitoring must use the promoted route, image and budgets.")
        key = f"{epoch}:{proposed['signature']}"
        previous = state["monitor"].get(key)
        batch = state["monitor"][key] = _reserve(state, proposed, previous)
        if previous is None:
            registry.audit("monitor_started", active=active["id"], epoch=epoch, tasks=len(batch["task_ids"]))
        return key, batch


def _monitor_pair(registry: Registry, epoch: int, key: str, pair: dict) -> bool:
    incumbent, observed = pair["baseline"]["outcome"], pair["candidate"]["outcome"]
    regression = incumbent == "pass" and observed == "fail"
    result = "regression" if regression else "inconclusive" if "unknown" in (incumbent, observed) else "verified"
    with registry.change() as state:
        active = _monitor_epoch(state, epoch)
        state["monitor"][key]["pairs"][pair["task_id"]] = pair
        registry.audit("monitor_observed", active=active["id"], epoch=epoch, task_id=pair["task_id"],
                       predecessor=incumbent, observed=observed, result=result)
        if regression:
            state["monitor"][key]["rolled_back"] = True
            _restore(registry, state, "automatic_rollback", task_id=pair["task_id"])
    return not regression


def monitor(registry: Registry, manifest: TrialManifest) -> dict:
    with registry.execution_lock():
        initial = registry.read()
        epoch = initial["epoch"]
        active = _monitor_epoch(initial, epoch)
        setup = prepare_trial(manifest, deployment=True)
        key, batch = _monitor_batch(registry, epoch, manifest, setup)
        predecessor = initial["activations"].get(active["previous"])
        run_trial(manifest, RetryPolicy.from_json(active["policy"]), baseline=_policy(predecessor), setup=setup,
                  completed=batch["pairs"], on_pair=lambda pair: _monitor_pair(registry, epoch, key, pair))
        state = registry.read()
        current = state["monitor"][key]
        if not current.get("rolled_back"):
            _monitor_epoch(state, epoch)
        return {"active": _active(state), "epoch": state["epoch"], "rolled_back": current.get("rolled_back", False),
                **_summary(current)}


def status(registry: Registry | None) -> dict:
    if registry is None:
        return {"active": None, "epoch": 0, "staged": [], "audit": []}
    with registry.connection:
        registry.connection.execute("BEGIN")
        state = registry.read()
        entries = [{"id": entry["id"], "policy": entry["policy"], "incumbent": entry["incumbent"], "epoch": entry["epoch"],
                    "stale": entry["epoch"] != state["epoch"], "holdout_pass_divergences": entry["holdout_pass_divergences"],
                    "canary": _summary(entry["canary"]) if entry["canary"] is not None else None}
                   for entry in state["stages"].values()]
        return {"active": _active(state), "epoch": state["epoch"], "staged": entries, "audit": registry.history()}
