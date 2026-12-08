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
    with registry.change() as state:
        return stage_verified(registry, state, verified)


def stage_verified(registry: Registry, state: dict, verified: dict, *, cycle_id: str | None = None) -> dict:
    candidate = RetryPolicy.from_json(verified["candidate"])
    if candidate == _policy(_active(state)):
        raise ValueError("This retry policy already matches the incumbent.")
    stage_id = uuid4().hex
    entry = {"id": stage_id, "policy": candidate.as_json(), "epoch": state["epoch"], "incumbent": state["active"],
             "holdout_pass_divergences": verified["holdout_pass_divergences"], "train_ids": verified["train_ids"],
             "holdout_ids": verified["holdout_ids"], "training_scores": verified["training_scores"], "canary": None,
             "cycle": cycle_id}
    state["stages"][stage_id] = entry
    registry.audit("staged", candidate=stage_id, incumbent=state["active"], epoch=state["epoch"],
                   holdout_pass_divergences=entry["holdout_pass_divergences"], cycle=cycle_id)
    return entry


def _staged(state: dict, stage_id: str) -> dict:
    entry = state["stages"].get(stage_id)
    if entry is None or entry["epoch"] != state["epoch"] or entry["incumbent"] != state["active"]:
        raise ValueError("The candidate is missing or was staged against a different incumbent revision.")
    return entry


def task_inputs(state: dict, manifest: TrialManifest) -> list[tuple[str, str, str]]:
    key = bytes.fromhex(state["task_key"])
    tasks = []
    for task in manifest.tasks:
        # Exclude operator labels and checkout paths from the reuse check. Renaming
        # a task or pointing to a second checkout cannot make its evidence fresh.
        digest = hmac.digest(key, canonical_json([task.commit, task.prompt, task.verifier]).encode(), sha256).hex()
        tasks.append((task.id, digest, str(task.repository)))
    if len({digest for _, digest, _ in tasks}) != len(tasks):
        raise ValueError("Paired deployment tasks must be distinct.")
    return tasks


def _batch(state: dict, manifest: TrialManifest, setup: TrialSetup) -> dict:
    key = bytes.fromhex(state["task_key"])
    tasks = task_inputs(state, manifest)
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
        _staged(registry.read(), stage_id)
        setup = prepare_trial(manifest, deployment=True)
        return run_cohort(registry, stage_id, manifest, setup, cohort="canary")


def same_trial_settings(first: dict, second: dict) -> bool:
    return all(first[key] == second[key] for key in ("route", "image", "budgets"))


def run_cohort(registry: Registry, stage_id: str, manifest: TrialManifest, setup: TrialSetup, *, cohort: str,
               manifest_pin: str | None = None) -> dict:
    """Checkpoint paired evidence under the caller's profile execution lock."""
    with registry.change() as state:
        entry = _staged(state, stage_id)
        incumbent = _active(state)
        if incumbent is not None and incumbent["route"] != setup.identity:
            raise ValueError("The canary route differs from the active policy's route. Disable it before staging a new route.")
        proposed = _batch(state, manifest, setup)
        if cohort == "confirmation" and not same_trial_settings(entry["canary"], proposed):
            raise ValueError("Confirmation must use the canary's route, image and budgets.")
        previous = entry.get(cohort)
        batch = entry[cohort] = _reserve(state, proposed, previous)
        if cohort == "confirmation":
            state["cycles"][entry["cycle"]]["confirmation_pin"] = manifest_pin
        if previous is None:
            registry.audit(f"{cohort}_started", candidate=stage_id, epoch=state["epoch"], tasks=len(batch["task_ids"]))

    def checkpoint(pair: dict) -> bool:
        with registry.change() as state:
            current = _staged(state, stage_id)[cohort]
            current["pairs"][pair["task_id"]] = pair
            evidence = _summary(current)
            regression = cohort == "confirmation" and bool(evidence["pass_regressions"])
            if regression or len(current["pairs"]) == len(current["task_ids"]):
                event = f"{cohort}_rejected" if regression else f"{cohort}_completed"
                registry.audit(event, candidate=stage_id, epoch=state["epoch"], evidence=evidence)
            return not regression

    summary = _summary(batch)
    stopped = cohort == "confirmation" and bool(summary["pass_regressions"])
    if not stopped and summary["completed_pairs"] < summary["total_pairs"]:
        run_trial(manifest, RetryPolicy.from_json(entry["policy"]), baseline=_policy(incumbent), setup=setup,
                  completed=batch["pairs"], on_pair=checkpoint)
    current = _staged(registry.read(), stage_id)[cohort]
    return {"candidate": stage_id, **_summary(current)}


def promote(registry: Registry, stage_id: str) -> dict:
    with registry.change() as state:
        entry = _staged(state, stage_id)
        return activate(registry, state, entry)


def activate(registry: Registry, state: dict, entry: dict, *, automatic: bool = False) -> dict:
    stage_id, batch = entry["id"], entry["canary"]
    if batch is None or not _summary(batch)["recommend"]:
        raise ValueError("Promotion requires a completed canary with known outcomes, zero lost passes, "
                         "a differing retry decision and fewer requests.")
    confirmation = entry.get("confirmation")
    if confirmation is not None and _summary(confirmation)["pass_regressions"]:
        raise ValueError("Promotion is blocked because confirmation lost a verified incumbent pass.")
    previous = state["active"]
    active = {"id": stage_id, "policy": entry["policy"], "route": batch["route"], "image": batch["image"],
              "budgets": batch["budgets"], "previous": previous}
    state["activations"][stage_id] = active
    state["active"] = stage_id
    state["epoch"] += 1
    cycle_id = entry.get("cycle")
    if cycle_id is not None:
        state["cycles"][cycle_id].update(status="promoted", reason=None, activation_epoch=state["epoch"],
                                         promotion="automatic" if automatic else "manual")
    registry.audit("automatically_promoted" if automatic else "promoted", active=stage_id, previous=previous,
                   epoch=state["epoch"], cycle=cycle_id)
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
        if not same_trial_settings(proposed, active):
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
        return {"active": None, "epoch": 0, "staged": [], "cycles": [], "audit": []}
    with registry.connection:
        registry.connection.execute("BEGIN")
        state = registry.read()
        entries = [{"id": entry["id"], "policy": entry["policy"], "incumbent": entry["incumbent"], "epoch": entry["epoch"],
                    "stale": entry["epoch"] != state["epoch"], "holdout_pass_divergences": entry["holdout_pass_divergences"],
                    "canary": _summary(entry["canary"]) if entry["canary"] is not None else None,
                    "confirmation": _summary(entry["confirmation"]) if entry.get("confirmation") is not None else None}
                   for entry in state["stages"].values()]
        cycles = [cycle_summary(state, item) for item in state.get("cycles", {}).values()]
        return {"active": _active(state), "epoch": state["epoch"], "staged": entries, "cycles": cycles, "audit": registry.history()}


def cycle_summary(state: dict, item: dict) -> dict:
    entry = state["stages"].get(item["candidate"], {})
    evidence = {cohort: _summary(entry[cohort]) if entry.get(cohort) is not None else None
                for cohort in ("canary", "confirmation")}
    status = item["status"]
    if status in {"staged", "awaiting_promotion"} and item["epoch"] != state["epoch"]:
        status = "stale"
    return {"id": item["id"], "status": status, "reason": item["reason"], "candidate": item["candidate"],
            "incumbent": item["incumbent"], "epoch": item["epoch"], "promotion": item.get("promotion"),
            "activation_epoch": item.get("activation_epoch"), **evidence}
