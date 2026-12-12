"""Resumable ordinary-session improvement with invocation-scoped promotion."""

import hmac
import re
import sqlite3

from agent.exploration_deployment_store import Registry, canonical_json
from agent.exploration_retry_policy import RetryPolicy
from hermes_cli import exploration_deploy as rollout
from hermes_cli.exploration_analysis import learn, load_runs, replay
from hermes_cli.exploration_trial import TrialManifest, prepare_trial


_FINISHED = frozenset({"no_improvement", "rejected", "promoted"})


def _manifest_pin(state: dict, manifest: TrialManifest, tasks: list) -> str:
    inputs = [manifest.provider, manifest.model, manifest.image, manifest.budgets, tasks]
    return hmac.digest(bytes.fromhex(state["task_key"]), canonical_json(inputs).encode(), "sha256").hex()


def _inputs(state: dict, train: list[str], holdout: list[str], canary: TrialManifest,
            confirmation: TrialManifest | None) -> tuple[dict, str | None]:
    primary_tasks = rollout.task_inputs(state, canary)
    primary = {"train": train, "holdout": holdout, "canary": _manifest_pin(state, canary, primary_tasks)}
    if confirmation is None:
        return primary, None
    secondary_tasks = rollout.task_inputs(state, confirmation)
    if {item[1] for item in primary_tasks} & {item[1] for item in secondary_tasks}:
        raise ValueError("Canary and confirmation tasks must be disjoint, including tasks with different labels.")
    return primary, _manifest_pin(state, confirmation, secondary_tasks)


def _current(state: dict, cycle_id: str) -> dict:
    item = state["cycles"][cycle_id]
    if item["status"] not in _FINISHED and (item["epoch"], item["incumbent"]) != (state["epoch"], state["active"]):
        raise ValueError("The cycle's incumbent revision changed. Start a new cycle.")
    return item


def _resume(state: dict, cycle_id: str, inputs: dict, confirmation_pin: str | None) -> dict:
    item = _current(state, cycle_id)
    if item["inputs"] != inputs or (confirmation_pin is not None
                                    and item["confirmation_pin"] not in {None, confirmation_pin}):
        raise ValueError("Resume the cycle with its original capture cohorts and trial manifests.")
    return item


def _start(registry: Registry, cycle_id: str, inputs: dict, initial: dict) -> dict:
    verified = learn(registry.home, inputs["train"], inputs["holdout"])
    with registry.change() as state:
        if state["epoch"] != initial["epoch"]:
            raise ValueError("The cycle's incumbent revision changed. Start a new cycle.")
        incumbent = state["activations"].get(state["active"], {})
        nominated = verified["candidate"]
        item = {"id": cycle_id, "inputs": inputs, "confirmation_pin": None, "candidate": None,
                "incumbent": state["active"], "epoch": state["epoch"], "status": "no_improvement",
                "reason": "no_different_candidate"}
        state.setdefault("cycles", {})[cycle_id] = item
        if nominated is not None and nominated != incumbent.get("policy"):
            entry = rollout.stage_verified(registry, state, verified, cycle_id=cycle_id)
            item.update(candidate=entry["id"], status="staged", reason=None)
        registry.audit("cycle_started", cycle=cycle_id, candidate=item["candidate"], epoch=item["epoch"],
                       status=item["status"], reason=item["reason"])
        return item


def _record_stop(registry: Registry, state: dict, item: dict, status: str, reason: str) -> dict:
    if (item["status"], item["reason"]) != (status, reason):
        item.update(status=status, reason=reason)
        registry.audit("cycle_stopped", cycle=item["id"], candidate=item["candidate"], epoch=item["epoch"],
                       status=status, reason=reason)
    return rollout.cycle_summary(state, item)


def _stop(registry: Registry, cycle_id: str, status: str, reason: str) -> dict:
    with registry.change() as state:
        item = _current(state, cycle_id)
        if item["status"] in _FINISHED:
            return rollout.cycle_summary(state, item)
        return _record_stop(registry, state, item, status, reason)


def _auto_objection(registry: Registry, state: dict, entry: dict) -> str | None:
    candidate = RetryPolicy.from_json(entry["policy"])
    configured = entry["canary"]["route"]["attempts"]
    incumbent = state["activations"].get(state["active"])
    incumbent_limit = RetryPolicy.from_json(incumbent["policy"]).limit(configured) if incumbent else configured
    if incumbent_limit - candidate.limit(configured) != 1:
        return "retry_ceiling_must_drop_by_one"
    try:
        held_out = replay(load_runs(registry.home, entry["holdout_ids"]), candidate)["runs"]
    except (OSError, sqlite3.Error, ValueError):
        return "holdout_evidence_unavailable"
    verified_passes = [run for run in held_out if run["observed"]["outcome"] == "pass"]
    if not verified_passes or any(run["coverage"] != "complete" or run["first_divergence"] is not None
                                  for run in verified_passes):
        return "holdout_requires_supported_unchanged_verified_passes"
    return None


def _activate_if_eligible(registry: Registry, cycle_id: str) -> dict:
    with registry.change() as state:
        item = _current(state, cycle_id)
        if item["status"] in _FINISHED:
            return rollout.cycle_summary(state, item)
        entry = rollout._staged(state, item["candidate"])
        summary = rollout.cycle_summary(state, item)
        if any(summary[cohort]["pass_regressions"] for cohort in ("canary", "confirmation")):
            return _record_stop(registry, state, item, "rejected", "verified_pass_regression")
        if not summary["canary"]["recommend"]:
            return _record_stop(registry, state, item, "rejected", "canary_failed")
        if not summary["confirmation"]["recommend"]:
            return _record_stop(registry, state, item, "awaiting_promotion", "confirmation_failed")
        if not rollout.same_trial_settings(entry["canary"], entry["confirmation"]):
            raise ValueError("Confirmation must use the canary's route, image and budgets.")
        if set(entry["canary"]["fingerprints"]) & set(entry["confirmation"]["fingerprints"]):
            raise ValueError("Canary and confirmation tasks must be disjoint.")
        reason = _auto_objection(registry, state, entry)
        if reason is not None:
            return _record_stop(registry, state, item, "awaiting_promotion", reason)
        rollout.activate(registry, state, entry, automatic=True)
        return rollout.cycle_summary(state, item)


def _advance(registry: Registry, item: dict, canary: TrialManifest, confirmation: TrialManifest | None,
             *, auto_promote: bool, confirmation_pin: str | None) -> dict:
    stage_id, cycle_id = item["candidate"], item["id"]
    rollout._staged(registry.read(), stage_id)
    setup = prepare_trial(canary, deployment=True)
    primary = rollout.run_cohort(registry, stage_id, canary, setup, cohort="canary")
    state = registry.read()
    entry = rollout._staged(state, stage_id)
    secondary = rollout.cycle_summary(state, item)["confirmation"]
    if primary["pass_regressions"] or (secondary is not None and secondary["pass_regressions"]):
        return _stop(registry, cycle_id, "rejected", "verified_pass_regression")
    if not primary["recommend"]:
        return _stop(registry, cycle_id, "rejected", "canary_failed")
    if not auto_promote or confirmation is None:
        return _stop(registry, cycle_id, "awaiting_promotion", item["reason"] or "explicit_promotion_required")
    reason = _auto_objection(registry, state, entry)
    if reason is not None:
        return _stop(registry, cycle_id, "awaiting_promotion", reason)
    confirmation_setup = prepare_trial(confirmation, deployment=True)
    rollout.run_cohort(registry, stage_id, confirmation, confirmation_setup, cohort="confirmation",
                       manifest_pin=confirmation_pin)
    return _activate_if_eligible(registry, cycle_id)


def cycle(registry: Registry, cycle_id: str, train: list[str], holdout: list[str], canary: TrialManifest, *,
          auto_promote: bool = False, confirmation: TrialManifest | None = None) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cycle_id):
        raise ValueError("Use a cycle ID with 1–64 letters, digits, dots, underscores or hyphens, starting with a letter or digit.")
    if auto_promote and confirmation is None:
        raise ValueError("--auto-promote requires --confirmation-tasks for this invocation.")
    with registry.execution_lock():
        initial = registry.read()
        inputs, pin = _inputs(initial, train, holdout, canary, confirmation)
        if cycle_id in initial.get("cycles", {}):
            item = _resume(initial, cycle_id, inputs, pin)
        else:
            item = _start(registry, cycle_id, inputs, initial)
        if item["status"] in _FINISHED:
            return rollout.cycle_summary(registry.read(), item)
        return _advance(registry, item, canary, confirmation, auto_promote=auto_promote, confirmation_pin=pin)
