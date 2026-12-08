"""Collect a bounded, verified discovery tree on one pinned repository task."""

from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from hermes_cli.exploration_frontier import STOP, ActionPlan, Attempt, Bounds, Frontier
from hermes_cli.exploration_search_policy import SearchPolicy
from hermes_cli.exploration_trial import TrialManifest, TrialSetup, _run_agent, _snapshot, _verification, prepare_trial
from hermes_cli.exploration_trial_sandbox import MAX_SNAPSHOT_BYTES, SnapshotUnavailable, WorkspaceUnavailable
from utils import atomic_json_write


@dataclass(frozen=True)
class Snapshot:
    path: Path
    digest: str


SnapshotVerifier = Callable[[TrialSetup, Snapshot], dict]


def _base_snapshot(manifest: TrialManifest, path: Path, setup: TrialSetup | None) -> Snapshot:
    _snapshot(manifest.tasks[0], path, timeout=setup.timeout if setup and setup.remaining is not None else None)
    if path.stat().st_size > MAX_SNAPSHOT_BYTES:
        raise ValueError("Pinned Git snapshot exceeds the 64 MiB limit.")
    with path.open("rb") as stream:
        return Snapshot(path, file_digest(stream, "sha256").hexdigest())


def _verify(setup: TrialSetup, manifest: TrialManifest, snapshot: Snapshot) -> dict:
    start = monotonic()
    verifier = manifest.tasks[0].verifier
    if setup.command_guard is not None and not setup.command_guard(verifier):
        return {"outcome": "unknown", "exit_code": None, "elapsed_ms": 0}
    try:
        with setup.docker.workspace() as workspace:
            setup.docker.seed(workspace, snapshot.path)
            result = setup.docker.run(workspace, verifier, timeout=setup.timeout(manifest.budgets["verify_seconds"]))
            exit_code = result.exit_code
    except (SnapshotUnavailable, WorkspaceUnavailable):
        exit_code = None
    return {"outcome": _verification(exit_code), "exit_code": exit_code, "elapsed_ms": round((monotonic() - start) * 1000)}


def _collect_attempt(attempt: Attempt, source: Snapshot, parent_result: dict | None, manifest: TrialManifest,
                     setup: TrialSetup, scratch: Path, verifier: SnapshotVerifier | None) -> tuple[dict, Snapshot | None]:
    task = manifest.tasks[0]
    if parent_result is not None:
        feedback = f"The parent attempt's verifier outcome was {parent_result['outcome']}."
        if parent_result.get("score") is not None:
            feedback += f" Its measured score was {parent_result['score']} (higher is better)."
        task = replace(task, prompt=f"{task.prompt}\n\nContinue from the supplied repository files. "
                                    f"{feedback}")
    start = monotonic()
    archive = scratch / f"{attempt.id}.tar"
    metrics = {"root_harness_requests": None, "tokens": None, "turn_elapsed_ms": None}
    verification = {"outcome": "unknown", "exit_code": None, "elapsed_ms": None}
    snapshot = None
    artifact_error = None
    turn_completed = False
    try:
        with setup.docker.workspace() as workspace:
            setup.docker.seed(workspace, source.path)
            result = _run_agent(task, setup, workspace, manifest, None, None, scratch / attempt.id)
            metrics = {key: result[key] for key in metrics}
            turn_completed = result.get("turn_completed", False)
            snapshot = Snapshot(archive, setup.docker.snapshot(workspace, archive))
    except SnapshotUnavailable as exc:
        archive.unlink(missing_ok=True)
        artifact_error = exc.reason
    except WorkspaceUnavailable:
        artifact_error = "workspace_unavailable"
    if verifier is None:
        if snapshot is not None:
            verification = _verify(setup, manifest, snapshot)
    elif snapshot is not None and turn_completed:
        verification = verifier(setup, snapshot)
    else:
        verification["score"] = None
    return {"attempt_id": attempt.id, "branch_id": attempt.branch_id, "parent_id": attempt.parent_id,
            "input_digest": source.digest, "output_digest": snapshot.digest if snapshot else None,
            "artifact_error": artifact_error, "verification": verification,
            "elapsed_ms": round((monotonic() - start) * 1000), **metrics}, snapshot


def _serial_groups(frontier: Frontier, policy: ActionPlan | SearchPolicy | None,
                   outcomes: dict[str, str]) -> Iterator[tuple[str, ...]]:
    if isinstance(policy, ActionPlan):
        yield from policy.groups
    else:
        yield from (policy or SearchPolicy()).groups(frontier, outcomes)


def _validate_live_policy(bounds: Bounds, budget: int, policy: ActionPlan) -> None:
    frontier = Frontier(bounds, budget)
    for ids in policy.groups:
        if len(ids) != 1:
            raise ValueError("Live collection accepts one attempt per step. Use replay-tree for parallel groups.")
        attempts = frontier.select(ids)
        # Preflight assuming each attempt produces a usable snapshot. Execution
        # checks the real frontier again after observing each result.
        frontier.complete(attempts, set(ids))


def _collect(tree: dict, manifest: TrialManifest, setup: TrialSetup, base: Snapshot,
             scratch: Path, output: Path, frontier: Frontier, policy: ActionPlan | SearchPolicy | None,
             verifier: SnapshotVerifier | None) -> None:
    parents: dict[str, tuple[Snapshot, dict]] = {}
    outcomes: dict[str, str] = {}
    for ids in _serial_groups(frontier, policy, outcomes):
        attempts = frontier.select(ids)
        attempt, = attempts
        tree["decisions"].append({"available": frontier.actions(), "selected": attempt.action()})
        source, parent = parents.pop(attempt.parent_id) if attempt.parent_id is not None else (base, None)
        record, snapshot = _collect_attempt(attempt, source, parent, manifest, setup, scratch, verifier)
        tree["attempts"].append(record)
        outcomes[attempt.id] = record["verification"]["outcome"]
        if attempt.parent_id is not None:
            source.path.unlink()
        if snapshot is not None:
            if attempt.depth < frontier.max_refinements:
                parents[attempt.id] = (snapshot, record["verification"])
            else:
                snapshot.path.unlink()
        frontier.complete(attempts, {attempt.id} if snapshot is not None else set())
        atomic_json_write(output, tree, mode=0o600)
    tree["decisions"].append({"available": frontier.actions(), "selected": STOP})


def collect_tree(manifest: TrialManifest, output: Path, *, branches: int = 2, refinements: int = 1,
                 policy: ActionPlan | SearchPolicy | None = None, budget: int | None = None,
                 setup: TrialSetup | None = None, verifier: SnapshotVerifier | None = None) -> dict:
    if len(manifest.tasks) != 1:
        raise ValueError("Repository discovery collection requires exactly one task.")
    bounds = Bounds(branches, refinements)
    frontier = Frontier(bounds, budget)
    if isinstance(policy, ActionPlan):
        _validate_live_policy(bounds, frontier.remaining, policy)

    task = manifest.tasks[0]
    with TemporaryDirectory(prefix="hermes-discovery-") as directory:
        scratch = Path(directory)
        base = _base_snapshot(manifest, scratch / "base.tar", setup)
        setup = setup or prepare_trial(manifest)
        tree = {"version": 1, "kind": "repository-discovery-tree", "run_id": uuid4().hex, "status": "running",
                "task_id": task.id, "commit": task.commit, "base_digest": base.digest, "image": setup.docker.image,
                "verifier_digest": sha256(task.verifier.encode()).hexdigest(),
                "route": setup.identity, "budget": {"branches": branches, "refinements_per_branch": refinements,
                                                     "max_attempts": bounds.max_attempts,
                                                     "attempt_limit": frontier.remaining,
                                                     "per_attempt": manifest.budgets},
                "attempts": [], "decisions": []}
        atomic_json_write(output, tree, mode=0o600)
        try:
            _collect(tree, manifest, setup, base, scratch, output, frontier, policy, verifier)
        except KeyboardInterrupt:
            tree["status"] = "interrupted"
            atomic_json_write(output, tree, mode=0o600)
            raise
        except (OSError, RuntimeError, ValueError, SubprocessError):
            tree["status"] = "failed"
            with suppress(OSError):
                atomic_json_write(output, tree, mode=0o600)
            raise
        tree["status"] = "completed"
        atomic_json_write(output, tree, mode=0o600)
        return tree
