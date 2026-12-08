"""Collect a bounded, verified discovery tree on one pinned repository task."""

from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from hermes_cli.exploration_trial import TrialManifest, TrialSetup, _run_agent, _snapshot, _verification, prepare_trial
from hermes_cli.exploration_trial_sandbox import MAX_SNAPSHOT_BYTES, SnapshotUnavailable, WorkspaceUnavailable
from utils import atomic_json_write


@dataclass(frozen=True)
class Attempt:
    branch_id: int
    depth: int = 0
    parent_id: str | None = None

    @property
    def id(self) -> str:
        return f"branch-{self.branch_id}-attempt-{self.depth}"

    def action(self) -> dict:
        return {"kind": "start" if self.parent_id is None else "refine", "attempt_id": self.id,
                "branch_id": self.branch_id, "parent_id": self.parent_id}


@dataclass(frozen=True)
class Snapshot:
    path: Path
    digest: str


def _base_snapshot(manifest: TrialManifest, path: Path) -> Snapshot:
    _snapshot(manifest.tasks[0], path)
    if path.stat().st_size > MAX_SNAPSHOT_BYTES:
        raise ValueError("Pinned Git snapshot exceeds the 64 MiB limit.")
    with path.open("rb") as stream:
        return Snapshot(path, file_digest(stream, "sha256").hexdigest())


def _verify(setup: TrialSetup, manifest: TrialManifest, snapshot: Snapshot) -> dict:
    start = monotonic()
    try:
        with setup.docker.workspace() as workspace:
            setup.docker.seed(workspace, snapshot.path)
            result = setup.docker.run(workspace, manifest.tasks[0].verifier, timeout=manifest.budgets["verify_seconds"])
            exit_code = result.exit_code
    except (SnapshotUnavailable, WorkspaceUnavailable):
        exit_code = None
    return {"outcome": _verification(exit_code), "exit_code": exit_code, "elapsed_ms": round((monotonic() - start) * 1000)}


def _collect_attempt(attempt: Attempt, source: Snapshot, parent_verdict: str | None, manifest: TrialManifest,
                     setup: TrialSetup, scratch: Path) -> tuple[dict, Snapshot | None]:
    task = manifest.tasks[0]
    if parent_verdict is not None:
        task = replace(task, prompt=f"{task.prompt}\n\nContinue from the supplied repository files. "
                                    f"The parent attempt's verifier outcome was {parent_verdict}.")
    start = monotonic()
    archive = scratch / f"{attempt.id}.tar"
    metrics = {"root_harness_requests": None, "tokens": None, "turn_elapsed_ms": None}
    verification = {"outcome": "unknown", "exit_code": None, "elapsed_ms": None}
    snapshot = None
    artifact_error = None
    try:
        with setup.docker.workspace() as workspace:
            setup.docker.seed(workspace, source.path)
            result = _run_agent(task, setup, workspace, manifest, None, None, scratch / attempt.id)
            metrics = {key: result[key] for key in metrics}
            snapshot = Snapshot(archive, setup.docker.snapshot(workspace, archive))
    except SnapshotUnavailable as exc:
        archive.unlink(missing_ok=True)
        artifact_error = exc.reason
    except WorkspaceUnavailable:
        artifact_error = "workspace_unavailable"
    if snapshot is not None:
        verification = _verify(setup, manifest, snapshot)
    return {"attempt_id": attempt.id, "branch_id": attempt.branch_id, "parent_id": attempt.parent_id,
            "input_digest": source.digest, "output_digest": snapshot.digest if snapshot else None,
            "artifact_error": artifact_error, "verification": verification,
            "elapsed_ms": round((monotonic() - start) * 1000), **metrics}, snapshot


def _collect(tree: dict, manifest: TrialManifest, setup: TrialSetup, base: Snapshot,
             scratch: Path, output: Path) -> None:
    frontier = deque(Attempt(branch) for branch in range(1, tree["budget"]["branches"] + 1))
    parents: dict[str, tuple[Snapshot, str]] = {}
    stop = {"kind": "stop"}
    while frontier:
        available = [pending.action() for pending in frontier] + [stop]
        attempt = frontier.popleft()
        tree["decisions"].append({"available": available, "selected": attempt.action()})
        source, verdict = parents.pop(attempt.parent_id) if attempt.parent_id is not None else (base, None)
        record, snapshot = _collect_attempt(attempt, source, verdict, manifest, setup, scratch)
        tree["attempts"].append(record)
        if attempt.parent_id is not None:
            source.path.unlink()
        if snapshot is not None:
            if attempt.depth < tree["budget"]["refinements_per_branch"]:
                frontier.append(Attempt(attempt.branch_id, attempt.depth + 1, attempt.id))
                parents[attempt.id] = (snapshot, record["verification"]["outcome"])
            else:
                snapshot.path.unlink()
        atomic_json_write(output, tree, mode=0o600)
    tree["decisions"].append({"available": [stop], "selected": stop})


def collect_tree(manifest: TrialManifest, output: Path, *, branches: int = 2, refinements: int = 1) -> None:
    if len(manifest.tasks) != 1:
        raise ValueError("Repository discovery collection requires exactly one task.")
    if type(branches) is not int or not 1 <= branches <= 4 or type(refinements) is not int or not 0 <= refinements <= 2:
        raise ValueError("Choose 1–4 branches and 0–2 refinements per branch.")

    task = manifest.tasks[0]
    with TemporaryDirectory(prefix="hermes-discovery-") as directory:
        scratch = Path(directory)
        base = _base_snapshot(manifest, scratch / "base.tar")
        setup = prepare_trial(manifest)
        tree = {"version": 1, "kind": "repository-discovery-tree", "run_id": uuid4().hex, "status": "running",
                "task_id": task.id, "commit": task.commit, "base_digest": base.digest, "image": setup.docker.image,
                "verifier_digest": sha256(task.verifier.encode()).hexdigest(),
                "route": setup.identity, "budget": {"branches": branches, "refinements_per_branch": refinements,
                                                     "max_attempts": branches * (refinements + 1),
                                                     "per_attempt": manifest.budgets},
                "attempts": [], "decisions": []}
        atomic_json_write(output, tree, mode=0o600)
        try:
            _collect(tree, manifest, setup, base, scratch, output)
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
