"""Prepare the pinned SimpleTES CPU workloads used by the upstream benchmark."""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from hermes_cli.exploration_analysis import read_json
from hermes_cli.exploration_trial import Task
from hermes_platform.resolver import locate_command
from utils import atomic_json_write


REVISION = "47d3413da1d85dc24341219d47452d2601e56a57"
SOURCE = f"https://raw.githubusercontent.com/wq-will/SimpleTES/{REVISION}"
TASKS = {
    "sums_diffs": "sums_diffs/sums_diffs",
    "autocorrelation_third": "autocorrelation/autocorrelation_third",
    "circle_packing_26": "circle_packing/circle_packing_26",
    "circle_packing_32": "circle_packing/circle_packing_32",
    "lasso_path": "numerical_tasks/lasso_path",
}
TRAIN = "sums_diffs"
HOLDOUT = "autocorrelation_third"
FINAL = ("circle_packing_26", "circle_packing_32")
SMOKE = "lasso_path"


def _fetch(relative: str) -> bytes:
    with urlopen(f"{SOURCE}/{relative}", timeout=30) as response:
        content = response.read(1_048_577)
    if not 0 < len(content) <= 1_048_576:
        raise ValueError(f"Unexpected size for the upstream asset {relative}.")
    return content


def _git(directory: Path, *args: str) -> bytes:
    git = locate_command("git").command
    if not git:
        raise ValueError("The upstream benchmark requires Git.")
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")
    return subprocess.check_output([*git, "-C", str(directory), "-c", f"core.hooksPath={os.devnull}", *args],
                                   env=env, timeout=30)


def _files(task: str) -> dict[str, str]:
    return {f"{task}.txt": "problem.txt", "init_program.py": "repository/program.py", "evaluator.py": "evaluator.py"}


def prepare(workspace: Path) -> dict:
    destination = workspace / "assets"
    workspace.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f"Prepared assets already exist at {destination}.")
    with TemporaryDirectory(dir=workspace, prefix=".prepare-") as scratch:
        assets = Path(scratch) / "assets"
        assets.mkdir()
        license_bytes = _fetch("LICENSE")
        (assets / "LICENSE.SimpleTES").write_bytes(license_bytes)
        manifest = {"version": 1, "revision": REVISION, "source": SOURCE,
                    "license_sha256": sha256(license_bytes).hexdigest(), "tasks": {}}
        for task, subdir in TASKS.items():
            folder = assets / task
            repo = folder / "repository"
            repo.mkdir(parents=True)
            hashes = {}
            for source_name, target_name in _files(task).items():
                content = _fetch(f"datasets/{subdir}/{source_name}")
                (folder / target_name).write_bytes(content)
                hashes[target_name] = sha256(content).hexdigest()
            _git(repo, "init", "-q")
            _git(repo, "add", "--", "program.py")
            _git(repo, "-c", "user.name=Hermes benchmark", "-c", "user.email=benchmark@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "Pin upstream SimpleTES seed")
            commit = _git(repo, "rev-parse", "HEAD").decode("ascii").strip()
            manifest["tasks"][task] = {"commit": commit, "files": hashes}
        atomic_json_write(assets / "manifest.json", manifest, mode=0o600)
        assets.rename(destination)
    return manifest


def load(workspace: Path) -> tuple[dict, dict[str, Task]]:
    assets = workspace / "assets"
    manifest = read_json(assets / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("revision") != REVISION or manifest.get("version") != 1
            or set(manifest.get("tasks", {})) != TASKS.keys()
            or sha256((assets / "LICENSE.SimpleTES").read_bytes()).hexdigest() != manifest.get("license_sha256")):
        raise ValueError("The workspace does not contain the pinned upstream asset manifest.")
    tasks = {}
    for task, record in manifest["tasks"].items():
        folder = assets / task
        if set(record["files"]) != set(_files(task).values()):
            raise ValueError(f"Incomplete prepared assets for {task}.")
        for name, digest in record["files"].items():
            if sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Prepared asset changed for {task}: {name}.")
        commit = record.get("commit")
        if not isinstance(commit, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
            raise ValueError(f"Invalid pinned Git commit for {task}.")
        seed = _git(folder / "repository", "cat-file", "blob", f"{commit}:program.py")
        if sha256(seed).hexdigest() != record["files"]["repository/program.py"]:
            raise ValueError(f"Pinned Git seed changed for {task}.")
        problem = (folder / "problem.txt").read_text(encoding="utf-8")
        prompt = (f"{problem}\n\nThe initial program is /workspace/program.py. "
                  "Apply the change to that file, preserving the evaluator's entry point. "
                  "The external evaluator scores the saved file after this turn.")
        tasks[task] = Task(task, folder / "repository", commit, prompt,
                           f'SimpleTES {task} evaluator {record["files"]["evaluator.py"]}')
    return manifest, tasks
