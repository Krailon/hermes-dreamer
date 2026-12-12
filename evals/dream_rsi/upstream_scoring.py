"""Run the upstream evaluator on a candidate from a repository discovery snapshot."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from sys import float_info
import tarfile
from tempfile import TemporaryFile
from time import monotonic

from hermes_cli.exploration_tree import Snapshot
from hermes_cli.exploration_tree_replay import is_score
from hermes_cli.exploration_trial import TrialSetup
from hermes_cli.exploration_trial_sandbox import CommandResult, SnapshotUnavailable, TrialDocker, WorkspaceUnavailable

from .upstream_assets import SMOKE
from .upstream_worker import MAX_RESULT_BYTES, RESULT_PREFIX


_WORKER = Path(__file__).with_name("upstream_worker.py")
_MAX_PROGRAM_BYTES = 256 * 1024
_VERIFICATION_SECONDS = {"sums_diffs": 240, "autocorrelation_third": 120,
                         "circle_packing_26": 600, "circle_packing_32": 600, SMOKE: 660}


def _read_program(snapshot: Snapshot) -> bytes | None:
    with tarfile.open(snapshot.path, mode="r|") as archive:
        program = None
        for entry in archive:
            if entry.name.removeprefix("./") != "program.py":
                continue
            if program is not None or not entry.isfile() or not 0 < entry.size <= _MAX_PROGRAM_BYTES:
                return None
            stream = archive.extractfile(entry)
            if stream is None:
                return None
            with stream:
                program = stream.read(_MAX_PROGRAM_BYTES + 1)
    return program


def _add(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    entry = tarfile.TarInfo(name)
    entry.size = len(content)
    archive.addfile(entry, BytesIO(content))


def _run(docker: TrialDocker, step: str, task: str, files: dict[str, bytes], timeout: float,
         *, submission: dict | None = None) -> CommandResult:
    with docker.workspace() as workspace, TemporaryFile() as archive, TemporaryFile() as source:
        with tarfile.open(fileobj=archive, mode="w") as bundle:
            _add(bundle, "worker.py", _WORKER.read_bytes())
            for name, contents in files.items():
                _add(bundle, name, contents)
        archive.seek(0)
        seeded = docker.run(workspace, "tar -xf -", timeout=60, source=archive)
        if seeded.exit_code != 0:
            raise SnapshotUnavailable("Could not seed the upstream evaluation container.")
        if submission is not None:
            source.write(json.dumps(submission, allow_nan=False, separators=(",", ":")).encode("utf-8"))
            source.seek(0)
        return docker.run(workspace, f"python3 -I /workspace/worker.py {step} {task}", timeout=timeout,
                          source=source if submission is not None else None,
                          output_limit=2 * MAX_RESULT_BYTES if step == "candidate" else 16_000)


def _parse(result: CommandResult) -> dict | None:
    if result.exit_code != 0:
        return None
    lines = [line[len(RESULT_PREFIX):] for line in result.output.splitlines() if line.startswith(RESULT_PREFIX)]
    if len(lines) != 1 or len(lines[0]) > MAX_RESULT_BYTES:
        return None
    try:
        value = json.loads(lines[0], parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _reject_constant(_name: str) -> None:
    raise ValueError("The evaluator returned a non-finite number.")


def _eval_score(result: CommandResult) -> int | float | None:
    payload = _parse(result)
    if payload is None or set(payload) != {"score", "valid"} or type(payload["valid"]) is not bool:
        return None
    score = payload["score"]
    if not is_score(score) or payload["valid"] != (score > 0):
        return None
    return score


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and -float_info.max <= value <= float_info.max


def _submission_valid(task: str, data: dict) -> bool:
    expected = {"solution", "reported"}
    if task == "autocorrelation_third":
        expected.update(("loss", "n_points"))
    if data.keys() != expected or not isinstance(data["solution"], list):
        return False
    if any(data[key] is not None and not _number(data[key]) for key in expected - {"solution"}):
        return False
    if task.startswith("circle_packing_"):
        return all(isinstance(row, list) and len(row) == 3 and all(map(_number, row)) for row in data["solution"])
    return all(map(_number, data["solution"]))


@dataclass(frozen=True)
class Evaluator:
    task: str
    source: bytes

    def _score(self, docker: TrialDocker, program: bytes, seconds: float) -> int | float | None:
        files = {"evaluator.py": self.source}
        if self.task == SMOKE:
            files["program.py"] = program
            return _eval_score(_run(docker, "score", self.task, files, seconds))
        data = _parse(_run(docker, "candidate", self.task, {"program.py": program}, seconds - 20))
        if data is None:
            return None
        if data == {"rejected": True}:
            return 0
        # The scorer sees data from the candidate, and has no access to its source or files.
        if not _submission_valid(self.task, data):
            return 0
        return _eval_score(_run(docker, "score", self.task, files, 20, submission=data))

    def verify(self, docker: TrialDocker, program: bytes | None, *, seconds: float | None = None) -> dict:
        started = monotonic()
        try:
            score = 0 if program is None else self._score(docker, program, seconds or _VERIFICATION_SECONDS[self.task])
        except (SnapshotUnavailable, WorkspaceUnavailable, TimeoutError):
            score = None
        outcome = ("unknown" if score is None else "pass" if score > 0 else "fail")
        return {"outcome": outcome, "score": score, "exit_code": None, "elapsed_ms": round((monotonic() - started) * 1000)}

    def __call__(self, setup: TrialSetup, snapshot: Snapshot) -> dict:
        try:
            program = _read_program(snapshot)
        except (OSError, tarfile.TarError, EOFError):
            return {"outcome": "unknown", "score": None, "exit_code": None, "elapsed_ms": None}
        return self.verify(setup.docker, program, seconds=setup.timeout(_VERIFICATION_SECONDS[self.task]))
