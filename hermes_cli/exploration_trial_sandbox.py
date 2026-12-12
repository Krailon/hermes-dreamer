"""Disposable, networkless Docker workspaces for operator-requested trials."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from typing import BinaryIO
from uuid import uuid4

from agent.memory_provider import spawn_context_thread
from terminal_backends.docker import find_docker
from terminal_backends.environment_output import _BoundedOutputCollector
from terminal_backends.remote_common import run_capture


MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None
    output: str = ""


class SnapshotUnavailable(ValueError):
    """The workspace could not be exported or seeded from its archive."""

    def __init__(self, message: str, *, reason: str = "snapshot_unavailable") -> None:
        super().__init__(message)
        self.reason = reason


class WorkspaceUnavailable(ValueError):
    """Docker could not allocate a disposable workspace."""


class TrialDocker:
    _remaining = None

    def __init__(self, image: str, *, remaining=None):
        self._remaining = remaining
        executable = find_docker()
        if not executable:
            raise ValueError("Paired trials require a local Docker executable and daemon.")
        self.executable = executable
        self._require_local_daemon()
        checked = self._control("image", "inspect", "--format", "{{.Id}}", image)
        if checked.returncode != 0:
            raise ValueError(f"Could not inspect the locally pinned trial image: {checked.stderr.strip()}")
        self.image = checked.stdout.strip()
        if not self.image.startswith("sha256:"):
            raise ValueError("Docker did not resolve the trial image to an image ID.")
        with self.workspace() as workspace:
            check = self.run(workspace, "command -v tar >/dev/null && test -w /workspace", timeout=15)
            if check.exit_code != 0:
                raise ValueError("The trial image must provide /bin/sh, tar, and a writable /workspace.")

    def _control(self, *args: str):
        # Cleanup still needs to remove the isolated workspace after a deadline or interrupt.
        cleanup = args[0] == "rm" or args[:2] in {("volume", "rm"), ("volume", "inspect"), ("container", "inspect")}
        return run_capture([self.executable, *args], timeout=20 if cleanup else self._timeout(20))

    def _timeout(self, seconds: float) -> float:
        timeout = min(seconds, self._remaining()) if self._remaining is not None else seconds
        if timeout <= 0:
            raise TimeoutError("The verified search time budget is exhausted.")
        return timeout

    def _require_local_daemon(self) -> None:
        host = None if os.environ.get("DOCKER_CONTEXT") else os.environ.get("DOCKER_HOST")
        if not host:
            context = self._control("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
            if context.returncode != 0:
                raise ValueError("Could not resolve the local Docker context for paired trials.")
            host = context.stdout.strip()
        if not host.startswith(("unix://", "npipe:////./pipe/")):
            raise ValueError("Paired trials require a local Docker socket or named pipe.")

    @contextmanager
    def workspace(self):
        name = f"hermes-exploration-{uuid4().hex}"
        try:
            created = self._control("volume", "create", "--driver", "local", name)
            if created.returncode != 0:
                raise WorkspaceUnavailable(f"Could not allocate a disposable trial workspace: {created.stderr.strip()}")
            yield name
        finally:
            removed = self._control("volume", "rm", name)
            if removed.returncode and self._control("volume", "inspect", name).returncode == 0:
                raise ValueError(f"Could not remove disposable trial workspace {name}.")

    def seed(self, workspace: str, archive: Path) -> None:
        with archive.open("rb") as source:
            result = self.run(workspace, "tar -xf -", timeout=60, source=source)
        if result.exit_code != 0:
            raise SnapshotUnavailable("Could not materialize the snapshot in the trial workspace.", reason="seed_failed")

    @contextmanager
    def _container(self, workspace: str, command: str):
        name = f"hermes-exploration-{uuid4().hex}"
        try:
            created = self._control(
                "create", "--name", name, "--pull=never", "--network=none", "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--no-healthcheck",
                "--pids-limit=128", "--memory=1g", "--cpus=2", "--ulimit", "fsize=268435456",
                "--log-driver=none", "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m", "--interactive",  # no-tmp: ok — container mount
                "--mount", f"type=volume,source={workspace},target=/workspace,volume-nocopy",
                "--workdir", "/workspace", "--user", "0:0", "--env", "HOME=/tmp",  # no-tmp: ok — container home
                "--entrypoint", "/bin/sh",
                self.image, "-c", command,
            )
            yield name if created.returncode == 0 else None
        finally:
            removed = self._control("rm", "--force", "--volumes", name)
            if removed.returncode and self._control("container", "inspect", name).returncode == 0:
                raise ValueError(f"Could not remove disposable trial container {name}.")

    def _exit_code(self, name: str) -> int | None:
        state = self._control("inspect", "--format", "{{.State.Status}} {{.State.OOMKilled}} {{.State.ExitCode}}", name)
        fields = state.stdout.split()
        if state.returncode or len(fields) != 3 or fields[:2] != ["exited", "false"] or not fields[2].isdigit():
            return None
        return int(fields[2])

    def run(self, workspace: str, command: str, *, timeout: float, source: BinaryIO | None = None,
            output_limit: int = 16_000) -> CommandResult:
        try:
            with self._container(workspace, command) as name:
                if name is None:
                    return CommandResult(None)
                output = self._start(name, source, self._timeout(timeout), output_limit)
                return CommandResult(self._exit_code(name), output)
        except subprocess.TimeoutExpired:
            return CommandResult(None)

    def snapshot(self, workspace: str, archive: Path) -> str:
        """Keep the tar byte stream separate from diagnostics and out of host extraction paths."""
        try:
            with self._container(workspace, "tar -cf - .") as name:
                if name is None:
                    raise SnapshotUnavailable("Could not start a container to export the workspace.")
                digest = self._stream_snapshot(name, archive)
                if self._exit_code(name) != 0:
                    raise SnapshotUnavailable("Workspace snapshot export failed.")
                return digest
        except subprocess.TimeoutExpired as exc:
            raise SnapshotUnavailable("Workspace snapshot export timed out.", reason="snapshot_timeout") from exc

    def _stream_snapshot(self, name: str, archive: Path) -> str:
        digest = sha256()
        problems: list[Exception] = []
        args = [self.executable, "start", "--attach", name]
        timeout = self._timeout(60)
        with archive.open("xb") as target, subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as process:
            stdout = process.stdout
            assert stdout is not None

            def drain() -> None:
                size = 0
                try:
                    for chunk in iter(lambda: stdout.read(64 * 1024), b""):
                        size += len(chunk)
                        if size > MAX_SNAPSHOT_BYTES:
                            raise SnapshotUnavailable("Workspace snapshot exceeds the 64 MiB limit.", reason="snapshot_too_large")
                        target.write(chunk)
                        digest.update(chunk)
                except (OSError, SnapshotUnavailable) as exc:
                    problems.append(exc)
                    if process.poll() is None:
                        process.kill()

            self._wait_for_output(process, drain, timeout=timeout)
            if problems:
                if isinstance(problems[0], SnapshotUnavailable):
                    raise problems[0]
                raise SnapshotUnavailable("Could not save the workspace snapshot.") from problems[0]
            if process.returncode != 0 or target.tell() == 0:
                raise SnapshotUnavailable("Workspace snapshot export failed.")
        return digest.hexdigest()

    def _start(self, name: str, source: BinaryIO | None, timeout: float, output_limit: int) -> str:
        capture = _BoundedOutputCollector(output_limit)
        args = [self.executable, "start", "--attach"]
        if source is not None:
            args.append("--interactive")
        with subprocess.Popen([*args, name], stdin=source if source is not None else subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            stdout = process.stdout
            assert stdout is not None

            def drain() -> None:
                for chunk in iter(lambda: stdout.read(4096), ""):
                    capture.append(chunk)

            self._wait_for_output(process, drain, timeout=timeout)
        return capture.render()

    @staticmethod
    def _wait_for_output(process: subprocess.Popen, drain, *, timeout: float) -> None:
        reader = spawn_context_thread(drain, name="exploration-trial-output")
        reader.start()
        try:
            process.wait(timeout=timeout)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join()
