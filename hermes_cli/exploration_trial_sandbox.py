"""Disposable, networkless Docker workspaces for operator-requested trials."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import BinaryIO
from uuid import uuid4

from agent.memory_provider import spawn_context_thread
from terminal_backends.docker import find_docker
from terminal_backends.environment_output import _BoundedOutputCollector
from terminal_backends.remote_common import run_capture


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None
    output: str = ""


class TrialDocker:
    def __init__(self, image: str):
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
        return run_capture([self.executable, *args], timeout=20)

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
                raise ValueError(f"Could not allocate a disposable trial workspace: {created.stderr.strip()}")
            yield name
        finally:
            removed = self._control("volume", "rm", name)
            if removed.returncode and self._control("volume", "inspect", name).returncode == 0:
                raise ValueError(f"Could not remove disposable trial workspace {name}.")

    def seed(self, workspace: str, archive: Path) -> None:
        with archive.open("rb") as source:
            result = self.run(workspace, "tar -xf -", timeout=60, source=source)
        if result.exit_code != 0:
            raise ValueError("Could not materialize the pinned Git snapshot in the trial workspace.")

    def run(self, workspace: str, command: str, *, timeout: int, source: BinaryIO | None = None) -> CommandResult:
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
            if created.returncode != 0:
                return CommandResult(None)
            output = self._start(name, source, timeout)
            state = self._control("inspect", "--format", "{{.State.Status}} {{.State.OOMKilled}} {{.State.ExitCode}}", name)
            fields = state.stdout.split()
            if state.returncode or len(fields) != 3 or fields[:2] != ["exited", "false"] or not fields[2].isdigit():
                return CommandResult(None)
            return CommandResult(int(fields[2]), output)
        except subprocess.TimeoutExpired:
            return CommandResult(None)
        finally:
            removed = self._control("rm", "--force", "--volumes", name)
            if removed.returncode and self._control("container", "inspect", name).returncode == 0:
                raise ValueError(f"Could not remove disposable trial container {name}.")

    def _start(self, name: str, source: BinaryIO | None, timeout: int) -> str:
        capture = _BoundedOutputCollector(16_000)
        args = [self.executable, "start", "--attach"]
        if source is not None:
            args.append("--interactive")
        with subprocess.Popen([*args, name], stdin=source if source is not None else subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            def drain() -> None:
                for chunk in iter(lambda: process.stdout.read(4096), ""):
                    capture.append(chunk)

            reader = spawn_context_thread(drain, name="exploration-trial-output")
            reader.start()
            try:
                process.wait(timeout=timeout)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                reader.join()
        return capture.render()
