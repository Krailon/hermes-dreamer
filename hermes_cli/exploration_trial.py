"""Paired trials of runtime retry policies on explicitly supplied repository tasks."""

from collections.abc import Callable
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic

from agent.exploration_retry_policy import RetryPolicy, agent_route_identity, retry_settings, route_identity, trial_turn
from hermes_cli.exploration_analysis import read_json
from hermes_cli.exploration_trial_sandbox import TrialDocker


_HEX_ID = r"[a-f0-9]{64}"
_COMMIT = re.compile(rf"(?:[a-f0-9]{{40}}|{_HEX_ID})")
_IMAGE = re.compile(rf"(?:sha256:{_HEX_ID}|[^\s@]+@sha256:{_HEX_ID})")
_TOOL = "exploration_terminal"
_TOOL_SCHEMA = {
    "name": _TOOL,
    "description": "Run a shell command in the disposable repository at /workspace. Files persist between commands.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"], "additionalProperties": False},
}
_DEFAULT_BUDGET = {"max_iterations": 12, "turn_seconds": 300, "command_seconds": 30, "verify_seconds": 60}
_MAX_BUDGET = {"max_iterations": 50, "turn_seconds": 900, "command_seconds": 120, "verify_seconds": 300}


@dataclass(frozen=True)
class Task:
    id: str
    repository: Path
    commit: str
    prompt: str
    verifier: str


@dataclass(frozen=True)
class TrialManifest:
    provider: str
    model: str
    image: str
    tasks: list[Task]
    budgets: dict[str, int]


@dataclass(frozen=True)
class TrialSetup:
    docker: TrialDocker
    route: dict
    identity: dict
    profile_settings: dict
    deployment: bool
    command_guard: Callable[[str], bool] | None = None
    remaining: Callable[[], float] | None = None
    parent: object | None = None
    retry_policy: RetryPolicy | None = None
    retry_policy_id: str | None = None
    max_output_tokens: int | None = None

    def timeout(self, seconds: int) -> float:
        remaining = min(seconds, self.remaining()) if self.remaining is not None else seconds
        if remaining <= 0:
            raise TimeoutError("The verified search time budget is exhausted.")
        return remaining


def _strings(value: dict, limits: dict[str, int]) -> None:
    for field, limit in limits.items():
        text = value.get(field)
        if not isinstance(text, str) or not text.strip() or len(text) > limit or "\0" in text:
            raise ValueError(f"Trial manifest {field} must be a nonempty string of at most {limit} characters.")


def read_manifest(path: Path) -> TrialManifest:
    raw = read_json(path)
    required = {"version", "image", "provider", "model", "tasks"}
    if (not isinstance(raw, dict) or not required <= raw.keys() <= required | {"budgets"}
            or type(raw["version"]) is not int or raw["version"] != 1):
        raise ValueError("Expected a version 1 trial manifest with image, provider, model and tasks.")
    _strings(raw, {"image": 512, "provider": 128, "model": 256})
    if raw["provider"].lower() == "auto" or not _IMAGE.fullmatch(raw["image"]):
        raise ValueError("Trials require a named provider and a Docker image ID or image digest.")
    overrides = raw.get("budgets", {})
    if not isinstance(overrides, dict) or any(
        key not in _MAX_BUDGET or type(value) is not int or not 1 <= value <= _MAX_BUDGET[key]
        for key, value in overrides.items()
    ):
        raise ValueError("Invalid or out-of-range trial budget.")
    if not isinstance(raw["tasks"], list) or not 1 <= len(raw["tasks"]) <= 20:
        raise ValueError("A trial manifest must contain 1 to 20 tasks.")
    tasks = [_read_task(task, path.parent) for task in raw["tasks"]]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Trial task IDs must be distinct.")
    return TrialManifest(raw["provider"], raw["model"], raw["image"], tasks, _DEFAULT_BUDGET | overrides)


def _read_task(raw: object, directory: Path) -> Task:
    limits = {"id": 128, "repository": 4096, "commit": 64, "prompt": 20_000, "verifier": 8_192}
    if not isinstance(raw, dict) or set(raw) != set(limits):
        raise ValueError("Every trial task needs id, repository, commit, prompt and verifier.")
    _strings(raw, limits)
    repository = (directory / raw["repository"]).resolve()
    if not repository.is_dir() or not _COMMIT.fullmatch(raw["commit"]):
        raise ValueError(f"Trial task {raw['id']} requires an existing local repository and a full commit ID.")
    return Task(raw["id"], repository, raw["commit"], raw["prompt"], raw["verifier"])


def read_candidate(path: Path) -> RetryPolicy:
    return learning_candidate(read_json(path))


def learning_candidate(report: object) -> RetryPolicy:
    if (not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1
            or report.get("kind") != "runtime-retry-learning"):
        raise ValueError("Expected a version 1 runtime retry learning report.")
    if report.get("candidate") is None:
        raise ValueError("The learning report did not nominate a retry policy for trial.")
    return RetryPolicy.from_json(report["candidate"])


def _snapshot(task: Task, archive: Path, *, timeout=None) -> None:
    from hermes_platform.resolver import locate_command

    git = locate_command("git").command
    if not git:
        raise ValueError("Paired trials require Git.")
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1",
               GIT_CEILING_DIRECTORIES=str(task.repository.parent))
    cmd = [*git, "-C", str(task.repository), "-c", "protocol.allow=never"]
    check_timeout = timeout(30) if timeout is not None else 30
    checked = subprocess.run([*cmd, "cat-file", "-t", task.commit], env=env, capture_output=True, timeout=check_timeout, check=False)
    if checked.returncode or checked.stdout.strip() != b"commit":
        raise ValueError(f"Trial task {task.id} does not resolve to a local Git commit.")
    archive_timeout = timeout(60) if timeout is not None else 60
    result = subprocess.run([*cmd, "archive", "--format=tar", f"--output={archive}", task.commit],
                            env=env, capture_output=True, timeout=archive_timeout, check=False)
    if result.returncode:
        raise ValueError(f"Could not archive the pinned commit for trial task {task.id}.")


@contextmanager
def _child_scope(parent, child):
    from tools.delegate_tool_child_run import _attach_child, _detach_child

    if parent is not None:
        _attach_child(parent, child)
    try:
        yield
    finally:
        if parent is not None:
            _detach_child(parent, child)


def _run_agent(task: Task, setup: TrialSetup, workspace: str, manifest: TrialManifest, policy: RetryPolicy | None,
               comparator: RetryPolicy | None, home: Path, *, delegation: dict | None = None) -> dict:
    from agent.exploration_interactive import trial_children
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from gateway.session_context import scoped_current_session_id
    from hermes_cli.config import atomic_config_replace
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from run_agent import AIAgent
    from tools.delegate_tool_config import gateway_delegation_inline_scope
    from tools.registry import registry

    closed = Event()
    command_lock = Lock()
    route = setup.route

    def terminal(args: dict, **_kwargs) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not 0 < len(command) <= 16_000 or "\0" in command:
            return json.dumps({"error": "Provide a nonempty shell command of at most 16000 characters."})
        with command_lock:
            if closed.is_set():
                return json.dumps({"error": "The trial arm has finished."})
            if setup.command_guard is not None and not setup.command_guard(command):
                return json.dumps({"error": "The profile blocked this command."})
            result = setup.docker.run(workspace, command, timeout=setup.timeout(manifest.budgets["command_seconds"]))
        if result.exit_code is None:
            return json.dumps({"error": "The sandbox command timed out or could not complete."})
        return json.dumps({"returncode": result.exit_code, "output": result.output})

    home.mkdir()
    home_token = set_hermes_home_override(home)
    secret_token = set_secret_scope({}, profile_home=str(home))
    try:
        atomic_config_replace(home / "config.yaml", setup.profile_settings)
        scope = registry.current_scope_key()
        registry.register(name=_TOOL, toolset=_TOOL, schema=_TOOL_SCHEMA, handler=terminal, scope=scope)
        try:
            toolsets = [_TOOL] if delegation is None else [_TOOL, "delegation"]
            with scoped_current_session_id(), gateway_delegation_inline_scope(delegation is not None), closing(AIAgent(
                provider=route["provider"], base_url=route["base_url"], api_mode=route["api_mode"],
                api_key=route.get("api_key"), model=manifest.model, platform="cli", cwd=str(home),
                enabled_toolsets=toolsets, quiet_mode=True, skip_context_files=True, skip_memory=True,
                skip_background_review=True, fallback_model={}, max_iterations=manifest.budgets["max_iterations"],
                max_tokens=setup.max_output_tokens,
                run_budget_seconds=setup.timeout(manifest.budgets["turn_seconds"]),
            )) as agent, trial_turn(agent, policy or setup.retry_policy, comparator,
                                    route=setup.identity if setup.deployment else None) as observations, (
                trial_children(agent, delegation["max_children"]) if delegation is not None else nullcontext()
            ) as child_metrics:
                expected = {_TOOL} if delegation is None else {_TOOL, "delegate_task"}
                if agent.valid_tool_names != expected or agent_route_identity(agent) != setup.identity:
                    raise ValueError("The trial agent could not bind its restricted sandbox tool and pinned route.")
                started = monotonic()
                with _child_scope(setup.parent, agent):
                    result = agent.run_conversation(task.prompt)
                elapsed = round((monotonic() - started) * 1000)
        finally:
            # A tool worker may still be unwinding after cancellation. Seal the
            # workspace and wait for its last write before running the verifier.
            closed.set()
            with command_lock:
                registry.deregister(_TOOL, scope=scope)
    finally:
        reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)
    if result.get("interrupted"):
        raise KeyboardInterrupt
    metrics = {"root_harness_requests": observations.requests, "interventions": observations.interventions,
               "tokens": result.get("total_tokens"), "turn_elapsed_ms": elapsed}
    if setup.max_output_tokens is not None:
        metrics["turn_completed"] = result.get("completed") is True and not result.get("failed")
    if child_metrics is not None:
        metrics.update(child_requests=child_metrics.child_requests, children=child_metrics.used, refusals=child_metrics.refusals)
    return metrics


def _verification(exit_code: int | None) -> str:
    if exit_code is None or exit_code >= 126 or exit_code < 0:
        return "unknown"
    return "pass" if exit_code == 0 else "fail"


def trial_recommendation(pairs: list[dict]) -> dict:
    base_requests = sum(pair["baseline"]["root_harness_requests"] for pair in pairs)
    candidate_requests = sum(pair["candidate"]["root_harness_requests"] for pair in pairs)
    unknown = [pair["task_id"] for pair in pairs if any(pair[arm]["outcome"] == "unknown" for arm in ("baseline", "candidate"))]
    regressions = [pair["task_id"] for pair in pairs
                   if pair["baseline"]["outcome"] == "pass" and pair["candidate"]["outcome"] == "fail"]
    interventions = sum(pair["candidate"]["interventions"] for pair in pairs)
    return {"recommend": not unknown and not regressions and interventions > 0 and candidate_requests < base_requests,
            "unknown_pairs": unknown, "pass_regressions": regressions, "candidate_interventions": interventions,
            "baseline_requests": base_requests, "candidate_requests": candidate_requests}


def prepare_trial(manifest: TrialManifest, *, deployment: bool = False,
                  remaining: Callable[[], float] | None = None) -> TrialSetup:
    from agent.safe_worker_policy import safe_worker_enabled
    from hermes_cli.config import load_config_readonly
    from hermes_cli.managed_scope import pinned_terminal_backend
    from hermes_cli.runtime_provider import resolve_runtime_provider

    if safe_worker_enabled() or pinned_terminal_backend() not in (None, "docker"):
        raise ValueError("The active terminal policy does not allow local Docker trials.")
    docker = TrialDocker(manifest.image) if remaining is None else TrialDocker(manifest.image, remaining=remaining)
    config = load_config_readonly()
    agent_config = config.get("agent")
    attempts, recovery = retry_settings(agent_config if isinstance(agent_config, dict) else {})
    model_config = config.get("model")
    streaming_setting = model_config.get("streaming", True) if isinstance(model_config, dict) else True
    streaming = deployment and str(streaming_setting).strip().lower() not in {"false", "0", "no", "off"}
    profile_settings = {
        "model": {"streaming": streaming},
        "agent": {"environment_probe": False, "api_max_retries": attempts, "auto_recovery_cycles": recovery},
        "tools": {"tool_search": {"enabled": "off"}},
    }
    route = resolve_runtime_provider(requested=manifest.provider, target_model=manifest.model)
    identity = route_identity(route.get("provider"), manifest.model, route.get("api_mode"), route.get("base_url"),
                              streaming=streaming, attempts=attempts, recovery=recovery)
    if identity is None:
        raise ValueError("Paired trials require an OpenAI-compatible chat-completions provider route.")
    return TrialSetup(docker, route, identity, profile_settings, deployment)


def _run_pair(task: Task, manifest: TrialManifest, setup: TrialSetup, root: Path, index: int,
              policy: RetryPolicy, baseline: RetryPolicy | None) -> dict:
    order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
    pair = {"task_id": task.id, "commit": task.commit, "order": order}
    archive = root / f"source-{index}.tar"
    for arm in order:
        primary, comparator = (policy, baseline) if arm == "candidate" else (baseline, policy)
        with setup.docker.workspace() as workspace:
            setup.docker.seed(workspace, archive)
            metrics = _run_agent(task, setup, workspace, manifest, primary, comparator, root / f"{index}-{arm}")
            result = setup.docker.run(workspace, task.verifier, timeout=manifest.budgets["verify_seconds"])
            pair[arm] = {**metrics, "outcome": _verification(result.exit_code), "verifier_exit_code": result.exit_code}
    return pair


def run_trial(manifest: TrialManifest, policy: RetryPolicy, *, baseline: RetryPolicy | None = None,
              setup: TrialSetup | None = None, completed: dict | None = None, on_pair=None) -> dict:
    setup = setup or prepare_trial(manifest)
    completed = completed or {}
    pairs = []
    with TemporaryDirectory(prefix="hermes-exploration-") as directory:
        root = Path(directory)
        for index, task in enumerate(manifest.tasks):
            if task.id not in completed:
                _snapshot(task, root / f"source-{index}.tar")
        for index, task in enumerate(manifest.tasks):
            if task.id in completed:
                pairs.append(completed[task.id])
                continue
            pair = _run_pair(task, manifest, setup, root, index, policy, baseline)
            pairs.append(pair)
            if on_pair is not None and not on_pair(pair):
                break
    return {"version": 1, "kind": "runtime-retry-trial", "policy": policy.as_json(), "image": setup.docker.image,
            "provider": setup.route["provider"], "model": manifest.model, "budgets": manifest.budgets,
            "pairs": pairs, "recommendation": trial_recommendation(pairs)}
