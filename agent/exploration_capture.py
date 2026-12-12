"""Best-effort exploration observations through the normal Hermes turn entry point."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import sqlite3
from time import monotonic
from typing import Any
from uuid import uuid4

from agent import exploration_store as store
from hermes_constants import get_hermes_home


logger = logging.getLogger(__name__)
_STORE_ERRORS = (OSError, sqlite3.Error, ValueError)
_CHILD_STATUSES = frozenset({"completed", "failed", "interrupted", "timeout", "error", "cancelled", "blocked", "refused"})


@dataclass(frozen=True)
class Branch:
    home: Path
    run_id: str
    id: str
    opened_event: str | None = None
    external: bool = False


@dataclass
class TurnCapture:
    branch: Branch
    started: float
    tip: str | None = None
    checkpoint: str | None = None
    request_id: str | None = None
    retry_pending: bool = False
    tool_calls: int = 0
    retry_decisions: int = 0
    trace_incomplete: bool = False
    finished: bool = False


_current: ContextVar[TurnCapture | None] = ContextVar("exploration_capture", default=None)


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value < 2**63 else None


def _write(branch: Branch, parent: str | None, action: str, *, event_id: str | None = None, **metadata) -> str | None:
    event_id = event_id or uuid4().hex
    try:
        if store.append_event(branch.home, branch.run_id, event_id, branch.id, parent, action, **metadata):
            return event_id
    except _STORE_ERRORS:
        logger.debug("Exploration capture could not record an event")
    return None


def _enabled() -> bool:
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config import load_config_readonly

    try:
        settings = load_config_readonly().get("exploration")
    except ConfigBackendUnavailable:
        return False
    return isinstance(settings, Mapping) and settings.get("capture") is True


def _advance(capture: TurnCapture, action: str, **metadata) -> str | None:
    event = _write(capture.branch, capture.tip, action, **metadata)
    if event is None:
        capture.trace_incomplete = True
    else:
        capture.tip = event
    return event


def _local_workspace(cwd: Path | str | None) -> Path | None:
    from terminal_backends.terminal_scope import terminal_env

    if cwd and terminal_env("TERMINAL_ENV", "local").strip().lower() == "local":
        path = Path(cwd)
        if path.is_absolute() and path.is_dir():
            return path
    return None


def _start(agent: Any, cwd: Path | str | None) -> TurnCapture | None:
    try:
        inherited = getattr(agent, "_exploration_branch", None)
        if not isinstance(inherited, Branch) and not _enabled():
            return None
        home = get_hermes_home().resolve()
        if isinstance(inherited, Branch) and not inherited.external and inherited.home == home:
            return TurnCapture(inherited, monotonic(), tip=inherited.opened_event)
        if isinstance(inherited, Branch) and not _enabled():
            return None
        branch = Branch(home, store.create_run(home, _local_workspace(cwd)), uuid4().hex)
        return TurnCapture(branch, monotonic())
    except _STORE_ERRORS:
        logger.debug("Exploration capture could not start")
        return None


@contextmanager
def exploration_turn(agent: Any, cwd: Path | str | None) -> Iterator[TurnCapture | None]:
    capture = _start(agent, cwd)
    token = _current.set(capture)
    try:
        yield capture
    except (InterruptedError, KeyboardInterrupt):
        finish_turn(capture, {"interrupted": True})
        raise
    finally:
        finish_turn(capture, {"failed": True})
        _current.reset(token)


def _turn_status(result: Mapping) -> str:
    if result.get("interrupted") is True:
        return "interrupted"
    if result.get("failed") is True or result.get("error"):
        return "failed"
    return "completed" if result.get("completed") is True else "incomplete"


def finish_turn(capture: TurnCapture | None, result: Any) -> None:
    if capture is None or capture.finished:
        return
    capture.finished = True
    result = result if isinstance(result, Mapping) else {}
    status = _turn_status(result)
    elapsed = round((monotonic() - capture.started) * 1000)
    counts = {"elapsed_ms": elapsed, "api_calls": _count(result.get("api_calls")), "tokens": _count(result.get("total_tokens"))}
    _advance(capture, "stop", status=status, tool_calls=capture.tool_calls, **counts)
    if capture.branch.opened_event is None:
        try:
            store.finish_run(capture.branch.home, capture.branch.run_id, status, **counts,
                             retry_decision_count=capture.retry_decisions, trace_incomplete=capture.trace_incomplete)
        except _STORE_ERRORS:
            logger.debug("Exploration capture could not finalize")


def record_request(request_id: str) -> None:
    capture = _current.get()
    if capture is None:
        return
    retry = capture.retry_pending or request_id == capture.request_id
    if not retry:
        capture.checkpoint = capture.tip
    capture.retry_pending = False
    capture.request_id = request_id
    _advance(capture, "retry" if retry else "continue", api_calls=1)


def record_retry_decision(attempt: int, configured_limit: int, *, effective_limit: int,
                          policy_id: str | None, exhaust: bool) -> None:
    capture = _current.get()
    if capture is None or capture.branch.opened_event is not None:
        return
    capture.retry_decisions += 1
    try:
        store.append_retry_decision(capture.branch.home, capture.branch.run_id, capture.tip, attempt=attempt,
                                    configured_limit=configured_limit, effective_limit=effective_limit,
                                    policy_id=policy_id, action="exhaust" if exhaust else "retry")
    except _STORE_ERRORS:
        capture.trace_incomplete = True
        logger.debug("Exploration capture could not record retry budget decision")


def mark_retry() -> None:
    capture = _current.get()
    if capture is not None:
        capture.retry_pending = True


def record_backtrack() -> None:
    capture = _current.get()
    if capture is not None:
        _advance(capture, "backtrack", restored_id=capture.checkpoint)


def record_tool_round(count: int) -> None:
    capture = _current.get()
    if capture is not None:
        capture.tool_calls += count


def open_delegation(children: list, refused: list) -> dict[int, Branch]:
    capture = _current.get()
    if capture is None:
        return {}
    parent = capture.branch
    batch_event = _advance(capture, "delegate")
    if batch_event is None:
        return {}
    branches = {}
    for index, _, child in children:
        child_home = getattr(child, "_delegate_profile_home", None)
        external = child_home is not None and not _same_home(parent.home, child_home)
        branch = _open_child(parent, batch_event, external)
        if branch is not None:
            branches[index] = branch
            if not external:
                child._exploration_branch = branch
    for entry in refused:
        branch = _open_child(parent, batch_event, False)
        if branch is not None:
            record_child_result(branch, entry, background=False)
    return branches


def _same_home(home: Path, candidate: Path) -> bool:
    try:
        return home == Path(candidate).resolve()
    except _STORE_ERRORS:
        return False


def _open_child(parent: Branch, event_id: str, external: bool) -> Branch | None:
    branch = Branch(parent.home, parent.run_id, uuid4().hex, external=external)
    opened = _write(branch, event_id, "branch", status="external" if external else "started")
    return Branch(branch.home, branch.run_id, branch.id, opened, external) if opened is not None else None


def record_child_result(branch: Branch | None, entry: dict, *, background: bool) -> None:
    if not isinstance(branch, Branch):
        return
    status = entry.get("status")
    if not isinstance(status, str) or status not in _CHILD_STATUSES:
        status = "unknown"
    if status == "completed" and entry.get("truncated") is True:
        status = "incomplete"
    metadata: dict[str, Any] = {"status": status, "mode": "background" if background else "sync"}
    if not branch.external:
        duration = entry.get("duration_seconds")
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and 0 <= duration < 2**53 and math.isfinite(duration):
            metadata["elapsed_ms"] = _count(round(duration * 1000))
        metadata["api_calls"] = _count(entry.get("api_calls"))
        tokens = entry.get("tokens")
        if isinstance(tokens, dict):
            inp, out = _count(tokens.get("input")), _count(tokens.get("output"))
            if inp is not None and out is not None:
                metadata["tokens"] = _count(inp + out)
    _write(branch, branch.opened_event, "branch_result", event_id=f"{branch.id}-result", **metadata)
