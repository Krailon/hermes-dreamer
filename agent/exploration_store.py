"""Versioned, profile-local storage for metadata-only exploration captures."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import hashlib
import hmac
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from hermes_constants import mkdir_under_hermes_home


SCHEMA_VERSION = 3
RETENTION_SECONDS = 30 * 24 * 60 * 60
MAX_RUNS = 200
MAX_EVENTS = 1000
MAX_VERIFICATIONS = 20

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, workspace_key BLOB NOT NULL)",
    "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, task_id TEXT NOT NULL, workspace BLOB, started INTEGER NOT NULL, "
    "status TEXT NOT NULL DEFAULT 'running', elapsed_ms INTEGER, api_calls INTEGER, tokens INTEGER, truncated INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE IF NOT EXISTS events (sequence INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, "
    "run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, branch_id TEXT NOT NULL, parent_id TEXT, "
    "action TEXT NOT NULL, status TEXT, mode TEXT, elapsed_ms INTEGER, api_calls INTEGER, tokens INTEGER, tool_calls INTEGER, restored_id TEXT)",
    "CREATE INDEX IF NOT EXISTS events_run ON events(run_id)",
    "CREATE TABLE IF NOT EXISTS verifications (sequence INTEGER PRIMARY KEY, "
    "run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, recorded INTEGER NOT NULL, scope TEXT NOT NULL, outcome TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS verifications_run ON verifications(run_id)",
)

_RETRY_SCHEMA = (
    "ALTER TABLE runs ADD COLUMN retry_decision_count INTEGER",
    "CREATE TABLE retry_decisions (sequence INTEGER PRIMARY KEY, "
    "run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, event_id TEXT, "
    "attempt INTEGER NOT NULL, configured_limit INTEGER NOT NULL, action TEXT NOT NULL)",
    "CREATE INDEX retry_decisions_run ON retry_decisions(run_id)",
)

_DEPLOYMENT_SCHEMA = (
    "ALTER TABLE retry_decisions ADD COLUMN effective_limit INTEGER",
    "ALTER TABLE retry_decisions ADD COLUMN policy_id TEXT",
)


@contextmanager
def _connect(home: Path, *, create: bool = False, write: bool = False) -> Iterator[sqlite3.Connection]:
    db = home / "exploration.sqlite3"
    if create:
        mkdir_under_hermes_home(home)
        try:
            os.close(os.open(db, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            pass
    mode = "rw" if create or write else "ro"
    with closing(sqlite3.connect(db.as_uri() + f"?mode={mode}", uri=True, timeout=0.05)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        with conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if (create and version == 0) or ((create or write) and version in (1, 2)):
                conn.execute("BEGIN IMMEDIATE")
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    for statement in _SCHEMA:
                        conn.execute(statement)
                    conn.execute("INSERT INTO settings VALUES (1, ?)", (os.urandom(32),))
                    version = 1
                if version == 1:
                    for statement in _RETRY_SCHEMA:
                        conn.execute(statement)
                    version = 2
                if version == 2:
                    for statement in _DEPLOYMENT_SCHEMA:
                        conn.execute(statement)
                    conn.execute("PRAGMA user_version=3")
                    version = 3
                conn.commit()
            if version not in (1, 2, SCHEMA_VERSION):
                raise ValueError("Unsupported exploration store schema.")
            yield conn


def _workspace_digest(conn: sqlite3.Connection, cwd: str | Path) -> bytes:
    key = conn.execute("SELECT workspace_key FROM settings WHERE id=1").fetchone()[0]
    return hmac.digest(key, os.fsencode(os.path.normcase(str(Path(cwd).resolve()))), hashlib.sha256)


def _cutoff() -> int:
    return int(time.time()) - RETENTION_SECONDS


def create_run(home: Path, cwd: str | Path | None) -> str:
    run_id = uuid4().hex
    with _connect(home, create=True) as conn:
        workspace = _workspace_digest(conn, cwd) if cwd else None
        conn.execute("INSERT INTO runs(id,task_id,workspace,started,retry_decision_count) VALUES(?,?,?,?,0)",
                     (run_id, uuid4().hex, workspace, int(time.time())))
        conn.execute("DELETE FROM runs WHERE started < ?", (_cutoff(),))
        conn.execute("DELETE FROM runs WHERE id IN (SELECT id FROM runs ORDER BY rowid DESC LIMIT -1 OFFSET ?)", (MAX_RUNS,))
    return run_id


def finish_run(home: Path, run_id: str, status: str, *, elapsed_ms: int, api_calls: int | None,
               tokens: int | None, retry_decision_count: int, trace_incomplete: bool) -> None:
    with _connect(home, write=True) as conn:
        conn.execute("UPDATE runs SET status=?, elapsed_ms=?, api_calls=?, tokens=?, retry_decision_count=?, "
                     "truncated=MAX(truncated, ?) WHERE id=?",
                     (status, elapsed_ms, api_calls, tokens, retry_decision_count, trace_incomplete, run_id))


def append_event(
    home: Path, run_id: str, event_id: str, branch_id: str, parent_id: str | None, action: str, *,
    status: str | None = None, mode: str | None = None, elapsed_ms: int | None = None,
    api_calls: int | None = None, tokens: int | None = None, tool_calls: int | None = None,
    restored_id: str | None = None,
) -> bool:
    with _connect(home, write=True) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute("SELECT 1 FROM runs WHERE id=? AND started>=?", (run_id, _cutoff())).fetchone():
            return False
        if conn.execute("SELECT 1 FROM events WHERE id=?", (event_id,)).fetchone():
            return False
        if conn.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (run_id,)).fetchone()[0] >= MAX_EVENTS:
            conn.execute("UPDATE runs SET truncated=1 WHERE id=?", (run_id,))
            return False
        return bool(conn.execute(
            "INSERT OR IGNORE INTO events(id,run_id,branch_id,parent_id,action,status,mode,elapsed_ms,api_calls,tokens,tool_calls,restored_id) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (event_id, run_id, branch_id, parent_id, action, status, mode, elapsed_ms, api_calls, tokens, tool_calls, restored_id),
        ).rowcount)


def append_retry_decision(home: Path, run_id: str, event_id: str | None, *, attempt: int,
                          configured_limit: int, effective_limit: int, policy_id: str | None, action: str) -> None:
    with _connect(home, write=True) as conn:
        conn.execute(
            "INSERT INTO retry_decisions(run_id,event_id,attempt,configured_limit,action,effective_limit,policy_id) "
            "SELECT id,?,?,?,?,?,? FROM runs WHERE id=? AND started>=? "
            "AND (SELECT COUNT(*) FROM retry_decisions WHERE run_id=?) < ?",
            (event_id, attempt, configured_limit, action, effective_limit, policy_id, run_id, _cutoff(), run_id, MAX_EVENTS),
        )


_RUN_FIELDS = "id,task_id,started,status,elapsed_ms,api_calls,tokens,truncated"


def list_runs(home: Path) -> list[dict]:
    if not (home / "exploration.sqlite3").is_file():
        return []
    with _connect(home) as conn:
        return [dict(row) for row in conn.execute(f"SELECT {_RUN_FIELDS} FROM runs WHERE started>=? ORDER BY rowid DESC", (_cutoff(),))]


def show_run(home: Path, run_id: str) -> dict:
    if not (home / "exploration.sqlite3").is_file():
        raise ValueError("No capture with that ID in this profile.")
    with _connect(home) as conn:
        conn.execute("BEGIN")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        retry_field = "retry_decision_count" if version >= 2 else "NULL AS retry_decision_count"
        row = conn.execute(f"SELECT {_RUN_FIELDS}, {retry_field} FROM runs WHERE id=? AND started>=?",
                           (run_id, _cutoff())).fetchone()
        if row is None:
            raise ValueError("No capture with that ID in this profile.")
        events = [dict(event) for event in conn.execute("SELECT * FROM events WHERE run_id=? ORDER BY sequence", (run_id,))]
        verifications = [dict(event) for event in conn.execute(
            "SELECT recorded,scope,outcome FROM verifications WHERE run_id=? ORDER BY sequence", (run_id,),
        )]
        deployment_fields = ",effective_limit,policy_id" if version >= 3 else ",NULL AS effective_limit,NULL AS policy_id"
        retry_decisions = [] if row["retry_decision_count"] is None else [dict(decision) for decision in conn.execute(
            "SELECT event_id,attempt,configured_limit,action" + deployment_fields +
            " FROM retry_decisions WHERE run_id=? ORDER BY sequence",
            (run_id,),
        )]
    return {"schema_version": version, **dict(row), "events": events, "verifications": verifications,
            "retry_decisions": retry_decisions,
            "outcome": verifications[-1]["outcome"] if verifications else "unknown"}


def _require_workspace(conn: sqlite3.Connection, run_id: str, cwd: Path) -> None:
    row = conn.execute("SELECT workspace,status FROM runs WHERE id=? AND started>=?", (run_id, _cutoff())).fetchone()
    if row is None:
        raise ValueError("No capture with that ID in this profile.")
    if row["status"] == "running":
        raise ValueError("The captured turn must finish before verification can be attached.")
    if row["workspace"] != _workspace_digest(conn, cwd):
        raise ValueError("The verification workspace does not match the captured turn.")


def check_workspace(home: Path, run_id: str, cwd: Path) -> None:
    if not (home / "exploration.sqlite3").is_file():
        raise ValueError("No capture with that ID in this profile.")
    with _connect(home) as conn:
        _require_workspace(conn, run_id, cwd)


def attach_verification(home: Path, run_id: str, cwd: Path, *, scope: str, outcome: str) -> None:
    with _connect(home, write=True) as conn:
        conn.execute("BEGIN IMMEDIATE")
        _require_workspace(conn, run_id, cwd)
        conn.execute("INSERT INTO verifications(run_id,recorded,scope,outcome) VALUES(?,?,?,?)",
                     (run_id, int(time.time()), scope, outcome))
        conn.execute("DELETE FROM verifications WHERE sequence IN (SELECT sequence FROM verifications "
                     "WHERE run_id=? ORDER BY sequence DESC LIMIT -1 OFFSET ?)", (run_id, MAX_VERIFICATIONS))
