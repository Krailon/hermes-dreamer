"""Private, transactional state for opt-in benchmark deployment."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from pm.filesystem import lock_fd

from .policy import INCUMBENT, Policy, canonical_json


SCHEMA_VERSION = 1
State = dict[str, Any]


def _initial_state() -> State:
    return {
        "enabled": False,
        "epoch": 0,
        "active": 0,
        "activations": [{"policy_hash": INCUMBENT.digest, "previous": None, "campaign": None}],
        "policies": {INCUMBENT.digest: INCUMBENT.to_dict()},
        "campaigns": [],
        "monitor_tasks": [],
    }


class Registry:
    def __init__(self, workspace: Path, connection: sqlite3.Connection):
        self.workspace = workspace
        self.connection = connection

    def read(self) -> State:
        row = self.connection.execute("SELECT body FROM workspace WHERE id=1").fetchone()
        return json.loads(row[0])

    @contextmanager
    def change(self) -> Iterator[State]:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            state = self.read()
            yield state
            self.connection.execute("UPDATE workspace SET body=? WHERE id=1", (canonical_json(state),))

    def audit(self, event: str, **details: Any) -> None:
        self.connection.execute("INSERT INTO audit (event, details) VALUES (?, ?)", (event, canonical_json(details)))

    def history(self) -> list[dict[str, Any]]:
        return [{"id": row[0], "time": row[1], "event": row[2], "details": json.loads(row[3])}
                for row in self.connection.execute("SELECT id, time, event, details FROM audit ORDER BY id")]

    @contextmanager
    def execution_lock(self) -> Iterator[None]:
        # A process exit releases the kernel lock. The lock file keeps a stable inode across commands.
        with (self.workspace / "execution.lock").open("a+b") as handle:
            if not lock_fd(handle.fileno(), wait=False):
                raise ValueError("A cycle, canary, or monitoring run already owns this workspace.")
            yield


@contextmanager
def open_registry(workspace: Path, *, create: bool = False) -> Iterator[Registry]:
    path = workspace / "registry.sqlite3"
    if create:
        workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            pass
    if not path.is_file():
        raise ValueError("Workspace registry does not exist. Run stage or configure first.")
    with closing(sqlite3.connect(path, timeout=5)) as connection:
        if create:
            _initialize(connection)
        if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("Unsupported benchmark registry schema version.")
        yield Registry(workspace, connection)


def _initialize(connection: sqlite3.Connection) -> None:
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("PRAGMA user_version").fetchone()[0] != 0:
            return
        if connection.execute("SELECT 1 FROM sqlite_schema WHERE type='table' LIMIT 1").fetchone():
            raise ValueError("The existing database is not a benchmark registry.")
        connection.execute("CREATE TABLE workspace (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL)")
        connection.execute("CREATE TABLE audit (id INTEGER PRIMARY KEY, time TEXT DEFAULT CURRENT_TIMESTAMP, "
                           "event TEXT NOT NULL, details TEXT NOT NULL)")
        connection.execute("INSERT INTO workspace VALUES (1, ?)", (canonical_json(_initial_state()),))
        connection.execute("PRAGMA user_version = 1")


def registered_policy(state: State, digest: str) -> Policy:
    policy = Policy.from_dict(state["policies"][digest])
    if policy.digest != digest:
        raise ValueError("Registered policy content does not match its hash.")
    return policy


def current_campaign(state: State, digest: str, *, epoch: int | None = None) -> State:
    if epoch is not None and state["epoch"] != epoch:
        raise ValueError("The incumbent changed during canary execution.")
    for campaign in reversed(state["campaigns"]):
        if campaign["candidate"] == digest and campaign["epoch"] == state["epoch"]:
            return campaign
    raise ValueError("No candidate is staged against the current incumbent with that hash.")


def cycle_at_epoch(state: State, cycle_id: str) -> State:
    cycle = state["cycles"][cycle_id]
    if cycle["epoch"] != state["epoch"]:
        raise ValueError("The incumbent changed after this cycle started.")
    return cycle


def cycle_summary(cycle: State, *, epoch: int | None = None) -> State:
    fields = ("seed", "budget", "incumbent", "epoch", "status", "candidate", "reason")
    summary = {key: cycle[key] for key in fields} | {
        "train_completed": len(cycle["train"]), "holdout_completed": len(cycle["holdout"]),
        "history_cycles": cycle["history"],
    }
    if epoch is not None and cycle["epoch"] != epoch and cycle["status"] in (
        "collecting", "learning", "learned", "staged", "awaiting_promotion",
    ):
        summary.update(status="stale", reason="The incumbent changed after this cycle started.")
    return summary
