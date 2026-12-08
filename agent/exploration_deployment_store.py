"""Private profile state and the read-only active retry policy snapshot."""

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3

from hermes_constants import mkdir_under_hermes_home


_FILENAME = "exploration-deployment.sqlite3"
_VERSION = 1


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _initial_state() -> dict:
    return {"epoch": 0, "active": None, "activations": {}, "stages": {}, "cycles": {}, "monitor": {}, "used_tasks": [],
            "task_key": os.urandom(32).hex()}


def _initialize(connection: sqlite3.Connection) -> None:
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("PRAGMA user_version").fetchone()[0] != 0:
            return
        connection.execute("CREATE TABLE deployment (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL, active TEXT)")
        connection.execute("CREATE TABLE audit (id INTEGER PRIMARY KEY, time TEXT DEFAULT CURRENT_TIMESTAMP, "
                           "event TEXT NOT NULL, details TEXT NOT NULL)")
        connection.execute("INSERT INTO deployment(id,body) VALUES (1,?)", (canonical_json(_initial_state()),))
        connection.execute("PRAGMA user_version=1")


def _check_version(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA user_version").fetchone()[0] != _VERSION:
        raise ValueError("Unsupported exploration deployment registry schema.")


def read_active(home: Path) -> dict | None:
    path = home / _FILENAME
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.05)) as connection:
        _check_version(connection)
        row = connection.execute("SELECT active FROM deployment WHERE id=1").fetchone()
        if row and row[0] is not None:
            return json.loads(row[0])
    return None


def read_active_lane(home: Path, lane: str) -> dict | None:
    path = home / _FILENAME
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.05)) as connection:
        _check_version(connection)
        row = connection.execute(
            "SELECT json_extract(body, ?) FROM deployment WHERE id=1", (f"$.lanes.{lane}.active",),
        ).fetchone()
        return json.loads(row[0]) if row and row[0] is not None else None


class Registry:
    def __init__(self, home: Path, connection: sqlite3.Connection):
        self.home = home
        self.connection = connection

    def read(self) -> dict:
        return json.loads(self.connection.execute("SELECT body FROM deployment WHERE id=1").fetchone()[0])

    @contextmanager
    def change(self):
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            state = self.read()
            yield state
            active = state["activations"].get(state["active"])
            self.connection.execute("UPDATE deployment SET body=?, active=? WHERE id=1",
                                    (canonical_json(state), canonical_json(active) if active is not None else None))

    def audit(self, event: str, **details) -> None:
        self.connection.execute("INSERT INTO audit (event,details) VALUES (?,?)", (event, canonical_json(details)))

    def history(self) -> list[dict]:
        return [{"id": row[0], "time": row[1], "event": row[2], "details": json.loads(row[3])}
                for row in self.connection.execute("SELECT id,time,event,details FROM audit ORDER BY id")]

    @contextmanager
    def execution_lock(self):
        from pm.filesystem import lock_fd

        path = self.home / "exploration-deployment.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "r+b") as handle:
            if not lock_fd(handle.fileno(), wait=False):
                raise ValueError("A deployment cycle, canary, or monitor is already running in this profile.")
            yield


@contextmanager
def open_registry(home: Path, *, create: bool = False):
    path = home / _FILENAME
    if create:
        mkdir_under_hermes_home(home)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
    if not path.is_file():
        yield None
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        if create:
            _initialize(connection)
        _check_version(connection)
        yield Registry(home, connection)
