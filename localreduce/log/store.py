"""SQLite decision log (spec §4).

One row per request in ``decisions``. Full request/response bodies land in a
companion ``bodies`` table only when ``LOCALREDUCE_LOG_BODIES=1`` — the whole
point of the sensitive lane is that content stays contained, so nothing is
persisted by default.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import platformdirs

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                   REAL NOT NULL,
    rule_name            TEXT,
    route_decision       TEXT,
    escalated            INTEGER DEFAULT 0,
    confidence_score     REAL,
    workflow_name        TEXT,
    subagent_count       INTEGER,
    subagent_failures    INTEGER,
    request_hash         TEXT,
    request_chars        INTEGER,
    latency_local_ms     REAL,
    latency_cloud_ms     REAL,
    tokens_local         INTEGER,
    tokens_cloud         INTEGER,
    cloud_cost_estimate_usd REAL,
    error                TEXT
);

CREATE TABLE IF NOT EXISTS bodies (
    decision_id  INTEGER PRIMARY KEY,
    request      TEXT,
    response     TEXT,
    FOREIGN KEY (decision_id) REFERENCES decisions(id)
);
"""


@dataclass
class Decision:
    """One request's routing outcome. Timestamps and IDs are filled by the
    store on insert."""

    rule_name: str | None = None
    route_decision: str | None = None
    escalated: bool = False
    confidence_score: float | None = None
    workflow_name: str | None = None
    subagent_count: int | None = None
    subagent_failures: int | None = None
    request_hash: str | None = None
    request_chars: int | None = None
    latency_local_ms: float | None = None
    latency_cloud_ms: float | None = None
    tokens_local: int | None = None
    tokens_cloud: int | None = None
    cloud_cost_estimate_usd: float | None = None
    error: str | None = None
    ts: float = field(default_factory=time.time)


def default_db_path() -> Path:
    """DB location: ``LOCALREDUCE_DB_PATH`` or a platform data dir."""
    env = os.environ.get("LOCALREDUCE_DB_PATH")
    if env:
        return Path(env)
    data_dir = Path(platformdirs.user_data_dir("local-reduce"))
    return data_dir / "decisions.db"


def log_bodies_enabled() -> bool:
    return os.environ.get("LOCALREDUCE_LOG_BODIES", "0") == "1"


class DecisionLog:
    """Thin SQLite wrapper. WAL mode; safe for the router's single process."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_db_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may touch this from worker threads.
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if str(self.path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def record(
        self,
        decision: Decision,
        request_body: str | None = None,
        response_body: str | None = None,
    ) -> int:
        cols = asdict(decision)
        cols["escalated"] = int(bool(cols["escalated"]))
        keys = ", ".join(cols.keys())
        placeholders = ", ".join(f":{k}" for k in cols)
        cur = self._conn.execute(
            f"INSERT INTO decisions ({keys}) VALUES ({placeholders})", cols
        )
        decision_id = int(cur.lastrowid)
        if log_bodies_enabled() and (request_body is not None or response_body is not None):
            self._conn.execute(
                "INSERT INTO bodies (decision_id, request, response) VALUES (?, ?, ?)",
                (decision_id, request_body, response_body),
            )
        self._conn.commit()
        return decision_id

    def all_decisions(self) -> list[sqlite3.Row]:
        return list(self._conn.execute("SELECT * FROM decisions ORDER BY ts").fetchall())

    def since(self, ts: float) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM decisions WHERE ts >= ? ORDER BY ts", (ts,)
            ).fetchall()
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "DecisionLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
