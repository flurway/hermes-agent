"""Authoritative task-state persistence backed by a Hermes SessionDB.

This module deliberately owns only the SQLite row contract. Semantic task-state
transitions live in ``tools.task_state.TaskStateManager`` so storage code never
needs to understand actions, evidence, or constraints.

Phase 1 uses composition instead of modifying ``SessionDB`` itself: the store
receives a live SessionDB and reuses its ``_conn`` read connection plus its
serialized ``_execute_write`` / ``BEGIN IMMEDIATE`` write path. The side table
is created lazily when State Validation is actually used, keeping the feature
isolated until runtime integration lands.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional


_TASK_STATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_task_state (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    state_json TEXT NOT NULL,
    state_version INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
)
"""


class TaskStateVersionConflictError(RuntimeError):
    """Raised when a task-state compare-and-swap sees a stale version."""

    def __init__(self, session_id: str, expected: int, current: Optional[int]):
        self.session_id = session_id
        self.expected = expected
        self.current = current
        super().__init__(
            "task state version conflict for session "
            f"{session_id!r}: expected {expected}, current {current}"
        )


def copy_task_state_for_compression_child(
    conn,
    parent_session_id: str,
    child_session_id: str,
    *,
    updated_at: Optional[float] = None,
) -> int:
    """Clone a parent's authoritative row inside the caller's transaction.

    ``SessionDB.publish_compression_child`` owns the surrounding
    ``BEGIN IMMEDIATE`` transaction and passes its live connection here. This
    helper must therefore execute direct SQL only: calling SessionDB's write
    funnel would create a nested transaction and break atomic publication.

    State Validation storage is lazy. If the side table does not exist, or the
    parent has never acquired authoritative state, rotation is a no-op and no
    empty child row is synthesized. A real row is copied byte-for-byte except
    for its session key and publication timestamp; both the JSON-embedded and
    SQLite ``state_version`` values remain unchanged.
    """
    table = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type = 'table' AND name = 'session_task_state'"
    ).fetchone()
    if table is None:
        return 0

    published_at = time.time() if updated_at is None else float(updated_at)
    cursor = conn.execute(
        "INSERT INTO session_task_state "
        "(session_id, state_json, state_version, updated_at) "
        "SELECT ?, state_json, state_version, ? "
        "FROM session_task_state WHERE session_id = ?",
        (child_session_id, published_at, parent_session_id),
    )
    return max(0, int(cursor.rowcount))


class SessionTaskStateStore:
    """SQLite persistence API for one authoritative task-state row per session."""

    def __init__(self, session_db):
        self._db = session_db
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        """Create the isolated side table through SessionDB's write funnel."""

        def _write(conn):
            conn.execute(_TASK_STATE_SCHEMA_SQL)

        self._db._execute_write(_write)

    def load_task_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the persisted task-state envelope, or ``None`` when absent.

        The JSON payload is decoded before return so malformed durable safety
        state fails loudly instead of being silently replaced with an empty
        state by a higher layer.
        """
        row = self._db._conn.execute(
            "SELECT state_json, state_version, updated_at "
            "FROM session_task_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None

        state_json = row["state_json"] if hasattr(row, "keys") else row[0]
        state_version = row["state_version"] if hasattr(row, "keys") else row[1]
        updated_at = row["updated_at"] if hasattr(row, "keys") else row[2]
        payload = json.loads(state_json)
        if not isinstance(payload, dict):
            raise ValueError(
                f"persisted task state for session {session_id!r} is not an object"
            )
        return {
            "state": payload,
            "state_version": int(state_version),
            "updated_at": float(updated_at),
        }

    def save_task_state(
        self,
        session_id: str,
        state: Dict[str, Any],
        *,
        expected_version: int,
    ) -> int:
        """Atomically persist *state* and return its new monotonic version.

        ``expected_version`` is a compare-and-swap fence. Version ``0`` means
        the caller expects no row yet. The check and write share SessionDB's
        ``BEGIN IMMEDIATE`` transaction, protecting task state from concurrent
        agents/processes in addition to the manager's in-process lock.
        """
        if not isinstance(state, dict):
            raise TypeError("task state must be a dict")
        if expected_version < 0:
            raise ValueError("expected_version must be >= 0")

        encoded = json.dumps(
            state,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        now = time.time()

        def _write(conn):
            row = conn.execute(
                "SELECT state_version FROM session_task_state WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            current = None if row is None else int(row[0])
            if current is None:
                if expected_version != 0:
                    raise TaskStateVersionConflictError(
                        session_id, expected_version, current
                    )
                new_version = 1
                conn.execute(
                    "INSERT INTO session_task_state "
                    "(session_id, state_json, state_version, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (session_id, encoded, new_version, now),
                )
                return new_version

            if current != expected_version:
                raise TaskStateVersionConflictError(
                    session_id, expected_version, current
                )
            new_version = current + 1
            cursor = conn.execute(
                "UPDATE session_task_state "
                "SET state_json = ?, state_version = ?, updated_at = ? "
                "WHERE session_id = ? AND state_version = ?",
                (encoded, new_version, now, session_id, current),
            )
            if cursor.rowcount != 1:
                latest = conn.execute(
                    "SELECT state_version FROM session_task_state "
                    "WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                latest_version = None if latest is None else int(latest[0])
                raise TaskStateVersionConflictError(
                    session_id, expected_version, latest_version
                )
            return new_version

        return self._db._execute_write(_write)
