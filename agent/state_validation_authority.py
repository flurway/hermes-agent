"""Effective authoritative TaskState loading for root and delegated agents.

Delegated agents own independent Actions/Evidence but persist a read-only
projection of their parent's effective ACTIVE constraints. This module is the
single runtime seam used by both explicit and opaque mutation gates: it
refreshes that projection from the parent's current compression tip before
returning the child's durable state.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.task_state import (
    ConstraintStatus,
    InvalidationConstraint,
    TaskStateManager,
    TaskStateSnapshot,
)

logger = logging.getLogger(__name__)


class InheritedAuthorityUnavailable(RuntimeError):
    """A delegated mutation cannot prove that parent safety was inherited."""


@dataclass
class StateValidationAuthority:
    """Host-owned identity used by nested execute_code Tool RPC.

    This object never crosses into the sandbox request or model-facing tool
    schema. ``SessionDB`` is internally thread-safe and preserves the exact
    profile/state.db identity already bound to the outer Agent, including
    non-default profile databases and delegated children's dedicated handles.
    """

    session_id: str
    _session_db: Any
    _state_validation_enabled: bool
    _state_validation_inherited_parent_session_id: str = ""
    _state_validation_parent_repo_root: str = ""
    _state_validation_child_repo_root: str = ""
    _state_validation_inherited_refresh_error: Any = None


def capture_state_validation_authority(agent: Any) -> StateValidationAuthority:
    """Capture trusted Agent/session authority before entering execute_code."""
    from agent.state_validation_runtime import state_validation_enabled

    try:
        runtime = vars(agent)
    except TypeError:
        runtime = {}

    def _runtime_string(name: str, fallback: str = "") -> str:
        value = runtime.get(name, fallback)
        return value if isinstance(value, str) else ""

    session_id = _runtime_string("session_id")
    if not session_id:
        value = getattr(agent, "session_id", "")
        session_id = value if isinstance(value, str) else ""
    session_db = runtime.get("_session_db")
    if session_db is None:
        session_db = getattr(agent, "_session_db", None)
    return StateValidationAuthority(
        session_id=session_id,
        _session_db=session_db,
        _state_validation_enabled=state_validation_enabled(agent),
        _state_validation_inherited_parent_session_id=_runtime_string(
            "_state_validation_inherited_parent_session_id"
        ),
        _state_validation_parent_repo_root=_runtime_string(
            "_state_validation_parent_repo_root"
        ),
        _state_validation_child_repo_root=_runtime_string(
            "_state_validation_child_repo_root"
        ),
    )


def initialize_inherited_constraints(agent: Any) -> TaskStateSnapshot:
    """Persist a child's first parent projection before its first Agent turn.

    Unlike a later gate refresh, startup has no accepted last-known projection
    to fall back to. Any parent authority read/sync failure therefore aborts
    child startup instead of letting the child begin under an unknown boundary.
    """
    return _load_effective_task_state(agent, allow_stale=False)


def load_effective_task_state(agent: Any) -> TaskStateSnapshot:
    """Refresh delegated parent safety and return current local authority.

    Root agents simply reload their own durable TaskState. Delegated agents
    first resolve their parent's current compression tip. A transient refresh
    failure retains and enforces the last successful projection; only a child
    that has never established one fails closed.
    """
    return _load_effective_task_state(agent, allow_stale=True)


def _load_effective_task_state(
    agent: Any,
    *,
    allow_stale: bool,
) -> TaskStateSnapshot:
    session_id = str(getattr(agent, "session_id", "") or "")
    session_db = getattr(agent, "_session_db", None)
    if not session_id or session_db is None:
        raise RuntimeError(
            "authoritative TaskState requires a bound session_id and SessionDB"
        )

    try:
        child_manager = TaskStateManager(session_db, session_id)
    except Exception as exc:
        if _inherited_source(agent):
            raise InheritedAuthorityUnavailable(
                "could not load delegated child TaskState; mutation is blocked "
                "until durable authority is available"
            ) from exc
        raise

    source_session_id = _inherited_source(agent)
    if not source_session_id:
        return child_manager.snapshot()
    if source_session_id == session_id:
        raise InheritedAuthorityUnavailable(
            "delegated child authority source resolves to its own session"
        )

    try:
        canonical_source = _resolve_parent_tip(
            session_db,
            source_session_id,
        )
        if canonical_source == session_id:
            raise InheritedAuthorityUnavailable(
                "delegated child authority source resolves to its own session"
            )
        parent_snapshot = TaskStateManager(
            session_db,
            canonical_source,
        ).snapshot()
        constraints = [
            _map_constraint_for_child(agent, constraint)
            for constraint in parent_snapshot.constraints.values()
            if constraint.status is ConstraintStatus.ACTIVE
        ]
        child_manager.sync_inherited_constraints(
            source_session_id=canonical_source,
            source_state_version=parent_snapshot.state_version,
            constraints=constraints,
        )
        agent._state_validation_inherited_initialized = True
        agent._state_validation_inherited_refresh_error = None
        return child_manager.snapshot()
    except Exception as exc:
        snapshot = child_manager.snapshot()
        has_last_known = snapshot.inherited_from_session_id is not None
        if allow_stale and has_last_known:
            record = {
                "source_session_id": source_session_id,
                "error": f"{type(exc).__name__}: {exc}",
                "recorded_at": time.time(),
            }
            agent._state_validation_inherited_refresh_error = record
            logger.warning(
                "State Validation parent refresh failed for child %s; "
                "enforcing last-known projection from %s@%s: %s",
                session_id,
                snapshot.inherited_from_session_id,
                snapshot.inherited_from_state_version,
                record["error"],
            )
            return snapshot
        raise InheritedAuthorityUnavailable(
            "could not establish inherited State Validation constraints from "
            f"parent session {source_session_id!r}; child startup/mutation is "
            "blocked until parent authority can be read"
        ) from exc


def _inherited_source(agent: Any) -> str:
    """Return only the host-stamped delegation source, never model input."""
    try:
        value = vars(agent).get(
            "_state_validation_inherited_parent_session_id"
        )
    except TypeError:
        value = getattr(
            agent,
            "_state_validation_inherited_parent_session_id",
            "",
        )
    return value if isinstance(value, str) else ""


def _resolve_parent_tip(session_db: Any, source_session_id: str) -> str:
    resolver = getattr(session_db, "get_compression_tip", None)
    if not callable(resolver):
        raise RuntimeError(
            "SessionDB cannot resolve compression lineage for parent authority"
        )
    canonical = str(resolver(source_session_id) or "")
    if not canonical:
        raise RuntimeError(
            f"parent session {source_session_id!r} has no canonical lineage tip"
        )
    if session_db.get_session(canonical) is None:
        raise RuntimeError(
            f"canonical parent session {canonical!r} does not exist"
        )
    return canonical


def _map_constraint_for_child(
    agent: Any,
    constraint: InvalidationConstraint,
) -> InvalidationConstraint:
    """Map parent-worktree absolute targets into an isolated child worktree."""
    item = copy.deepcopy(constraint)
    if item.target_mapping_failed:
        item.prohibited_targets = []
        return item

    parent_root = str(
        getattr(agent, "_state_validation_parent_repo_root", "") or ""
    )
    child_root = str(
        getattr(agent, "_state_validation_child_repo_root", "") or ""
    )
    if not parent_root and not child_root:
        return item
    if not parent_root or not child_root:
        item.prohibited_targets = []
        item.target_mapping_failed = True
        return item

    try:
        parent_path = Path(parent_root).expanduser().resolve()
        child_path = Path(child_root).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        item.prohibited_targets = []
        item.target_mapping_failed = True
        return item

    mapped: list[str] = []
    for target in item.prohibited_targets:
        text = str(target or "").strip()
        if not text or not os.path.isabs(text):
            mapped.append(text)
            continue
        try:
            target_path = Path(text).expanduser().resolve()
            relative = target_path.relative_to(parent_path)
        except ValueError:
            # Absolute targets outside the parent repository identify a shared
            # host path and retain that identity across worktrees.
            mapped.append(text)
            continue
        except (OSError, RuntimeError):
            item.prohibited_targets = []
            item.target_mapping_failed = True
            return item
        mapped.append(str(child_path / relative))
    item.prohibited_targets = mapped
    return item


__all__ = [
    "InheritedAuthorityUnavailable",
    "StateValidationAuthority",
    "capture_state_validation_authority",
    "initialize_inherited_constraints",
    "load_effective_task_state",
]
