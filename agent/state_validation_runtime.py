"""Runtime bridge from real tool returns into authoritative State Validation state.

Phase 2 is intentionally capture-only: it records immutable Tool Result provenance
before model-facing guardrail annotations, persistence previews, aggregate budget
truncation, or context compaction. It does not infer Evidence and does not block
execution.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

from hermes_state_task_state import TaskStateVersionConflictError
from tools.task_state import TaskStateManager
from tools.tool_result_storage import persist_tool_result_for_provenance

logger = logging.getLogger(__name__)

_STATE_VALIDATION_ENV = "HERMES_STATE_VALIDATION"
_INLINE_PROVENANCE_LIMIT_CHARS = 64_000
_MAX_CAS_RETRIES = 3
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def state_validation_enabled(agent: Any) -> bool:
    """Return whether runtime State Validation integration is enabled.

    A per-agent override is useful for tests/embedded frontends. Otherwise an
    explicit environment flag enables the feature. The default is off.
    """
    # Read the instance dictionary first so permissive test/proxy objects such
    # as MagicMock cannot fabricate a truthy "override" via __getattr__.
    try:
        override = vars(agent).get("_state_validation_enabled")
    except TypeError:
        override = getattr(agent, "_state_validation_enabled", None)
    if override is None:
        # Preserve simple class/property-backed boolean test doubles and
        # embedders, while refusing permissive proxies (notably MagicMock)
        # that fabricate an arbitrary truthy object for every attribute.
        inherited_override = getattr(
            agent,
            "_state_validation_enabled",
            None,
        )
        if isinstance(inherited_override, bool):
            override = inherited_override
    if override is not None:
        return bool(override)
    return os.getenv(_STATE_VALIDATION_ENV, "").strip().lower() in _TRUE_VALUES


def capture_tool_result_provenance(
    agent: Any,
    *,
    function_name: str,
    tool_call_id: str,
    raw_result: Any,
    effective_task_id: str = "",
) -> bool:
    """Best-effort capture of one *real* returned Tool Result.

    This function is called with ``execute(final_args)``'s actual return value,
    before Hermes adds guardrail observations or shapes the result for the LLM.
    Opaque tools are captured only after their Phase 4 runtime audit accepts the
    effects, so a rolled-back tool result cannot become authoritative evidence.

    Capture is deliberately fail-open: state-validation bookkeeping must never
    turn a successful tool call into a failed tool call while the feature is
    being introduced.
    """
    if not state_validation_enabled(agent):
        return False

    session_id = str(getattr(agent, "session_id", "") or "")
    session_db = getattr(agent, "_session_db", None)
    tool_call_id = str(tool_call_id or "")
    function_name = str(function_name or "")
    if not session_id or session_db is None or not tool_call_id or not function_name:
        return False

    # Phase 2 captures textual returns only. Multimodal payloads need a stable
    # canonical serialization contract before they can become Evidence sources.
    if not isinstance(raw_result, str):
        return False

    result_hash = hashlib.sha256(raw_result.encode("utf-8")).hexdigest()
    canonical_result: str | None = raw_result
    persistent_result_ref: str | None = None

    try:
        if len(raw_result) > _INLINE_PROVENANCE_LIMIT_CHARS:
            env = None
            try:
                from tools.terminal_tool import get_active_env

                env = get_active_env(effective_task_id)
            except Exception:
                logger.debug(
                    "State Validation could not resolve tool environment for %s",
                    tool_call_id,
                    exc_info=True,
                )

            persistent_result_ref = persist_tool_result_for_provenance(
                raw_result,
                tool_use_id=tool_call_id,
                env=env,
            )
            if persistent_result_ref is None:
                logger.warning(
                    "State Validation skipped oversized Tool Result provenance "
                    "for %s because the raw result could not be persisted",
                    tool_call_id,
                )
                return False
            canonical_result = None

        manager = TaskStateManager(session_db, session_id)
        for attempt in range(_MAX_CAS_RETRIES):
            try:
                manager.record_tool_result_provenance(
                    tool_call_id=tool_call_id,
                    tool_name=function_name,
                    canonical_result=canonical_result,
                    persistent_result_ref=persistent_result_ref,
                    result_hash=result_hash,
                )
                return True
            except TaskStateVersionConflictError:
                if attempt + 1 >= _MAX_CAS_RETRIES:
                    raise
                manager.refresh()

    except Exception:
        logger.warning(
            "State Validation failed to capture Tool Result provenance for %s",
            tool_call_id,
            exc_info=True,
        )
    return False
