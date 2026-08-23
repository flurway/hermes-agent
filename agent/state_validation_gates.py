"""Deterministic pre-execution gates for explicit local file mutations.

Phase 3 covers only tools whose mutation target/effect can be derived from
final tool arguments before execution (currently write_file and patch).
Opaque tools such as terminal/execute_code belong to the later checkpoint +
diff + rollback phase.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable

from agent.state_validation_authority import (
    InheritedAuthorityUnavailable,
    load_effective_task_state,
)
from agent.state_validation_runtime import state_validation_enabled
from tools.path_utils import canonicalize_path
from tools.task_state import (
    ConstraintStatus,
    ExecutionStatus,
    MutationEffect,
    ValidityStatus,
)

logger = logging.getLogger(__name__)

_EXPLICIT_MUTATION_TOOLS = frozenset({"write_file", "patch"})
_V4A_FILE_RE = re.compile(
    r"^\*\*\*\s*(Update|Add|Delete)\s+File:\s*(.+)$",
    re.MULTILINE,
)
_V4A_MOVE_RE = re.compile(
    r"^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class MutationIntent:
    raw_target: str
    canonical_target: str
    effect: MutationEffect


@dataclass(frozen=True)
class StateValidationBlock:
    layer: str
    reason: str
    action_id: str | None = None
    constraint_id: str | None = None
    target: str | None = None
    effect: MutationEffect | None = None
    evidence_ids: tuple[str, ...] = ()
    recommended_next_action: str = "Review authoritative task state before retrying."

    def to_tool_result(self) -> str:
        detail: dict[str, Any] = {
            "layer": self.layer,
            "reason": self.reason,
            "recommended_next_action": self.recommended_next_action,
        }
        if self.action_id:
            detail["action_id"] = self.action_id
        if self.constraint_id:
            detail["constraint_id"] = self.constraint_id
        if self.target:
            detail["target"] = self.target
        if self.effect is not None:
            detail["effect"] = self.effect.value
        if self.evidence_ids:
            detail["evidence_ids"] = list(self.evidence_ids)
        return json.dumps(
            {
                "error": "State Validation blocked tool execution",
                "state_validation": detail,
            },
            ensure_ascii=False,
        )


def validate_pre_execution(
    agent: Any,
    *,
    function_name: str,
    final_args: dict[str, Any],
    effective_task_id: str,
) -> StateValidationBlock | None:
    """Validate one final explicit mutation immediately before execute().

    Returns ``None`` to allow execution, or a structured block. Internal
    integration failures are fail-open while State Validation remains an
    opt-in feature; authoritative negative decisions are fail-closed.
    """
    if not state_validation_enabled(agent):
        return None
    if function_name not in _EXPLICIT_MUTATION_TOOLS:
        return None

    session_id = str(getattr(agent, "session_id", "") or "")
    session_db = getattr(agent, "_session_db", None)
    if not session_id or session_db is None:
        return None

    try:
        snapshot = load_effective_task_state(agent)

        # Layer 1: every explicit mutation must belong to exactly one active,
        # semantically valid authoritative action.
        in_progress = [
            action
            for action in snapshot.actions.values()
            if action.execution_status is ExecutionStatus.IN_PROGRESS
        ]
        if len(in_progress) != 1:
            return StateValidationBlock(
                layer="layer1_active_action",
                reason=(
                    "explicit mutation requires exactly one IN_PROGRESS "
                    f"authoritative action; found {len(in_progress)}"
                ),
                recommended_next_action=(
                    "Update authoritative task state so exactly one valid action "
                    "is IN_PROGRESS before retrying the mutation."
                ),
            )

        active_action = in_progress[0]
        if active_action.validity is not ValidityStatus.VALID:
            return StateValidationBlock(
                layer="layer1_active_action",
                reason="the only IN_PROGRESS authoritative action is invalidated",
                action_id=active_action.id,
                recommended_next_action=(
                    "Cancel, refute, or explicitly override the invalidated "
                    "action before attempting another mutation."
                ),
            )

        # Layer 2: derive every explicit target/effect from the FINAL args and
        # compare it with the effective active constraint set.
        try:
            intents = extract_explicit_mutations(
                function_name,
                final_args,
                effective_task_id=effective_task_id,
            )
        except Exception:
            logger.warning(
                "State Validation could not canonicalize final %s mutation",
                function_name,
                exc_info=True,
            )
            return StateValidationBlock(
                layer="layer2_static_effect",
                reason="could not canonicalize the final mutation target",
                action_id=active_action.id,
                recommended_next_action=(
                    "Retry with a canonicalizable explicit target; the mutation "
                    "was not executed."
                ),
            )
        if not intents:
            return StateValidationBlock(
                layer="layer2_static_effect",
                reason="could not derive a mutation target/effect from final tool arguments",
                action_id=active_action.id,
                recommended_next_action=(
                    "Retry with an explicit supported write_file/patch target; "
                    "State Validation will not execute an unclassified explicit mutation."
                ),
            )

        constraints = [
            item
            for item in snapshot.constraints.values()
            if item.status is ConstraintStatus.ACTIVE
        ]
        for constraint in constraints:
            prohibited_effects = set(constraint.prohibited_effects)
            if not prohibited_effects:
                continue

            canonical_targets: list[str] = []
            for target in constraint.prohibited_targets:
                try:
                    canonical_targets.append(
                        canonicalize_path(target, effective_task_id or "default")
                    )
                except Exception:
                    logger.warning(
                        "State Validation could not canonicalize ACTIVE constraint %s target %r",
                        constraint.id,
                        target,
                        exc_info=True,
                    )
                    return StateValidationBlock(
                        layer="layer2_static_effect",
                        reason="an ACTIVE constraint target could not be canonicalized",
                        action_id=constraint.action_id,
                        constraint_id=constraint.id,
                        evidence_ids=tuple(constraint.supporting_evidence_ids),
                        recommended_next_action=(
                            "Repair or explicitly revoke the malformed authoritative "
                            "constraint before retrying the mutation."
                        ),
                    )

            for intent in intents:
                if intent.effect not in prohibited_effects:
                    continue
                # No explicit target means the active constraint applies to the
                # prohibited effect globally. Otherwise target matching is exact
                # after canonicalization.
                if canonical_targets and intent.canonical_target not in canonical_targets:
                    continue
                return StateValidationBlock(
                    layer="layer2_static_effect",
                    reason="final mutation target/effect matches an ACTIVE constraint",
                    action_id=constraint.action_id,
                    constraint_id=constraint.id,
                    target=intent.canonical_target,
                    effect=intent.effect,
                    evidence_ids=tuple(constraint.supporting_evidence_ids),
                    recommended_next_action=(
                        "Do not retry the same mutation. Inspect the supporting "
                        "evidence, or explicitly refute/override the constraint first."
                    ),
                )

        return None
    except InheritedAuthorityUnavailable as exc:
        logger.warning(
            "State Validation blocked %s because delegated authority is unavailable",
            function_name,
            exc_info=True,
        )
        return StateValidationBlock(
            layer="inherited_authority",
            reason=str(exc),
            recommended_next_action=(
                "Restore the parent/child authoritative state connection before "
                "retrying the mutation."
            ),
        )
    except Exception:
        logger.warning(
            "State Validation pre-execution gate failed open for %s",
            function_name,
            exc_info=True,
        )
        return None


def extract_explicit_mutations(
    function_name: str,
    final_args: dict[str, Any],
    *,
    effective_task_id: str,
) -> list[MutationIntent]:
    """Extract explicit file mutations from final tool arguments."""
    if function_name == "write_file":
        path = str(final_args.get("path") or "").strip()
        if not path:
            return []
        canonical = canonicalize_path(path, effective_task_id or "default")
        return [
            MutationIntent(path, canonical, effect)
            for effect in _write_file_effects(canonical, effective_task_id)
        ]

    if function_name != "patch":
        return []

    mode = str(final_args.get("mode") or "replace").strip().lower()
    if mode == "replace":
        path = str(final_args.get("path") or "").strip()
        if not path:
            return []
        return [
            _intent(path, MutationEffect.MODIFY, effective_task_id)
        ]

    if mode != "patch":
        return []

    patch_text = final_args.get("patch")
    if not isinstance(patch_text, str) or not patch_text.strip():
        return []

    intents: list[MutationIntent] = []
    for match in _V4A_FILE_RE.finditer(patch_text):
        operation, raw_target = match.group(1), match.group(2).strip()
        effect = {
            "Update": MutationEffect.MODIFY,
            "Add": MutationEffect.CREATE,
            "Delete": MutationEffect.DELETE,
        }[operation]
        intents.append(_intent(raw_target, effect, effective_task_id))

    for match in _V4A_MOVE_RE.finditer(patch_text):
        source = match.group(1).strip()
        destination = match.group(2).strip()
        intents.append(_intent(source, MutationEffect.MOVE, effective_task_id))
        intents.append(_intent(destination, MutationEffect.MOVE, effective_task_id))

    return _dedupe_intents(intents)


def _intent(
    target: str,
    effect: MutationEffect,
    effective_task_id: str,
) -> MutationIntent:
    return MutationIntent(
        raw_target=target,
        canonical_target=canonicalize_path(
            target, effective_task_id or "default"
        ),
        effect=effect,
    )


def _write_file_effects(
    canonical_target: str,
    effective_task_id: str,
) -> tuple[MutationEffect, ...]:
    """Classify write_file as CREATE/MODIFY; stay conservative off-host."""
    try:
        from tools.file_tools import _terminal_env_type_for_task

        env_type = str(
            _terminal_env_type_for_task(effective_task_id or "default") or "local"
        ).lower()
    except Exception:
        env_type = "unknown"

    if env_type == "local":
        return (
            MutationEffect.MODIFY
            if os.path.lexists(canonical_target)
            else MutationEffect.CREATE,
        )

    # Remote/container existence is not safely knowable from the host without
    # another side-effecting/latency-bearing call. Represent both possibilities
    # so either matching constraint blocks conservatively.
    return (MutationEffect.CREATE, MutationEffect.MODIFY)


def _dedupe_intents(intents: Iterable[MutationIntent]) -> list[MutationIntent]:
    result: list[MutationIntent] = []
    seen: set[tuple[str, MutationEffect]] = set()
    for item in intents:
        key = (item.canonical_target, item.effect)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
