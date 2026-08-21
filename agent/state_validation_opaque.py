"""Runtime State Validation for opaque filesystem-mutating tools.

Phase 4 covers tools such as terminal and execute_code whose final arguments
do not reliably describe their filesystem effects.  When authoritative ACTIVE
constraints exist, the tool executes behind a required checkpoint; its actual
changes are diffed afterwards and the whole tool is rolled back on violation.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.state_validation_gates import StateValidationBlock
from agent.state_validation_runtime import state_validation_enabled
from tools.path_utils import canonicalize_path
from tools.task_state import (
    ConstraintStatus,
    ExecutionStatus,
    InvalidationConstraint,
    MutationEffect,
    TaskStateManager,
    ValidityStatus,
)

logger = logging.getLogger(__name__)

_OPAQUE_MUTATION_TOOLS = frozenset({"terminal", "execute_code"})


class StateValidationRollbackError(BaseException):
    """Fatal safety error: a violating opaque tool could not be rolled back."""


@dataclass(frozen=True)
class _PreparedConstraint:
    constraint: InvalidationConstraint
    canonical_targets: tuple[str, ...]


@dataclass(frozen=True)
class _ToolCheckpoint:
    working_dir: str
    commit_hash: str


@dataclass(frozen=True)
class OpaqueToolAudit:
    function_name: str
    active_action_id: str
    constraints: tuple[_PreparedConstraint, ...]
    checkpoints: tuple[_ToolCheckpoint, ...]
    checkpoint_manager: Any


@dataclass(frozen=True)
class RuntimeMutation:
    effect: MutationEffect
    target: str
    destination: str | None = None

    @property
    def match_targets(self) -> tuple[str, ...]:
        if self.destination:
            return (self.target, self.destination)
        return (self.target,)


def prepare_opaque_tool_audit(
    agent: Any,
    *,
    function_name: str,
    final_args: dict[str, Any],
    effective_task_id: str,
) -> tuple[OpaqueToolAudit | None, StateValidationBlock | None]:
    """Create the immediate pre-tool checkpoint when runtime auditing applies."""
    if not state_validation_enabled(agent) or function_name not in _OPAQUE_MUTATION_TOOLS:
        return None, None

    session_id = str(getattr(agent, "session_id", "") or "")
    session_db = getattr(agent, "_session_db", None)
    if not session_id or session_db is None:
        return None, None

    try:
        snapshot = TaskStateManager(session_db, session_id).snapshot()
    except Exception:
        logger.exception("State Validation could not load state before %s", function_name)
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="could not load authoritative state for opaque-tool auditing",
            recommended_next_action=(
                "Repair the authoritative task state before retrying the opaque tool."
            ),
        )

    active_constraints = [
        constraint
        for constraint in snapshot.constraints.values()
        if constraint.status is ConstraintStatus.ACTIVE
        and constraint.prohibited_effects
    ]
    if not active_constraints:
        return None, None

    in_progress = [
        action
        for action in snapshot.actions.values()
        if action.execution_status is ExecutionStatus.IN_PROGRESS
    ]
    if len(in_progress) != 1:
        return None, StateValidationBlock(
            layer="layer1_active_action",
            reason=(
                "opaque mutation requires exactly one IN_PROGRESS authoritative "
                f"action; found {len(in_progress)}"
            ),
            recommended_next_action=(
                "Update authoritative task state so exactly one valid action is "
                "IN_PROGRESS before retrying the opaque tool."
            ),
        )
    active_action = in_progress[0]
    if active_action.validity is not ValidityStatus.VALID:
        return None, StateValidationBlock(
            layer="layer1_active_action",
            reason="the only IN_PROGRESS authoritative action is invalidated",
            action_id=active_action.id,
            recommended_next_action=(
                "Cancel, refute, or explicitly override the invalidated action "
                "before attempting another opaque mutation."
            ),
        )

    from tools.file_tools import (
        _resolve_base_dir,
        _resolve_path_for_task,
        _terminal_env_type_for_task,
    )

    env_type = str(
        _terminal_env_type_for_task(effective_task_id or "default") or "local"
    ).lower()
    if env_type != "local":
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason=(
                f"opaque tool uses non-rollbackable {env_type!r} filesystem effects"
            ),
            action_id=active_action.id,
            recommended_next_action=(
                "Use a local rollback-capable environment, or explicitly resolve "
                "the ACTIVE constraints before retrying."
            ),
        )
    if function_name == "terminal" and bool(final_args.get("background")):
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="background terminal effects cannot be audited and rolled back atomically",
            action_id=active_action.id,
            recommended_next_action=(
                "Run the command in the foreground, or resolve the ACTIVE constraints first."
            ),
        )

    prepared_constraints: list[_PreparedConstraint] = []
    try:
        for constraint in active_constraints:
            target_identities: list[str] = []
            for target in constraint.prohibited_targets:
                canonical = canonicalize_path(
                    target, effective_task_id or "default"
                )
                lexical = os.path.normcase(
                    os.path.abspath(
                        _resolve_path_for_task(
                            target, effective_task_id or "default"
                        )
                    )
                )
                for identity in (canonical, lexical):
                    if identity not in target_identities:
                        target_identities.append(identity)
            prepared_constraints.append(
                _PreparedConstraint(constraint, tuple(target_identities))
            )
    except Exception:
        logger.exception("State Validation could not canonicalize an ACTIVE constraint")
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="an ACTIVE constraint target could not be canonicalized",
            action_id=active_action.id,
            recommended_next_action=(
                "Repair or revoke the malformed authoritative constraint before retrying."
            ),
        )

    checkpoint_manager = getattr(agent, "_checkpoint_mgr", None)
    if checkpoint_manager is None:
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="required runtime checkpoint manager is unavailable",
            action_id=active_action.id,
        )

    try:
        requested_workdir = final_args.get("workdir") if function_name == "terminal" else None
        base_path = (
            _resolve_path_for_task(str(requested_workdir), effective_task_id or "default")
            if requested_workdir
            else _resolve_base_dir(effective_task_id or "default", container_paths=False)
        )
        roots = [checkpoint_manager.get_working_dir_for_path(str(base_path))]
        for prepared in prepared_constraints:
            for target in prepared.canonical_targets:
                roots.append(checkpoint_manager.get_working_dir_for_path(target))
        roots = _deduplicate_checkpoint_roots(roots)
    except Exception:
        logger.exception("State Validation could not resolve runtime checkpoint roots")
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="could not resolve a rollback-safe checkpoint root",
            action_id=active_action.id,
        )

    checkpoints: list[_ToolCheckpoint] = []
    for root in roots:
        try:
            result = checkpoint_manager.take_tool_checkpoint(
                root,
                reason=f"state validation before {function_name}",
            )
        except Exception as exc:
            logger.exception("Required pre-tool checkpoint raised for %s", root)
            result = {"success": False, "error": str(exc)}
        if not result.get("success"):
            return None, StateValidationBlock(
                layer="layer3_runtime_effect",
                reason=(
                    "required pre-tool checkpoint failed: "
                    f"{result.get('error', 'unknown checkpoint error')}"
                ),
                action_id=active_action.id,
                recommended_next_action=(
                    "Fix checkpoint availability before retrying; the opaque tool "
                    "was not executed."
                ),
            )
        checkpoints.append(
            _ToolCheckpoint(
                working_dir=str(result["working_dir"]),
                commit_hash=str(result["commit_hash"]),
            )
        )

    return (
        OpaqueToolAudit(
            function_name=function_name,
            active_action_id=active_action.id,
            constraints=tuple(prepared_constraints),
            checkpoints=tuple(checkpoints),
            checkpoint_manager=checkpoint_manager,
        ),
        None,
    )


def finalize_opaque_tool_audit(audit: OpaqueToolAudit) -> StateValidationBlock | None:
    """Diff actual effects and rollback the whole opaque tool on violation."""
    mutations: list[RuntimeMutation] = []
    for checkpoint in audit.checkpoints:
        result = audit.checkpoint_manager.diff_tool_changes(
            checkpoint.working_dir,
            checkpoint.commit_hash,
        )
        if not result.get("success"):
            _rollback_or_raise(audit, reason="runtime diff failure")
            return StateValidationBlock(
                layer="layer3_runtime_effect",
                reason=(
                    "could not audit opaque-tool filesystem effects; all effects "
                    "were rolled back"
                ),
                action_id=audit.active_action_id,
                recommended_next_action=(
                    "Fix runtime diff availability before retrying the opaque tool."
                ),
            )
        for change in result.get("changes", []):
            try:
                mutations.append(
                    RuntimeMutation(
                        effect=MutationEffect(str(change["effect"])),
                        target=str(change["path"]),
                        destination=(
                            str(change["destination"])
                            if change.get("destination")
                            else None
                        ),
                    )
                )
            except (KeyError, ValueError, TypeError):
                _rollback_or_raise(audit, reason="unclassified runtime effect")
                return StateValidationBlock(
                    layer="layer3_runtime_effect",
                    reason="an opaque-tool effect could not be classified; all effects were rolled back",
                    action_id=audit.active_action_id,
                )

    violation = _find_violation(audit.constraints, mutations)
    if violation is None:
        return None

    prepared, mutation, matched_target = violation
    _rollback_or_raise(audit, reason="ACTIVE constraint violation")
    constraint = prepared.constraint
    return StateValidationBlock(
        layer="layer3_runtime_effect",
        reason="actual opaque-tool effect matched an ACTIVE constraint and was rolled back",
        action_id=constraint.action_id,
        constraint_id=constraint.id,
        target=matched_target,
        effect=mutation.effect,
        evidence_ids=tuple(constraint.supporting_evidence_ids),
        recommended_next_action=(
            "Do not retry the same opaque mutation. Inspect the supporting "
            "evidence, or explicitly refute/override the constraint first."
        ),
    )


def _find_violation(
    constraints: tuple[_PreparedConstraint, ...],
    mutations: list[RuntimeMutation],
) -> tuple[_PreparedConstraint, RuntimeMutation, str] | None:
    for prepared in constraints:
        prohibited_effects = set(prepared.constraint.prohibited_effects)
        for mutation in mutations:
            if mutation.effect not in prohibited_effects:
                continue
            if not prepared.canonical_targets:
                return prepared, mutation, mutation.target
            matched_target = next(
                (
                    target
                    for target in mutation.match_targets
                    if target in prepared.canonical_targets
                ),
                None,
            )
            if matched_target is not None:
                return prepared, mutation, matched_target
    return None


def _rollback_or_raise(audit: OpaqueToolAudit, *, reason: str) -> None:
    failures: list[str] = []
    for checkpoint in reversed(audit.checkpoints):
        result = audit.checkpoint_manager.restore_tool_checkpoint(
            checkpoint.working_dir,
            checkpoint.commit_hash,
        )
        if not result.get("success"):
            failures.append(
                f"{checkpoint.working_dir}: {result.get('error', 'unknown rollback error')}"
            )
    if failures:
        message = (
            f"FATAL State Validation rollback failure after {reason}: "
            + "; ".join(failures)
        )
        logger.critical(message)
        raise StateValidationRollbackError(message)


def _deduplicate_checkpoint_roots(roots: list[str]) -> list[str]:
    normalized = sorted(
        {str(Path(root).expanduser().resolve()) for root in roots},
        key=lambda item: (len(Path(item).parts), item),
    )
    result: list[str] = []
    for candidate in normalized:
        candidate_path = Path(candidate)
        if any(
            candidate_path == Path(parent) or Path(parent) in candidate_path.parents
            for parent in result
        ):
            continue
        result.append(candidate)
    return result


__all__ = [
    "OpaqueToolAudit",
    "RuntimeMutation",
    "StateValidationRollbackError",
    "finalize_opaque_tool_audit",
    "prepare_opaque_tool_audit",
]
