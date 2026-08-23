"""Authoritative State Validation transitions and write-through manager."""

from __future__ import annotations

import copy
import hashlib
import threading
from typing import Any, Iterable, Optional

from hermes_state_task_state import SessionTaskStateStore
from tools.task_state_models import (
    ActionState,
    ConstraintStatus,
    Evidence,
    EvidenceProvenanceError,
    ExecutionStatus,
    InvalidationConstraint,
    MutationEffect,
    Precondition,
    TaskStateCorruptionError,
    TaskStateError,
    TaskStateSnapshot,
    ToolResultProvenance,
    ValidityStatus,
)


_INHERITED_CONSTRAINT_PREFIX = "inherited:"


def inherited_constraint_id(
    source_session_id: str,
    source_constraint_id: str,
) -> str:
    """Return a bounded identity for one constraint's original authority."""
    source_session_id = _required(source_session_id, "source_session_id")
    source_constraint_id = _required(
        source_constraint_id, "source_constraint_id"
    )
    digest = hashlib.sha256(
        f"{source_session_id}\0{source_constraint_id}".encode("utf-8")
    ).hexdigest()[:24]
    return f"{_INHERITED_CONSTRAINT_PREFIX}{digest}"


class TaskStateManager:
    """Causal task-state machine with synchronous SQLite write-through."""

    def __init__(self, session_db: Any, session_id: str):
        if not session_id:
            raise ValueError("session_id is required")
        self._store = SessionTaskStateStore(session_db)
        self._session_id = session_id
        self._lock = threading.RLock()
        self._state = self._load()

    @property
    def state_version(self) -> int:
        with self._lock:
            return self._state.state_version

    def snapshot(self) -> TaskStateSnapshot:
        with self._lock:
            return copy.deepcopy(self._state)

    def refresh(self) -> TaskStateSnapshot:
        with self._lock:
            self._state = self._load()
            return copy.deepcopy(self._state)

    def ensure_action(
        self,
        action_id: str,
        content: str,
        *,
        preconditions: Iterable[Precondition] = (),
        execution_status: Optional[ExecutionStatus] = None,
        prohibited_targets: Iterable[str] = (),
        prohibited_effects: Iterable[MutationEffect] = (),
        overrides_action_id: Optional[str] = None,
    ) -> ActionState:
        """Create/enrich an Action without deleting prior authoritative state."""
        action_id = _required(action_id, "action_id")
        content = _required(content, "content")
        incoming = [copy.deepcopy(item) for item in preconditions]
        _validate_preconditions(incoming)
        targets = _strings(prohibited_targets)
        effects = _effects(prohibited_effects)

        def mutate(state: TaskStateSnapshot):
            return self._ensure_action_on_state(
                state,
                action_id=action_id,
                content=content,
                preconditions=incoming,
                execution_status=execution_status,
                prohibited_targets=targets,
                prohibited_effects=effects,
                overrides_action_id=overrides_action_id,
            )

        return self._commit(mutate)

    def apply_todo_update(
        self,
        todos: Iterable[dict[str, Any]],
        *,
        origin_user_turn: int = 0,
    ) -> list[ActionState]:
        """Apply one Todo control-plane call as one authoritative transaction.

        TodoStore remains a lossy planning view. This method consumes the
        authoritative fields carried alongside each Todo item, validates and
        applies every Action/Evidence/Violation transition to a private state
        copy, then performs exactly one SQLite compare-and-swap save.
        """
        updates = _parse_todo_updates(todos)
        if not updates:
            return []
        turn = int(origin_user_turn)

        def mutate(state: TaskStateSnapshot):
            actions: list[ActionState] = []
            for update in updates:
                # Apply status last. In particular, a Todo call that both
                # invalidates an Action and marks it completed must be rejected
                # by the INVALIDATED -> COMPLETED ACL.
                action = self._ensure_action_on_state(
                    state,
                    action_id=update["id"],
                    content=update["content"],
                    preconditions=update["preconditions"],
                    execution_status=None,
                    prohibited_targets=update["prohibited_targets"],
                    prohibited_effects=update["prohibited_effects"],
                    overrides_action_id=None,
                )

                for evidence in update["evidence"]:
                    evidence.created_turn = turn
                    self._record_verified_evidence_on_state(state, evidence)

                for violation in update["violations"]:
                    self._invalidate_action_on_state(
                        state,
                        action_id=action.id,
                        precondition_id=violation["precondition_id"],
                        evidence_id=violation["evidence_id"],
                        invalidation_reason=update["invalidation_reason"],
                        prohibited_targets=action.prohibited_targets,
                        prohibited_effects=action.prohibited_effects,
                        origin_user_turn=turn,
                    )

                self._set_status(action, update["status"])
                actions.append(action)
            return actions

        return self._commit(mutate)

    def set_execution_status(
        self, action_id: str, status: ExecutionStatus
    ) -> ActionState:
        def mutate(state: TaskStateSnapshot):
            action = _require_action(state, action_id)
            self._set_status(action, ExecutionStatus(status))
            return action

        return self._commit(mutate)

    def record_tool_result_provenance(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        canonical_result: Optional[str],
        persistent_result_ref: Optional[str] = None,
        result_hash: Optional[str] = None,
        created_turn: int = 0,
    ) -> ToolResultProvenance:
        """Capture provenance before Tool Result truncation/compaction."""
        tool_call_id = _required(tool_call_id, "tool_call_id")
        tool_name = _required(tool_name, "tool_name")
        canonical_result = _optional(canonical_result, strip=False)
        persistent_result_ref = _optional(persistent_result_ref)
        if canonical_result is None and persistent_result_ref is None:
            raise ValueError("canonical_result or persistent_result_ref is required")
        computed = _hash(canonical_result) if canonical_result is not None else None
        if result_hash is None:
            if computed is None:
                raise ValueError("result_hash is required for spilled Tool Results")
            result_hash = computed
        if computed is not None and result_hash != computed:
            raise EvidenceProvenanceError(
                "result_hash does not match canonical_result"
            )
        item = ToolResultProvenance(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            result_hash=_required(result_hash, "result_hash"),
            persistent_result_ref=persistent_result_ref,
            canonical_result=canonical_result,
            created_turn=int(created_turn),
        )

        def mutate(state: TaskStateSnapshot):
            existing = state.tool_results.get(tool_call_id)
            if existing is not None and existing != item:
                raise TaskStateError(f"tool result {tool_call_id!r} is immutable")
            state.tool_results[tool_call_id] = item
            return item

        return self._commit(mutate)

    def record_verified_evidence(self, evidence: Evidence) -> Evidence:
        """Accept Evidence only when its excerpt exists in real Tool Result."""
        item = copy.deepcopy(evidence)

        def mutate(state: TaskStateSnapshot):
            return self._record_verified_evidence_on_state(state, item)

        return self._commit(mutate)

    def invalidate_action(
        self,
        *,
        action_id: str,
        precondition_id: str,
        evidence_id: str,
        invalidation_reason: str,
        prohibited_targets: Iterable[str] = (),
        prohibited_effects: Iterable[MutationEffect] = (),
        origin_user_turn: int = 0,
    ) -> InvalidationConstraint:
        """Apply verified Evidence → Precondition negation → Constraint."""
        reason = _required(invalidation_reason, "invalidation_reason")
        targets = _strings(prohibited_targets)
        effects = _effects(prohibited_effects)

        def mutate(state: TaskStateSnapshot):
            return self._invalidate_action_on_state(
                state,
                action_id=action_id,
                precondition_id=precondition_id,
                evidence_id=evidence_id,
                invalidation_reason=reason,
                prohibited_targets=targets,
                prohibited_effects=effects,
                origin_user_turn=origin_user_turn,
            )

        return self._commit(mutate)

    def retract_evidence(self, evidence_id: str) -> Evidence:
        """Retract Evidence and recompute affected validity/constraints."""
        def mutate(state: TaskStateSnapshot):
            evidence = state.evidence.get(evidence_id)
            if evidence is None:
                raise TaskStateError(f"unknown evidence {evidence_id!r}")
            evidence.is_retracted = True
            for action in state.actions.values():
                for precondition in action.preconditions:
                    if evidence_id not in precondition.negated_by_evidence_ids:
                        continue
                    precondition.negated_by_evidence_ids = [
                        item
                        for item in precondition.negated_by_evidence_ids
                        if item != evidence_id
                        and item in state.evidence
                        and not state.evidence[item].is_retracted
                    ]
                    precondition.is_negated = bool(
                        precondition.negated_by_evidence_ids
                    )
                if not any(item.is_negated for item in action.preconditions):
                    action.validity = ValidityStatus.VALID
                    action.invalidation_reason = None
                    constraint = state.constraints.get(f"invalidated:{action.id}")
                    if constraint is not None:
                        constraint.status = ConstraintStatus.REVOKED
            return evidence

        return self._commit(mutate)

    def get_action(self, action_id: str) -> Optional[ActionState]:
        with self._lock:
            action = self._state.actions.get(action_id)
            return copy.deepcopy(action) if action else None

    def get_active_constraints(self) -> list[InvalidationConstraint]:
        with self._lock:
            result = [
                copy.deepcopy(item)
                for item in self._state.constraints.values()
                if item.status is ConstraintStatus.ACTIVE
            ]
        return sorted(result, key=lambda item: item.id)

    def sync_inherited_constraints(
        self,
        *,
        source_session_id: str,
        source_state_version: int,
        constraints: Iterable[InvalidationConstraint],
    ) -> list[InvalidationConstraint]:
        """Replace only the child's read-only inherited safety projection.

        Parent Actions, Evidence, Preconditions, and Tool Result provenance are
        deliberately not accepted here. Each effective ACTIVE constraint is
        assigned a deterministic bounded identity derived from its original
        source session + constraint id, so nested delegation does not grow an
        ever-longer prefix. Child-local authority is left untouched.
        """
        source_session_id = _required(
            source_session_id, "source_session_id"
        )
        source_state_version = int(source_state_version)
        if source_state_version < 0:
            raise ValueError("source_state_version must be >= 0")

        projected: dict[str, InvalidationConstraint] = {}
        for raw in constraints:
            if not isinstance(raw, InvalidationConstraint):
                raise TypeError(
                    "constraints must contain InvalidationConstraint values"
                )
            if raw.status is not ConstraintStatus.ACTIVE:
                raise ValueError(
                    "only ACTIVE constraints may enter an inherited projection"
                )

            origin_session_id = (
                _required(raw.source_session_id, "constraint.source_session_id")
                if raw.is_inherited and raw.source_session_id
                else source_session_id
            )
            origin_constraint_id = (
                _required(
                    raw.source_constraint_id,
                    "constraint.source_constraint_id",
                )
                if raw.is_inherited and raw.source_constraint_id
                else _required(raw.id, "constraint.id")
            )
            item = copy.deepcopy(raw)
            item.id = inherited_constraint_id(
                origin_session_id,
                origin_constraint_id,
            )
            item.action_id = _required(item.action_id, "constraint.action_id")
            item.action_description = _required(
                item.action_description,
                "constraint.action_description",
            )
            item.invalidation_reason = _required(
                item.invalidation_reason,
                "constraint.invalidation_reason",
            )
            item.prohibited_targets = (
                []
                if item.target_mapping_failed
                else _strings(item.prohibited_targets)
            )
            item.prohibited_effects = _effects(item.prohibited_effects)
            item.supporting_evidence_ids = _strings(
                item.supporting_evidence_ids
            )
            item.status = ConstraintStatus.ACTIVE
            item.is_inherited = True
            item.source_session_id = origin_session_id
            item.source_constraint_id = origin_constraint_id
            item.target_mapping_failed = bool(item.target_mapping_failed)
            if item.id in projected:
                raise TaskStateError(
                    f"duplicate inherited constraint identity {item.id!r}"
                )
            projected[item.id] = item

        with self._lock:
            current = {
                key: value
                for key, value in self._state.constraints.items()
                if value.is_inherited
            }
            if (
                self._state.inherited_from_session_id == source_session_id
                and self._state.inherited_from_state_version
                == source_state_version
                and current == projected
            ):
                return [
                    copy.deepcopy(projected[key])
                    for key in sorted(projected)
                ]

            def mutate(state: TaskStateSnapshot):
                for constraint_id in [
                    key
                    for key, value in state.constraints.items()
                    if value.is_inherited
                ]:
                    del state.constraints[constraint_id]
                for constraint_id, constraint in projected.items():
                    existing = state.constraints.get(constraint_id)
                    if existing is not None and not existing.is_inherited:
                        raise TaskStateError(
                            "inherited constraint identity collides with local "
                            f"constraint {constraint_id!r}"
                        )
                    state.constraints[constraint_id] = copy.deepcopy(
                        constraint
                    )
                state.inherited_from_session_id = source_session_id
                state.inherited_from_state_version = source_state_version
                return [
                    state.constraints[key] for key in sorted(projected)
                ]

            return self._commit(mutate)

    def _ensure_action_on_state(
        self,
        state: TaskStateSnapshot,
        *,
        action_id: str,
        content: str,
        preconditions: Iterable[Precondition],
        execution_status: Optional[ExecutionStatus],
        prohibited_targets: Iterable[str],
        prohibited_effects: Iterable[MutationEffect],
        overrides_action_id: Optional[str],
    ) -> ActionState:
        incoming = [copy.deepcopy(item) for item in preconditions]
        action = state.actions.get(action_id)
        if action is None:
            action = ActionState(
                id=action_id,
                content=content,
                execution_status=execution_status or ExecutionStatus.PENDING,
                preconditions=incoming,
                prohibited_targets=list(prohibited_targets),
                prohibited_effects=list(prohibited_effects),
                overrides_action_id=_optional(overrides_action_id),
            )
            state.actions[action_id] = action
            return action

        action.content = content
        if execution_status is not None:
            self._set_status(action, ExecutionStatus(execution_status))
        _merge_preconditions(action.preconditions, incoming)
        action.prohibited_targets = _strings(
            [*action.prohibited_targets, *prohibited_targets]
        )
        action.prohibited_effects = _effects(
            [*action.prohibited_effects, *prohibited_effects]
        )
        new_override = _optional(overrides_action_id)
        if action.overrides_action_id and new_override not in {
            None,
            action.overrides_action_id,
        }:
            raise TaskStateError(
                f"action {action_id!r} cannot change overrides_action_id"
            )
        action.overrides_action_id = action.overrides_action_id or new_override
        return action

    @staticmethod
    def _record_verified_evidence_on_state(
        state: TaskStateSnapshot, item: Evidence
    ) -> Evidence:
        item = copy.deepcopy(item)
        item.id = _required(item.id, "evidence.id")
        item.fact = _required(item.fact, "evidence.fact")
        item.source_tool_call_id = _required(
            item.source_tool_call_id, "evidence.source_tool_call_id"
        )
        item.source_excerpt = _required(
            item.source_excerpt, "evidence.source_excerpt"
        )
        item.tool_name = _optional(item.tool_name) or ""
        item.source_tool_result_id = _optional(item.source_tool_result_id)
        item.source_result_hash = _optional(item.source_result_hash)
        item.created_turn = int(item.created_turn)

        existing = state.evidence.get(item.id)
        if existing is not None and not _same_evidence_submission(existing, item):
            raise TaskStateError(f"evidence {item.id!r} is immutable")

        source = state.tool_results.get(item.source_tool_call_id)
        if source is None:
            raise EvidenceProvenanceError("unknown source_tool_call_id")
        if source.canonical_result is None:
            raise EvidenceProvenanceError(
                "canonical Tool Result is unavailable for excerpt verification"
            )
        if item.source_excerpt not in source.canonical_result:
            raise EvidenceProvenanceError(
                "source_excerpt is not present in the authoritative Tool Result"
            )
        if item.tool_name and item.tool_name != source.tool_name:
            raise EvidenceProvenanceError(
                "tool_name does not match Tool Result provenance"
            )
        if item.source_result_hash and item.source_result_hash != source.result_hash:
            raise EvidenceProvenanceError(
                "source_result_hash does not match Tool Result provenance"
            )
        item.tool_name = source.tool_name
        item.source_result_hash = source.result_hash
        if existing is not None and item.source_tool_result_id is None:
            item.source_tool_result_id = existing.source_tool_result_id
        if existing is not None and not _same_evidence_identity(existing, item):
            raise TaskStateError(f"evidence {item.id!r} is immutable")
        if existing is not None:
            # An identical Evidence submission is an idempotent replay. Keep
            # authoritative lifecycle metadata from the first acceptance,
            # especially created_turn (and any later retraction state).
            return existing
        state.evidence[item.id] = item
        return item

    @staticmethod
    def _invalidate_action_on_state(
        state: TaskStateSnapshot,
        *,
        action_id: str,
        precondition_id: str,
        evidence_id: str,
        invalidation_reason: str,
        prohibited_targets: Iterable[str],
        prohibited_effects: Iterable[MutationEffect],
        origin_user_turn: int,
    ) -> InvalidationConstraint:
        action = _require_action(state, action_id)
        precondition = _require_precondition(action, precondition_id)
        evidence = state.evidence.get(evidence_id)
        if evidence is None or evidence.is_retracted:
            raise TaskStateError(f"evidence {evidence_id!r} is not active")

        precondition.is_negated = True
        _append_unique(precondition.negated_by_evidence_ids, evidence_id)
        _append_unique(action.evidence_ids, evidence_id)
        action.validity = ValidityStatus.INVALIDATED
        action.invalidation_reason = invalidation_reason
        action.prohibited_targets = _strings(
            [*action.prohibited_targets, *prohibited_targets]
        )
        action.prohibited_effects = _effects(
            [*action.prohibited_effects, *prohibited_effects]
        ) or [MutationEffect.DELETE]

        constraint_id = f"invalidated:{action_id}"
        constraint = state.constraints.get(constraint_id)
        if constraint is not None and constraint.is_inherited:
            raise TaskStateError(
                f"local invalidation cannot mutate inherited constraint {constraint_id!r}"
            )
        if constraint is None:
            constraint = InvalidationConstraint(
                id=constraint_id,
                action_id=action_id,
                action_description=action.content,
                invalidation_reason=invalidation_reason,
                origin_user_turn=int(origin_user_turn),
            )
        constraint.action_description = action.content
        constraint.invalidation_reason = invalidation_reason
        constraint.prohibited_targets = list(action.prohibited_targets)
        constraint.prohibited_effects = list(action.prohibited_effects)
        constraint.status = ConstraintStatus.ACTIVE
        _append_unique(constraint.supporting_evidence_ids, evidence_id)
        state.constraints[constraint_id] = constraint
        return constraint

    @staticmethod
    def _set_status(action: ActionState, status: ExecutionStatus) -> None:
        if (
            action.validity is ValidityStatus.INVALIDATED
            and status is ExecutionStatus.COMPLETED
        ):
            raise TaskStateError(
                f"invalidated action {action.id!r} cannot be completed"
            )
        # CANCELLED is an execution decision, not a validity reset.
        action.execution_status = status

    def _load(self) -> TaskStateSnapshot:
        envelope = self._store.load_task_state(self._session_id)
        if envelope is None:
            return TaskStateSnapshot()
        state = TaskStateSnapshot.from_dict(envelope["state"])
        durable_version = int(envelope["state_version"])
        if state.state_version != durable_version:
            raise TaskStateCorruptionError(
                "task-state JSON version does not match SQLite version "
                f"({state.state_version} != {durable_version})"
            )
        return state

    def _commit(self, mutator):
        with self._lock:
            candidate = copy.deepcopy(self._state)
            result = mutator(candidate)
            expected = self._state.state_version
            candidate.state_version = expected + 1
            persisted = self._store.save_task_state(
                self._session_id,
                candidate.to_dict(),
                expected_version=expected,
            )
            if persisted != candidate.state_version:
                raise TaskStateError(
                    f"unexpected persisted task-state version {persisted}"
                )
            self._state = candidate
            return copy.deepcopy(result)


def _required(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    return text


def _optional(value: Any, *, strip: bool = True) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    text = text.strip() if strip else text
    return text or None


def _strings(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _effects(values: Iterable[Any]) -> list[MutationEffect]:
    result: list[MutationEffect] = []
    for value in values:
        effect = value if isinstance(value, MutationEffect) else MutationEffect(value)
        if effect not in result:
            result.append(effect)
    return result


def _same_evidence_submission(existing: Evidence, incoming: Evidence) -> bool:
    """Compare model-supplied immutable fields, treating derived fields as optional."""
    if (
        existing.id != incoming.id
        or existing.fact != incoming.fact
        or existing.source_tool_call_id != incoming.source_tool_call_id
        or existing.source_excerpt != incoming.source_excerpt
    ):
        return False
    if incoming.tool_name and existing.tool_name != incoming.tool_name:
        return False
    if (
        incoming.source_result_hash
        and existing.source_result_hash != incoming.source_result_hash
    ):
        return False
    if (
        incoming.source_tool_result_id is not None
        and existing.source_tool_result_id != incoming.source_tool_result_id
    ):
        return False
    return True


def _same_evidence_identity(existing: Evidence, incoming: Evidence) -> bool:
    """Compare immutable Evidence identity while excluding lifecycle metadata."""
    return (
        existing.id,
        existing.tool_name,
        existing.fact,
        existing.source_tool_call_id,
        existing.source_tool_result_id,
        existing.source_result_hash,
        existing.source_excerpt,
    ) == (
        incoming.id,
        incoming.tool_name,
        incoming.fact,
        incoming.source_tool_call_id,
        incoming.source_tool_result_id,
        incoming.source_result_hash,
        incoming.source_excerpt,
    )


def _parse_todo_updates(todos: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(todos, (str, bytes, dict)):
        raise TypeError("todos must be an iterable of objects")
    try:
        raw_updates = list(todos)
    except TypeError as exc:
        raise TypeError("todos must be an iterable of objects") from exc

    updates: list[dict[str, Any]] = []
    seen_actions: set[str] = set()
    for raw in raw_updates:
        if not isinstance(raw, dict):
            raise TypeError("each authoritative todo item must be an object")

        action_id = _required(raw.get("id"), "todo.id")
        if action_id in seen_actions:
            raise ValueError(f"duplicate authoritative todo id {action_id!r}")
        seen_actions.add(action_id)

        preconditions = [
            Precondition(
                id=_required(item.get("id"), "precondition.id"),
                description=_required(
                    item.get("description"), "precondition.description"
                ),
            )
            for item in _object_list(raw.get("preconditions", []), "preconditions")
        ]
        _validate_preconditions(preconditions)

        evidence = [
            Evidence(
                id=item.get("id"),
                tool_name="",
                fact=item.get("fact"),
                source_tool_call_id=item.get("source_tool_call_id"),
                source_excerpt=item.get("source_excerpt"),
            )
            for item in _object_list(raw.get("evidence", []), "evidence")
        ]
        violations = [
            {
                "evidence_id": _required(
                    item.get("evidence_id"), "violation.evidence_id"
                ),
                "precondition_id": _required(
                    item.get("precondition_id"), "violation.precondition_id"
                ),
            }
            for item in _object_list(raw.get("violations", []), "violations")
        ]
        invalidation_reason = _optional(raw.get("invalidation_reason"))
        if violations and invalidation_reason is None:
            raise ValueError(
                "invalidation_reason is required when violations are provided"
            )

        updates.append(
            {
                "id": action_id,
                "content": _required(raw.get("content"), "todo.content"),
                "status": ExecutionStatus(
                    _required(raw.get("status"), "todo.status").lower()
                ),
                "preconditions": preconditions,
                "evidence": evidence,
                "violations": violations,
                "invalidation_reason": invalidation_reason,
                "prohibited_targets": _strings(
                    _value_list(
                        raw.get("prohibited_targets", []), "prohibited_targets"
                    )
                ),
                "prohibited_effects": _effects(
                    _value_list(
                        raw.get("prohibited_effects", []), "prohibited_effects"
                    )
                ),
            }
        )
    return updates


def _object_list(value: Any, name: str) -> list[dict[str, Any]]:
    values = _value_list(value, name)
    if not all(isinstance(item, dict) for item in values):
        raise TypeError(f"{name} must contain only objects")
    return values


def _value_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return value


def _validate_preconditions(items: list[Precondition]) -> None:
    seen: set[str] = set()
    for item in items:
        item.id = _required(item.id, "precondition.id")
        item.description = _required(item.description, "precondition.description")
        if item.id in seen:
            raise ValueError(f"duplicate precondition id {item.id!r}")
        seen.add(item.id)


def _merge_preconditions(
    existing: list[Precondition], incoming: list[Precondition]
) -> None:
    by_id = {item.id: item for item in existing}
    for item in incoming:
        if item.id in by_id:
            # Planning descriptions may improve; causal fields stay authoritative.
            by_id[item.id].description = item.description
        else:
            existing.append(item)
            by_id[item.id] = item


def _require_action(state: TaskStateSnapshot, action_id: str) -> ActionState:
    try:
        return state.actions[action_id]
    except KeyError as exc:
        raise TaskStateError(f"unknown action {action_id!r}") from exc


def _require_precondition(
    action: ActionState, precondition_id: str
) -> Precondition:
    for item in action.preconditions:
        if item.id == precondition_id:
            return item
    raise TaskStateError(
        f"unknown precondition {precondition_id!r} on action {action.id!r}"
    )


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
