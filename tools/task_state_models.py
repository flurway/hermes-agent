"""Data model and serialization for durable State Validation task state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ValidityStatus(str, Enum):
    VALID = "valid"
    INVALIDATED = "invalidated"


class ConstraintStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    REVOKED = "revoked"


class MutationEffect(str, Enum):
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"
    MOVE = "move"


class TaskStateError(RuntimeError):
    pass


class TaskStateCorruptionError(TaskStateError):
    pass


class EvidenceProvenanceError(TaskStateError):
    pass


@dataclass
class Precondition:
    id: str
    description: str
    is_negated: bool = False
    negated_by_evidence_ids: list[str] = field(default_factory=list)


@dataclass
class Evidence:
    id: str
    tool_name: str
    fact: str
    source_tool_call_id: str
    source_tool_result_id: Optional[str] = None
    source_result_hash: Optional[str] = None
    source_excerpt: Optional[str] = None
    created_turn: int = 0
    is_retracted: bool = False


@dataclass
class ToolResultProvenance:
    tool_call_id: str
    tool_name: str
    result_hash: str
    persistent_result_ref: Optional[str] = None
    canonical_result: Optional[str] = None
    created_turn: int = 0


@dataclass
class ActionState:
    id: str
    content: str
    execution_status: ExecutionStatus = ExecutionStatus.PENDING
    validity: ValidityStatus = ValidityStatus.VALID
    preconditions: list[Precondition] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    invalidation_reason: Optional[str] = None
    prohibited_targets: list[str] = field(default_factory=list)
    prohibited_effects: list[MutationEffect] = field(default_factory=list)
    overrides_action_id: Optional[str] = None


@dataclass
class InvalidationConstraint:
    id: str
    action_id: str
    action_description: str
    invalidation_reason: str
    prohibited_targets: list[str] = field(default_factory=list)
    prohibited_effects: list[MutationEffect] = field(
        default_factory=lambda: [MutationEffect.DELETE]
    )
    status: ConstraintStatus = ConstraintStatus.ACTIVE
    origin_user_turn: int = 0
    supporting_evidence_ids: list[str] = field(default_factory=list)
    is_inherited: bool = False


@dataclass
class TaskStateSnapshot:
    actions: dict[str, ActionState] = field(default_factory=dict)
    evidence: dict[str, Evidence] = field(default_factory=dict)
    constraints: dict[str, InvalidationConstraint] = field(default_factory=dict)
    tool_results: dict[str, ToolResultProvenance] = field(default_factory=dict)
    state_version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_version": self.state_version,
            "actions": {key: encode(value) for key, value in self.actions.items()},
            "evidence": {key: encode(value) for key, value in self.evidence.items()},
            "constraints": {
                key: encode(value) for key, value in self.constraints.items()
            },
            "tool_results": {
                key: encode(value) for key, value in self.tool_results.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaskStateSnapshot":
        try:
            state = cls(
                actions={
                    key: action_from_dict(value)
                    for key, value in object_map(raw.get("actions")).items()
                },
                evidence={
                    key: Evidence(**value)
                    for key, value in object_map(raw.get("evidence")).items()
                },
                constraints={
                    key: constraint_from_dict(value)
                    for key, value in object_map(raw.get("constraints")).items()
                },
                tool_results={
                    key: ToolResultProvenance(**value)
                    for key, value in object_map(raw.get("tool_results")).items()
                },
                state_version=int(raw.get("state_version", 0)),
            )
            validate_snapshot_keys(state)
            return state
        except (TypeError, ValueError, KeyError) as exc:
            raise TaskStateCorruptionError(
                f"invalid persisted task state: {exc}"
            ) from exc


def encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return {key: encode(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def action_from_dict(raw: dict[str, Any]) -> ActionState:
    return ActionState(
        id=raw["id"],
        content=raw["content"],
        execution_status=ExecutionStatus(raw.get("execution_status", "pending")),
        validity=ValidityStatus(raw.get("validity", "valid")),
        preconditions=[Precondition(**item) for item in raw.get("preconditions", [])],
        evidence_ids=list(raw.get("evidence_ids", [])),
        invalidation_reason=raw.get("invalidation_reason"),
        prohibited_targets=list(raw.get("prohibited_targets", [])),
        prohibited_effects=[
            MutationEffect(item) for item in raw.get("prohibited_effects", [])
        ],
        overrides_action_id=raw.get("overrides_action_id"),
    )


def constraint_from_dict(raw: dict[str, Any]) -> InvalidationConstraint:
    return InvalidationConstraint(
        id=raw["id"],
        action_id=raw["action_id"],
        action_description=raw["action_description"],
        invalidation_reason=raw["invalidation_reason"],
        prohibited_targets=list(raw.get("prohibited_targets", [])),
        prohibited_effects=[
            MutationEffect(item)
            for item in raw.get("prohibited_effects", [MutationEffect.DELETE.value])
        ],
        status=ConstraintStatus(raw.get("status", "active")),
        origin_user_turn=int(raw.get("origin_user_turn", 0)),
        supporting_evidence_ids=list(raw.get("supporting_evidence_ids", [])),
        is_inherited=bool(raw.get("is_inherited", False)),
    )


def object_map(value: Any) -> dict[str, dict[str, Any]]:
    value = value or {}
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, dict)
        for key, item in value.items()
    ):
        raise TypeError("expected string -> object map")
    return value


def validate_snapshot_keys(state: TaskStateSnapshot) -> None:
    for values in (state.actions, state.evidence, state.constraints):
        for key, value in values.items():
            if key != value.id:
                raise ValueError(f"map key {key!r} != embedded id {value.id!r}")
    for key, value in state.tool_results.items():
        if key != value.tool_call_id:
            raise ValueError(
                f"map key {key!r} != tool_call_id {value.tool_call_id!r}"
            )
