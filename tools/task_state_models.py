"""Data model and serialization for durable State Validation task state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


TASK_STATE_PROMPT_HEADER = (
    "[Authoritative Task State Snapshot — read-only]"
)
TASK_STATE_PROMPT_MAX_CHARS = 7_200
TASK_STATE_PROMPT_FIELD_MAX_CHARS = 240
TASK_STATE_PROMPT_ENTRY_MAX_CHARS = 600
TASK_STATE_PROMPT_MAX_IN_PROGRESS_ACTIONS = 6
TASK_STATE_PROMPT_MAX_PRECONDITIONS_PER_ACTION = 4
TASK_STATE_PROMPT_MAX_EVIDENCE = 10
TASK_STATE_PROMPT_MAX_INVALIDATED_ACTIONS = 8
TASK_STATE_PROMPT_MAX_ACTIVE_CONSTRAINTS = 8
TASK_STATE_PROMPT_MAX_TARGETS_PER_CONSTRAINT = 6

_TASK_STATE_ACTION_SECTION_MAX_CHARS = 2_200
_TASK_STATE_INVALIDATED_SECTION_MAX_CHARS = 1_200
_TASK_STATE_CONSTRAINT_SECTION_MAX_CHARS = 1_800
_TASK_STATE_EVIDENCE_SECTION_MAX_CHARS = 1_400
_PROMPT_TRUNCATION_MARKER = "… [bounded snapshot truncated]"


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
    source_session_id: Optional[str] = None
    source_constraint_id: Optional[str] = None
    target_mapping_failed: bool = False


@dataclass
class TaskStateSnapshot:
    actions: dict[str, ActionState] = field(default_factory=dict)
    evidence: dict[str, Evidence] = field(default_factory=dict)
    constraints: dict[str, InvalidationConstraint] = field(default_factory=dict)
    tool_results: dict[str, ToolResultProvenance] = field(default_factory=dict)
    state_version: int = 0
    inherited_from_session_id: Optional[str] = None
    inherited_from_state_version: Optional[int] = None

    def format_for_prompt(self) -> Optional[str]:
        """Render a bounded, read-only model view of authoritative state."""
        return format_task_state_for_prompt(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_version": self.state_version,
            "inherited_from_session_id": self.inherited_from_session_id,
            "inherited_from_state_version": self.inherited_from_state_version,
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
                inherited_from_session_id=raw.get(
                    "inherited_from_session_id"
                ),
                inherited_from_state_version=(
                    int(raw["inherited_from_state_version"])
                    if raw.get("inherited_from_state_version") is not None
                    else None
                ),
            )
            validate_snapshot_keys(state)
            return state
        except (TypeError, ValueError, KeyError) as exc:
            raise TaskStateCorruptionError(
                f"invalid persisted task state: {exc}"
            ) from exc


def format_task_state_for_prompt(snapshot: TaskStateSnapshot) -> Optional[str]:
    """Project authoritative state without exposing raw Tool Result data.

    This formatter is intentionally lossy and bounded. ``session_task_state``
    remains the authority; this text is only a post-compaction model view.
    """
    in_progress = [
        action
        for action in snapshot.actions.values()
        if action.execution_status is ExecutionStatus.IN_PROGRESS
    ]
    invalidated = [
        action
        for action in snapshot.actions.values()
        if action.validity is ValidityStatus.INVALIDATED
    ]
    active_constraints = [
        constraint
        for constraint in snapshot.constraints.values()
        if constraint.status is ConstraintStatus.ACTIVE
    ]
    recent_evidence = sorted(
        (
            (index, evidence)
            for index, evidence in enumerate(snapshot.evidence.values())
            if not evidence.is_retracted
        ),
        key=lambda item: (item[1].created_turn, item[0]),
        reverse=True,
    )

    if not (in_progress or invalidated or active_constraints or recent_evidence):
        return None

    sections: list[str] = []
    if in_progress:
        entries: list[str] = []
        for action in in_progress:
            lines = [
                f"- {_prompt_text(action.id)}: {_prompt_text(action.content)} "
                f"[validity={action.validity.value}]"
            ]
            preconditions = action.preconditions[
                :TASK_STATE_PROMPT_MAX_PRECONDITIONS_PER_ACTION
            ]
            if preconditions:
                for precondition in preconditions:
                    status = "NEGATED" if precondition.is_negated else "required"
                    lines.append(
                        f"  - {_prompt_text(precondition.id)} [{status}]: "
                        f"{_prompt_text(precondition.description)}"
                    )
                omitted = len(action.preconditions) - len(preconditions)
                if omitted:
                    lines.append(f"  - … {omitted} more precondition(s) omitted")
            else:
                lines.append("  - Preconditions: none recorded")
            entries.append(_prompt_entry("\n".join(lines)))
        sections.append(
            _bounded_prompt_section(
                "IN_PROGRESS Actions + Preconditions",
                entries,
                item_limit=TASK_STATE_PROMPT_MAX_IN_PROGRESS_ACTIONS,
                char_limit=_TASK_STATE_ACTION_SECTION_MAX_CHARS,
            )
        )

    if invalidated:
        entries = [
            _prompt_entry(
                f"- {_prompt_text(action.id)}: "
                f"{_prompt_text(action.invalidation_reason or 'reason unavailable')}"
            )
            for action in invalidated
        ]
        sections.append(
            _bounded_prompt_section(
                "INVALIDATED Actions",
                entries,
                item_limit=TASK_STATE_PROMPT_MAX_INVALIDATED_ACTIONS,
                char_limit=_TASK_STATE_INVALIDATED_SECTION_MAX_CHARS,
            )
        )

    if active_constraints:
        entries = []
        for constraint in active_constraints:
            targets = constraint.prohibited_targets[
                :TASK_STATE_PROMPT_MAX_TARGETS_PER_CONSTRAINT
            ]
            target_text = ", ".join(_prompt_text(item) for item in targets) or "*"
            omitted_targets = len(constraint.prohibited_targets) - len(targets)
            if omitted_targets:
                target_text += f", … +{omitted_targets} more"
            effect_text = ", ".join(
                effect.value for effect in constraint.prohibited_effects
            ) or "unspecified"
            entries.append(
                _prompt_entry(
                    f"- {_prompt_text(constraint.id)}: "
                    f"targets=[{target_text}]; effects=[{effect_text}]; "
                    f"reason={_prompt_text(constraint.invalidation_reason)}"
                )
            )
        sections.append(
            _bounded_prompt_section(
                "ACTIVE Constraints",
                entries,
                item_limit=TASK_STATE_PROMPT_MAX_ACTIVE_CONSTRAINTS,
                char_limit=_TASK_STATE_CONSTRAINT_SECTION_MAX_CHARS,
            )
        )

    if recent_evidence:
        entries = [
            _prompt_entry(
                f"- {_prompt_text(evidence.id)}: {_prompt_text(evidence.fact)}"
            )
            for _, evidence in recent_evidence
        ]
        sections.append(
            _bounded_prompt_section(
                "Recent verified Evidence (raw Tool Results omitted)",
                entries,
                item_limit=TASK_STATE_PROMPT_MAX_EVIDENCE,
                char_limit=_TASK_STATE_EVIDENCE_SECTION_MAX_CHARS,
            )
        )

    rendered = (
        f"{TASK_STATE_PROMPT_HEADER}\n"
        f"state_version: {snapshot.state_version}\n"
        "This is a read-only projection. Do not infer missing history from it.\n\n"
        + "\n\n".join(sections)
    )
    if len(rendered) > TASK_STATE_PROMPT_MAX_CHARS:
        keep = TASK_STATE_PROMPT_MAX_CHARS - len(_PROMPT_TRUNCATION_MARKER) - 1
        rendered = rendered[:keep].rstrip() + "\n" + _PROMPT_TRUNCATION_MARKER
    return rendered


def _prompt_text(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= TASK_STATE_PROMPT_FIELD_MAX_CHARS:
        return text
    keep = TASK_STATE_PROMPT_FIELD_MAX_CHARS - len(" …[truncated]")
    return text[:keep].rstrip() + " …[truncated]"


def _prompt_entry(value: str) -> str:
    if len(value) <= TASK_STATE_PROMPT_ENTRY_MAX_CHARS:
        return value
    keep = TASK_STATE_PROMPT_ENTRY_MAX_CHARS - len(" …[truncated]")
    return value[:keep].rstrip() + " …[truncated]"


def _bounded_prompt_section(
    title: str,
    entries: list[str],
    *,
    item_limit: int,
    char_limit: int,
) -> str:
    selected = entries[:item_limit]
    omitted = len(entries) - len(selected)
    if omitted:
        selected.append(f"- … {omitted} more item(s) omitted")
    rendered = title + "\n" + "\n".join(selected)
    if len(rendered) <= char_limit:
        return rendered
    keep = char_limit - len(_PROMPT_TRUNCATION_MARKER) - 1
    return rendered[:keep].rstrip() + "\n" + _PROMPT_TRUNCATION_MARKER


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
        source_session_id=raw.get("source_session_id"),
        source_constraint_id=raw.get("source_constraint_id"),
        target_mapping_failed=bool(raw.get("target_mapping_failed", False)),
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
    projection_fields = (
        state.inherited_from_session_id,
        state.inherited_from_state_version,
    )
    if (projection_fields[0] is None) != (projection_fields[1] is None):
        raise ValueError(
            "inherited projection session/version metadata must be paired"
        )
    if (
        state.inherited_from_state_version is not None
        and state.inherited_from_state_version < 0
    ):
        raise ValueError("inherited projection state_version must be >= 0")
    for values in (state.actions, state.evidence, state.constraints):
        for key, value in values.items():
            if key != value.id:
                raise ValueError(f"map key {key!r} != embedded id {value.id!r}")
    for constraint in state.constraints.values():
        if constraint.is_inherited and not (
            constraint.source_session_id
            and constraint.source_constraint_id
        ):
            raise ValueError(
                f"inherited constraint {constraint.id!r} lacks source identity"
            )
    for key, value in state.tool_results.items():
        if key != value.tool_call_id:
            raise ValueError(
                f"map key {key!r} != tool_call_id {value.tool_call_id!r}"
            )
