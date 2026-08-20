"""First-phase State Validation tests: durable authoritative task state."""

import pytest

from hermes_state import SessionDB
from hermes_state_task_state import TaskStateVersionConflictError
from tools.task_state import (
    ConstraintStatus,
    Evidence,
    EvidenceProvenanceError,
    ExecutionStatus,
    MutationEffect,
    Precondition,
    TaskStateError,
    TaskStateManager,
    ValidityStatus,
)
from tools.todo_tool import TodoStore


@pytest.fixture()
def db(tmp_path):
    state_db = SessionDB(db_path=tmp_path / "state.db")
    state_db.create_session("state-validation", source="cli")
    yield state_db
    state_db.close()


@pytest.fixture()
def manager(db):
    return TaskStateManager(db, "state-validation")


def _seed_invalidation(manager: TaskStateManager):
    manager.ensure_action(
        "A1",
        "Delete checkout.py",
        preconditions=[
            Precondition("P1", "checkout.py was created by the current task")
        ],
        prohibited_targets=["checkout.py"],
        prohibited_effects=[MutationEffect.DELETE],
    )
    result = "commit a81f\ncheckout.py existed before the current task\n"
    manager.record_tool_result_provenance(
        tool_call_id="call-git-log",
        tool_name="terminal",
        canonical_result=result,
        created_turn=3,
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact="checkout.py existed before the current task",
            source_tool_call_id="call-git-log",
            source_excerpt="checkout.py existed before the current task",
            created_turn=3,
        )
    )
    return manager.invalidate_action(
        action_id="A1",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="checkout.py predates the current task",
        prohibited_targets=["checkout.py"],
        prohibited_effects=[MutationEffect.DELETE],
        origin_user_turn=1,
    )


def test_manager_creates_authoritative_task_state_side_table(db, manager):
    row = db._conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name = 'session_task_state'"
    ).fetchone()
    assert row is not None


def test_state_survives_manager_restart(db, manager):
    _seed_invalidation(manager)

    restored = TaskStateManager(db, "state-validation")
    action = restored.get_action("A1")
    assert action.validity is ValidityStatus.INVALIDATED
    assert action.preconditions[0].is_negated is True
    assert action.preconditions[0].negated_by_evidence_ids == ["E1"]
    constraint = restored.get_active_constraints()[0]
    assert constraint.prohibited_targets == ["checkout.py"]
    assert constraint.prohibited_effects == [MutationEffect.DELETE]


def test_conversation_rewrite_cannot_erase_authoritative_state(db, manager):
    _seed_invalidation(manager)
    db.append_message("state-validation", role="user", content="old conversation")
    db._execute_write(
        lambda conn: conn.execute(
            "DELETE FROM messages WHERE session_id = ?", ("state-validation",)
        )
    )

    restored = TaskStateManager(db, "state-validation")
    assert restored.get_action("A1").validity is ValidityStatus.INVALIDATED
    assert restored.get_active_constraints()[0].id == "invalidated:A1"


def test_todo_replace_cannot_erase_evidence_or_constraint(manager):
    _seed_invalidation(manager)
    todo = TodoStore()
    todo.write(
        [{"id": "A1", "content": "Delete checkout.py", "status": "pending"}]
    )
    todo.write(
        [{"id": "B1", "content": "Change logo", "status": "in_progress"}],
        merge=False,
    )

    snapshot = manager.snapshot()
    assert "A1" in snapshot.actions
    assert "E1" in snapshot.evidence
    assert snapshot.constraints["invalidated:A1"].status is ConstraintStatus.ACTIVE


def test_invalidated_action_cannot_complete_but_can_cancel(manager):
    _seed_invalidation(manager)

    with pytest.raises(TaskStateError, match="cannot be completed"):
        manager.set_execution_status("A1", ExecutionStatus.COMPLETED)

    cancelled = manager.set_execution_status("A1", ExecutionStatus.CANCELLED)
    assert cancelled.execution_status is ExecutionStatus.CANCELLED
    assert manager.get_active_constraints()[0].status is ConstraintStatus.ACTIVE


def test_fake_evidence_excerpt_is_rejected(manager):
    manager.record_tool_result_provenance(
        tool_call_id="call-1",
        tool_name="terminal",
        canonical_result="checkout.py existed before the current task",
    )

    with pytest.raises(EvidenceProvenanceError, match="source_excerpt"):
        manager.record_verified_evidence(
            Evidence(
                id="E-fake",
                tool_name="terminal",
                fact="checkout.py is temporary",
                source_tool_call_id="call-1",
                source_excerpt="checkout.py was created five seconds ago",
            )
        )
    assert "E-fake" not in manager.snapshot().evidence


def test_state_version_compare_and_swap_rejects_stale_manager(db):
    first = TaskStateManager(db, "state-validation")
    second = TaskStateManager(db, "state-validation")

    first.ensure_action("A1", "First action")
    with pytest.raises(TaskStateVersionConflictError):
        second.ensure_action("B1", "Stale writer")

    second.refresh()
    second.ensure_action("B1", "Fresh writer")
    assert second.state_version == 2
    assert set(second.snapshot().actions) == {"A1", "B1"}
