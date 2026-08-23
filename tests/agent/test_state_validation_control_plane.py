"""Phase 5A: Todo control-plane updates authoritative TaskState atomically."""

import json

import pytest

from agent.agent_runtime_helpers import invoke_tool
from hermes_state import SessionDB
from tools.task_state import (
    ConstraintStatus,
    ExecutionStatus,
    MutationEffect,
    TaskStateManager,
    ValidityStatus,
)
from tools.todo_tool import TODO_SCHEMA, TodoStore, todo_tool_for_agent


@pytest.fixture()
def db(tmp_path):
    state_db = SessionDB(db_path=tmp_path / "state.db")
    state_db.create_session("state-validation", source="cli")
    yield state_db
    state_db.close()


class _RuntimeAgent:
    def __init__(self, db):
        self.session_id = "state-validation"
        self._session_db = db
        self._state_validation_enabled = True
        self._todo_store = TodoStore()
        self._user_turn_count = 7
        self._current_turn_id = "turn-7"
        self._current_api_request_id = "request-7"
        self._memory_manager = None


def _call_todo(agent, todos, *, merge=False):
    return json.loads(
        todo_tool_for_agent(agent, {"todos": todos, "merge": merge})
    )


def _seed_provenance(db):
    manager = TaskStateManager(db, "state-validation")
    manager.record_tool_result_provenance(
        tool_call_id="call-123",
        tool_name="terminal",
        canonical_result=(
            "commit a81f\n"
            "Initial commit: Add checkout route\n"
            "checkout.py existed before the current task\n"
        ),
    )


def _invalidation_payload():
    return [
        {
            "id": "A1",
            "content": "Delete checkout.py",
            "status": "in_progress",
            "preconditions": [
                {
                    "id": "P1",
                    "description": "checkout.py was created during this task",
                }
            ],
            "evidence": [
                {
                    "id": "E1",
                    "fact": "checkout.py existed before the current task",
                    "source_tool_call_id": "call-123",
                    "source_excerpt": "Initial commit: Add checkout route",
                }
            ],
            "violations": [
                {"evidence_id": "E1", "precondition_id": "P1"}
            ],
            "invalidation_reason": (
                "checkout.py was not created during the current task"
            ),
            "prohibited_targets": ["checkout.py"],
            "prohibited_effects": ["delete"],
        }
    ]


def test_agent_loop_todo_creates_action_without_polluting_todo_store(db):
    agent = _RuntimeAgent(db)
    item_properties = TODO_SCHEMA["parameters"]["properties"]["todos"]["items"][
        "properties"
    ]
    assert {
        "preconditions",
        "evidence",
        "violations",
        "invalidation_reason",
        "prohibited_targets",
        "prohibited_effects",
    } <= set(item_properties)
    payload = {
        "todos": [
            {
                "id": "A1",
                "content": "Delete checkout.py",
                "status": "pending",
                "preconditions": [
                    {
                        "id": "P1",
                        "description": "checkout.py was created during this task",
                    }
                ],
                "prohibited_targets": ["checkout.py"],
                "prohibited_effects": ["delete"],
            }
        ]
    }

    result = json.loads(
        invoke_tool(
            agent,
            "todo",
            payload,
            "default",
            tool_call_id="call-todo-1",
            pre_tool_block_checked=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
        )
    )

    assert "error" not in result
    assert agent._todo_store.read() == [
        {"id": "A1", "content": "Delete checkout.py", "status": "pending"}
    ]
    action = TaskStateManager(db, "state-validation").get_action("A1")
    assert action.execution_status is ExecutionStatus.PENDING
    assert [(item.id, item.description) for item in action.preconditions] == [
        ("P1", "checkout.py was created during this task")
    ]
    assert action.prohibited_targets == ["checkout.py"]
    assert action.prohibited_effects == [MutationEffect.DELETE]


def test_todo_status_update_synchronizes_execution_status(db):
    agent = _RuntimeAgent(db)
    assert "error" not in _call_todo(
        agent,
        [{"id": "A1", "content": "Inspect checkout", "status": "pending"}],
    )

    result = _call_todo(
        agent,
        [{"id": "A1", "status": "in_progress"}],
        merge=True,
    )

    assert "error" not in result
    assert agent._todo_store.read()[0]["status"] == "in_progress"
    action = TaskStateManager(db, "state-validation").get_action("A1")
    assert action.content == "Inspect checkout"
    assert action.execution_status is ExecutionStatus.IN_PROGRESS


def test_real_tool_result_provenance_accepts_todo_evidence(db):
    agent = _RuntimeAgent(db)
    _seed_provenance(db)

    result = _call_todo(
        agent,
        [
            {
                "id": "A1",
                "content": "Inspect checkout history",
                "status": "in_progress",
                "evidence": [
                    {
                        "id": "E1",
                        "fact": "checkout.py predates this task",
                        "source_tool_call_id": "call-123",
                        "source_excerpt": "Initial commit: Add checkout route",
                    }
                ],
            }
        ],
    )

    assert "error" not in result
    snapshot = TaskStateManager(db, "state-validation").snapshot()
    assert snapshot.evidence["E1"].tool_name == "terminal"
    assert snapshot.evidence["E1"].source_result_hash
    assert snapshot.evidence["E1"].created_turn == 7
    assert snapshot.state_version == 2


def test_fake_evidence_rejects_entire_control_plane_transaction(db):
    agent = _RuntimeAgent(db)
    agent._todo_store.write(
        [{"id": "B1", "content": "Keep existing view", "status": "pending"}]
    )
    _seed_provenance(db)
    before = TaskStateManager(db, "state-validation").snapshot()
    payload = _invalidation_payload()
    payload[0]["evidence"][0]["source_excerpt"] = "forged excerpt"

    result = _call_todo(agent, payload)

    assert "error" in result
    assert agent._todo_store.read() == [
        {"id": "B1", "content": "Keep existing view", "status": "pending"}
    ]
    after = TaskStateManager(db, "state-validation").snapshot()
    assert after == before
    assert "A1" not in after.actions
    assert "E1" not in after.evidence
    assert not after.constraints


def test_todo_evidence_violation_activates_constraint_and_status_acl(db):
    agent = _RuntimeAgent(db)
    _seed_provenance(db)

    result = _call_todo(agent, _invalidation_payload())

    assert "error" not in result
    snapshot = TaskStateManager(db, "state-validation").snapshot()
    action = snapshot.actions["A1"]
    assert action.validity is ValidityStatus.INVALIDATED
    assert action.execution_status is ExecutionStatus.IN_PROGRESS
    assert action.preconditions[0].is_negated is True
    constraint = snapshot.constraints["invalidated:A1"]
    assert constraint.status is ConstraintStatus.ACTIVE
    assert constraint.prohibited_targets == ["checkout.py"]
    assert constraint.prohibited_effects == [MutationEffect.DELETE]
    assert constraint.supporting_evidence_ids == ["E1"]
    assert snapshot.state_version == 2

    rejected = _call_todo(
        agent,
        [{"id": "A1", "status": "completed"}],
        merge=True,
    )
    assert "error" in rejected
    assert agent._todo_store.read()[0]["status"] == "in_progress"

    cancelled = _call_todo(
        agent,
        [{"id": "A1", "status": "cancelled"}],
        merge=True,
    )
    assert "error" not in cancelled
    restored = TaskStateManager(db, "state-validation")
    assert restored.get_action("A1").execution_status is ExecutionStatus.CANCELLED
    assert restored.get_active_constraints()[0].status is ConstraintStatus.ACTIVE


def test_todo_replace_does_not_delete_authoritative_history(db):
    agent = _RuntimeAgent(db)
    _seed_provenance(db)
    assert "error" not in _call_todo(agent, _invalidation_payload())

    replaced = _call_todo(
        agent,
        [{"id": "B1", "content": "Change logo", "status": "in_progress"}],
        merge=False,
    )

    assert "error" not in replaced
    assert agent._todo_store.read() == [
        {"id": "B1", "content": "Change logo", "status": "in_progress"}
    ]
    snapshot = TaskStateManager(db, "state-validation").snapshot()
    assert set(snapshot.actions) == {"A1", "B1"}
    assert snapshot.actions["A1"].validity is ValidityStatus.INVALIDATED
    assert "E1" in snapshot.evidence
    assert snapshot.constraints["invalidated:A1"].status is ConstraintStatus.ACTIVE
