"""Phase 5B: bounded authoritative state projection after in-place compaction."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.conversation_compression import _task_state_snapshot_for_compaction
from hermes_state import SessionDB
from tools.task_state import (
    ActionState,
    ConstraintStatus,
    Evidence,
    ExecutionStatus,
    InvalidationConstraint,
    MutationEffect,
    Precondition,
    TASK_STATE_PROMPT_HEADER,
    TASK_STATE_PROMPT_MAX_CHARS,
    TaskStateManager,
    TaskStateSnapshot,
    ToolResultProvenance,
    ValidityStatus,
)
from tools.todo_tool import TODO_INJECTION_HEADER


def _build_agent_with_db(db: SessionDB, session_id: str):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform="cli",
            quiet_mode=True,
            session_db=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    compressor = MagicMock()
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "current tail"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    agent.compression_in_place = True
    agent._compression_feasibility_checked = True
    agent._state_validation_enabled = True
    agent._cached_system_prompt = "sys"
    return agent


def _large_messages(*, include_raw_result: bool = False) -> list[dict]:
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"message {index} " + "x" * 500,
        }
        for index in range(30)
    ]
    if include_raw_result:
        messages[4]["content"] += " RAW_TOOL_RESULT_MUST_DISAPPEAR"
    return messages


def _seed_invalidated_state(db: SessionDB, session_id: str) -> TaskStateSnapshot:
    manager = TaskStateManager(db, session_id)
    manager.ensure_action(
        "A1",
        "Delete checkout.py",
        preconditions=[
            Precondition("P1", "checkout.py was created during this task")
        ],
        execution_status=ExecutionStatus.IN_PROGRESS,
        prohibited_targets=["checkout.py"],
        prohibited_effects=[MutationEffect.DELETE],
    )
    manager.record_tool_result_provenance(
        tool_call_id="call-123",
        tool_name="terminal",
        canonical_result=(
            "RAW_TOOL_RESULT_MUST_DISAPPEAR\n"
            "checkout.py existed before the current task"
        ),
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact="checkout.py existed before the current task",
            source_tool_call_id="call-123",
            source_excerpt="checkout.py existed before the current task",
            created_turn=3,
        )
    )
    manager.invalidate_action(
        action_id="A1",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="checkout.py predates the current task",
        prohibited_targets=["checkout.py"],
        prohibited_effects=[MutationEffect.DELETE],
        origin_user_turn=1,
    )
    return manager.snapshot()


def _rendered(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False)


def _assert_no_consecutive_users(messages: list[dict]) -> None:
    roles = [message.get("role") for message in messages]
    assert all(
        not (left == right == "user")
        for left, right in zip(roles, roles[1:])
    )


def test_in_place_compaction_keeps_authority_version_and_session_unchanged(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "STATE_VALIDATION_IN_PLACE"
    db.create_session(session_id, source="cli")
    agent = _build_agent_with_db(db, session_id)
    before = _seed_invalidated_state(db, session_id)

    compressed, _ = agent._compress_context(
        _large_messages(), "sys", approx_tokens=120_000
    )

    after = TaskStateManager(db, session_id).snapshot()
    assert agent.session_id == session_id
    assert after == before
    assert after.state_version == before.state_version
    assert TASK_STATE_PROMPT_HEADER in _rendered(compressed)
    assert TASK_STATE_PROMPT_HEADER in _rendered(db.get_messages(session_id))
    _assert_no_consecutive_users(compressed)
    db.close()


def test_task_state_projection_requires_enabled_in_place_compaction(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "STATE_VALIDATION_IN_PLACE_GATE"
    db.create_session(session_id, source="cli")
    agent = _build_agent_with_db(db, session_id)
    _seed_invalidated_state(db, session_id)

    assert _task_state_snapshot_for_compaction(agent, in_place=False) == ""
    agent._state_validation_enabled = False
    assert _task_state_snapshot_for_compaction(agent, in_place=True) == ""
    agent._state_validation_enabled = True
    assert TASK_STATE_PROMPT_HEADER in _task_state_snapshot_for_compaction(
        agent, in_place=True
    )
    db.close()


def test_compacted_tool_history_is_replaced_by_safe_authoritative_projection(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "STATE_VALIDATION_TOOL_HISTORY"
    db.create_session(session_id, source="cli")
    agent = _build_agent_with_db(db, session_id)
    _seed_invalidated_state(db, session_id)

    compressed, _ = agent._compress_context(
        _large_messages(include_raw_result=True),
        "sys",
        approx_tokens=120_000,
    )

    rendered = _rendered(compressed)
    assert "RAW_TOOL_RESULT_MUST_DISAPPEAR" not in rendered
    assert "INVALIDATED Actions" in rendered
    assert "A1" in rendered
    assert "checkout.py predates the current task" in rendered
    assert "ACTIVE Constraints" in rendered
    assert "targets=[checkout.py]" in rendered
    assert "effects=[delete]" in rendered
    db.close()


def test_constraint_snapshot_survives_todo_replace_that_removes_action(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "STATE_VALIDATION_TODO_INDEPENDENT"
    db.create_session(session_id, source="cli")
    agent = _build_agent_with_db(db, session_id)
    _seed_invalidated_state(db, session_id)
    agent._todo_store.write(
        [{"id": "A1", "content": "Delete checkout.py", "status": "pending"}]
    )
    agent._todo_store.write(
        [{"id": "B1", "content": "Change logo", "status": "in_progress"}],
        merge=False,
    )

    compressed, _ = agent._compress_context(
        _large_messages(), "sys", approx_tokens=120_000
    )

    rendered = _rendered(compressed)
    assert "B1" in rendered
    assert TODO_INJECTION_HEADER in rendered
    assert TASK_STATE_PROMPT_HEADER in rendered
    assert "invalidated:A1" in rendered
    assert "targets=[checkout.py]" in rendered
    db.close()


def test_repeated_in_place_compaction_refreshes_single_task_state_snapshot(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "STATE_VALIDATION_REPEAT"
    db.create_session(session_id, source="cli")
    agent = _build_agent_with_db(db, session_id)
    _seed_invalidated_state(db, session_id)

    first, _ = agent._compress_context(
        _large_messages(), "sys", approx_tokens=120_000
    )
    first_rendered = _rendered(first)
    assert first_rendered.count(TASK_STATE_PROMPT_HEADER) == 1

    manager = TaskStateManager(db, session_id)
    manager.invalidate_action(
        action_id="A1",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="LATEST authoritative invalidation reason",
        prohibited_targets=["checkout.py"],
        prohibited_effects=[MutationEffect.DELETE],
        origin_user_turn=1,
    )
    stale_tail = copy.deepcopy(first[-1])
    agent.context_compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] refreshed summary"},
        {"role": "assistant", "content": "refreshed acknowledgement"},
        stale_tail,
    ]
    second_input = first + _large_messages()

    second, _ = agent._compress_context(
        second_input, "sys", approx_tokens=120_000
    )

    second_rendered = _rendered(second)
    assert second_rendered.count(TASK_STATE_PROMPT_HEADER) == 1
    assert "LATEST authoritative invalidation reason" in second_rendered
    assert "checkout.py predates the current task" not in second_rendered
    _assert_no_consecutive_users(second)
    db.close()


def test_prompt_formatter_bounds_large_history_and_omits_raw_results():
    completed_only = TaskStateSnapshot(
        actions={
            f"DONE-{index}": ActionState(
                id=f"DONE-{index}",
                content="completed historical action",
                execution_status=ExecutionStatus.COMPLETED,
            )
            for index in range(200)
        }
    )
    assert completed_only.format_for_prompt() is None

    snapshot = TaskStateSnapshot(state_version=999)
    for index in range(200):
        snapshot.actions[f"DONE-{index}"] = ActionState(
            id=f"DONE-{index}",
            content="completed historical action " + "x" * 1_000,
            execution_status=ExecutionStatus.COMPLETED,
        )
    for index in range(40):
        snapshot.actions[f"RUN-{index}"] = ActionState(
            id=f"RUN-{index}",
            content="current action " + "y" * 1_000,
            execution_status=ExecutionStatus.IN_PROGRESS,
            preconditions=[
                Precondition(f"P-{index}-{pre}", "condition " + "z" * 1_000)
                for pre in range(20)
            ],
        )
        snapshot.actions[f"BAD-{index}"] = ActionState(
            id=f"BAD-{index}",
            content="invalidated action",
            execution_status=ExecutionStatus.CANCELLED,
            validity=ValidityStatus.INVALIDATED,
            invalidation_reason="invalid because " + "r" * 1_000,
        )
        snapshot.constraints[f"C-{index}"] = InvalidationConstraint(
            id=f"C-{index}",
            action_id=f"BAD-{index}",
            action_description="invalidated action",
            invalidation_reason="constraint because " + "c" * 1_000,
            prohibited_targets=[f"target-{target}-" + "t" * 500 for target in range(20)],
            prohibited_effects=[MutationEffect.DELETE, MutationEffect.MODIFY],
            status=ConstraintStatus.ACTIVE,
        )
        snapshot.evidence[f"E-{index}"] = Evidence(
            id=f"E-{index}",
            tool_name="terminal",
            fact="verified fact " + "e" * 1_000,
            source_tool_call_id=f"call-{index}",
            source_excerpt="short excerpt",
            created_turn=index,
        )
        snapshot.tool_results[f"call-{index}"] = ToolResultProvenance(
            tool_call_id=f"call-{index}",
            tool_name="terminal",
            result_hash=f"hash-{index}",
            canonical_result="RAW_CANONICAL_SECRET_" + "s" * 10_000,
        )
    snapshot.evidence["E-retracted"] = Evidence(
        id="E-retracted",
        tool_name="terminal",
        fact="RETRACTED_FACT_MUST_NOT_APPEAR",
        source_tool_call_id="call-0",
        source_excerpt="short excerpt",
        created_turn=10_000,
        is_retracted=True,
    )

    rendered = snapshot.format_for_prompt()

    assert rendered is not None
    assert len(rendered) <= TASK_STATE_PROMPT_MAX_CHARS
    assert "DONE-0" not in rendered
    assert "DONE-199" not in rendered
    assert "RAW_CANONICAL_SECRET" not in rendered
    assert "RETRACTED_FACT_MUST_NOT_APPEAR" not in rendered
    assert rendered.count(TASK_STATE_PROMPT_HEADER) == 1
