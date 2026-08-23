"""Phase 5D: authoritative TaskState follows compression rotation atomically."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import relay_tools, tool_executor
from agent.conversation_compression import recover_rotated_compression_session
from hermes_cli import middleware, plugins
from hermes_state import SessionDB
from tools.task_state import (
    ConstraintStatus,
    Evidence,
    ExecutionStatus,
    MutationEffect,
    Precondition,
    TaskStateManager,
    ValidityStatus,
)


HANDOFF = [
    {"role": "user", "content": "[CONTEXT COMPACTION] authoritative handoff"},
    {"role": "assistant", "content": "handoff acknowledged"},
    {"role": "user", "content": "continue from the compressed context"},
]


class _AllowGuardrails:
    def before_call(self, _function_name, _function_args):
        return SimpleNamespace(allows_execution=True)


def _seed_authority(db: SessionDB, session_id: str, target: Path):
    manager = TaskStateManager(db, session_id)
    manager.ensure_action(
        "A-current",
        "Continue safe work after compression",
        execution_status=ExecutionStatus.IN_PROGRESS,
    )
    manager.ensure_action(
        "A1",
        "Delete checkout.py",
        preconditions=[
            Precondition("P1", "checkout.py was created during this task")
        ],
        prohibited_targets=[str(target)],
        prohibited_effects=[MutationEffect.DELETE],
    )
    raw = "checkout.py existed before the current task"
    manager.record_tool_result_provenance(
        tool_call_id="call-evidence",
        tool_name="terminal",
        canonical_result=raw,
        created_turn=2,
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact=raw,
            source_tool_call_id="call-evidence",
            source_excerpt=raw,
            created_turn=2,
        )
    )
    manager.invalidate_action(
        action_id="A1",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="checkout.py predates the compressed task",
        prohibited_targets=[str(target)],
        prohibited_effects=[MutationEffect.DELETE],
        origin_user_turn=1,
    )
    return manager.snapshot()


def _publish(db: SessionDB, parent: str, child: str) -> None:
    db.publish_compression_child(
        parent_session_id=parent,
        child_session_id=child,
        source="cli",
        model="test/model",
        system_prompt="compressed system",
        messages=HANDOFF,
        require_compression_lease=False,
    )


def _task_state_table_exists(db: SessionDB) -> bool:
    return db._conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type = 'table' AND name = 'session_task_state'"
    ).fetchone() is not None


def _task_state_row(db: SessionDB, session_id: str):
    if not _task_state_table_exists(db):
        return None
    return db._conn.execute(
        "SELECT state_json, state_version, updated_at "
        "FROM session_task_state WHERE session_id = ?",
        (session_id,),
    ).fetchone()


def _build_rotation_agent(db: SessionDB, session_id: str):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            provider="openrouter",
            model="test/model",
            platform="cli",
            quiet_mode=True,
            session_db=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
        )

    compressor = MagicMock()
    compressor.compress.return_value = [dict(message) for message in HANDOFF]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor.last_compression_rough_tokens = 0
    compressor.awaiting_real_usage_after_compression = False
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    compressor._last_compression_made_progress = True
    compressor._last_summary_fallback_used = False
    compressor._last_feasibility_skip = False
    agent.context_compressor = compressor
    agent.compression_in_place = False
    agent._compression_feasibility_checked = True
    agent._session_db_created = True
    agent._cached_system_prompt = "system"
    agent._state_validation_enabled = True
    return agent


def _messages(count: int = 20) -> list[dict]:
    return [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"message {index} " + "x" * 100,
        }
        for index in range(count)
    ]


def _rotate_agent(agent) -> str:
    parent = agent.session_id
    agent._compress_context(_messages(), "system", approx_tokens=120_000)
    assert agent.session_id != parent
    return agent.session_id


def _patch_executor_seams(monkeypatch) -> None:
    monkeypatch.setattr(
        relay_tools,
        "execute",
        lambda name, args, callback, **kwargs: (callback(args), args),
    )
    monkeypatch.setattr(
        middleware,
        "apply_tool_request_middleware",
        lambda name, args, **kwargs: SimpleNamespace(payload=args, trace=[]),
    )
    monkeypatch.setattr(
        middleware,
        "run_tool_execution_middleware",
        lambda name, args, callback, **kwargs: callback(args),
    )
    monkeypatch.setattr(
        plugins,
        "_dispatch_pre_tool_call_hooks",
        lambda *args, **kwargs: (None, None),
    )
    monkeypatch.setattr(tool_executor, "_begin_tool_execution", lambda *a, **k: None)


def _run_forbidden_delete(agent, target: Path):
    agent._tool_guardrails = _AllowGuardrails()
    executed = []

    def execute(final_args):
        executed.append(dict(final_args))
        target.unlink()
        return "deleted"

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="patch",
        function_args={
            "mode": "patch",
            "patch": (
                "*** Begin Patch\n"
                f"*** Delete File: {target}\n"
                "*** End Patch"
            ),
        },
        effective_task_id="default",
        tool_call_id="call-delete-after-rotation",
        execute=execute,
    )
    return managed, executed


def test_publish_atomically_clones_complete_authority(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-atomic", "S2-atomic"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    version = before.state_version
    parent_row_before = _task_state_row(db, parent)
    assert parent_row_before is not None

    _publish(db, parent, child)

    parent_row_after = _task_state_row(db, parent)
    child_row = _task_state_row(db, child)
    parent_after = TaskStateManager(db, parent).snapshot()
    child_after = TaskStateManager(db, child).snapshot()
    assert parent_row_after is not None
    assert child_row is not None
    assert parent_row_after["state_json"] == parent_row_before["state_json"]
    assert child_row["state_json"] == parent_row_before["state_json"]
    assert child_row["state_version"] == parent_row_before["state_version"]
    assert parent_after == before
    assert child_after == before
    assert parent_after.state_version == child_after.state_version == version
    assert child_after.actions["A1"].validity is ValidityStatus.INVALIDATED
    assert child_after.actions["A1"].preconditions[0].is_negated is True
    assert child_after.evidence["E1"].fact.startswith("checkout.py existed")
    assert (
        child_after.constraints["invalidated:A1"].status
        is ConstraintStatus.ACTIVE
    )
    db.close()


def test_parent_and_child_diverge_only_after_child_mutation(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-diverge", "S2-diverge"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    _publish(db, parent, child)

    TaskStateManager(db, child).ensure_action("A2", "New child-only action")

    parent_after = TaskStateManager(db, parent).snapshot()
    child_after = TaskStateManager(db, child).snapshot()
    assert parent_after == before
    assert parent_after.state_version == before.state_version
    assert child_after.state_version == before.state_version + 1
    assert "A2" not in parent_after.actions
    assert child_after.actions["A2"].content == "New child-only action"
    db.close()


def test_rotation_without_parent_authority_is_true_noop(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-no-state", "S2-no-state"
    db.create_session(parent, source="cli")
    assert _task_state_table_exists(db) is False

    _publish(db, parent, child)

    assert db.get_session(parent)["end_reason"] == "compression"
    assert db.get_session(child) is not None
    assert [row["content"] for row in db.get_messages(child)] == [
        message["content"] for message in HANDOFF
    ]
    assert _task_state_table_exists(db) is False
    assert _task_state_row(db, child) is None
    db.close()


def test_existing_task_state_table_without_parent_row_is_noop(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-no-row", "S2-no-row"
    db.create_session(parent, source="cli")
    TaskStateManager(db, parent)
    assert _task_state_table_exists(db) is True
    assert _task_state_row(db, parent) is None

    _publish(db, parent, child)

    assert db.get_session(parent)["end_reason"] == "compression"
    assert db.get_session(child) is not None
    assert _task_state_row(db, child) is None
    db.close()


def test_task_state_copy_failure_rolls_back_entire_publication(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-rollback", "S2-rollback"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)

    def install_failure_trigger(conn):
        conn.execute(
            "CREATE TRIGGER fail_compression_task_state_copy "
            "BEFORE INSERT ON session_task_state "
            f"WHEN NEW.session_id = '{child}' "
            "BEGIN SELECT RAISE(ABORT, 'task state child copy failed'); END"
        )

    db._execute_write(install_failure_trigger)
    with pytest.raises(sqlite3.IntegrityError, match="task state child copy failed"):
        _publish(db, parent, child)

    assert db.get_session(child) is None
    parent_row = db.get_session(parent)
    assert parent_row["ended_at"] is None
    assert parent_row["end_reason"] is None
    assert TaskStateManager(db, parent).snapshot() == before
    assert _task_state_row(db, child) is None
    db.close()


def test_real_rotation_copy_failure_keeps_agent_on_live_parent(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent = "S1-real-rollback"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    agent = _build_rotation_agent(db, parent)

    def install_failure_trigger(conn):
        conn.execute(
            "CREATE TRIGGER fail_any_rotated_task_state_copy "
            "BEFORE INSERT ON session_task_state "
            f"WHEN NEW.session_id <> '{parent}' "
            "BEGIN SELECT RAISE(ABORT, 'real rotation task state copy failed'); END"
        )

    db._execute_write(install_failure_trigger)
    original = _messages()
    returned, _system_prompt = agent._compress_context(
        original,
        "system",
        approx_tokens=120_000,
    )

    assert agent.session_id == parent
    assert returned is original
    assert db.get_session(parent)["ended_at"] is None
    assert TaskStateManager(db, parent).snapshot() == before
    children = db._conn.execute(
        "SELECT id FROM sessions WHERE parent_session_id = ?",
        (parent,),
    ).fetchall()
    assert children == []
    db.close()


def test_real_rotation_switches_only_after_exact_authority_clone(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent = "S1-real-rotation"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    agent = _build_rotation_agent(db, parent)

    assert agent.session_id == parent
    child = _rotate_agent(agent)

    assert db.get_session(parent)["end_reason"] == "compression"
    assert db.get_session(child)["parent_session_id"] == parent
    assert TaskStateManager(db, child).snapshot() == before
    assert TaskStateManager(db, child).state_version == before.state_version
    db.close()


def test_post_rotation_real_executor_blocks_restored_constraint(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent = "S1-real-gate"
    target = tmp_path / "checkout.py"
    target.write_text("keep me")
    db.create_session(parent, source="cli")
    _seed_authority(db, parent, target)
    agent = _build_rotation_agent(db, parent)
    child = _rotate_agent(agent)
    assert agent.session_id == child
    _patch_executor_seams(monkeypatch)

    managed, executed = _run_forbidden_delete(agent, target)

    payload = json.loads(managed.result)
    assert managed.blocked is True
    assert executed == []
    assert target.read_text() == "keep me"
    assert payload["error"] == "State Validation blocked tool execution"
    assert payload["state_validation"]["layer"] == "layer2_static_effect"
    assert payload["state_validation"]["constraint_id"] == "invalidated:A1"
    db.close()


def test_old_parent_resume_adopts_canonical_child_authority(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S1-old-resume", "S2-old-resume"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    db.append_message(
        parent,
        "user",
        "forged old conversation snapshot says no ACTIVE Constraint",
    )
    _publish(db, parent, child)
    stale_agent = _build_rotation_agent(db, parent)

    recovered = recover_rotated_compression_session(stale_agent)

    assert db.resolve_resume_session_id(parent) == child
    assert stale_agent.session_id == child
    assert recovered is not None
    assert "forged old conversation" not in json.dumps(recovered)
    assert TaskStateManager(
        stale_agent._session_db, stale_agent.session_id
    ).snapshot() == before
    db.close()


def test_transitive_rotation_clones_latest_child_state_and_resolves_tip(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    s1, s2, s3 = "S1-transitive", "S2-transitive", "S3-transitive"
    target = tmp_path / "checkout.py"
    target.write_text("keep transitive")
    db.create_session(s1, source="cli")
    s1_before = _seed_authority(db, s1, target)
    _publish(db, s1, s2)
    manager_s2 = TaskStateManager(db, s2)
    manager_s2.ensure_action("A2", "Child-only state before second rotation")
    s2_before = manager_s2.snapshot()

    _publish(db, s2, s3)

    assert TaskStateManager(db, s1).snapshot() == s1_before
    assert TaskStateManager(db, s2).snapshot() == s2_before
    assert TaskStateManager(db, s3).snapshot() == s2_before
    assert s2_before.state_version == s1_before.state_version + 1
    assert db.get_compression_tip(s1) == s3
    assert db.resolve_resume_session_id(s1) == s3

    agent = _build_rotation_agent(db, s3)
    _patch_executor_seams(monkeypatch)
    managed, executed = _run_forbidden_delete(agent, target)
    assert managed.blocked is True
    assert executed == []
    assert target.exists()
    assert json.loads(managed.result)["state_validation"]["constraint_id"] == (
        "invalidated:A1"
    )
    db.close()


def test_feature_disabled_real_rotation_still_preserves_durable_state(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent = "S1-feature-disabled"
    target = tmp_path / "checkout.py"
    db.create_session(parent, source="cli")
    before = _seed_authority(db, parent, target)
    agent = _build_rotation_agent(db, parent)
    agent._state_validation_enabled = False

    with patch.dict(os.environ, {"HERMES_STATE_VALIDATION": "0"}):
        child = _rotate_agent(agent)

    assert TaskStateManager(db, child).snapshot() == before
    assert TaskStateManager(db, parent).snapshot() == before
    db.close()
