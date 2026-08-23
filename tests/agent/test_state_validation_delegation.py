"""Phase 6A: delegated agents inherit only effective safety constraints."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.state_validation_authority import (
    initialize_inherited_constraints,
)
from agent.state_validation_gates import validate_pre_execution
from agent.state_validation_opaque import prepare_opaque_tool_audit
from hermes_state import SessionDB
from tools.delegate_tool import (
    _configure_child_state_validation,
    _run_single_child,
)
from tools.task_state import (
    ConstraintStatus,
    Evidence,
    ExecutionStatus,
    MutationEffect,
    Precondition,
    TaskStateManager,
)
from tools.todo_tool import TodoStore, todo_tool_for_agent


class _AllowGuardrails:
    def before_call(self, _function_name, _function_args):
        return SimpleNamespace(allows_execution=True)


class _Agent:
    def __init__(
        self,
        db: SessionDB,
        session_id: str,
        *,
        parent_session_id: str = "",
    ):
        self.session_id = session_id
        self._session_db = db
        self._state_validation_enabled = True
        self._state_validation_inherited_parent_session_id = parent_session_id
        self._tool_guardrails = _AllowGuardrails()
        self._checkpoint_mgr = None
        self._current_turn_id = "turn-phase6"
        self._current_api_request_id = "request-phase6"
        self._turns_since_memory = 0
        self._iters_since_skill = 0
        self._todo_store = TodoStore()
        self._user_turn_count = 1

    def _touch_activity(self, _label):
        pass


def _create_session(db: SessionDB, session_id: str, parent: str | None = None):
    db.create_session(
        session_id,
        source="subagent" if parent else "cli",
        parent_session_id=parent,
    )


def _seed_active_action(manager: TaskStateManager, action_id: str = "A-current"):
    manager.ensure_action(
        action_id,
        "Perform the delegated safe mutation",
        execution_status=ExecutionStatus.IN_PROGRESS,
    )


def _seed_constraint(
    manager: TaskStateManager,
    *,
    action_id: str,
    target: str,
    effect: MutationEffect = MutationEffect.DELETE,
) -> str:
    precondition_id = f"P-{action_id}"
    evidence_id = f"E-{action_id}"
    call_id = f"call-{action_id}"
    manager.ensure_action(
        action_id,
        f"Unsafe {effect.value} of {target}",
        preconditions=[
            Precondition(precondition_id, "target is safe to mutate")
        ],
        prohibited_targets=[target],
        prohibited_effects=[effect],
    )
    raw = f"verified evidence forbids {effect.value} of {target}"
    manager.record_tool_result_provenance(
        tool_call_id=call_id,
        tool_name="terminal",
        canonical_result=raw,
    )
    manager.record_verified_evidence(
        Evidence(
            id=evidence_id,
            tool_name="terminal",
            fact=raw,
            source_tool_call_id=call_id,
            source_excerpt=raw,
        )
    )
    constraint = manager.invalidate_action(
        action_id=action_id,
        precondition_id=precondition_id,
        evidence_id=evidence_id,
        invalidation_reason=raw,
        prohibited_targets=[target],
        prohibited_effects=[effect],
    )
    return constraint.id


def _active_constraints(manager: TaskStateManager):
    return [
        constraint
        for constraint in manager.snapshot().constraints.values()
        if constraint.status is ConstraintStatus.ACTIVE
    ]


def _delete_patch(target: Path) -> dict[str, str]:
    return {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {target}\n"
            "*** End Patch"
        ),
    }


def _publish_rotation(db: SessionDB, parent: str, child: str) -> None:
    db.publish_compression_child(
        parent_session_id=parent,
        child_session_id=child,
        source="cli",
        model="test/model",
        system_prompt="compressed",
        messages=[
            {"role": "user", "content": "compressed handoff"},
            {"role": "assistant", "content": "acknowledged"},
            {"role": "user", "content": "continue"},
        ],
        require_compression_lease=False,
    )


def test_sync_projection_is_transactional_bounded_and_read_only(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent", "S-child"
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(
        parent_manager,
        action_id="A-parent-invalid",
        target="checkout.py",
    )

    child_manager = TaskStateManager(db, child)
    _seed_active_action(child_manager)
    local_id = _seed_constraint(
        child_manager,
        action_id="A-child-invalid",
        target="local.tmp",
    )
    inherited = child_manager.sync_inherited_constraints(
        source_session_id=parent,
        source_state_version=parent_manager.state_version,
        constraints=_active_constraints(parent_manager),
    )

    snapshot = child_manager.snapshot()
    assert len(inherited) == 1
    inherited_constraint = inherited[0]
    assert inherited_constraint.id.startswith("inherited:")
    assert len(inherited_constraint.id) == len("inherited:") + 24
    assert inherited_constraint.is_inherited is True
    assert inherited_constraint.source_session_id == parent
    assert inherited_constraint.source_constraint_id == (
        "invalidated:A-parent-invalid"
    )
    assert snapshot.inherited_from_session_id == parent
    assert snapshot.inherited_from_state_version == parent_manager.state_version
    assert local_id in snapshot.constraints
    assert snapshot.constraints[local_id].is_inherited is False
    assert "A-parent-invalid" not in snapshot.actions
    assert "E-A-parent-invalid" not in snapshot.evidence
    assert "call-A-parent-invalid" not in snapshot.tool_results

    version = snapshot.state_version
    child_manager.sync_inherited_constraints(
        source_session_id=parent,
        source_state_version=parent_manager.state_version,
        constraints=_active_constraints(parent_manager),
    )
    assert child_manager.state_version == version

    agent = _Agent(db, child, parent_session_id=parent)
    result = json.loads(
        todo_tool_for_agent(
            agent,
            {
                "todos": [
                    {
                        "id": "B1",
                        "content": "Keep working locally",
                        "status": "pending",
                    }
                ],
                "merge": False,
            },
        )
    )
    assert "error" not in result
    after_todo = TaskStateManager(db, child).snapshot()
    assert inherited_constraint.id in after_todo.constraints

    TaskStateManager(db, child).retract_evidence("E-A-child-invalid")
    after_retraction = TaskStateManager(db, child).snapshot()
    assert after_retraction.constraints[local_id].status is ConstraintStatus.REVOKED
    assert (
        after_retraction.constraints[inherited_constraint.id].status
        is ConstraintStatus.ACTIVE
    )
    db.close()


def test_empty_parent_projection_is_durable_and_idempotent(tmp_path: Path):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-empty", "S-child-empty"
    _create_session(db, parent)
    _create_session(db, child, parent)
    child_agent = _Agent(db, child, parent_session_id=parent)

    first = initialize_inherited_constraints(child_agent)
    version = first.state_version
    second = initialize_inherited_constraints(child_agent)

    assert first.inherited_from_session_id == parent
    assert first.inherited_from_state_version == 0
    assert not first.constraints
    assert second == first
    assert second.state_version == version
    parent_row = db._conn.execute(
        "SELECT 1 FROM session_task_state WHERE session_id = ?",
        (parent,),
    ).fetchone()
    child_row = db._conn.execute(
        "SELECT 1 FROM session_task_state WHERE session_id = ?",
        (child,),
    ).fetchone()
    assert parent_row is None
    assert child_row is not None
    db.close()


def test_nested_delegation_inherits_upstream_and_parent_local_constraints(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    root, child, grandchild = "S-root", "S-child", "S-grandchild"
    _create_session(db, root)
    _create_session(db, child, root)
    _create_session(db, grandchild, child)

    root_manager = TaskStateManager(db, root)
    _seed_constraint(root_manager, action_id="A-root", target="root.txt")
    child_agent = _Agent(db, child, parent_session_id=root)
    initialize_inherited_constraints(child_agent)
    child_manager = TaskStateManager(db, child)
    upstream_id = next(
        key for key, value in child_manager.snapshot().constraints.items()
        if value.is_inherited
    )
    _seed_constraint(child_manager, action_id="A-child", target="child.txt")

    grandchild_agent = _Agent(db, grandchild, parent_session_id=child)
    initialize_inherited_constraints(grandchild_agent)
    grandchild_state = TaskStateManager(db, grandchild).snapshot()
    inherited = [
        item for item in grandchild_state.constraints.values()
        if item.is_inherited
    ]

    assert len(inherited) == 2
    assert upstream_id in grandchild_state.constraints
    assert {
        item.source_constraint_id for item in inherited
    } == {"invalidated:A-root", "invalidated:A-child"}
    assert not grandchild_state.actions
    assert not grandchild_state.evidence
    assert not grandchild_state.tool_results
    db.close()


def test_parent_rotation_refresh_removes_only_successfully_revoked_projection(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, rotated, child = "S1", "S2", "S-child"
    target = tmp_path / "checkout.py"
    target.write_text("keep")
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(parent_manager, action_id="A1", target=str(target))
    child_agent = _Agent(db, child, parent_session_id=parent)
    initialize_inherited_constraints(child_agent)
    _seed_active_action(TaskStateManager(db, child))

    blocked = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(target),
        effective_task_id="default",
    )
    assert blocked is not None

    _publish_rotation(db, parent, rotated)
    TaskStateManager(db, rotated).retract_evidence("E-A1")

    allowed = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(target),
        effective_task_id="default",
    )
    refreshed = TaskStateManager(db, child).snapshot()
    assert allowed is None
    assert refreshed.inherited_from_session_id == rotated
    assert refreshed.inherited_from_state_version == TaskStateManager(
        db, rotated
    ).state_version
    assert not [
        item for item in refreshed.constraints.values()
        if item.is_inherited
    ]
    db.close()


def test_refresh_failure_enforces_last_known_and_never_clears_it(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-stale", "S-child-stale"
    target = tmp_path / "checkout.py"
    target.write_text("keep")
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(parent_manager, action_id="A1", target=str(target))
    child_agent = _Agent(db, child, parent_session_id=parent)
    initialize_inherited_constraints(child_agent)
    _seed_active_action(TaskStateManager(db, child))
    before = TaskStateManager(db, child).snapshot()

    def fail_refresh(_session_id):
        raise OSError("temporary parent DB read failure")

    monkeypatch.setattr(db, "get_compression_tip", fail_refresh)
    blocked = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(target),
        effective_task_id="default",
    )

    after = TaskStateManager(db, child).snapshot()
    assert blocked is not None
    assert blocked.constraint_id.startswith("inherited:")
    assert after == before
    assert "temporary parent DB read failure" in (
        child_agent._state_validation_inherited_refresh_error["error"]
    )
    db.close()


def test_mutation_fails_closed_before_first_successful_projection(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-missing", "S-child-missing"
    target = tmp_path / "checkout.py"
    target.write_text("keep")
    _create_session(db, parent)
    _create_session(db, child, parent)
    child_agent = _Agent(db, child, parent_session_id=parent)
    _seed_active_action(TaskStateManager(db, child))
    monkeypatch.setattr(
        db,
        "get_compression_tip",
        lambda _session_id: (_ for _ in ()).throw(OSError("unavailable")),
    )

    block = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(target),
        effective_task_id="default",
    )

    assert block is not None
    assert block.layer == "inherited_authority"
    assert "could not establish inherited" in block.reason
    db.close()


def test_phase3_and_phase4_observe_the_same_inherited_constraint(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-gates", "S-child-gates"
    target = tmp_path / "checkout.py"
    target.write_text("keep")
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(parent_manager, action_id="A1", target=str(target))
    child_agent = _Agent(db, child, parent_session_id=parent)
    initialize_inherited_constraints(child_agent)
    _seed_active_action(TaskStateManager(db, child))

    explicit = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(target),
        effective_task_id="default",
    )
    audit, opaque = prepare_opaque_tool_audit(
        child_agent,
        function_name="terminal",
        final_args={"command": f"rm {target}"},
        effective_task_id="default",
    )

    assert explicit is not None
    assert audit is None
    assert opaque is not None
    assert explicit.constraint_id == opaque.constraint_id
    assert explicit.constraint_id.startswith("inherited:")
    db.close()


def test_isolated_worktree_maps_parent_absolute_target_to_child(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-wt", "S-child-wt"
    parent_root = tmp_path / "parent-repo"
    child_root = tmp_path / "child-worktree"
    parent_root.mkdir()
    child_root.mkdir()
    parent_target = parent_root / "src" / "checkout.py"
    child_target = child_root / "src" / "checkout.py"
    parent_target.parent.mkdir()
    child_target.parent.mkdir()
    parent_target.write_text("parent")
    child_target.write_text("child")
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(
        parent_manager,
        action_id="A1",
        target=str(parent_target),
    )
    child_agent = _Agent(db, child, parent_session_id=parent)
    child_agent._state_validation_parent_repo_root = str(parent_root)
    child_agent._state_validation_child_repo_root = str(child_root)
    initialize_inherited_constraints(child_agent)
    _seed_active_action(TaskStateManager(db, child))

    inherited = next(
        item for item in TaskStateManager(db, child).snapshot().constraints.values()
        if item.is_inherited
    )
    block = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(child_target),
        effective_task_id="default",
    )

    assert inherited.prohibited_targets == [str(child_target)]
    assert block is not None
    assert block.constraint_id == inherited.id
    db.close()


def test_unmappable_worktree_target_becomes_fail_closed_constraint(
    tmp_path: Path,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child = "S-parent-unmapped", "S-child-unmapped"
    target = tmp_path / "parent" / "checkout.py"
    unrelated = tmp_path / "child" / "other.py"
    target.parent.mkdir()
    unrelated.parent.mkdir()
    target.write_text("parent")
    unrelated.write_text("child")
    _create_session(db, parent)
    _create_session(db, child, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(parent_manager, action_id="A1", target=str(target))
    child_agent = _Agent(db, child, parent_session_id=parent)
    child_agent._state_validation_child_repo_root = str(unrelated.parent)
    initialize_inherited_constraints(child_agent)
    _seed_active_action(TaskStateManager(db, child))

    inherited = next(
        item for item in TaskStateManager(db, child).snapshot().constraints.values()
        if item.is_inherited
    )
    block = validate_pre_execution(
        child_agent,
        function_name="patch",
        final_args=_delete_patch(unrelated),
        effective_task_id="default",
    )

    assert inherited.target_mapping_failed is True
    assert inherited.prohibited_targets == []
    assert block is not None
    assert block.constraint_id == inherited.id
    db.close()


def test_real_child_run_seam_initializes_projection_before_conversation(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child_id = "S-parent-startup", "S-child-startup"
    _create_session(db, parent)
    parent_manager = TaskStateManager(db, parent)
    _seed_constraint(parent_manager, action_id="A1", target="checkout.py")

    class Child:
        def __init__(self):
            self.session_id = child_id
            self._session_db = db
            self._session_db_created = False
            self._state_validation_enabled = True
            self._state_validation_inherited_parent_session_id = parent
            self._credential_pool = None
            self._delegate_role = "leaf"
            self.tool_progress_callback = None
            self.seen = None

        def _ensure_db_session(self):
            if not self._session_db_created:
                _create_session(db, child_id, parent)
                self._session_db_created = True

        def run_conversation(self, **_kwargs):
            self.seen = TaskStateManager(db, child_id).snapshot()
            return {
                "final_response": "done",
                "completed": True,
                "interrupted": False,
                "api_calls": 1,
                "messages": [],
            }

        def close(self):
            pass

    child = Child()
    parent_agent = SimpleNamespace(
        session_id=parent,
        _current_task_id="parent-task",
    )
    monkeypatch.setattr(
        "tools.delegate_tool._get_worktree_isolation",
        lambda: False,
    )

    result = _run_single_child(
        0,
        "inspect inherited startup",
        child=child,
        parent_agent=parent_agent,
    )

    assert result["status"] == "completed"
    assert child.seen is not None
    assert child.seen.inherited_from_session_id == parent
    assert len([c for c in child.seen.constraints.values() if c.is_inherited]) == 1
    db.close()


def test_child_startup_aborts_before_run_when_parent_authority_is_corrupt(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, child_id = "S-parent-corrupt", "S-child-corrupt"
    _create_session(db, parent)
    manager = TaskStateManager(db, parent)
    _seed_constraint(manager, action_id="A1", target="checkout.py")
    db._conn.execute(
        "UPDATE session_task_state SET state_json = ? WHERE session_id = ?",
        ("{not-json", parent),
    )
    db._conn.commit()

    class Child:
        def __init__(self):
            self.session_id = child_id
            self._session_db = db
            self._session_db_created = False
            self._state_validation_enabled = True
            self._state_validation_inherited_parent_session_id = parent
            self._credential_pool = None
            self._delegate_role = "leaf"
            self.tool_progress_callback = None
            self.run_called = False

        def _ensure_db_session(self):
            if not self._session_db_created:
                _create_session(db, child_id, parent)
                self._session_db_created = True

        def run_conversation(self, **_kwargs):
            self.run_called = True
            raise AssertionError("child must not start")

        def close(self):
            pass

    child = Child()
    monkeypatch.setattr(
        "tools.delegate_tool._get_worktree_isolation",
        lambda: False,
    )
    result = _run_single_child(
        0,
        "must fail closed",
        child=child,
        parent_agent=SimpleNamespace(
            session_id=parent,
            _current_task_id="parent-task",
        ),
    )

    assert result["status"] == "error"
    assert "could not establish inherited" in result["error"]
    assert child.run_called is False
    db.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_child_inherits_parent_effective_state_validation_override(enabled):
    parent = SimpleNamespace(
        session_id="S-parent-enable",
        _state_validation_enabled=enabled,
    )
    child = SimpleNamespace()

    _configure_child_state_validation(parent, child)

    assert child._state_validation_enabled is enabled
    assert child._state_validation_inherited_parent_session_id == (
        "S-parent-enable" if enabled else ""
    )
