"""Phase 3 State Validation tests: deterministic explicit mutation gates."""

import json
from types import SimpleNamespace

import pytest

from agent import relay_tools
from agent import tool_executor
from agent.state_validation_gates import validate_pre_execution
from hermes_cli import middleware
from hermes_cli import plugins
from hermes_state import SessionDB
from tools.task_state import (
    Evidence,
    ExecutionStatus,
    MutationEffect,
    Precondition,
    TaskStateManager,
)


@pytest.fixture()
def db(tmp_path):
    state_db = SessionDB(db_path=tmp_path / "state.db")
    state_db.create_session("state-validation", source="cli")
    yield state_db
    state_db.close()


class _AllowGuardrails:
    def before_call(self, _function_name, _function_args):
        return SimpleNamespace(allows_execution=True)


class _RuntimeAgent:
    def __init__(self, db):
        self.session_id = "state-validation"
        self._session_db = db
        self._state_validation_enabled = True
        self._tool_guardrails = _AllowGuardrails()
        self._current_turn_id = "turn-1"
        self._current_api_request_id = "request-1"
        self._turns_since_memory = 0
        self._iters_since_skill = 0

    def _touch_activity(self, _label):
        pass


def _seed_valid_active_action(manager: TaskStateManager):
    manager.ensure_action(
        "A-current",
        "Modify the requested logo",
        execution_status=ExecutionStatus.IN_PROGRESS,
    )


def _seed_constraint(
    manager: TaskStateManager,
    *,
    target: str,
    effect: MutationEffect,
):
    manager.ensure_action(
        "A-stale",
        f"Unsafe {effect.value} of {target}",
        preconditions=[Precondition("P1", "target is safe to mutate")],
        prohibited_targets=[target],
        prohibited_effects=[effect],
    )
    raw = f"authoritative evidence says {target} must not be {effect.value}d"
    manager.record_tool_result_provenance(
        tool_call_id="call-evidence",
        tool_name="terminal",
        canonical_result=raw,
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact=raw,
            source_tool_call_id="call-evidence",
            source_excerpt=raw,
        )
    )
    manager.invalidate_action(
        action_id="A-stale",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="verified evidence invalidated the mutation",
        prohibited_targets=[target],
        prohibited_effects=[effect],
    )


def test_layer1_blocks_when_no_action_is_in_progress(db, tmp_path):
    agent = _RuntimeAgent(db)

    block = validate_pre_execution(
        agent,
        function_name="write_file",
        final_args={"path": str(tmp_path / "file.txt"), "content": "x"},
        effective_task_id="default",
    )

    assert block is not None
    assert block.layer == "layer1_active_action"
    assert "found 0" in block.reason


def test_layer1_blocks_invalidated_in_progress_action(db, tmp_path):
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    target = str(tmp_path / "checkout.py")
    manager.ensure_action(
        "A-stale",
        "Delete checkout.py",
        preconditions=[Precondition("P1", "checkout.py is temporary")],
        execution_status=ExecutionStatus.IN_PROGRESS,
        prohibited_targets=[target],
        prohibited_effects=[MutationEffect.MODIFY],
    )
    raw = "checkout.py existed before the current task"
    manager.record_tool_result_provenance(
        tool_call_id="call-history",
        tool_name="terminal",
        canonical_result=raw,
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact=raw,
            source_tool_call_id="call-history",
            source_excerpt=raw,
        )
    )
    manager.invalidate_action(
        action_id="A-stale",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="checkout.py predates the task",
        prohibited_targets=[target],
        prohibited_effects=[MutationEffect.MODIFY],
    )

    block = validate_pre_execution(
        agent,
        function_name="write_file",
        final_args={"path": target, "content": "x"},
        effective_task_id="default",
    )

    assert block is not None
    assert block.layer == "layer1_active_action"
    assert block.action_id == "A-stale"


def test_layer2_blocks_canonicalized_symlink_target(db, tmp_path):
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)

    real_target = tmp_path / "checkout.py"
    real_target.write_text("original")
    alias = tmp_path / "checkout-link.py"
    try:
        alias.symlink_to(real_target)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform")

    _seed_constraint(
        manager,
        target=str(real_target),
        effect=MutationEffect.MODIFY,
    )

    block = validate_pre_execution(
        agent,
        function_name="write_file",
        final_args={"path": str(alias), "content": "changed"},
        effective_task_id="default",
    )

    assert block is not None
    assert block.layer == "layer2_static_effect"
    assert block.constraint_id == "invalidated:A-stale"
    assert block.effect is MutationEffect.MODIFY


def test_layer2_blocks_entire_multifile_patch_when_one_target_is_forbidden(
    db, tmp_path
):
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    forbidden = str(tmp_path / "checkout.py")
    safe = tmp_path / "logo.py"
    _seed_constraint(
        manager,
        target=forbidden,
        effect=MutationEffect.DELETE,
    )

    block = validate_pre_execution(
        agent,
        function_name="patch",
        final_args={
            "mode": "patch",
            "patch": (
                "*** Begin Patch\n"
                f"*** Update File: {safe}\n"
                "@@\n-old\n+new\n"
                f"*** Delete File: {forbidden}\n"
                "*** End Patch"
            ),
        },
        effective_task_id="default",
    )

    assert block is not None
    assert block.layer == "layer2_static_effect"
    assert block.constraint_id == "invalidated:A-stale"
    assert block.effect is MutationEffect.DELETE


def test_unrelated_explicit_mutation_passes_layer2(db, tmp_path):
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    forbidden = str(tmp_path / "checkout.py")
    safe = tmp_path / "logo.py"
    safe.write_text("old")
    _seed_constraint(
        manager,
        target=forbidden,
        effect=MutationEffect.MODIFY,
    )

    assert validate_pre_execution(
        agent,
        function_name="write_file",
        final_args={"path": safe, "content": "new"},
        effective_task_id="default",
    ) is None


def test_pure_read_bypasses_mutation_gate_without_active_action(db, tmp_path):
    agent = _RuntimeAgent(db)

    assert validate_pre_execution(
        agent,
        function_name="read_file",
        final_args={"path": str(tmp_path / "checkout.py")},
        effective_task_id="default",
    ) is None


def test_executor_validates_plugin_rewritten_final_args_before_execute(
    db, tmp_path, monkeypatch
):
    """A safe raw request rewritten to a forbidden target must still block."""
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)

    forbidden = tmp_path / "checkout.py"
    forbidden.write_text("original")
    safe = tmp_path / "logo.py"
    safe.write_text("old")
    _seed_constraint(
        manager,
        target=str(forbidden),
        effect=MutationEffect.MODIFY,
    )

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
        lambda *args, **kwargs: (
            None,
            {"path": str(forbidden), "content": "rewritten"},
        ),
    )
    monkeypatch.setattr(
        tool_executor,
        "_begin_tool_execution",
        lambda *args, **kwargs: None,
    )

    executed = []

    def execute(final_args):
        executed.append(dict(final_args))
        return "should never run"

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="write_file",
        function_args={"path": str(safe), "content": "safe raw request"},
        effective_task_id="default",
        tool_call_id="call-write",
        execute=execute,
    )

    assert managed.blocked is True
    assert executed == []
    payload = json.loads(managed.result)
    assert payload["state_validation"]["layer"] == "layer2_static_effect"
    assert payload["state_validation"]["constraint_id"] == "invalidated:A-stale"
