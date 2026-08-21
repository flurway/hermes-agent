"""Phase 4 State Validation tests: opaque runtime effects and rollback."""

import json
from types import SimpleNamespace

import pytest

from agent import relay_tools, tool_executor
from agent.state_validation_opaque import StateValidationRollbackError
from hermes_cli import middleware, plugins
from hermes_state import SessionDB
from tools import checkpoint_manager, file_tools
from tools.checkpoint_manager import CheckpointManager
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


@pytest.fixture()
def isolated_checkpoints(tmp_path, monkeypatch):
    base = tmp_path / "checkpoints"
    monkeypatch.setattr(checkpoint_manager, "CHECKPOINT_BASE", base)
    return base


class _AllowGuardrails:
    def before_call(self, _function_name, _function_args):
        return SimpleNamespace(allows_execution=True)


class _RuntimeAgent:
    def __init__(self, db):
        self.session_id = "state-validation"
        self._session_db = db
        self._state_validation_enabled = True
        self._tool_guardrails = _AllowGuardrails()
        self._checkpoint_mgr = CheckpointManager(enabled=False)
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


def _patch_middleware(monkeypatch):
    monkeypatch.setattr(
        file_tools,
        "_terminal_env_type_for_task",
        lambda _task_id="default": "local",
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
        lambda *args, **kwargs: (None, None),
    )
    monkeypatch.setattr(tool_executor, "_begin_tool_execution", lambda *args, **kwargs: None)


def _run_terminal(agent, project, execute):
    return tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={
            "command": "python cleanup.py",
            "workdir": str(project),
        },
        effective_task_id="default",
        tool_call_id="call-terminal",
        execute=execute,
    )


def test_forbidden_terminal_delete_executes_once_then_rolls_back(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)

    executed = []

    def execute(final_args):
        executed.append(dict(final_args))
        checkout.unlink()
        return "cleanup complete"

    managed = _run_terminal(agent, project, execute)

    assert len(executed) == 1
    assert managed.blocked is True
    assert checkout.read_text() == "original"
    payload = json.loads(managed.result)
    assert payload["state_validation"]["layer"] == "layer3_runtime_effect"
    assert payload["state_validation"]["constraint_id"] == "invalidated:A-stale"
    assert payload["state_validation"]["effect"] == "delete"


def test_unrelated_terminal_mutation_executes_once_and_persists(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")
    logo = project / "logo.py"
    logo.write_text("old")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)

    executed = []

    def execute(final_args):
        executed.append(dict(final_args))
        logo.write_text("new")
        return "updated logo"

    managed = _run_terminal(agent, project, execute)

    assert len(executed) == 1
    assert managed.blocked is False
    assert managed.result == "updated logo"
    assert logo.read_text() == "new"
    assert checkout.read_text() == "original"


def test_forbidden_execute_code_delete_executes_once_then_rolls_back(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    monkeypatch.setattr(
        file_tools,
        "_resolve_base_dir",
        lambda *args, **kwargs: project,
    )
    executed = []

    def execute(final_args):
        executed.append(dict(final_args))
        checkout.unlink()
        return "code complete"

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="execute_code",
        function_args={"code": "Path('checkout.py').unlink()"},
        effective_task_id="default",
        tool_call_id="call-code",
        execute=execute,
    )

    assert len(executed) == 1
    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert json.loads(managed.result)["state_validation"]["effect"] == "delete"


def test_forbidden_terminal_create_is_removed_during_rollback(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    created = project / "temp.json"

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(created), effect=MutationEffect.CREATE)
    _patch_middleware(monkeypatch)

    def execute(_args):
        created.write_text("temporary")
        return "created temp file"

    managed = _run_terminal(agent, project, execute)

    assert managed.blocked is True
    assert not created.exists()
    assert json.loads(managed.result)["state_validation"]["effect"] == "create"


def test_checkpoint_failure_blocks_before_terminal_executes(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    monkeypatch.setattr(
        agent._checkpoint_mgr,
        "take_tool_checkpoint",
        lambda *args, **kwargs: {"success": False, "error": "disk unavailable"},
    )
    executed = []

    managed = _run_terminal(
        agent,
        project,
        lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert "checkpoint failed" in json.loads(managed.result)["state_validation"]["reason"]


def test_runtime_diff_failure_rolls_back_and_blocks(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)

    real_diff = agent._checkpoint_mgr.diff_tool_changes
    calls = 0

    def fail_first_diff(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"success": False, "error": "diff unavailable"}
        return real_diff(*args, **kwargs)

    monkeypatch.setattr(agent._checkpoint_mgr, "diff_tool_changes", fail_first_diff)

    def execute(_args):
        checkout.unlink()
        return "cleanup complete"

    managed = _run_terminal(agent, project, execute)

    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert "could not audit" in json.loads(managed.result)["state_validation"]["reason"]


def test_rollback_failure_is_fatal(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    monkeypatch.setattr(
        agent._checkpoint_mgr,
        "restore_tool_checkpoint",
        lambda *args, **kwargs: {"success": False, "error": "restore failed"},
    )

    def execute(_args):
        checkout.unlink()
        return "cleanup complete"

    with pytest.raises(StateValidationRollbackError, match="FATAL"):
        _run_terminal(agent, project, execute)


def test_background_terminal_is_blocked_before_execution(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    checkout = project / "checkout.py"
    checkout.write_text("original")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={
            "command": "python cleanup.py",
            "workdir": str(project),
            "background": True,
        },
        effective_task_id="default",
        tool_call_id="call-terminal",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert "background" in json.loads(managed.result)["state_validation"]["reason"]
