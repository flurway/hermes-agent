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


def _seed_global_constraint(
    manager: TaskStateManager,
    *,
    effect: MutationEffect,
):
    manager.ensure_action(
        "A-stale",
        f"Unsafe global {effect.value}",
        preconditions=[Precondition("P1", "global mutation is safe")],
        prohibited_effects=[effect],
    )
    raw = f"authoritative evidence globally forbids {effect.value}"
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
        invalidation_reason="verified evidence forbids the global effect",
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


def test_mutation_terminal_without_constraints_still_requires_active_action(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    agent = _RuntimeAgent(db)
    _patch_middleware(monkeypatch)
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={"command": "touch output.txt", "workdir": str(project)},
        effective_task_id="default",
        tool_call_id="call-terminal",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert json.loads(managed.result)["state_validation"]["layer"] == "layer1_active_action"


def test_mutation_terminal_without_constraints_executes_with_valid_active_action(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    agent = _RuntimeAgent(db)
    _seed_valid_active_action(TaskStateManager(db, "state-validation"))
    _patch_middleware(monkeypatch)
    created = project / "output.txt"
    executed = []

    def execute(args):
        executed.append(dict(args))
        created.write_text("ok")
        return "created"

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={"command": "touch output.txt", "workdir": str(project)},
        effective_task_id="default",
        tool_call_id="call-terminal",
        execute=execute,
    )

    assert len(executed) == 1
    assert managed.blocked is False
    assert created.read_text() == "ok"


def test_pure_read_terminal_bypasses_mutation_layer1(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_constraint(
        manager,
        target=str(project / "checkout.py"),
        effect=MutationEffect.DELETE,
    )
    _patch_middleware(monkeypatch)
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={"command": "git status --short", "workdir": str(project)},
        effective_task_id="default",
        tool_call_id="call-status",
        execute=lambda args: executed.append(dict(args)) or "clean",
    )

    assert len(executed) == 1
    assert managed.blocked is False
    assert managed.result == "clean"


def test_simple_rm_quick_scan_blocks_before_execution(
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
        function_args={"command": "rm checkout.py", "workdir": str(project)},
        effective_task_id="default",
        tool_call_id="call-rm",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert json.loads(managed.result)["state_validation"]["layer"] == "layer2_static_effect"


def test_simple_mv_quick_scan_blocks_before_execution(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    source = project / "checkout.py"
    source.write_text("original")
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(source), effect=MutationEffect.MOVE)
    _patch_middleware(monkeypatch)
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={
            "command": "mv checkout.py archived.py",
            "workdir": str(project),
        },
        effective_task_id="default",
        tool_call_id="call-mv",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert source.read_text() == "original"
    payload = json.loads(managed.result)["state_validation"]
    assert payload["layer"] == "layer2_static_effect"
    assert payload["effect"] == "move"


def test_terminal_quick_scan_uses_plugin_rewritten_final_args(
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
        plugins,
        "_dispatch_pre_tool_call_hooks",
        lambda *args, **kwargs: (
            None,
            {"command": "rm checkout.py", "workdir": str(project)},
        ),
    )
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={"command": "git status", "workdir": str(project)},
        effective_task_id="default",
        tool_call_id="call-rewritten",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert json.loads(managed.result)["state_validation"]["layer"] == "layer2_static_effect"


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
    assert "call-terminal" not in manager.snapshot().tool_results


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


def test_ignored_constrained_env_file_is_audited_and_restored(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    protected = project / ".env"
    protected.write_text("SECRET=original\n")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(protected), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    executed = []

    def execute(args):
        executed.append(dict(args))
        protected.unlink()
        return "cleanup complete"

    managed = _run_terminal(agent, project, execute)

    assert len(executed) == 1
    assert managed.blocked is True
    assert protected.read_text() == "SECRET=original\n"
    assert agent._checkpoint_mgr.list_checkpoints(str(project)) == []


def test_oversized_constrained_file_is_audited_and_restored(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    protected = project / "large.bin"
    original = b"x" * (2 * 1024 * 1024)
    protected.write_bytes(original)

    agent = _RuntimeAgent(db)
    agent._checkpoint_mgr = CheckpointManager(enabled=False, max_file_size_mb=1)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(protected), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)

    def execute(_args):
        protected.unlink()
        return "cleanup complete"

    managed = _run_terminal(agent, project, execute)

    assert managed.blocked is True
    assert protected.read_bytes() == original


def test_global_constraint_blocks_opaque_mutation_before_execution(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='test'\n")
    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_global_constraint(manager, effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    executed = []

    managed = _run_terminal(
        agent,
        project,
        lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    payload = json.loads(managed.result)["state_validation"]
    assert payload["layer"] == "layer3_runtime_effect"
    assert payload["constraint_id"] == "invalidated:A-stale"


def test_obvious_terminal_async_escape_is_blocked_before_execution(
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
            "command": "sh -c 'sleep 1 && rm checkout.py &'",
            "workdir": str(project),
        },
        effective_task_id="default",
        tool_call_id="call-async",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert "descendant" in json.loads(managed.result)["state_validation"]["reason"]


def test_obvious_execute_code_async_escape_is_blocked_before_execution(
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
    monkeypatch.setattr(file_tools, "_resolve_base_dir", lambda *args, **kwargs: project)
    executed = []

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="execute_code",
        function_args={
            "code": "subprocess.Popen(['sh', '-c', 'sleep 1; rm checkout.py'])"
        },
        effective_task_id="default",
        tool_call_id="call-code-async",
        execute=lambda args: executed.append(dict(args)),
    )

    assert executed == []
    assert managed.blocked is True
    assert "process-spawn" in json.loads(managed.result)["state_validation"]["reason"]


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


def test_runtime_diff_exception_rolls_back_and_blocks(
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

    def raise_first_diff(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("diff exploded")
        return real_diff(*args, **kwargs)

    monkeypatch.setattr(agent._checkpoint_mgr, "diff_tool_changes", raise_first_diff)

    def execute(_args):
        checkout.unlink()
        return "cleanup complete"

    managed = _run_terminal(agent, project, execute)

    assert managed.blocked is True
    assert checkout.read_text() == "original"
    assert "could not audit" in json.loads(managed.result)["state_validation"]["reason"]


def test_restore_exceptions_attempt_every_checkpoint_root_before_fatal(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    protected_project = tmp_path / "protected"
    protected_project.mkdir()
    (protected_project / "pyproject.toml").write_text("[project]\nname='protected'\n")
    checkout = protected_project / "checkout.py"
    checkout.write_text("original")
    work_project = tmp_path / "work"
    work_project.mkdir()
    (work_project / "pyproject.toml").write_text("[project]\nname='work'\n")

    agent = _RuntimeAgent(db)
    manager = TaskStateManager(db, "state-validation")
    _seed_valid_active_action(manager)
    _seed_constraint(manager, target=str(checkout), effect=MutationEffect.DELETE)
    _patch_middleware(monkeypatch)
    attempted_roots = []

    def raising_restore(working_dir, *args, **kwargs):
        attempted_roots.append(working_dir)
        raise OSError(f"restore exploded for {working_dir}")

    monkeypatch.setattr(
        agent._checkpoint_mgr,
        "restore_tool_checkpoint",
        raising_restore,
    )

    def execute(_args):
        checkout.unlink()
        return "cleanup complete"

    with pytest.raises(StateValidationRollbackError, match="FATAL"):
        _run_terminal(agent, work_project, execute)

    assert set(attempted_roots) == {str(protected_project), str(work_project)}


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


def test_nonrollbackable_opaque_environment_fails_closed_before_execution(
    db, tmp_path, isolated_checkpoints, monkeypatch
):
    """Failure matrix: Category 5 cannot run under an ACTIVE constraint."""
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
        "_terminal_env_type_for_task",
        lambda _task_id="default": "ssh",
    )
    executed = []

    managed = _run_terminal(
        agent,
        project,
        lambda args: executed.append(dict(args)),
    )

    payload = json.loads(managed.result)["state_validation"]
    assert managed.blocked is True
    assert executed == []
    assert checkout.read_text() == "original"
    assert payload["layer"] == "layer3_runtime_effect"
    assert "non-rollbackable 'ssh'" in payload["reason"]
