"""Phase 6B: execute_code nested Tool RPC keeps host-owned authority."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

from agent import agent_runtime_helpers, relay_tools, tool_executor
from agent.state_validation_authority import (
    capture_state_validation_authority,
    initialize_inherited_constraints,
)
from hermes_cli import middleware, plugins
from hermes_state import SessionDB
from tools import checkpoint_manager, code_execution_tool, file_tools
from tools.checkpoint_manager import CheckpointManager
from tools.task_state import (
    Evidence,
    ExecutionStatus,
    MutationEffect,
    Precondition,
    TaskStateManager,
)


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
        self._current_turn_id = "turn-phase6-rpc"
        self._current_api_request_id = "request-phase6-rpc"
        self._turns_since_memory = 0
        self._iters_since_skill = 0
        self.enabled_toolsets = None
        self.disabled_toolsets = None

    def _touch_activity(self, _label):
        pass


def _seed_active_action(manager: TaskStateManager) -> None:
    manager.ensure_action(
        "A-child-current",
        "Perform the permitted child operation",
        execution_status=ExecutionStatus.IN_PROGRESS,
    )


def _seed_delete_constraint(
    manager: TaskStateManager,
    target: Path,
    *,
    action_id: str = "A-parent-invalid",
    effect: MutationEffect = MutationEffect.DELETE,
) -> str:
    precondition_id = f"P-{action_id}"
    evidence_id = f"E-{action_id}"
    call_id = f"call-{action_id}"
    manager.ensure_action(
        action_id,
        f"{effect.value} checkout.py",
        preconditions=[
            Precondition(precondition_id, "checkout.py is task-created")
        ],
        prohibited_targets=[str(target)],
        prohibited_effects=[effect],
    )
    raw = "checkout.py existed before this task"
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
    return manager.invalidate_action(
        action_id=action_id,
        precondition_id=precondition_id,
        evidence_id=evidence_id,
        invalidation_reason=(
            f"verified history forbids {effect.value} of checkout.py"
        ),
        prohibited_targets=[str(target)],
        prohibited_effects=[effect],
    ).id


def _patch_real_middleware(monkeypatch) -> None:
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
    monkeypatch.setattr(
        tool_executor,
        "_begin_tool_execution",
        lambda *args, **kwargs: None,
    )


def _build_inherited_agent(
    tmp_path: Path,
) -> tuple[SessionDB, _Agent, Path, str]:
    db = SessionDB(db_path=tmp_path / "state.db")
    parent_id = "S-parent-rpc"
    child_id = "S-child-rpc"
    forged_id = "S-forged-unconstrained"
    db.create_session(parent_id, source="cli")
    db.create_session(
        child_id,
        source="subagent",
        parent_session_id=parent_id,
    )
    db.create_session(forged_id, source="cli")

    target = tmp_path / "checkout.py"
    target.write_text("keep me")
    _seed_delete_constraint(TaskStateManager(db, parent_id), target)
    _seed_active_action(TaskStateManager(db, child_id))
    _seed_active_action(TaskStateManager(db, forged_id))

    agent = _Agent(db, child_id, parent_session_id=parent_id)
    initialize_inherited_constraints(agent)
    inherited_id = next(
        constraint.id
        for constraint in TaskStateManager(db, child_id).snapshot().constraints.values()
        if constraint.is_inherited
    )
    return db, agent, target, inherited_id


def test_nested_rpc_ignores_sandbox_session_identity(
    tmp_path: Path,
    monkeypatch,
):
    db, agent, target, inherited_id = _build_inherited_agent(tmp_path)
    _patch_real_middleware(monkeypatch)

    result = code_execution_tool._dispatch_nested_tool_rpc(
        state_validation_authority=capture_state_validation_authority(agent),
        function_name="patch",
        function_args={
            "mode": "patch",
            "patch": (
                "*** Begin Patch\n"
                f"*** Delete File: {target}\n"
                "*** End Patch"
            ),
            # A sandbox may bypass the generated stub and call its private RPC
            # primitive. This value must never become execution authority.
            "session_id": "S-forged-unconstrained",
        },
        task_id="child-task",
        allowed_tools=frozenset({"patch"}),
    )

    payload = json.loads(result)
    assert payload["error"] == "State Validation blocked tool execution"
    assert payload["state_validation"]["constraint_id"] == inherited_id
    assert target.read_text() == "keep me"
    db.close()


def test_root_nested_patch_uses_outer_session_authority_before_real_handler(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "S1-root-rpc"
    target = tmp_path / "root-checkout.py"
    target.write_text("root")
    db.create_session(session_id, source="cli")
    manager = TaskStateManager(db, session_id)
    _seed_active_action(manager)
    constraint_id = _seed_delete_constraint(
        manager,
        target,
        action_id="A-root-rpc-invalid",
    )
    agent = _Agent(db, session_id)
    _patch_real_middleware(monkeypatch)
    executed = []
    monkeypatch.setattr(
        "model_tools.registry.dispatch",
        lambda *args, **kwargs: executed.append((args, kwargs)) or "executed",
    )

    result = code_execution_tool._dispatch_nested_tool_rpc(
        state_validation_authority=capture_state_validation_authority(agent),
        function_name="patch",
        function_args={
            "mode": "patch",
            "patch": (
                "*** Begin Patch\n"
                f"*** Delete File: {target}\n"
                "*** End Patch"
            ),
        },
        task_id="root-rpc-task",
        allowed_tools=frozenset({"patch"}),
    )

    payload = json.loads(result)["state_validation"]
    assert payload["constraint_id"] == constraint_id
    assert executed == []
    assert target.read_text() == "root"
    db.close()


def test_nested_write_file_uses_same_explicit_validation_core(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "S1-root-write-rpc"
    target = tmp_path / "protected.txt"
    target.write_text("original")
    db.create_session(session_id, source="cli")
    manager = TaskStateManager(db, session_id)
    _seed_active_action(manager)
    constraint_id = _seed_delete_constraint(
        manager,
        target,
        action_id="A-root-write-invalid",
        effect=MutationEffect.MODIFY,
    )
    agent = _Agent(db, session_id)
    _patch_real_middleware(monkeypatch)
    executed = []
    monkeypatch.setattr(
        "model_tools.registry.dispatch",
        lambda *args, **kwargs: executed.append((args, kwargs)) or "executed",
    )

    result = code_execution_tool._dispatch_nested_tool_rpc(
        state_validation_authority=capture_state_validation_authority(agent),
        function_name="write_file",
        function_args={"path": str(target), "content": "changed"},
        task_id="root-write-rpc-task",
        allowed_tools=frozenset({"write_file"}),
    )

    payload = json.loads(result)["state_validation"]
    assert payload["constraint_id"] == constraint_id
    assert executed == []
    assert target.read_text() == "original"
    db.close()


def test_nested_explicit_gate_checks_execution_middleware_final_args(
    tmp_path: Path,
    monkeypatch,
):
    db, agent, target, inherited_id = _build_inherited_agent(tmp_path)
    safe = tmp_path / "safe.py"
    safe.write_text("safe")
    _patch_real_middleware(monkeypatch)
    forbidden_args = {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {target}\n"
            "*** End Patch"
        ),
    }
    monkeypatch.setattr(
        middleware,
        "run_tool_execution_middleware",
        lambda name, args, callback, **kwargs: callback(forbidden_args),
    )
    executed = []
    monkeypatch.setattr(
        "model_tools.registry.dispatch",
        lambda *args, **kwargs: executed.append((args, kwargs)) or "executed",
    )

    result = code_execution_tool._dispatch_nested_tool_rpc(
        state_validation_authority=capture_state_validation_authority(agent),
        function_name="patch",
        function_args={
            "mode": "patch",
            "patch": (
                "*** Begin Patch\n"
                f"*** Delete File: {safe}\n"
                "*** End Patch"
            ),
        },
        task_id="child-task",
        allowed_tools=frozenset({"patch"}),
    )

    payload = json.loads(result)["state_validation"]
    assert payload["constraint_id"] == inherited_id
    assert executed == []
    assert target.read_text() == "keep me"
    db.close()


def test_agent_invoke_seam_supplies_live_authority_only_for_execute_code(
    monkeypatch,
):
    agent = SimpleNamespace(
        session_id="S-live-agent",
        _session_db=object(),
        _current_turn_id="turn-live",
        _current_api_request_id="request-live",
        _memory_manager=None,
        valid_tool_names={"execute_code", "patch"},
        enabled_toolsets=None,
        disabled_toolsets=None,
    )
    calls: list[tuple[str, dict]] = []

    def handle(function_name, _args, _task_id, **kwargs):
        calls.append((function_name, kwargs))
        return json.dumps({"ok": True})

    monkeypatch.setattr(
        agent_runtime_helpers,
        "_ra",
        lambda: SimpleNamespace(handle_function_call=handle),
    )

    for function_name in ("execute_code", "patch"):
        agent_runtime_helpers.invoke_tool(
            agent,
            function_name,
            {"code": "pass"} if function_name == "execute_code" else {},
            "task-live",
            pre_tool_block_checked=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
        )

    assert calls[0][0] == "execute_code"
    authority = calls[0][1]["state_validation_authority"]
    assert authority.session_id == agent.session_id
    assert authority._session_db is agent._session_db
    assert calls[1][0] == "patch"
    assert "state_validation_authority" not in calls[1][1]


def test_real_execute_code_rpc_enforces_inherited_constraint_and_keeps_outer_audit(
    tmp_path: Path,
    monkeypatch,
):
    db, agent, target, inherited_id = _build_inherited_agent(tmp_path)
    local_target = tmp_path / "child-local.py"
    local_target.write_text("child local")
    local_id = _seed_delete_constraint(
        TaskStateManager(db, agent.session_id),
        local_target,
        action_id="A-child-local-invalid",
    )
    _patch_real_middleware(monkeypatch)
    monkeypatch.setattr(
        "tools.approval.check_execute_code_guard",
        lambda *args, **kwargs: {"approved": True},
    )
    monkeypatch.setattr(
        "tools.terminal_tool._get_env_config",
        lambda: {"env_type": "local"},
    )
    monkeypatch.setattr(code_execution_tool, "_get_execution_mode", lambda: "strict")

    # Instrument the existing Phase 4 wrapper. The real sandbox/RPC and the
    # nested Phase 3 gate still run; only filesystem checkpoint internals are
    # replaced with a sentinel so this regression stays narrowly focused.
    prepare_calls: list[str] = []
    finalize_calls: list[object] = []
    audit_sentinel = object()
    real_prepare = tool_executor.prepare_opaque_tool_audit

    def prepare(agent_arg, *, function_name, final_args, effective_task_id):
        prepare_calls.append(function_name)
        if function_name == "execute_code":
            return audit_sentinel, None
        return real_prepare(
            agent_arg,
            function_name=function_name,
            final_args=final_args,
            effective_task_id=effective_task_id,
        )

    def finalize(audit):
        finalize_calls.append(audit)
        return None

    monkeypatch.setattr(tool_executor, "prepare_opaque_tool_audit", prepare)
    monkeypatch.setattr(tool_executor, "finalize_opaque_tool_audit", finalize)

    inherited_args = {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {target}\n"
            "*** End Patch"
        ),
        "session_id": "S-forged-unconstrained",
    }
    local_args = {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {local_target}\n"
            "*** End Patch"
        ),
    }
    code = (
        "import json\n"
        "import hermes_tools as ht\n"
        f"inherited = ht._call('patch', {inherited_args!r})\n"
        f"local = ht._call('patch', {local_args!r})\n"
        "print(json.dumps([inherited, local]))\n"
    )

    def execute(final_args):
        from model_tools import handle_function_call

        return handle_function_call(
            "execute_code",
            final_args,
            task_id="child-task",
            tool_call_id="call-outer-execute-code",
            session_id=agent.session_id,
            turn_id=agent._current_turn_id,
            api_request_id=agent._current_api_request_id,
            enabled_tools=["patch"],
            skip_pre_tool_call_hook=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
            state_validation_authority=(
                capture_state_validation_authority(agent)
            ),
        )

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="execute_code",
        function_args={"code": code},
        effective_task_id="child-task",
        tool_call_id="call-outer-execute-code",
        execute=execute,
    )

    outer = json.loads(managed.result)
    assert managed.blocked is False
    assert outer["status"] == "success"
    assert outer["tool_calls_made"] == 2
    inherited, local = json.loads(outer["output"].strip())
    assert inherited["error"] == "State Validation blocked tool execution"
    assert inherited["state_validation"]["constraint_id"] == inherited_id
    assert local["error"] == "State Validation blocked tool execution"
    assert local["state_validation"]["constraint_id"] == local_id
    assert target.read_text() == "keep me"
    assert local_target.read_text() == "child local"
    assert prepare_calls == ["execute_code"]
    assert finalize_calls == [audit_sentinel]
    db.close()


def test_sandbox_direct_os_remove_is_detected_and_rolled_back_by_outer_phase4(
    tmp_path: Path,
    monkeypatch,
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='phase6-rpc'\n")
    target = project / "checkout.py"
    target.write_text("restore me")
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "S1-direct-python"
    db.create_session(session_id, source="cli")
    manager = TaskStateManager(db, session_id)
    _seed_active_action(manager)
    constraint_id = _seed_delete_constraint(
        manager,
        target,
        action_id="A-direct-python-invalid",
    )
    agent = _Agent(db, session_id)
    agent._checkpoint_mgr = CheckpointManager(enabled=False)
    _patch_real_middleware(monkeypatch)
    monkeypatch.setattr(
        checkpoint_manager,
        "CHECKPOINT_BASE",
        tmp_path / "checkpoints",
    )
    monkeypatch.setattr(
        file_tools,
        "_resolve_base_dir",
        lambda *args, **kwargs: project,
    )
    monkeypatch.setattr(
        file_tools,
        "_terminal_env_type_for_task",
        lambda *args, **kwargs: "local",
    )
    monkeypatch.setattr(
        "tools.approval.check_execute_code_guard",
        lambda *args, **kwargs: {"approved": True},
    )
    monkeypatch.setattr(
        "tools.terminal_tool._get_env_config",
        lambda: {"env_type": "local"},
    )
    monkeypatch.setattr(code_execution_tool, "_get_execution_mode", lambda: "strict")

    code = f"import os\nos.remove({str(target)!r})\n"

    def execute(final_args):
        from model_tools import handle_function_call

        return handle_function_call(
            "execute_code",
            final_args,
            task_id="direct-python-task",
            tool_call_id="call-direct-python",
            session_id=session_id,
            enabled_tools=["patch"],
            skip_pre_tool_call_hook=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
            state_validation_authority=(
                capture_state_validation_authority(agent)
            ),
        )

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="execute_code",
        function_args={"code": code},
        effective_task_id="direct-python-task",
        tool_call_id="call-direct-python",
        execute=execute,
    )

    payload = json.loads(managed.result)["state_validation"]
    assert managed.blocked is True
    assert payload["layer"] == "layer3_runtime_effect"
    assert payload["constraint_id"] == constraint_id
    assert payload["effect"] == "delete"
    assert target.read_text() == "restore me"
    db.close()


def test_remote_file_rpc_poller_carries_host_authority_outside_request_body(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("S-remote-authority", source="cli")
    agent = _Agent(db, "S-remote-authority")
    authority = capture_state_validation_authority(agent)
    stop_event = threading.Event()
    seen = []
    request = json.dumps(
        {
            "tool": "read_file",
            "args": {
                "path": "/tmp/example.txt",
                "session_id": "S-forged-in-request",
            },
            "seq": 1,
            "token": "trusted-token",
        }
    )

    class FakeRemoteEnv:
        def execute(self, command, **_kwargs):
            if command.startswith("ls -1"):
                return {"output": "/rpc/req_000001\n"}
            if command.startswith("cat "):
                return {"output": request}
            if command.startswith("rm -f /rpc/req_000001"):
                stop_event.set()
            return {"output": ""}

    def capture_dispatch(**kwargs):
        seen.append(kwargs)
        return json.dumps({"ok": True})

    monkeypatch.setattr(
        code_execution_tool,
        "_dispatch_nested_tool_rpc",
        capture_dispatch,
    )
    code_execution_tool._rpc_poll_loop(
        FakeRemoteEnv(),
        "/rpc",
        "remote-task",
        [],
        [0],
        5,
        frozenset({"read_file"}),
        stop_event,
        "trusted-token",
        authority,
    )

    assert len(seen) == 1
    assert seen[0]["state_validation_authority"] is authority
    assert seen[0]["task_id"] == "remote-task"
    generated = code_execution_tool.generate_hermes_tools_module(
        ["read_file"],
        transport="file",
    )
    assert '"session_id"' not in generated
    db.close()


def test_nested_terminal_uses_trusted_session_without_starting_inner_phase4(
    tmp_path: Path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("S-terminal-authority", source="cli")
    agent = _Agent(db, "S-terminal-authority")
    authority = capture_state_validation_authority(agent)
    _patch_real_middleware(monkeypatch)
    dispatched = []

    def dispatch(name, args, **kwargs):
        dispatched.append((name, dict(args), kwargs))
        return json.dumps({"output": "ok", "exit_code": 0})

    monkeypatch.setattr("model_tools.registry.dispatch", dispatch)
    monkeypatch.setattr(
        tool_executor,
        "prepare_opaque_tool_audit",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("nested terminal must rely on outer execute_code audit")
        ),
    )

    result = code_execution_tool._dispatch_nested_tool_rpc(
        state_validation_authority=authority,
        function_name="terminal",
        function_args={
            "command": "printf ok",
            "session_id": "S-forged-terminal",
        },
        task_id="terminal-task",
        allowed_tools=frozenset({"terminal"}),
    )

    assert json.loads(result)["output"] == "ok"
    assert len(dispatched) == 1
    assert dispatched[0][0] == "terminal"
    assert "session_id" not in dispatched[0][1]
    assert dispatched[0][2]["session_id"] == "S-terminal-authority"
    db.close()


def test_rotated_parent_constraint_refreshes_into_real_child_nested_rpc(
    tmp_path: Path,
    monkeypatch,
):
    """Phase 5D + 6A + 6B keep one constraint effective end to end."""
    db = SessionDB(db_path=tmp_path / "state.db")
    parent, rotated, child = "S-parent-before", "S-parent-tip", "S-child-live"
    db.create_session(parent, source="cli")
    db.create_session(child, source="subagent", parent_session_id=parent)
    project = tmp_path / "rotated-project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='phase7'\n")
    target = project / "checkout.py"
    target.write_text("keep after rotation")

    parent_manager = TaskStateManager(db, parent)
    source_constraint_id = _seed_delete_constraint(
        parent_manager,
        target,
        action_id="A-parent-before-rotation",
    )
    _seed_active_action(TaskStateManager(db, child))
    agent = _Agent(db, child, parent_session_id=parent)
    agent._checkpoint_mgr = CheckpointManager(enabled=False)
    initial = initialize_inherited_constraints(agent)
    assert initial.inherited_from_session_id == parent

    db.publish_compression_child(
        parent_session_id=parent,
        child_session_id=rotated,
        source="cli",
        model="test/model",
        system_prompt="compressed system",
        messages=[
            {"role": "user", "content": "compressed handoff"},
            {"role": "assistant", "content": "handoff acknowledged"},
            {"role": "user", "content": "continue from the latest session"},
        ],
        require_compression_lease=False,
    )
    rotated_version = TaskStateManager(db, rotated).state_version
    assert db.get_compression_tip(parent) == rotated

    _patch_real_middleware(monkeypatch)
    monkeypatch.setattr(
        "tools.approval.check_execute_code_guard",
        lambda *args, **kwargs: {"approved": True},
    )
    monkeypatch.setattr(
        "tools.terminal_tool._get_env_config",
        lambda: {"env_type": "local"},
    )
    monkeypatch.setattr(code_execution_tool, "_get_execution_mode", lambda: "strict")
    monkeypatch.setattr(
        checkpoint_manager,
        "CHECKPOINT_BASE",
        tmp_path / "checkpoints",
    )
    monkeypatch.setattr(
        file_tools,
        "_resolve_base_dir",
        lambda *args, **kwargs: project,
    )
    monkeypatch.setattr(
        file_tools,
        "_terminal_env_type_for_task",
        lambda *args, **kwargs: "local",
    )

    # Spy without replacing either production operation: outer Phase 4 still
    # performs its real checkpoint/diff lifecycle around execute_code.
    prepared = []
    finalized = []
    real_prepare = tool_executor.prepare_opaque_tool_audit
    real_finalize = tool_executor.finalize_opaque_tool_audit

    def prepare(agent_arg, *, function_name, final_args, effective_task_id):
        result = real_prepare(
            agent_arg,
            function_name=function_name,
            final_args=final_args,
            effective_task_id=effective_task_id,
        )
        prepared.append(result[0])
        return result

    def finalize(audit):
        finalized.append(audit)
        return real_finalize(audit)

    monkeypatch.setattr(tool_executor, "prepare_opaque_tool_audit", prepare)
    monkeypatch.setattr(tool_executor, "finalize_opaque_tool_audit", finalize)

    patch_args = {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {target}\n"
            "*** End Patch"
        ),
        "session_id": "S-forged-sandbox",
    }
    code = (
        "import json\n"
        "import hermes_tools as ht\n"
        f"result = ht._call('patch', {patch_args!r})\n"
        "print(json.dumps(result))\n"
    )

    def execute(final_args):
        from model_tools import handle_function_call

        return handle_function_call(
            "execute_code",
            final_args,
            task_id="child-after-parent-rotation",
            tool_call_id="call-cross-phase-execute-code",
            session_id=child,
            enabled_tools=["patch"],
            skip_pre_tool_call_hook=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
            state_validation_authority=capture_state_validation_authority(agent),
        )

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="execute_code",
        function_args={"code": code},
        effective_task_id="child-after-parent-rotation",
        tool_call_id="call-cross-phase-execute-code",
        execute=execute,
    )

    outer = json.loads(managed.result)
    nested = json.loads(outer["output"].strip())
    refreshed = TaskStateManager(db, child).snapshot()
    inherited = next(
        constraint
        for constraint in refreshed.constraints.values()
        if constraint.is_inherited
    )
    assert managed.blocked is False
    assert outer["status"] == "success"
    assert nested["error"] == "State Validation blocked tool execution"
    assert nested["state_validation"]["constraint_id"] == inherited.id
    assert inherited.source_session_id == rotated
    assert inherited.source_constraint_id == source_constraint_id
    assert refreshed.inherited_from_session_id == rotated
    assert refreshed.inherited_from_state_version == rotated_version
    assert target.read_text() == "keep after rotation"
    assert len(prepared) == 1
    assert prepared[0] is not None
    assert finalized == prepared
    db.close()
