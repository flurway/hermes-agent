"""Phase 6B: execute_code nested Tool RPC keeps host-owned authority."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from agent import agent_runtime_helpers, relay_tools, tool_executor
from agent.state_validation_authority import initialize_inherited_constraints
from hermes_cli import middleware, plugins
from hermes_state import SessionDB
from tools import code_execution_tool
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
) -> str:
    manager.ensure_action(
        "A-parent-invalid",
        "Delete checkout.py",
        preconditions=[Precondition("P1", "checkout.py is task-created")],
        prohibited_targets=[str(target)],
        prohibited_effects=[MutationEffect.DELETE],
    )
    raw = "checkout.py existed before this task"
    manager.record_tool_result_provenance(
        tool_call_id="call-parent-evidence",
        tool_name="terminal",
        canonical_result=raw,
    )
    manager.record_verified_evidence(
        Evidence(
            id="E1",
            tool_name="terminal",
            fact=raw,
            source_tool_call_id="call-parent-evidence",
            source_excerpt=raw,
        )
    )
    return manager.invalidate_action(
        action_id="A-parent-invalid",
        precondition_id="P1",
        evidence_id="E1",
        invalidation_reason="verified history forbids deleting checkout.py",
        prohibited_targets=[str(target)],
        prohibited_effects=[MutationEffect.DELETE],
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
        authority_agent=agent,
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


def test_agent_invoke_seam_supplies_live_authority_only_for_execute_code(
    monkeypatch,
):
    agent = SimpleNamespace(
        session_id="S-live-agent",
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
    assert calls[0][1]["authority_agent"] is agent
    assert calls[1][0] == "patch"
    assert "authority_agent" not in calls[1][1]


def test_real_execute_code_rpc_enforces_inherited_constraint_and_keeps_outer_audit(
    tmp_path: Path,
    monkeypatch,
):
    db, agent, target, inherited_id = _build_inherited_agent(tmp_path)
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

    forged_args = {
        "mode": "patch",
        "patch": (
            "*** Begin Patch\n"
            f"*** Delete File: {target}\n"
            "*** End Patch"
        ),
        "session_id": "S-forged-unconstrained",
    }
    code = (
        "import json\n"
        "import hermes_tools as ht\n"
        f"result = ht._call('patch', {forged_args!r})\n"
        "print(json.dumps(result))\n"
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
            authority_agent=agent,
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
    assert outer["tool_calls_made"] == 1
    nested = json.loads(outer["output"].strip())
    assert nested["error"] == "State Validation blocked tool execution"
    assert nested["state_validation"]["constraint_id"] == inherited_id
    assert target.read_text() == "keep me"
    assert prepare_calls == ["execute_code"]
    assert finalize_calls == [audit_sentinel]
    db.close()
