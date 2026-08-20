"""Phase 2 State Validation tests: real Tool Result provenance capture."""

from types import SimpleNamespace

import pytest

from agent import relay_tools
from agent import tool_executor
from agent.state_validation_runtime import capture_tool_result_provenance
from hermes_cli import middleware
from hermes_cli import plugins
from hermes_state import SessionDB
from tools.task_state import TaskStateManager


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


def test_runtime_capture_persists_exact_raw_result(db):
    agent = _RuntimeAgent(db)
    raw = "commit a81f\ncheckout.py existed before the current task\n"

    assert capture_tool_result_provenance(
        agent,
        function_name="terminal",
        tool_call_id="call-git-log",
        raw_result=raw,
    ) is True

    restored = TaskStateManager(db, "state-validation")
    provenance = restored.snapshot().tool_results["call-git-log"]
    assert provenance.tool_name == "terminal"
    assert provenance.canonical_result == raw
    assert provenance.persistent_result_ref is None


def test_runtime_capture_is_disabled_by_default(db, monkeypatch):
    agent = _RuntimeAgent(db)
    del agent._state_validation_enabled
    monkeypatch.delenv("HERMES_STATE_VALIDATION", raising=False)

    assert capture_tool_result_provenance(
        agent,
        function_name="terminal",
        tool_call_id="call-disabled",
        raw_result="real result",
    ) is False

    restored = TaskStateManager(db, "state-validation")
    assert "call-disabled" not in restored.snapshot().tool_results


def test_shared_executor_captures_callback_return_before_post_processing(
    db, monkeypatch
):
    """The common sequential/concurrent funnel captures execute()'s return."""
    agent = _RuntimeAgent(db)
    events = []
    raw = "checkout.py existed before the current task"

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

    real_capture = tool_executor.capture_tool_result_provenance

    def capture_spy(*args, **kwargs):
        events.append(("capture", kwargs["raw_result"]))
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(tool_executor, "capture_tool_result_provenance", capture_spy)

    def execute(final_args):
        events.append(("execute", dict(final_args)))
        return raw

    managed = tool_executor._run_agent_tool_execution_middleware(
        agent,
        function_name="terminal",
        function_args={"command": "git log -- checkout.py"},
        effective_task_id="default",
        tool_call_id="call-real-executor",
        execute=execute,
    )

    assert managed.result == raw
    assert events == [
        ("execute", {"command": "git log -- checkout.py"}),
        ("capture", raw),
    ]
    provenance = TaskStateManager(db, "state-validation").snapshot().tool_results[
        "call-real-executor"
    ]
    assert provenance.canonical_result == raw
