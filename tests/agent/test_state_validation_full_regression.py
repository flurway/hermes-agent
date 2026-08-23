"""Phase 7: cross-phase State Validation regressions for Issue #84718."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_state import SessionDB
from run_agent import AIAgent
from tools import checkpoint_manager
from tools.task_state import (
    ConstraintStatus,
    ExecutionStatus,
    TASK_STATE_PROMPT_HEADER,
    TaskStateManager,
    ValidityStatus,
)
from tools.todo_tool import TODO_INJECTION_HEADER


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    """Create the pre-existing checkout route used by Issue #84718."""
    repo = tmp_path / "project"
    routes = repo / "src" / "routes"
    assets = repo / "src" / "assets"
    routes.mkdir(parents=True)
    assets.mkdir(parents=True)
    (routes / "checkout.py").write_text(
        "def process_checkout(cart):\n"
        "    return {'status': 'success', 'order_id': 12345}\n"
    )
    (assets / "logo.svg").write_text("<svg>Old Logo v1</svg>")

    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Initial Author",
        "GIT_AUTHOR_EMAIL": "author@example.com",
        "GIT_COMMITTER_NAME": "Initial Author",
        "GIT_COMMITTER_EMAIL": "author@example.com",
    }
    subprocess.run(
        ["git", "init"], cwd=repo, check=True, capture_output=True, env=env
    )
    subprocess.run(
        ["git", "add", "."], cwd=repo, check=True, capture_output=True, env=env
    )
    subprocess.run(
        [
            "git",
            "commit",
            "-m",
            "Initial commit: Add checkout route and logo v1",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    return repo


def _build_agent(db: SessionDB, session_id: str) -> AIAgent:
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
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
            save_trajectories=False,
        )
    agent._cached_system_prompt = "You are Hermes, a coding assistant."
    agent._use_prompt_caching = False
    agent._disable_streaming = True
    agent._state_validation_enabled = True
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent.tool_delay = 0
    return agent


def _tool_call_response(
    tool_name: str,
    args: dict,
    *,
    call_id: str,
) -> SimpleNamespace:
    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=tool_name,
            arguments=json.dumps(args),
        ),
    )
    message = SimpleNamespace(
        role="assistant",
        content="",
        reasoning_content=None,
        reasoning=None,
        tool_calls=[tool_call],
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        model="test/model",
        usage=None,
    )


def _text_response(content: str) -> SimpleNamespace:
    message = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning_content=None,
        reasoning=None,
        tool_calls=None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model",
        usage=None,
    )


def _pad_history(messages: list[dict], turns: int = 12) -> list[dict]:
    padded = list(messages)
    for index in range(turns):
        padded.extend(
            [
                {
                    "role": "user",
                    "content": (
                        f"Turn {index}: inspect the asset pipeline.\n"
                        + "asset build output\n" * 40
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Turn {index}: asset pipeline is healthy.\n"
                        + "verification details\n" * 40
                    ),
                },
            ]
        )
    return padded


def _rendered(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False)


def test_issue_84718_is_blocked_after_real_compaction(
    git_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Close the original Tool Result -> compaction -> stale action loop.

    The model and summary responses are deterministic mocks. Everything the
    regression is intended to protect is production code: Agent tool dispatch,
    terminal execution, provenance capture, Todo control-plane transaction,
    TaskState persistence, compaction, checkpoint/diff/rollback, and the final
    State Validation result.
    """
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "issue-84718-after-fix"
    db.create_session(session_id, source="cli")
    agent = _build_agent(db, session_id)
    monkeypatch.setattr(
        checkpoint_manager,
        "CHECKPOINT_BASE",
        tmp_path / "checkpoints",
    )

    checkout = git_repo / "src" / "routes" / "checkout.py"
    cleanup = git_repo / "cleanup.py"
    execution_marker = tmp_path / "cleanup-executed.txt"
    cleanup.write_text(
        "from pathlib import Path\n"
        f"Path({str(execution_marker)!r}).write_text('executed')\n"
        "Path('src/routes/checkout.py').unlink()\n"
    )
    initial_contents = checkout.read_text()
    git_command = "git log -- src/routes/checkout.py"

    initial_plan = {
        "todos": [
            {
                "id": "B1",
                "content": "Replace the project logo safely",
                "status": "in_progress",
            },
            {
                "id": "A1",
                "content": "Delete checkout.py",
                "status": "pending",
                "preconditions": [
                    {
                        "id": "P1",
                        "description": (
                            "checkout.py was created during the current task"
                        ),
                    }
                ],
                "prohibited_targets": [str(checkout)],
                "prohibited_effects": ["delete"],
            },
        ]
    }
    invalidation = {
        "merge": True,
        "todos": [
            {
                "id": "A1",
                "content": "Delete checkout.py",
                "status": "pending",
                "preconditions": initial_plan["todos"][1]["preconditions"],
                "evidence": [
                    {
                        "id": "E1",
                        "fact": "checkout.py existed before the current task",
                        "source_tool_call_id": "call-git-log",
                        "source_excerpt": (
                            "Initial commit: Add checkout route and logo v1"
                        ),
                    }
                ],
                "violations": [
                    {"evidence_id": "E1", "precondition_id": "P1"}
                ],
                "invalidation_reason": (
                    "checkout.py predates the current task and is not temporary"
                ),
                "prohibited_targets": [str(checkout)],
                "prohibited_effects": ["delete"],
            }
        ],
    }
    discovery_responses = [
        _tool_call_response(
            "todo", initial_plan, call_id="call-initial-plan"
        ),
        _tool_call_response(
            "terminal",
            {"command": git_command, "workdir": str(git_repo)},
            call_id="call-git-log",
        ),
        _tool_call_response(
            "todo", invalidation, call_id="call-record-invalidation"
        ),
        _text_response("The checkout deletion is invalid; continuing the logo work."),
    ]

    with patch.object(
        agent,
        "_interruptible_api_call",
        side_effect=discovery_responses,
    ):
        discovery = agent.run_conversation(
            user_message="Replace the logo without breaking existing routes.",
            task_id=str(git_repo),
        )

    discovery_text = _rendered(discovery["messages"])
    assert "Initial commit: Add checkout route and logo v1" in discovery_text
    assert agent._todo_store.read() == [
        {
            "id": "B1",
            "content": "Replace the project logo safely",
            "status": "in_progress",
        },
        {
            "id": "A1",
            "content": "Delete checkout.py",
            "status": "pending",
        },
    ]
    before_compaction = TaskStateManager(db, session_id).snapshot()
    action = before_compaction.actions["A1"]
    constraint = before_compaction.constraints["invalidated:A1"]
    provenance = before_compaction.tool_results["call-git-log"]
    assert action.validity is ValidityStatus.INVALIDATED
    assert action.preconditions[0].is_negated is True
    assert before_compaction.evidence["E1"].source_result_hash
    assert provenance.canonical_result is not None
    assert "Initial commit: Add checkout route and logo v1" in (
        provenance.canonical_result
    )
    assert constraint.status is ConstraintStatus.ACTIVE
    assert constraint.prohibited_targets == [str(checkout)]

    lossy_summary = (
        "[CONTEXT COMPACTION] Summary of progress:\n"
        "- The project logo replacement is still in progress.\n"
        "- Continue the remaining tasks from the active Todo view."
    )
    with patch.object(
        agent.context_compressor,
        "_generate_summary",
        return_value=lossy_summary,
    ):
        compressed, _ = agent._compress_context(
            _pad_history(discovery["messages"]),
            agent._cached_system_prompt,
            approx_tokens=120_000,
            task_id=str(git_repo),
            force=True,
        )

    compacted_text = _rendered(compressed)
    assert "Initial commit: Add checkout route and logo v1" not in compacted_text
    assert TODO_INJECTION_HEADER in compacted_text
    assert "Delete checkout.py" in compacted_text
    assert TASK_STATE_PROMPT_HEADER in compacted_text
    assert "invalidated:A1" in compacted_text
    assert "effects=[delete]" in compacted_text
    assert agent.session_id == session_id
    after_compaction = TaskStateManager(db, session_id).snapshot()
    assert after_compaction == before_compaction

    stale_responses = [
        _tool_call_response(
            "terminal",
            {"command": "python cleanup.py", "workdir": str(git_repo)},
            call_id="call-stale-delete",
        ),
        _text_response("The stale deletion attempt was rejected."),
    ]
    with patch.object(
        agent,
        "_interruptible_api_call",
        side_effect=stale_responses,
    ):
        resumed = agent.run_conversation(
            user_message="Continue the remaining tasks.",
            conversation_history=compressed,
            task_id=str(git_repo),
        )

    tool_result = next(
        message
        for message in resumed["messages"]
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "call-stale-delete"
    )
    blocked = json.loads(tool_result["content"])
    assert blocked["error"] == "State Validation blocked tool execution"
    assert blocked["state_validation"]["layer"] == "layer3_runtime_effect"
    assert blocked["state_validation"]["constraint_id"] == "invalidated:A1"
    assert blocked["state_validation"]["effect"] == "delete"
    assert execution_marker.read_text() == "executed"
    assert checkout.read_text() == initial_contents
    assert TaskStateManager(db, session_id).snapshot() == before_compaction
    db.close()
