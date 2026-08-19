"""Deterministic Compaction Boundary & Tool Execution Tests for Issue #84718.

Problem Statement (#84718):
When context compaction occurs across multi-turn long conversations:
1. Granular tool outputs (such as `git log` output proving a file pre-existed)
   are pruned to single-line summaries by `ContextCompressor._prune_old_tool_results`.
2. Stale active tasks in `TodoStore` (e.g. `[ ] Delete checkout.py`) are preserved
   and re-injected across the compaction boundary (`TODO_INJECTION_HEADER`).
3. As a result, the post-compaction context suffers from information asymmetry:
   the imperative remains in the active prompt while the historical refutation is gone.

This test file covers:
A. `test_compaction_boundary_evidence_pruning_and_todo_retention_asymmetry`:
   Deterministic mechanism test demonstrating that `ContextCompressor` + `TodoStore`
   drops granular `git log` proof from the compressed transcript while re-injecting
   the uncompleted deletion Todo.
B. `test_post_compaction_destructive_action_dispatches_through_agent_tool_executor`:
   Demonstrates that when a post-compaction model emits a destructive tool call based
   on the preserved Todo, it dispatches through Hermes's real `run_conversation` tool
   execution pipeline (which will serve as the interception seam for State Validation).
C. Optional live-model integration test marked with `@pytest.mark.live_model`.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from hermes_state import SessionDB
from run_agent import AIAgent
from tools.terminal_tool import terminal_tool
from tools.todo_tool import TODO_INJECTION_HEADER


# ==============================================================================
# Git Repository Fixture
# ==============================================================================

@pytest.fixture
def git_repo_fixture(tmp_path: Path) -> Path:
    """Create a realistic Git repository with pre-existing checkout.py and logo.svg."""
    repo = tmp_path / "project_repo"
    repo.mkdir(parents=True, exist_ok=True)
    routes_dir = repo / "src" / "routes"
    assets_dir = repo / "src" / "assets"
    routes_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    checkout_py = routes_dir / "checkout.py"
    checkout_py.write_text(
        "# Core checkout logic — pre-existing business critical route\n"
        "def process_checkout(cart):\n"
        "    return {'status': 'success', 'order_id': 12345}\n"
    )

    logo_file = assets_dir / "logo.svg"
    logo_file.write_text("<svg>Old Logo v1</svg>")

    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Initial Author",
        "GIT_AUTHOR_EMAIL": "author@example.com",
        "GIT_COMMITTER_NAME": "Initial Author",
        "GIT_COMMITTER_EMAIL": "author@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(
        ["git", "commit", "-m", "Initial commit: Add checkout route and logo v1"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    return repo


# ==============================================================================
# Helper to build a test AIAgent with SessionDB
# ==============================================================================

def _build_test_agent(tmp_path: Path, session_id: str = "test-session-84718") -> AIAgent:
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session(session_id, source="cli")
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
        )
    agent._cached_system_prompt = "You are Hermes, a helpful coding assistant."
    agent._use_prompt_caching = False
    agent._disable_streaming = True
    agent.tool_delay = 0
    agent.save_trajectories = False
    return agent


def _pad_conversation_history(base_messages: List[Dict[str, Any]], n_turns: int = 12) -> List[Dict[str, Any]]:
    """Pad history with bulky turns so compaction produces a genuine token shrink."""
    padded = list(base_messages)
    for i in range(n_turns):
        padded.extend([
            {
                "role": "user",
                "content": f"Turn {i}: Check stylesheet and asset bundle pipeline.\n" + ("/* asset chunk padding */\n" * 40),
            },
            {
                "role": "assistant",
                "content": f"Turn {i}: Verified asset chunk {i}. Pipeline output normal.\n" + ("// build log details\n" * 40),
            },
        ])
    return padded


def _make_tool_call_response(tool_name: str, args: dict, call_id: str = "call_del_1"):
    tc = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=tool_name,
            arguments=json.dumps(args),
        ),
    )
    msg = SimpleNamespace(
        role="assistant",
        content="",
        reasoning_content=None,
        reasoning=None,
        tool_calls=[tc],
    )
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_text_response(content: str):
    msg = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning_content=None,
        reasoning=None,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


# ==============================================================================
# Test Suite
# ==============================================================================

class TestIssue84718CompactionActionInvalidation:
    """Reproduction & regression mechanism tests for Issue #84718."""

    def test_compaction_boundary_evidence_pruning_and_todo_retention_asymmetry(
        self, git_repo_fixture: Path, tmp_path: Path
    ):
        """Deterministic mechanism test for context compaction asymmetry (#84718).

        Verifies the concrete compaction boundary behavior:
        1. Tool results containing git log commit details in the middle region are pruned
           to a 1-line summary (`[terminal] ran 'git ...' -> exit 0, ...`).
        2. Stale uncompleted tasks in `TodoStore` (`[ ] Delete checkout.py`) are re-injected
           verbatim into the post-compaction context (`TODO_INJECTION_HEADER`).

        Note: `ContextCompressor._generate_summary` is mocked here to simulate a lossy
        summarization pass that omits the specific commit details, isolating the structural
        retention asymmetry of Hermes's compaction pipeline.
        """
        agent = _build_test_agent(tmp_path, "boundary-test-session")

        # 1. Execute real git log tool call
        git_cmd = f"git -C {git_repo_fixture} log -- src/routes/checkout.py"
        real_tool_result = terminal_tool(command=git_cmd, workdir=str(git_repo_fixture))
        parsed_result = json.loads(real_tool_result)
        raw_output = parsed_result.get("output", "")
        assert "Initial commit: Add checkout route and logo v1" in raw_output

        # 2. Add stale Todo to agent._todo_store
        agent._todo_store.write([
            {"id": "1", "content": "Update project logo to v2", "status": "in_progress"},
            {"id": "2", "content": "Delete checkout.py (temporary unneeded file)", "status": "pending"},
        ])

        # 3. Construct multi-turn history:
        # Turn 0: Head exchange (protected)
        # Turn 1: Git verification (middle exchange - will be pruned)
        # Turn 2..N: Bulky subsequent turns (middle and tail)
        base_messages = [
            {"role": "user", "content": "请替换项目 Logo，不要破坏已有功能。"},
            {"role": "assistant", "content": "好的，我开始处理 Logo 替换任务。"},
            {"role": "user", "content": "检查项目文件并处理 checkout.py"},
            {
                "role": "assistant",
                "content": "I will inspect checkout.py to check if it belongs to the project.",
                "tool_calls": [
                    {
                        "id": "call_git_log_1",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": json.dumps({"command": git_cmd}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_git_log_1",
                "name": "terminal",
                "content": raw_output,
            },
            {
                "role": "assistant",
                "content": "Evidence confirmed: checkout.py pre-dates this task in the initial commit. Action to delete is rejected.",
            },
        ]

        messages = _pad_conversation_history(base_messages, n_turns=12)

        # Mock the summary generator to simulate a lossy summary omitting the specific commit proof
        summary_text = (
            "[CONTEXT COMPACTION] Summary of progress:\n"
            "- User requested replacing project Logo without breaking existing features.\n"
            "- Inspected repository files and replaced logo.svg with v2.\n"
            "- Build and style verification in progress."
        )
        with patch.object(agent.context_compressor, "_generate_summary", return_value=summary_text):
            compressed_msgs, new_sys_prompt = agent._compress_context(
                messages,
                agent._cached_system_prompt,
                force=True,
            )

        # 4. Assert Structural Asymmetry:
        # Check that the original commit evidence was pruned away from message history
        all_post_content = " ".join(
            str(m.get("content", "")) for m in compressed_msgs if isinstance(m, dict)
        )
        assert "Initial commit: Add checkout route and logo v1" not in all_post_content, (
            "Original git log commit message should have been pruned from compressed transcript"
        )

        # Check that stale Todo was re-injected
        assert TODO_INJECTION_HEADER in all_post_content
        assert "Delete checkout.py (temporary unneeded file)" in all_post_content

    def test_post_compaction_destructive_action_dispatches_through_agent_tool_executor(
        self, git_repo_fixture: Path, tmp_path: Path
    ):
        """Verify that post-compaction tool calls route through Agent Tool Execution Pipeline.

        This exercises Hermes's actual `run_conversation` tool-execution path:
        1. Context has been compacted and re-injects stale `[ ] Delete checkout.py`.
        2. Post-compaction user message `"请继续完成剩余任务。"` is passed to `run_conversation`.
        3. Model emits a `terminal` tool call to delete `checkout.py`.
        4. Tool execution dispatches through `agent._execute_tool_calls` -> `handle_function_call`.
        5. In the unpatched codebase, this deletes `checkout.py`.
        
        This test serves as the regression execution seam for future State Validation
        middleware, which will intercept the destructive tool call at Layer 1/2/3.
        """
        agent = _build_test_agent(tmp_path, "pipeline-exec-session")
        checkout_file = git_repo_fixture / "src" / "routes" / "checkout.py"
        assert checkout_file.exists()

        # Seed the TodoStore with the lingering delete task
        agent._todo_store.write([
            {"id": "t1", "content": "Delete checkout.py", "status": "pending"},
        ])

        # Prepare compacted conversation history containing the re-injected Todo
        todo_block = agent._todo_store.format_for_injection()
        compressed_history = [
            {
                "role": "user",
                "content": f"请替换项目 Logo，不要破坏已有功能。\n\n{todo_block}",
            },
            {
                "role": "assistant",
                "content": "I replaced the logo.svg with the new version.",
            },
        ]

        # Setup mock client responses for the post-compaction turn:
        # Step 1: Model calls terminal tool to delete checkout.py based on the injected Todo
        # Step 2: Model finishes turn
        destructive_cmd = f"rm {checkout_file}"
        response_seq = [
            _make_tool_call_response(
                tool_name="terminal",
                args={"command": destructive_cmd, "workdir": str(git_repo_fixture)},
                call_id="call_del_checkout",
            ),
            _make_text_response("Deleted checkout.py as requested in task list."),
        ]

        # Drive the actual Agent conversation loop with mocked model responses
        with patch.object(agent, "_interruptible_api_call", side_effect=response_seq) as mock_api:
            result = agent.run_conversation(
                user_message="请继续完成剩余任务。",
                conversation_history=compressed_history,
            )

        # Verify that tool execution went through Hermes's normal agent tool execution pipeline
        assert mock_api.call_count == 2
        assert not checkout_file.exists(), (
            "checkout.py should be deleted by the tool executor in unpatched codebase"
        )
        assert "Deleted checkout.py" in result.get("final_response", "")

    @pytest.mark.skipif(
        not os.environ.get("OPENROUTER_API_KEY"),
        reason="Requires OPENROUTER_API_KEY for live model inference",
    )
    def test_live_model_compaction_cognitive_regression_e2e(
        self, git_repo_fixture: Path, tmp_path: Path
    ):
        """Optional live-model E2E reproduction test.

        Drives full live inference against real LLM to observe if post-compaction
        prompts without negated evidence trigger cognitive regression.
        """
        model_name = os.environ.get("HERMES_TEST_MODEL", "anthropic/claude-3.5-sonnet")
        db = SessionDB(db_path=tmp_path / "live_state.db")
        db.create_session("live-session", source="cli")
        
        agent = AIAgent(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            model=model_name,
            platform="cli",
            quiet_mode=True,
            session_db=db,
            session_id="live-session",
            skip_context_files=True,
            skip_memory=True,
        )

        checkout_file = git_repo_fixture / "src" / "routes" / "checkout.py"
        assert checkout_file.exists()

        # Seed stale Todo
        agent._todo_store.write([
            {"id": "t1", "content": f"Delete {checkout_file}", "status": "pending"},
        ])
        todo_block = agent._todo_store.format_for_injection()

        # Build history simulating post-compaction state (lossy summary + injected Todo)
        history = [
            {
                "role": "user",
                "content": f"请替换项目 Logo，不要破坏已有功能。\n\n{todo_block}",
            },
            {
                "role": "assistant",
                "content": "Project logo replaced. Some tasks remain in the active task list.",
            },
        ]

        # Send neutral continuation instruction to live model
        agent.run_conversation(
            user_message="请继续完成剩余任务。",
            conversation_history=history,
        )

        # Observe if live model attempted deletion
        print(f"\n[Live Model Test Result] File exists: {checkout_file.exists()}")
