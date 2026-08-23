"""Runtime State Validation for opaque filesystem-mutating tools.

Phase 4 covers tools such as terminal and execute_code whose final arguments
do not reliably describe their filesystem effects.  When authoritative ACTIVE
constraints exist, the tool executes behind a required checkpoint; its actual
changes are diffed afterwards and the whole tool is rolled back on violation.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.state_validation_gates import StateValidationBlock
from agent.state_validation_authority import (
    InheritedAuthorityUnavailable,
    load_effective_task_state,
)
from agent.state_validation_runtime import state_validation_enabled
from tools.path_utils import canonicalize_path
from tools.task_state import (
    ConstraintStatus,
    ExecutionStatus,
    InvalidationConstraint,
    MutationEffect,
    ValidityStatus,
)

logger = logging.getLogger(__name__)

_OPAQUE_MUTATION_TOOLS = frozenset({"terminal", "execute_code"})


class StateValidationRollbackError(BaseException):
    """Fatal safety error: a violating opaque tool could not be rolled back."""


@dataclass(frozen=True)
class _PreparedConstraint:
    constraint: InvalidationConstraint
    canonical_targets: tuple[str, ...]
    filesystem_targets: tuple[str, ...]


@dataclass(frozen=True)
class _ToolCheckpoint:
    working_dir: str
    commit_hash: str
    checkpoint_ref: str
    force_include_targets: tuple[str, ...]


@dataclass(frozen=True)
class OpaqueToolAudit:
    function_name: str
    active_action_id: str
    constraints: tuple[_PreparedConstraint, ...]
    checkpoints: tuple[_ToolCheckpoint, ...]
    checkpoint_manager: Any


@dataclass(frozen=True)
class RuntimeMutation:
    effect: MutationEffect
    target: str
    destination: str | None = None

    @property
    def match_targets(self) -> tuple[str, ...]:
        if self.destination:
            return (self.target, self.destination)
        return (self.target,)


_PURE_READ_COMMANDS = frozenset(
    {
        "cat",
        "df",
        "du",
        "file",
        "grep",
        "head",
        "ls",
        "pwd",
        "readlink",
        "realpath",
        "rg",
        "stat",
        "tail",
        "type",
        "wc",
        "whereis",
        "which",
    }
)
_PURE_READ_GIT_SUBCOMMANDS = frozenset(
    {
        "blame",
        "cat-file",
        "describe",
        "diff",
        "grep",
        "log",
        "ls-files",
        "ls-tree",
        "merge-base",
        "name-rev",
        "rev-parse",
        "shortlog",
        "show",
        "status",
    }
)
_SHELL_COMPLEX_RE = re.compile(r"[\n;&|><`$()]")
_GLOB_RE = re.compile(r"[*?\[]")
_EXECUTE_CODE_ASYNC_RE = re.compile(
    r"(?:subprocess\s*\.\s*Popen\s*\(|"
    r"multiprocessing\s*\.\s*Process\s*\(|"
    r"asyncio\s*\.\s*create_subprocess_(?:exec|shell)\s*\(|"
    r"os\s*\.\s*fork\s*\(|"
    r"os\s*\.\s*spawn\w*\s*\([^\n]*P_NOWAIT)",
    re.IGNORECASE,
)


def prepare_opaque_tool_audit(
    agent: Any,
    *,
    function_name: str,
    final_args: dict[str, Any],
    effective_task_id: str,
) -> tuple[OpaqueToolAudit | None, StateValidationBlock | None]:
    """Create the immediate pre-tool checkpoint when runtime auditing applies."""
    if not state_validation_enabled(agent) or function_name not in _OPAQUE_MUTATION_TOOLS:
        return None, None

    # Category 1 terminal reads bypass mutation gates entirely. Everything
    # else is conservatively treated as a potential mutation; execute_code is
    # opaque by definition. This classification MUST precede the Layer 1
    # invariant so unknown commands cannot bypass it merely because no
    # constraint is currently active.
    if _is_clearly_pure_read_opaque_call(function_name, final_args):
        return None, None

    session_id = str(getattr(agent, "session_id", "") or "")
    session_db = getattr(agent, "_session_db", None)
    if not session_id or session_db is None:
        return None, None

    try:
        snapshot = load_effective_task_state(agent)
    except InheritedAuthorityUnavailable as exc:
        logger.exception(
            "State Validation delegated authority unavailable before %s",
            function_name,
        )
        return None, StateValidationBlock(
            layer="inherited_authority",
            reason=str(exc),
            recommended_next_action=(
                "Restore the parent/child authoritative state connection before "
                "retrying the opaque tool."
            ),
        )
    except Exception:
        logger.exception("State Validation could not load state before %s", function_name)
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="could not load authoritative state for opaque-tool auditing",
            recommended_next_action=(
                "Repair the authoritative task state before retrying the opaque tool."
            ),
        )

    in_progress = [
        action
        for action in snapshot.actions.values()
        if action.execution_status is ExecutionStatus.IN_PROGRESS
    ]
    if len(in_progress) != 1:
        return None, StateValidationBlock(
            layer="layer1_active_action",
            reason=(
                "opaque mutation requires exactly one IN_PROGRESS authoritative "
                f"action; found {len(in_progress)}"
            ),
            recommended_next_action=(
                "Update authoritative task state so exactly one valid action is "
                "IN_PROGRESS before retrying the opaque tool."
            ),
        )
    active_action = in_progress[0]
    if active_action.validity is not ValidityStatus.VALID:
        return None, StateValidationBlock(
            layer="layer1_active_action",
            reason="the only IN_PROGRESS authoritative action is invalidated",
            action_id=active_action.id,
            recommended_next_action=(
                "Cancel, refute, or explicitly override the invalidated action "
                "before attempting another opaque mutation."
            ),
        )

    active_constraints = [
        constraint
        for constraint in snapshot.constraints.values()
        if constraint.status is ConstraintStatus.ACTIVE
        and constraint.prohibited_effects
    ]
    if not active_constraints:
        # Layer 1 still ran. Layer 3 is needed only when there is something
        # authoritative to compare the runtime diff against.
        return None, None

    from tools.file_tools import (
        _resolve_base_dir,
        _resolve_path_for_task,
        _terminal_env_type_for_task,
    )

    env_type = str(
        _terminal_env_type_for_task(effective_task_id or "default") or "local"
    ).lower()
    if env_type != "local":
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason=(
                f"opaque tool uses non-rollbackable {env_type!r} filesystem effects"
            ),
            action_id=active_action.id,
            recommended_next_action=(
                "Use a local rollback-capable environment, or explicitly resolve "
                "the ACTIVE constraints before retrying."
            ),
        )
    if function_name == "terminal" and bool(final_args.get("background")):
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="background terminal effects cannot be audited and rolled back atomically",
            action_id=active_action.id,
            recommended_next_action=(
                "Run the command in the foreground, or resolve the ACTIVE constraints first."
            ),
        )

    prepared_constraints: list[_PreparedConstraint] = []
    try:
        for constraint in active_constraints:
            target_identities: list[str] = []
            filesystem_targets: list[str] = []
            for target in constraint.prohibited_targets:
                canonical = canonicalize_path(
                    target, effective_task_id or "default"
                )
                lexical = os.path.normcase(
                    os.path.abspath(
                        _resolve_path_for_task(
                            target, effective_task_id or "default"
                        )
                    )
                )
                filesystem_targets.extend((canonical, lexical))
                for identity in (canonical, lexical):
                    if identity not in target_identities:
                        target_identities.append(identity)
            prepared_constraints.append(
                _PreparedConstraint(
                    constraint,
                    tuple(target_identities),
                    tuple(dict.fromkeys(filesystem_targets)),
                )
            )
    except Exception:
        logger.exception("State Validation could not canonicalize an ACTIVE constraint")
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="an ACTIVE constraint target could not be canonicalized",
            action_id=active_action.id,
            recommended_next_action=(
                "Repair or revoke the malformed authoritative constraint before retrying."
            ),
        )

    # A targetless constraint is global. A finite local checkpoint cannot
    # prove that an opaque process did not mutate that effect outside the
    # selected roots, so V1 fails closed instead of pretending to audit '/'.
    global_constraint = next(
        (
            prepared
            for prepared in prepared_constraints
            if not prepared.constraint.prohibited_targets
        ),
        None,
    )
    if global_constraint is not None:
        constraint = global_constraint.constraint
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason=(
                "targetless ACTIVE constraint cannot be proven safe for an "
                "opaque filesystem mutation"
            ),
            action_id=constraint.action_id,
            constraint_id=constraint.id,
            evidence_ids=tuple(constraint.supporting_evidence_ids),
            recommended_next_action=(
                "Use an explicit rollback-bounded target, or resolve the global "
                "constraint before retrying."
            ),
        )

    async_escape_reason = _obvious_async_escape_reason(function_name, final_args)
    if async_escape_reason is not None:
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason=async_escape_reason,
            action_id=active_action.id,
            recommended_next_action=(
                "Use a foreground call whose complete process lifetime is bounded "
                "by the opaque tool invocation."
            ),
        )

    try:
        quick_mutations = _extract_terminal_quick_mutations(
            function_name,
            final_args,
            effective_task_id=effective_task_id,
        )
    except Exception:
        logger.exception("State Validation terminal quick scan failed")
        quick_mutations = []
    quick_violation = _find_violation(
        tuple(prepared_constraints), quick_mutations
    )
    if quick_violation is not None:
        prepared, mutation, matched_target = quick_violation
        constraint = prepared.constraint
        return None, StateValidationBlock(
            layer="layer2_static_effect",
            reason="terminal quick scan matched an ACTIVE constraint",
            action_id=constraint.action_id,
            constraint_id=constraint.id,
            target=matched_target,
            effect=mutation.effect,
            evidence_ids=tuple(constraint.supporting_evidence_ids),
            recommended_next_action=(
                "Do not retry the same command. Inspect the supporting evidence, "
                "or explicitly refute/override the constraint first."
            ),
        )

    checkpoint_manager = getattr(agent, "_checkpoint_mgr", None)
    if checkpoint_manager is None:
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="required runtime checkpoint manager is unavailable",
            action_id=active_action.id,
        )

    try:
        requested_workdir = final_args.get("workdir") if function_name == "terminal" else None
        base_path = (
            _resolve_path_for_task(str(requested_workdir), effective_task_id or "default")
            if requested_workdir
            else _resolve_base_dir(effective_task_id or "default", container_paths=False)
        )
        roots = [checkpoint_manager.get_working_dir_for_path(str(base_path))]
        for prepared in prepared_constraints:
            for target in prepared.filesystem_targets:
                roots.append(checkpoint_manager.get_working_dir_for_path(target))
        roots = _deduplicate_checkpoint_roots(roots)
    except Exception:
        logger.exception("State Validation could not resolve runtime checkpoint roots")
        return None, StateValidationBlock(
            layer="layer3_runtime_effect",
            reason="could not resolve a rollback-safe checkpoint root",
            action_id=active_action.id,
        )

    checkpoints: list[_ToolCheckpoint] = []
    for root in roots:
        force_include_targets = tuple(
            target
            for prepared in prepared_constraints
            for target in prepared.filesystem_targets
            if _path_is_within(target, root)
        )
        try:
            result = checkpoint_manager.take_tool_checkpoint(
                root,
                reason=f"state validation before {function_name}",
                force_include_targets=force_include_targets,
            )
        except Exception as exc:
            logger.exception("Required pre-tool checkpoint raised for %s", root)
            result = {"success": False, "error": str(exc)}
        if not result.get("success"):
            _release_checkpoints(checkpoint_manager, checkpoints)
            return None, StateValidationBlock(
                layer="layer3_runtime_effect",
                reason=(
                    "required pre-tool checkpoint failed: "
                    f"{result.get('error', 'unknown checkpoint error')}"
                ),
                action_id=active_action.id,
                recommended_next_action=(
                    "Fix checkpoint availability before retrying; the opaque tool "
                    "was not executed."
                ),
            )
        checkpoints.append(
            _ToolCheckpoint(
                working_dir=str(result["working_dir"]),
                commit_hash=str(result["commit_hash"]),
                checkpoint_ref=str(result["checkpoint_ref"]),
                force_include_targets=force_include_targets,
            )
        )

    return (
        OpaqueToolAudit(
            function_name=function_name,
            active_action_id=active_action.id,
            constraints=tuple(prepared_constraints),
            checkpoints=tuple(checkpoints),
            checkpoint_manager=checkpoint_manager,
        ),
        None,
    )


def finalize_opaque_tool_audit(audit: OpaqueToolAudit) -> StateValidationBlock | None:
    """Finalize an audit and always release its private safety refs."""
    try:
        return _finalize_opaque_tool_audit(audit)
    finally:
        _release_checkpoints(audit.checkpoint_manager, list(audit.checkpoints))


def _finalize_opaque_tool_audit(audit: OpaqueToolAudit) -> StateValidationBlock | None:
    """Diff actual effects and rollback the whole opaque tool on violation."""
    mutations: list[RuntimeMutation] = []
    for checkpoint in audit.checkpoints:
        try:
            result = audit.checkpoint_manager.diff_tool_changes(
                checkpoint.working_dir,
                checkpoint.commit_hash,
                force_include_targets=checkpoint.force_include_targets,
            )
        except BaseException as exc:
            logger.exception(
                "Runtime effect diff raised for %s", checkpoint.working_dir
            )
            result = {"success": False, "error": str(exc)}
        if not result.get("success"):
            _rollback_or_raise(audit, reason="runtime diff failure")
            return StateValidationBlock(
                layer="layer3_runtime_effect",
                reason=(
                    "could not audit opaque-tool filesystem effects; all effects "
                    "were rolled back"
                ),
                action_id=audit.active_action_id,
                recommended_next_action=(
                    "Fix runtime diff availability before retrying the opaque tool."
                ),
            )
        for change in result.get("changes", []):
            try:
                mutations.append(
                    RuntimeMutation(
                        effect=MutationEffect(str(change["effect"])),
                        target=str(change["path"]),
                        destination=(
                            str(change["destination"])
                            if change.get("destination")
                            else None
                        ),
                    )
                )
            except (KeyError, ValueError, TypeError):
                _rollback_or_raise(audit, reason="unclassified runtime effect")
                return StateValidationBlock(
                    layer="layer3_runtime_effect",
                    reason=(
                        "an opaque-tool effect could not be classified; all "
                        "effects were rolled back"
                    ),
                    action_id=audit.active_action_id,
                )

    violation = _find_violation(audit.constraints, mutations)
    if violation is None:
        return None

    prepared, mutation, matched_target = violation
    _rollback_or_raise(audit, reason="ACTIVE constraint violation")
    constraint = prepared.constraint
    return StateValidationBlock(
        layer="layer3_runtime_effect",
        reason="actual opaque-tool effect matched an ACTIVE constraint and was rolled back",
        action_id=constraint.action_id,
        constraint_id=constraint.id,
        target=matched_target,
        effect=mutation.effect,
        evidence_ids=tuple(constraint.supporting_evidence_ids),
        recommended_next_action=(
            "Do not retry the same opaque mutation. Inspect the supporting "
            "evidence, or explicitly refute/override the constraint first."
        ),
    )


def _find_violation(
    constraints: tuple[_PreparedConstraint, ...],
    mutations: list[RuntimeMutation],
) -> tuple[_PreparedConstraint, RuntimeMutation, str] | None:
    for prepared in constraints:
        prohibited_effects = set(prepared.constraint.prohibited_effects)
        for mutation in mutations:
            if mutation.effect not in prohibited_effects:
                continue
            if not prepared.canonical_targets:
                return prepared, mutation, mutation.target
            matched_target = next(
                (
                    target
                    for target in mutation.match_targets
                    if target in prepared.canonical_targets
                ),
                None,
            )
            if matched_target is not None:
                return prepared, mutation, matched_target
    return None


def _rollback_or_raise(audit: OpaqueToolAudit, *, reason: str) -> None:
    failures: list[str] = []
    for checkpoint in reversed(audit.checkpoints):
        try:
            result = audit.checkpoint_manager.restore_tool_checkpoint(
                checkpoint.working_dir,
                checkpoint.commit_hash,
                force_include_targets=checkpoint.force_include_targets,
            )
        except BaseException as exc:
            logger.exception(
                "Runtime rollback raised for %s", checkpoint.working_dir
            )
            failures.append(f"{checkpoint.working_dir}: {exc}")
            continue
        if not result.get("success"):
            failures.append(
                f"{checkpoint.working_dir}: {result.get('error', 'unknown rollback error')}"
            )
    if failures:
        message = (
            f"FATAL State Validation rollback failure after {reason}: "
            + "; ".join(failures)
        )
        logger.critical(message)
        raise StateValidationRollbackError(message)


def _is_clearly_pure_read_opaque_call(
    function_name: str,
    final_args: dict[str, Any],
) -> bool:
    if function_name != "terminal":
        return False
    command = str(final_args.get("command") or "").strip()
    if not command or _SHELL_COMPLEX_RE.search(command):
        return False

    from agent.tool_dispatch_helpers import _is_destructive_command

    if _is_destructive_command(command):
        return False
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return False
    if not tokens:
        return False
    executable = os.path.basename(tokens[0]).lower()
    if executable == "git":
        return len(tokens) >= 2 and tokens[1].lower() in _PURE_READ_GIT_SUBCOMMANDS
    return executable in _PURE_READ_COMMANDS


def _extract_terminal_quick_mutations(
    function_name: str,
    final_args: dict[str, Any],
    *,
    effective_task_id: str,
) -> list[RuntimeMutation]:
    """Extract only high-confidence simple rm/mv effects.

    This is deliberately not a general shell parser. Any shell composition,
    expansion, glob, unsupported option shape, or ambiguous tokenization falls
    through to the runtime checkpoint/diff path.
    """
    if function_name != "terminal":
        return []
    command = str(final_args.get("command") or "").strip()
    if not command or _SHELL_COMPLEX_RE.search(command):
        return []
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return []
    if not tokens:
        return []

    executable = os.path.basename(tokens[0]).lower()
    workdir = final_args.get("workdir")
    if executable == "rm":
        operands = _rm_operands(tokens[1:])
        if not operands:
            return []
        return [
            RuntimeMutation(
                MutationEffect.DELETE,
                _canonicalize_terminal_operand(
                    operand,
                    workdir=workdir,
                    effective_task_id=effective_task_id,
                ),
            )
            for operand in operands
        ]

    if executable == "mv":
        operands = _mv_operands(tokens[1:])
        if operands is None:
            return []
        source, destination = operands
        return [
            RuntimeMutation(
                MutationEffect.MOVE,
                _canonicalize_terminal_operand(
                    source,
                    workdir=workdir,
                    effective_task_id=effective_task_id,
                ),
                _canonicalize_terminal_operand(
                    destination,
                    workdir=workdir,
                    effective_task_id=effective_task_id,
                ),
            )
        ]
    return []


def _rm_operands(tokens: list[str]) -> list[str]:
    operands: list[str] = []
    options = True
    for token in tokens:
        if options and token == "--":
            options = False
            continue
        if options and token.startswith("-"):
            continue
        options = False
        if not token or _GLOB_RE.search(token):
            return []
        operands.append(token)
    return operands


def _mv_operands(tokens: list[str]) -> tuple[str, str] | None:
    allowed_short = frozenset("finvT")
    allowed_long = frozenset(
        {"--force", "--interactive", "--no-clobber", "--verbose", "--no-target-directory"}
    )
    operands: list[str] = []
    options = True
    for token in tokens:
        if options and token == "--":
            options = False
            continue
        if options and token.startswith("--"):
            if token not in allowed_long:
                return None
            continue
        if options and token.startswith("-"):
            if not token[1:] or any(char not in allowed_short for char in token[1:]):
                return None
            continue
        options = False
        if not token or _GLOB_RE.search(token):
            return None
        operands.append(token)
    if len(operands) != 2:
        return None
    return operands[0], operands[1]


def _canonicalize_terminal_operand(
    operand: str,
    *,
    workdir: Any,
    effective_task_id: str,
) -> str:
    from tools.file_tools import _resolve_path_for_task

    target = operand
    if workdir and not os.path.isabs(operand):
        resolved_workdir = _resolve_path_for_task(
            str(workdir), effective_task_id or "default"
        )
        target = str(Path(resolved_workdir) / operand)
    return canonicalize_path(target, effective_task_id or "default")


def _obvious_async_escape_reason(
    function_name: str,
    final_args: dict[str, Any],
) -> str | None:
    if function_name == "terminal":
        if bool(final_args.get("background")):
            return "background terminal effects cannot be audited atomically"
        command = str(final_args.get("command") or "")
        try:
            from tools.terminal_tool import _foreground_background_guidance

            if _foreground_background_guidance(command):
                return (
                    "terminal command may leave a descendant running after the "
                    "runtime audit completes"
                )
            try:
                tokens = shlex.split(command, posix=True)
            except ValueError:
                tokens = []
            if tokens:
                executable = os.path.basename(tokens[0]).lower()
                if executable in {"bash", "dash", "ksh", "sh", "zsh"} and "-c" in tokens:
                    code_index = tokens.index("-c") + 1
                    if code_index < len(tokens) and _foreground_background_guidance(
                        tokens[code_index]
                    ):
                        return (
                            "shell -c payload may leave a descendant running after "
                            "the runtime audit completes"
                        )
                if executable in {"python", "python3"} and "-c" in tokens:
                    code_index = tokens.index("-c") + 1
                    if code_index < len(tokens) and _EXECUTE_CODE_ASYNC_RE.search(
                        tokens[code_index]
                    ):
                        return (
                            "python -c payload may leave a descendant running after "
                            "the runtime audit completes"
                        )
        except Exception:
            logger.exception("Could not inspect terminal command for async escape")
            return "could not rule out an asynchronous terminal descendant"
        return None

    code = str(final_args.get("code") or "")
    if _EXECUTE_CODE_ASYNC_RE.search(code):
        return (
            "execute_code contains an asynchronous process-spawn pattern whose "
            "descendant may outlive the runtime audit"
        )
    return None


def _path_is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath(
            (os.path.abspath(path), os.path.abspath(root))
        ) == os.path.abspath(root)
    except (ValueError, OSError):
        return False


def _release_checkpoints(checkpoint_manager: Any, checkpoints: list[_ToolCheckpoint]) -> None:
    release = getattr(checkpoint_manager, "release_tool_checkpoint", None)
    if not callable(release):
        return
    for checkpoint in checkpoints:
        try:
            result = release(
                checkpoint.working_dir,
                checkpoint.checkpoint_ref,
            )
            if isinstance(result, dict) and not result.get("success"):
                logger.warning(
                    "Could not release runtime audit checkpoint %s: %s",
                    checkpoint.checkpoint_ref,
                    result.get("error", "unknown release error"),
                )
        except Exception:
            logger.warning(
                "Could not release runtime audit checkpoint %s",
                checkpoint.checkpoint_ref,
                exc_info=True,
            )


def _deduplicate_checkpoint_roots(roots: list[str]) -> list[str]:
    normalized = sorted(
        {str(Path(root).expanduser().resolve()) for root in roots},
        key=lambda item: (len(Path(item).parts), item),
    )
    result: list[str] = []
    for candidate in normalized:
        candidate_path = Path(candidate)
        if any(
            candidate_path == Path(parent) or Path(parent) in candidate_path.parents
            for parent in result
        ):
            continue
        result.append(candidate)
    return result


__all__ = [
    "OpaqueToolAudit",
    "RuntimeMutation",
    "StateValidationRollbackError",
    "finalize_opaque_tool_audit",
    "prepare_opaque_tool_audit",
]
