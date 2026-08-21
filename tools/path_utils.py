"""Path canonicalization used by State Validation mutation gates."""

from __future__ import annotations

import os
import posixpath
from typing import Any


def canonicalize_path(path: Any, task_id: str = "default") -> str:
    """Return a stable path identity for constraint matching.

    File tools already own workspace/cwd resolution, so State Validation reuses
    that exact resolver instead of inventing another notion of "relative path".
    Local paths additionally resolve symlinks and platform case rules. Remote /
    container paths are normalized syntactically without dereferencing them on
    the Hermes host, where the same path may not exist.
    """
    raw = str(path or "").strip()
    if not raw:
        raise ValueError("path is required")

    from tools.file_tools import _resolve_path_for_task, _terminal_env_type_for_task

    resolved = _resolve_path_for_task(raw, task_id or "default")
    text = str(resolved)
    env_type = str(_terminal_env_type_for_task(task_id or "default") or "local").lower()

    if env_type == "local":
        return os.path.normcase(os.path.realpath(text))

    # Docker/SSH/remote execution paths are interpreted by the remote POSIX
    # filesystem. Host realpath() would incorrectly dereference a host-side
    # path with the same spelling.
    return posixpath.normpath(text.replace("\\", "/"))
