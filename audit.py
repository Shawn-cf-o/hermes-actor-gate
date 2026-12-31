"""Per-process rotating JSONL audit logger for Actor Gate.

Uses a per-PID filename (``audit.<pid>.jsonl``) to eliminate cross-process
rotation races across gateway, CLI, and worker processes. Records authorization
decisions (both allow and block) for guarded tools without ever logging tool
arguments or argument keys.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .policy import ActorIdentity, Decision

logger = logging.getLogger("hermes_actor_gate")

_WARN_INTERVAL_S = 60.0


class AuditLogger:
    """Thread-safe, per-process rotating JSONL audit trail."""

    def __init__(self, log_path: Path) -> None:
        self._path = log_path
        self._lock = threading.Lock()
        self._last_warn_monotonic = 0.0

    @classmethod
    def for_directory(cls, directory: Path, *, pid: int | None = None) -> "AuditLogger":
        actual_pid = os.getpid() if pid is None else pid
        return cls(directory / f"audit.{actual_pid}.jsonl")

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        identity: ActorIdentity,
        tool_name: Any,
        decision: Decision,
        max_bytes: int,
        backup_count: int,
    ) -> bool:
        """Write one JSONL audit entry. Returns True on success, False on error."""
        try:
            safe_tool = tool_name if isinstance(tool_name, str) else f"<{type(tool_name).__name__}>"
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "pid": os.getpid(),
                "source": identity.source,
                "platform": identity.platform,
                "chat_id": identity.chat_id,
                "actor_id": identity.actor_id,
                "chat_type": identity.chat_type,
                "turn_origin": identity.turn_origin,
                "tool": safe_tool,
                "auth_decision": "allow" if decision.allowed else "block",
                "reason": decision.reason,
                "deciding_rule": decision.deciding_rule,
                "matched_rules": list(decision.matched_rules),
                "matched_ceilings": list(decision.matched_ceilings),
            }
            line = (json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed(len(line), max_bytes=max_bytes, backup_count=backup_count)
                if os.name == "posix":
                    fd = os.open(str(self._path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    try:
                        os.fchmod(fd, 0o600)
                        with os.fdopen(fd, "ab") as fh:
                            fd = -1
                            fh.write(line)
                            fh.flush()
                    finally:
                        if fd >= 0:
                            os.close(fd)
                else:
                    with open(self._path, "ab") as fh:
                        fh.write(line)
                        fh.flush()
            return True
        except Exception as exc:
            now = time.monotonic()
            if now - self._last_warn_monotonic >= _WARN_INTERVAL_S:
                self._last_warn_monotonic = now
                logger.warning("actor-gate: failed to write audit log %s: %s", self._path, exc)
            return False

    def _rotate_if_needed(self, incoming_bytes: int, *, max_bytes: int, backup_count: int) -> None:
        if not self._path.exists():
            return
        current_size = self._path.stat().st_size
        if current_size + incoming_bytes <= max_bytes:
            return
        if backup_count <= 0:
            # Truncate in place instead of unlinking first so write failures don't leave a missing file.
            with open(self._path, "wb") as fh:
                fh.flush()
            return
        for idx in range(backup_count, 0, -1):
            src = self._path if idx == 1 else Path(f"{self._path}.{idx - 1}")
            dst = Path(f"{self._path}.{idx}")
            if src.exists():
                os.replace(src, dst)
