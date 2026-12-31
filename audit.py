"""Thread-safe JSONL audit logger with size-based rotation.

Records both allow and block decisions for guarded tools. Never records tool
arguments or argument keys so sensitive inputs cannot leak into the ledger.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .policy import ActorIdentity, Decision

logger = logging.getLogger("hermes_actor_gate")

_WARN_INTERVAL_S = 60.0


class AuditLogger:
    """Append-only rotating JSONL audit trail."""

    def __init__(self, log_path: Path) -> None:
        self._path = log_path
        self._lock = threading.Lock()
        self._last_warn_monotonic = 0.0

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        identity: ActorIdentity,
        tool_name: str,
        decision: Decision,
        max_bytes: int,
        backup_count: int,
    ) -> bool:
        """Write one JSONL audit entry. Returns True on success, False on error."""
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "source": identity.source,
            "platform": identity.platform,
            "actor_id": identity.actor_id,
            "chat_type": identity.chat_type,
            "tool": tool_name,
            "decision": "allow" if decision.allowed else "block",
            "reason": decision.reason,
            "matched_rules": list(decision.matched_rules),
        }
        line = (json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed(len(line), max_bytes=max_bytes, backup_count=backup_count)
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
        try:
            current_size = self._path.stat().st_size
        except OSError:
            return
        if current_size + incoming_bytes <= max_bytes:
            return
        if backup_count <= 0:
            # Truncate in place when backups are disabled.
            self._path.unlink(missing_ok=True)
            return
        for idx in range(backup_count, 0, -1):
            src = self._path if idx == 1 else Path(f"{self._path}.{idx - 1}")
            dst = Path(f"{self._path}.{idx}")
            if src.exists():
                os.replace(src, dst)
