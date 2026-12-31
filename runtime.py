"""Runtime integration between Actor Gate policy evaluation and Hermes Agent (v0.2.1).

Security design:
- Never performs blocking disk I/O during plugin ``register()``.
- Reads Hermes config strictly via ``ConfigStore.active().read(on_error=OnReadError.RAISE, readonly=True)``
  and rejects ``FailedConfigRead`` or missing/empty settings (fail-closed).
- Reads external ``policy_file`` fresh on every call using ``O_NOFOLLOW`` +
  regular-file & size checks + strict JSON (no duplicate keys, no NaN/Infinity),
  eliminating stale-cache and race windows.
- Never trusts process ``os.environ`` for human identity on ImportError or
  unbound turns; detects background automation (``bound_turn_origin``), kanban,
  and managed workers explicitly.
- Loads policy BEFORE reading identity and re-verifies that the bound identity
  did not change before allowing a guarded tool call.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from typing import Any, Callable, Mapping

from .audit import AuditLogger
from .policy import (
    DEFAULT_AUDIT_BACKUP_COUNT,
    DEFAULT_AUDIT_MAX_BYTES,
    ActorIdentity,
    Decision,
    PolicyConfig,
    PolicyValidationError,
    evaluate,
    parse_policy,
)

logger = logging.getLogger("hermes_actor_gate")

_PLUGIN_ID = "actor-gate"
_MAX_POLICY_FILE_BYTES = 256 * 1024  # 256 KiB


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise PolicyValidationError(f"Duplicate JSON key {key!r} in policy_file")
        obj[key] = value
    return obj


def _reject_non_standard_json_constant(token: str) -> Any:
    raise PolicyValidationError(f"Invalid JSON constant {token!r} in policy_file")


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_non_standard_json_constant,
    )


def _is_managed_or_kanban_worker() -> bool:
    if os.environ.get("HERMES_KANBAN_TASK"):
        return True
    try:
        from agent.runtime_session_store import is_worker_process

        if is_worker_process():
            return True
    except Exception:
        pass
    return False


def read_hermes_identity() -> ActorIdentity:
    """Read the current turn's trusted identity strictly from Hermes ContextVars.

    Security notes:
    - Never falls back to ``os.environ`` for human/gateway identity on
      ImportError or when ``session_context_engaged()`` is False.
    - Explicitly classifies background automation wakes (``bound_turn_origin``),
      kanban/managed workers, cron turns, true standalone local CLI turns, and
      verified human gateway turns.
    - Reads ``HERMES_SESSION_ACTOR_ID`` exclusively as the actor; never falls
      back to ``HERMES_SESSION_USER_ID``.
    """
    if _is_managed_or_kanban_worker():
        return ActorIdentity(source="worker")

    try:
        from gateway.session_context import (
            bound_session_env,
            bound_turn_origin,
            get_session_env,
            session_context_engaged,
        )
        import sys as _sys

        turn_requester_fn = getattr(_sys.modules.get("gateway.session_context"), "turn_requester", None)
    except Exception:
        # Fail closed when Hermes session context is unavailable (e.g. isolated host or version mismatch).
        return ActorIdentity(source="unbound")

    engaged = bool(session_context_engaged())
    reader = bound_session_env if engaged else get_session_env

    session_source = (reader("HERMES_SESSION_SOURCE") or "").strip().lower()
    if session_source == "kanban":
        return ActorIdentity(source="worker")

    cron_flag = (reader("HERMES_CRON_SESSION") or "").strip()
    if cron_flag == "1":
        return ActorIdentity(source="cron")

    turn_origin = bound_turn_origin() or ""
    platform = (reader("HERMES_SESSION_PLATFORM") or "").strip().lower()
    actor_id = reader("HERMES_SESSION_ACTOR_ID") or ""
    user_id = reader("HERMES_SESSION_USER_ID") or ""
    user_id_alt = reader("HERMES_SESSION_USER_ID_ALT") or ""
    chat_id = reader("HERMES_SESSION_CHAT_ID") or ""
    chat_type = (reader("HERMES_SESSION_CHAT_TYPE") or "").strip().lower()

    if turn_origin:
        return ActorIdentity(
            source="automation",
            platform=platform,
            actor_id=actor_id,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_id=chat_id,
            chat_type=chat_type,
            turn_origin=str(turn_origin),
        )

    if engaged and callable(turn_requester_fn):
        try:
            requester = turn_requester_fn()
        except Exception:
            requester = None
        if isinstance(requester, str) and not requester.strip():
            return ActorIdentity(
                source="automation",
                platform=platform,
                actor_id=actor_id,
                user_id=user_id,
                user_id_alt=user_id_alt,
                chat_id=chat_id,
                chat_type=chat_type,
                turn_origin="empty_turn_requester",
            )

    if not engaged:
        # Outside a gateway host: never trust process env for gateway human identity.
        # Only a clean standalone CLI invocation (no platform/actor env) qualifies as local_cli.
        if not platform and not actor_id:
            return ActorIdentity(source="local_cli")
        return ActorIdentity(
            source="unbound",
            platform=platform,
            actor_id=actor_id,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_id=chat_id,
            chat_type=chat_type,
        )

    if platform and actor_id:
        return ActorIdentity(
            source="gateway",
            platform=platform,
            actor_id=actor_id,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_id=chat_id,
            chat_type=chat_type,
        )

    return ActorIdentity(
        source="unbound",
        platform=platform,
        actor_id=actor_id,
        user_id=user_id,
        user_id_alt=user_id_alt,
        chat_id=chat_id,
        chat_type=chat_type,
    )


def _extract_plugin_settings_strict(config: Any, plugin_id: str) -> Mapping[str, Any]:
    """Strictly extract ``plugins.entries.<plugin_id>.settings`` from a Hermes config dict."""
    try:
        from hermes_cli.config_read_errors import FailedConfigRead

        if isinstance(config, FailedConfigRead):
            raise PolicyValidationError("Hermes config read returned FailedConfigRead (fail-closed)")
    except ImportError:
        pass

    if not isinstance(config, Mapping):
        raise PolicyValidationError(f"Hermes config must be a mapping, got {type(config).__name__}")

    plugins = config.get("plugins")
    if plugins is None:
        raise PolicyValidationError("Hermes config missing 'plugins' section")
    if not isinstance(plugins, Mapping):
        raise PolicyValidationError(f"Hermes config 'plugins' must be a mapping, got {type(plugins).__name__}")

    entries = plugins.get("entries")
    if entries is not None:
        if not isinstance(entries, Mapping):
            raise PolicyValidationError(
                f"Hermes config 'plugins.entries' must be a mapping, got {type(entries).__name__}"
            )
        if plugin_id in entries:
            entry = entries[plugin_id]
            if not isinstance(entry, Mapping):
                raise PolicyValidationError(
                    f"plugins.entries.{plugin_id} must be a mapping, got {type(entry).__name__}"
                )
            if "settings" in entry:
                raw_settings = entry["settings"]
                if not isinstance(raw_settings, Mapping):
                    raise PolicyValidationError(
                        f"plugins.entries.{plugin_id}.settings must be a mapping, got {type(raw_settings).__name__}"
                    )
                return raw_settings
            if "config" in entry:
                raw_cfg = entry["config"]
                if not isinstance(raw_cfg, Mapping):
                    raise PolicyValidationError(
                        f"plugins.entries.{plugin_id}.config must be a mapping, got {type(raw_cfg).__name__}"
                    )
                return raw_cfg
            raise PolicyValidationError(f"plugins.entries.{plugin_id} has neither 'settings' nor 'config'")

    if plugin_id in plugins:
        section = plugins[plugin_id]
        if not isinstance(section, Mapping):
            raise PolicyValidationError(
                f"plugins.{plugin_id} must be a mapping, got {type(section).__name__}"
            )
        return section

    raise PolicyValidationError(f"No settings configured for plugin {plugin_id!r}")


def _strict_hermes_settings_loader(plugin_id: str) -> Callable[[], Mapping[str, Any]]:
    """Load plugin settings using Hermes's fail-closed ConfigStore (OnReadError.RAISE)."""

    def _load() -> Mapping[str, Any]:
        from hermes_cli.config_store import ConfigStore, OnReadError

        config = ConfigStore.active().read(on_error=OnReadError.RAISE, readonly=True)
        return _extract_plugin_settings_strict(config, plugin_id)

    return _load


def _resolve_audit_logger(ctx: Any, plugin_id: str) -> tuple[AuditLogger | None, str]:
    """Resolve a deterministic per-process audit log path without silent multi-layer fallbacks."""
    data_dir = getattr(ctx, "data_dir", None)
    if callable(data_dir):
        try:
            base = Path(data_dir())
            return AuditLogger.for_directory(base), str(base)
        except Exception as exc:
            return None, f"error:{exc}"
    if isinstance(data_dir, (str, Path)):
        base = Path(data_dir)
        return AuditLogger.for_directory(base), str(base)
    try:
        from hermes_constants import get_hermes_home

        base = Path(get_hermes_home()) / "plugin-data" / plugin_id
        return AuditLogger.for_directory(base), str(base)
    except Exception as exc:
        return None, f"unavailable:{exc}"


def _read_regular_policy_file(raw_path: str) -> Mapping[str, Any]:
    """Open and parse an external JSON policy file safely without following symlinks."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise PolicyValidationError("policy_file path must be a non-empty string")
    if "\x00" in raw_path:
        raise PolicyValidationError("policy_file path must not contain NUL bytes")

    path = Path(raw_path.strip()).expanduser()
    if not path.is_absolute():
        raise PolicyValidationError(f"policy_file must be an absolute path, got {raw_path!r}")

    # Reject symlinks explicitly before open, and also use O_NOFOLLOW when available.
    lst = os.lstat(path)
    if stat.S_ISLNK(lst.st_mode):
        raise PolicyValidationError(f"policy_file must not be a symlink: {path}")
    if not stat.S_ISREG(lst.st_mode):
        raise PolicyValidationError(f"policy_file must be a regular file: {path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise PolicyValidationError(f"policy_file is not a regular file: {path}")
        if os.name == "posix" and (fst.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise PolicyValidationError(
                f"policy_file must not be group- or world-writable (use chmod 600): {path}"
            )
        if fst.st_size > _MAX_POLICY_FILE_BYTES:
            raise PolicyValidationError(
                f"policy_file exceeds max size ({_MAX_POLICY_FILE_BYTES} bytes): {fst.st_size}"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # ownership transferred to file handle
            raw_bytes = fh.read(_MAX_POLICY_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw_bytes) > _MAX_POLICY_FILE_BYTES:
        raise PolicyValidationError(f"policy_file grew beyond max size ({_MAX_POLICY_FILE_BYTES} bytes)")

    doc = _strict_json_loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PolicyValidationError(f"policy_file root must be a JSON object, got {type(doc).__name__}")
    return doc


class ActorGateRuntime:
    """Stateless-policy runtime wrapper with strict fail-closed loading and audit logging."""

    def __init__(
        self,
        *,
        settings_loader: Callable[[], Mapping[str, Any]],
        identity_reader: Callable[[], ActorIdentity] = read_hermes_identity,
        audit_logger: AuditLogger | None = None,
        audit_path_display: str = "disabled",
    ) -> None:
        self._settings_loader = settings_loader
        self._identity_reader = identity_reader
        self._audit = audit_logger
        self._audit_path_display = audit_path_display

    @property
    def audit_path_display(self) -> str:
        if self._audit is not None:
            return str(self._audit.path)
        return self._audit_path_display

    @classmethod
    def from_context(cls, ctx: Any) -> "ActorGateRuntime":
        plugin_id = str(getattr(ctx, "plugin_id", "") or _PLUGIN_ID)
        audit_logger, display = _resolve_audit_logger(ctx, plugin_id)
        return cls(
            settings_loader=_strict_hermes_settings_loader(plugin_id),
            identity_reader=read_hermes_identity,
            audit_logger=audit_logger,
            audit_path_display=display,
        )

    def load_policy(self) -> tuple[PolicyConfig | None, str | None]:
        """Load and validate the active policy fresh on each call, fully wrapped in exception handling."""
        try:
            raw_settings = self._settings_loader()
            if not isinstance(raw_settings, Mapping):
                raise PolicyValidationError(
                    f"Policy settings must be a mapping, got {type(raw_settings).__name__}"
                )
            if not raw_settings:
                raise PolicyValidationError("Policy settings are empty; configure explicit rules or policy_file")

            if "policy_file" in raw_settings:
                raw_file = raw_settings["policy_file"]
                if not isinstance(raw_file, str):
                    raise PolicyValidationError(
                        f"'policy_file' must be a string, got {type(raw_file).__name__}"
                    )
                if raw_file.strip():
                    extra_keys = sorted(k for k in raw_settings.keys() if k != "policy_file")
                    if extra_keys:
                        raise PolicyValidationError(
                            "Do not combine 'policy_file' with inline settings "
                            f"({', '.join(extra_keys)})"
                        )
                    doc = _read_regular_policy_file(raw_file)
                    return parse_policy(doc, allow_policy_file_pointer=False), None
                # Empty policy_file string -> strip it and validate inline settings strictly.
                inline_only = {k: v for k, v in raw_settings.items() if k != "policy_file"}
                return parse_policy(inline_only, allow_policy_file_pointer=False), None

            return parse_policy(raw_settings, allow_policy_file_pointer=False), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def pre_tool_call(
        self,
        tool_name: Any = "",
        args: Any = None,  # intentionally unused — arguments are never logged or trusted
        **_: Any,
    ) -> dict[str, str] | None:
        """Hermes ``pre_tool_call`` hook. Returns ``None`` to allow or ``{"action": "block", ...}``."""
        del args
        try:
            # Load policy BEFORE snapshotting identity to narrow mid-turn steer windows.
            policy, error = self.load_policy()
            identity = self._identity_reader()

            if error is not None or policy is None:
                logger.error("actor-gate: failing closed for %r: %s", tool_name, error)
                decision = Decision(
                    allowed=False,
                    reason="policy_error",
                    guarded=True,
                    block_message=(
                        f"BLOCKED by actor-gate: policy configuration is invalid; "
                        f"tool cannot run until the operator fixes the policy."
                    ),
                )
                if self._audit is not None:
                    self._audit.record(
                        identity=identity,
                        tool_name=tool_name,
                        decision=decision,
                        max_bytes=DEFAULT_AUDIT_MAX_BYTES,
                        backup_count=DEFAULT_AUDIT_BACKUP_COUNT,
                    )
                return {"action": "block", "message": decision.block_message}

            decision = evaluate(policy, identity, tool_name)

            # Re-verify bound identity right before allowing a guarded tool call.
            if decision.allowed and decision.guarded:
                rechecked = self._identity_reader()
                if rechecked != identity:
                    logger.warning(
                        "actor-gate: identity changed mid-evaluation (%s -> %s); failing closed",
                        identity.source,
                        rechecked.source,
                    )
                    identity = rechecked
                    decision = Decision(
                        allowed=False,
                        reason="identity_changed",
                        guarded=True,
                        block_message=(
                            "BLOCKED by actor-gate: sender identity changed during authorization "
                            "(fail-closed)."
                        ),
                    )

            if decision.guarded and policy.audit:
                if self._audit is None:
                    if decision.allowed and policy.audit_fail_closed:
                        return {
                            "action": "block",
                            "message": (
                                "BLOCKED by actor-gate: audit logger unavailable "
                                "(audit_fail_closed=true)."
                            ),
                        }
                else:
                    wrote = self._audit.record(
                        identity=identity,
                        tool_name=tool_name,
                        decision=decision,
                        max_bytes=policy.audit_max_bytes,
                        backup_count=policy.audit_backup_count,
                    )
                    if not wrote and decision.allowed and policy.audit_fail_closed:
                        return {
                            "action": "block",
                            "message": (
                                "BLOCKED by actor-gate: audit log write failed "
                                "(audit_fail_closed=true)."
                            ),
                        }

            if decision.allowed:
                return None
            return {"action": "block", "message": decision.block_message}
        except Exception as exc:
            logger.exception("actor-gate: unexpected error evaluating %r: %s", tool_name, exc)
            return {
                "action": "block",
                "message": "BLOCKED by actor-gate: internal policy evaluation error (fail-closed).",
            }
