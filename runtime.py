"""Runtime integration between Actor Gate policy evaluation and Hermes Agent."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .audit import AuditLogger
from .policy import (
    ActorIdentity,
    Decision,
    PolicyConfig,
    PolicyValidationError,
    evaluate,
    parse_policy,
)

logger = logging.getLogger("hermes_actor_gate")

_PLUGIN_ID = "actor-gate"


@dataclass(frozen=True)
class _FileCache:
    path: Path
    stat_key: tuple[int, int, int]
    policy: PolicyConfig | None
    error: str | None


def read_hermes_identity() -> ActorIdentity:
    """Read the current turn's trusted identity from Hermes session ContextVars.

    Security notes:
    - Uses ``bound_session_env`` when inside a gateway host
      (``session_context_engaged() == True``) so ``/bg``, kanban workers, and
      other unbound tasks NEVER inherit process-wide ``os.environ`` values and
      NEVER appear as local CLI turns.
    - Reads ``HERMES_SESSION_ACTOR_ID`` exclusively as the actor; never falls
      back to ``HERMES_SESSION_USER_ID``.
    """
    try:
        from gateway.session_context import (
            bound_session_env,
            get_session_env,
            session_context_engaged,
        )

        engaged = bool(session_context_engaged())
        reader = bound_session_env if engaged else get_session_env
        cron_flag = (reader("HERMES_CRON_SESSION") or "").strip()
        platform = (reader("HERMES_SESSION_PLATFORM") or "").strip().lower()
        actor_id = (reader("HERMES_SESSION_ACTOR_ID") or "").strip()
        user_id = (reader("HERMES_SESSION_USER_ID") or "").strip()
        user_id_alt = (reader("HERMES_SESSION_USER_ID_ALT") or "").strip()
        chat_type = (reader("HERMES_SESSION_CHAT_TYPE") or "").strip().lower()
    except ImportError:
        # Outside a Hermes runtime (e.g. unit tests without gateway module): fail closed.
        engaged = True
        cron_flag = (os.getenv("HERMES_CRON_SESSION") or "").strip()
        platform = (os.getenv("HERMES_SESSION_PLATFORM") or "").strip().lower()
        actor_id = (os.getenv("HERMES_SESSION_ACTOR_ID") or "").strip()
        user_id = (os.getenv("HERMES_SESSION_USER_ID") or "").strip()
        user_id_alt = (os.getenv("HERMES_SESSION_USER_ID_ALT") or "").strip()
        chat_type = (os.getenv("HERMES_SESSION_CHAT_TYPE") or "").strip().lower()

    if cron_flag == "1":
        return ActorIdentity(
            source="cron",
            platform=platform,
            actor_id=actor_id,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_type=chat_type,
        )

    if not engaged and not platform and not actor_id:
        return ActorIdentity(source="local_cli")

    if platform and actor_id:
        return ActorIdentity(
            source="gateway",
            platform=platform,
            actor_id=actor_id,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_type=chat_type,
        )

    return ActorIdentity(
        source="unbound",
        platform=platform,
        actor_id=actor_id,
        user_id=user_id,
        user_id_alt=user_id_alt,
        chat_type=chat_type,
    )


def _default_settings_loader(ctx: Any, plugin_id: str) -> Callable[[], Mapping[str, Any]]:
    """Return a callable yielding the full settings mapping for strict validation."""

    def _load() -> Mapping[str, Any]:
        # Prefer reading the full entry settings mapping so unknown keys are caught.
        try:
            from hermes_cli import plugins as plugins_facade

            config = plugins_facade.load_config_readonly() or {}
            entry = plugins_facade._plugin_settings_entry(config, plugin_id) or {}
            raw = entry.get("settings")
            if raw is None:
                raw = entry.get("config")
            if raw is not None:
                if not isinstance(raw, Mapping):
                    raise PolicyValidationError(
                        f"plugins.entries.{plugin_id}.settings must be a mapping, got {type(raw).__name__}"
                    )
                return raw
            plugins_section = config.get("plugins")
            if isinstance(plugins_section, Mapping) and plugin_id in plugins_section:
                section = plugins_section[plugin_id]
                if not isinstance(section, Mapping):
                    raise PolicyValidationError(
                        f"plugins.{plugin_id} must be a mapping, got {type(section).__name__}"
                    )
                return section
            return {}
        except PolicyValidationError:
            raise
        except Exception:
            # Fallback to ctx.get_config when running against a stubbed PluginContext
            # (e.g. hermes plugins validate or unit tests).
            get_cfg = getattr(ctx, "get_config", None)
            if not callable(get_cfg):
                return {}
            sentinel = object()
            collected: dict[str, Any] = {}
            for key in (
                "policy_file",
                "guarded_tools",
                "deny_tools",
                "cron_allow",
                "allow_local_cli",
                "rules",
                "audit",
                "audit_fail_closed",
                "audit_max_bytes",
                "audit_backup_count",
            ):
                val = get_cfg(key, sentinel)
                if val is not sentinel:
                    collected[key] = val
            return collected

    return _load


def _default_audit_path(ctx: Any, plugin_id: str) -> Path:
    data_dir = getattr(ctx, "data_dir", None)
    if callable(data_dir):
        try:
            return Path(data_dir()) / "audit.jsonl"
        except Exception:
            pass
    elif isinstance(data_dir, (str, Path)):
        return Path(data_dir) / "audit.jsonl"
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "plugin-data" / plugin_id / "audit.jsonl"
    except Exception:
        hermes_home = Path(os.getenv("HERMES_HOME") or (Path.home() / ".hermes"))
        return hermes_home / "plugin-data" / plugin_id / "audit.jsonl"


class ActorGateRuntime:
    """Stateful runtime wrapper holding the lock-free file cache and audit logger."""

    def __init__(
        self,
        *,
        settings_loader: Callable[[], Mapping[str, Any]],
        identity_reader: Callable[[], ActorIdentity] = read_hermes_identity,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._settings_loader = settings_loader
        self._identity_reader = identity_reader
        self._audit = audit_logger
        self._file_cache: _FileCache | None = None

    @classmethod
    def from_context(cls, ctx: Any) -> "ActorGateRuntime":
        plugin_id = str(getattr(ctx, "plugin_id", "") or _PLUGIN_ID)
        return cls(
            settings_loader=_default_settings_loader(ctx, plugin_id),
            identity_reader=read_hermes_identity,
            audit_logger=AuditLogger(_default_audit_path(ctx, plugin_id)),
        )

    def _load_policy_file(self, raw_path: str) -> tuple[PolicyConfig | None, str | None]:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            return None, f"policy_file must be an absolute path, got {raw_path!r}"
        try:
            st = path.stat()
        except OSError as exc:
            return None, f"cannot stat policy_file {path}: {exc}"
        stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
        cached = self._file_cache
        if cached is not None and cached.path == path and cached.stat_key == stat_key:
            return cached.policy, cached.error
        try:
            raw_doc = json.loads(path.read_text(encoding="utf-8"))
            parsed = parse_policy(raw_doc)
            self._file_cache = _FileCache(path=path, stat_key=stat_key, policy=parsed, error=None)
            return parsed, None
        except Exception as exc:
            err = f"invalid policy_file {path}: {exc}"
            self._file_cache = _FileCache(path=path, stat_key=stat_key, policy=None, error=err)
            return None, err

    def load_policy(self) -> tuple[PolicyConfig | None, str | None]:
        """Load and validate the active policy without holding any lock across I/O."""
        try:
            raw_settings = self._settings_loader()
            base = parse_policy(raw_settings)
        except Exception as exc:
            return None, f"invalid plugin settings: {exc}"

        raw_file = raw_settings.get("policy_file", "")
        if isinstance(raw_file, str) and raw_file.strip():
            return self._load_policy_file(raw_file.strip())
        return base, None

    def log_startup_status(self) -> None:
        policy, error = self.load_policy()
        audit_path = str(self._audit.path) if self._audit is not None else "disabled"
        if error is not None or policy is None:
            logger.error(
                "actor-gate: INVALID POLICY on startup (%s); ALL tool calls will be BLOCKED (fail-closed).",
                error,
            )
            return
        logger.info(
            "actor-gate: active (guarded=%d, deny=%d, rules=%d, cron_allow=%d, allow_local_cli=%s, audit=%s)",
            len(policy.guarded_tools),
            len(policy.deny_tools),
            len(policy.rules),
            len(policy.cron_allow),
            policy.allow_local_cli,
            audit_path if policy.audit else "off",
        )

    def pre_tool_call(
        self,
        tool_name: str = "",
        args: Any = None,  # intentionally unused — arguments are never logged or trusted
        **_: Any,
    ) -> dict[str, str] | None:
        """Hermes ``pre_tool_call`` hook. Returns ``None`` to allow or ``{"action": "block", ...}``."""
        del args
        try:
            identity = self._identity_reader()
            policy, error = self.load_policy()
            if error is not None or policy is None:
                logger.error("actor-gate: failing closed for %r: %s", tool_name, error)
                decision = Decision(
                    allowed=False,
                    reason="policy_error",
                    guarded=True,
                    block_message=(
                        f"BLOCKED by actor-gate: policy configuration is invalid; "
                        f"'{tool_name}' cannot run until the operator fixes the policy."
                    ),
                )
                if self._audit is not None:
                    self._audit.record(
                        identity=identity,
                        tool_name=str(tool_name or ""),
                        decision=decision,
                        max_bytes=10 * 1024 * 1024,
                        backup_count=5,
                    )
                return {"action": "block", "message": decision.block_message}

            decision = evaluate(policy, identity, tool_name)

            if decision.guarded and policy.audit and self._audit is not None:
                wrote = self._audit.record(
                    identity=identity,
                    tool_name=str(tool_name or ""),
                    decision=decision,
                    max_bytes=policy.audit_max_bytes,
                    backup_count=policy.audit_backup_count,
                )
                if not wrote and decision.allowed and policy.audit_fail_closed:
                    return {
                        "action": "block",
                        "message": (
                            f"BLOCKED by actor-gate: audit log write failed for '{tool_name}' "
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
                "message": (
                    f"BLOCKED by actor-gate: internal policy evaluation error while checking '{tool_name}' "
                    "(fail-closed)."
                ),
            }
