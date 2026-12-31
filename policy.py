"""Pure, strict policy parsing and evaluation for Actor Gate (v0.2.1).

Design invariants:
- Fail closed on any schema, type, duplicate-key, or unknown-field error.
- Empty or missing policy settings are invalid (never silently drop guards).
- Case-sensitive tool pattern matching matching Hermes's real tool registry.
- Never grant implicit owner access to empty/unbound/automation/worker turns.
- Only consult ``user_id_alt`` (e.g. Feishu ``union_id``) when ``actor_id`` is
  non-empty and equals the exact raw route ``user_id``, preventing cross-user
  privilege bleed in shared threads or queued/interrupted turns.
- Effective gateway permission is ``actor_rules INTERSECT chat_ceiling``:
  a chat ceiling can ONLY restrict, never widen, an actor's permissions.
  For ``allow``, exact ``platform:chat_id`` ceilings take precedence over
  ``platform:group:*`` and ``platform:*`` defaults. For ``deny``, all matching
  ceiling tiers accumulate so a broader ceiling's ``deny`` cannot be silently
  dropped by a narrower ceiling's ``allow``.
- Global ``deny_tools``, per-actor ``deny``, and chat ceiling ``deny`` always
  override ``allow``, even for tools outside ``guarded_tools``.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DEFAULT_GUARDED_TOOLS: tuple[str, ...] = ("*",)
DEFAULT_AUDIT_MAX_BYTES = 10 * 1024 * 1024
MAX_AUDIT_MAX_BYTES = 100 * 1024 * 1024
DEFAULT_AUDIT_BACKUP_COUNT = 5
MAX_AUDIT_BACKUP_COUNT = 50
MAX_ID_LENGTH = 256

_INLINE_POLICY_KEYS = frozenset(
    {
        "guarded_tools",
        "deny_tools",
        "cron_allow",
        "allow_local_cli",
        "rules",
        "chat_ceilings",
        "audit",
        "audit_fail_closed",
        "audit_max_bytes",
        "audit_backup_count",
    }
)
_KNOWN_POLICY_KEYS = frozenset({"policy_file"}) | _INLINE_POLICY_KEYS
_KNOWN_RULE_KEYS = frozenset({"name", "ids", "allow", "deny"})
_KNOWN_CEILING_KEYS = frozenset({"name", "chats", "allow", "deny"})
_PLATFORM_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_PRINTABLE_ASCII_ID_RE = re.compile(r"[\x21-\x7e]{1,256}")
_FEISHU_CHAT_ID_RE = re.compile(r"oc_[A-Za-z0-9_-]{1,128}")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_DM_CHAT_TYPES = frozenset({"dm", "p2p", "private", "direct"})


class PolicyValidationError(ValueError):
    """Raised when policy configuration has invalid types, values, or unknown keys."""


def _is_valid_runtime_id(value: str) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_ID_LENGTH
        and bool(_PRINTABLE_ASCII_ID_RE.fullmatch(value))
    )


def _is_valid_platform(value: str) -> bool:
    return isinstance(value, str) and bool(_PLATFORM_RE.fullmatch(value))


def _validate_entry_name(raw: Any, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise PolicyValidationError(f"'{field}' must be a non-empty string")
    name = raw.strip()
    if _CONTROL_CHAR_RE.search(name) is not None or len(name) > 128:
        raise PolicyValidationError(
            f"'{field}' must be <= 128 chars and contain no control characters/newlines: {raw!r}"
        )
    return name


@dataclass(frozen=True)
class ActorIdentity:
    """Trusted turn identity snapshot extracted from Hermes ContextVars."""

    source: str  # "gateway" | "cron" | "local_cli" | "automation" | "worker" | "unbound"
    platform: str = ""
    actor_id: str = ""
    user_id: str = ""
    user_id_alt: str = ""
    chat_id: str = ""
    chat_type: str = ""
    turn_origin: str = ""

    def candidate_principals(self) -> tuple[str, ...]:
        """Return ``platform:id`` principals trusted for this turn's actor."""
        if self.source != "gateway":
            return ()
        platform = self.platform.lower()
        if not _is_valid_platform(platform) or not _is_valid_runtime_id(self.actor_id):
            return ()
        principals = [f"{platform}:{self.actor_id}"]
        if (
            self.actor_id == self.user_id
            and _is_valid_runtime_id(self.user_id_alt)
            and self.user_id_alt != self.actor_id
        ):
            principals.append(f"{platform}:{self.user_id_alt}")
        return tuple(principals)

    def is_group_chat(self) -> bool:
        """True when this gateway turn is not explicitly a direct/private DM (fail-closed)."""
        ct = self.chat_type.strip().lower()
        return ct not in _DM_CHAT_TYPES


@dataclass(frozen=True)
class ActorRule:
    """One static per-actor allow/deny rule."""

    name: str
    exact_ids: frozenset[str]
    wildcard_platforms: frozenset[str]
    allow: tuple[str, ...]
    deny: tuple[str, ...]

    def matches_principals(self, principals: Sequence[str]) -> bool:
        for principal in principals:
            if principal in self.exact_ids:
                return True
            platform, sep, _ = principal.partition(":")
            if sep and platform in self.wildcard_platforms:
                return True
        return False


@dataclass(frozen=True)
class ChatCeiling:
    """One static per-chat upper bound on allowed tools."""

    name: str
    exact_chats: frozenset[str]               # "feishu:oc_xxx"
    group_wildcard_platforms: frozenset[str]  # "feishu" from "feishu:group:*"
    all_wildcard_platforms: frozenset[str]    # "feishu" from "feishu:*"
    platforms: frozenset[str]                 # all platforms referenced by this ceiling
    allow: tuple[str, ...]                    # empty tuple () = 0 guarded tools allowed in this chat
    deny: tuple[str, ...]

    def applies_to_platform(self, platform: str) -> bool:
        return platform in self.platforms

    def matches_exact(self, platform: str, chat_id: str) -> bool:
        return f"{platform}:{chat_id}" in self.exact_chats

    def matches_group_wildcard(self, platform: str, is_group: bool) -> bool:
        return is_group and platform in self.group_wildcard_platforms

    def matches_all_wildcard(self, platform: str) -> bool:
        return platform in self.all_wildcard_platforms


@dataclass(frozen=True)
class PolicyConfig:
    """Validated immutable policy configuration."""

    guarded_tools: tuple[str, ...]
    deny_tools: tuple[str, ...]
    cron_allow: tuple[str, ...]
    allow_local_cli: bool
    rules: tuple[ActorRule, ...]
    chat_ceilings: tuple[ChatCeiling, ...]
    audit: bool
    audit_fail_closed: bool
    audit_max_bytes: int
    audit_backup_count: int


@dataclass(frozen=True)
class Decision:
    """Result of evaluating one tool invocation."""

    allowed: bool
    reason: str
    guarded: bool
    deciding_rule: str = ""
    matched_rules: tuple[str, ...] = ()
    matched_ceilings: tuple[str, ...] = ()
    block_message: str = ""


def _require_bool(raw: Any, field: str) -> bool:
    if not isinstance(raw, bool):
        raise PolicyValidationError(f"'{field}' must be a boolean, got {type(raw).__name__}")
    return raw


def _require_int(raw: Any, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise PolicyValidationError(f"'{field}' must be an integer, got {type(raw).__name__}")
    if raw < minimum or raw > maximum:
        raise PolicyValidationError(f"'{field}' must be between {minimum} and {maximum}, got {raw}")
    return raw


def _require_pattern_list(raw: Any, field: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise PolicyValidationError(f"'{field}' must be a list of tool patterns, got {type(raw).__name__}")
    patterns: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            raise PolicyValidationError(f"'{field}[{idx}]' must be a string, got {type(item).__name__}")
        if not item or item != item.strip() or _CONTROL_OR_SPACE_RE.search(item) is not None:
            raise PolicyValidationError(
                f"'{field}[{idx}]' must be a non-empty tool pattern without whitespace/control chars: {item!r}"
            )
        if item.startswith("@"):
            raise PolicyValidationError(
                f"'{field}[{idx}]' uses unsupported group alias {item!r}; list explicit tool names or globs"
            )
        patterns.append(item)
    return tuple(patterns)


def _parse_principal_entry(raw: Any, field: str) -> tuple[str | None, str | None]:
    """Return ``(exact_principal, None)`` or ``(None, wildcard_platform)``."""
    if not isinstance(raw, str):
        raise PolicyValidationError(f"'{field}' must be a string, got {type(raw).__name__}")
    if not raw or raw != raw.strip() or ":" not in raw:
        raise PolicyValidationError(
            f"'{field}' must use 'platform:id' format without surrounding whitespace (e.g. 'feishu:ou_xxx'), got {raw!r}"
        )
    platform_raw, _, ident = raw.partition(":")
    platform = platform_raw.lower()
    if not _is_valid_platform(platform):
        raise PolicyValidationError(f"'{field}' has invalid platform {platform_raw!r}")
    if not ident:
        raise PolicyValidationError(f"'{field}' has empty id after ':'")
    if ident == "*":
        return None, platform
    if not _is_valid_runtime_id(ident):
        raise PolicyValidationError(f"'{field}' has invalid id {ident!r}")
    if "*" in ident or "?" in ident or "[" in ident:
        raise PolicyValidationError(
            f"'{field}' only allows exact IDs or 'platform:*', not partial wildcard {ident!r}"
        )
    return f"{platform}:{ident}", None


def _parse_chat_target(raw: Any, field: str) -> tuple[str, str, str]:
    """Return ``(kind, value, platform)`` where kind is 'exact' | 'group_wildcard' | 'all_wildcard'."""
    if not isinstance(raw, str):
        raise PolicyValidationError(f"'{field}' must be a string, got {type(raw).__name__}")
    if not raw or raw != raw.strip() or ":" not in raw:
        raise PolicyValidationError(
            f"'{field}' must use 'platform:chat_id', 'platform:group:*', or 'platform:*', got {raw!r}"
        )
    platform_raw, _, rest = raw.partition(":")
    platform = platform_raw.lower()
    if not _is_valid_platform(platform):
        raise PolicyValidationError(f"'{field}' has invalid platform {platform_raw!r}")
    if rest == "*":
        return "all_wildcard", platform, platform
    if rest == "group:*":
        return "group_wildcard", platform, platform
    if rest.lower().startswith("group:"):
        raise PolicyValidationError(
            f"'{field}' uses 'group:' prefix with a literal id {rest!r}; "
            f"use '{platform}:<chat_id>' or '{platform}:group:*'"
        )
    if not _is_valid_runtime_id(rest):
        raise PolicyValidationError(
            f"'{field}' has invalid chat_id {rest!r} (must be printable ASCII without whitespace)"
        )
    if "*" in rest or "?" in rest or "[" in rest:
        raise PolicyValidationError(
            f"'{field}' only allows exact chat_id, 'platform:group:*', or 'platform:*', got {rest!r}"
        )
    if platform == "feishu" and not _FEISHU_CHAT_ID_RE.fullmatch(rest):
        raise PolicyValidationError(
            f"'{field}' has invalid Feishu chat_id {rest!r} "
            "(expected 'oc_<alnum/underscore/dash>', 'feishu:group:*', or 'feishu:*')"
        )
    return "exact", f"{platform}:{rest}", platform


def _parse_rule(raw: Any, index: int, seen_names: set[str]) -> ActorRule:
    prefix = f"rules[{index}]"
    if not isinstance(raw, Mapping):
        raise PolicyValidationError(f"'{prefix}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - _KNOWN_RULE_KEYS)
    if unknown:
        raise PolicyValidationError(f"'{prefix}' has unknown key(s): {', '.join(unknown)}")

    name = _validate_entry_name(raw.get("name", f"rule-{index}"), f"{prefix}.name")
    if name in seen_names:
        raise PolicyValidationError(f"Duplicate rule name {name!r} at '{prefix}'")
    seen_names.add(name)

    if "ids" not in raw:
        raise PolicyValidationError(f"'{prefix}.ids' is required")
    raw_ids = raw["ids"]
    if not isinstance(raw_ids, list) or not raw_ids:
        raise PolicyValidationError(f"'{prefix}.ids' must be a non-empty list of 'platform:id' strings")

    exact_ids: set[str] = set()
    wildcard_platforms: set[str] = set()
    for idx, entry in enumerate(raw_ids):
        exact, wild_plat = _parse_principal_entry(entry, f"{prefix}.ids[{idx}]")
        if exact is not None:
            exact_ids.add(exact)
        if wild_plat is not None:
            wildcard_platforms.add(wild_plat)

    allow = _require_pattern_list(raw.get("allow", []), f"{prefix}.allow")
    deny = _require_pattern_list(raw.get("deny", []), f"{prefix}.deny")
    if not allow and not deny:
        raise PolicyValidationError(f"'{prefix}' must declare at least one 'allow' or 'deny' pattern")

    return ActorRule(
        name=name,
        exact_ids=frozenset(exact_ids),
        wildcard_platforms=frozenset(wildcard_platforms),
        allow=allow,
        deny=deny,
    )


def _parse_chat_ceiling(raw: Any, index: int, seen_names: set[str]) -> ChatCeiling:
    prefix = f"chat_ceilings[{index}]"
    if not isinstance(raw, Mapping):
        raise PolicyValidationError(f"'{prefix}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - _KNOWN_CEILING_KEYS)
    if unknown:
        raise PolicyValidationError(f"'{prefix}' has unknown key(s): {', '.join(unknown)}")

    name = _validate_entry_name(raw.get("name", f"ceiling-{index}"), f"{prefix}.name")
    if name in seen_names:
        raise PolicyValidationError(f"Duplicate chat_ceiling name {name!r} at '{prefix}'")
    seen_names.add(name)

    if "chats" not in raw:
        raise PolicyValidationError(f"'{prefix}.chats' is required")
    raw_chats = raw["chats"]
    if not isinstance(raw_chats, list) or not raw_chats:
        raise PolicyValidationError(f"'{prefix}.chats' must be a non-empty list of chat selectors")

    exact_chats: set[str] = set()
    group_wild: set[str] = set()
    all_wild: set[str] = set()
    platforms: set[str] = set()
    for idx, entry in enumerate(raw_chats):
        kind, val, plat = _parse_chat_target(entry, f"{prefix}.chats[{idx}]")
        platforms.add(plat)
        if kind == "exact":
            exact_chats.add(val)
        elif kind == "group_wildcard":
            group_wild.add(val)
        else:
            all_wild.add(val)

    # Note: allow MAY be [] (meaning zero guarded tools permitted in this chat).
    allow = _require_pattern_list(raw.get("allow", []), f"{prefix}.allow")
    deny = _require_pattern_list(raw.get("deny", []), f"{prefix}.deny")

    return ChatCeiling(
        name=name,
        exact_chats=frozenset(exact_chats),
        group_wildcard_platforms=frozenset(group_wild),
        all_wildcard_platforms=frozenset(all_wild),
        platforms=frozenset(platforms),
        allow=allow,
        deny=deny,
    )


def parse_policy(raw: Any, *, allow_policy_file_pointer: bool = False) -> PolicyConfig:
    """Strictly parse and validate a policy mapping."""
    if not isinstance(raw, Mapping):
        raise PolicyValidationError(f"Policy settings must be a mapping, got {type(raw).__name__}")
    if not raw:
        raise PolicyValidationError("Policy settings are empty; configure explicit rules or policy_file")

    allowed_keys = _KNOWN_POLICY_KEYS if allow_policy_file_pointer else _INLINE_POLICY_KEYS
    unknown = sorted(set(raw.keys()) - allowed_keys)
    if unknown:
        raise PolicyValidationError(f"Unknown policy key(s): {', '.join(unknown)}")

    if "policy_file" in raw:
        pf = raw["policy_file"]
        if not isinstance(pf, str):
            raise PolicyValidationError(f"'policy_file' must be a string, got {type(pf).__name__}")
        if pf.strip():
            conflict = sorted(set(raw.keys()) & _INLINE_POLICY_KEYS)
            if conflict:
                raise PolicyValidationError(
                    "Do not combine 'policy_file' with inline policy keys "
                    f"({', '.join(conflict)}); place all policy fields inside the file"
                )
            raise PolicyValidationError("Internal: policy_file pointer must be resolved before parse_policy")

    guarded_tools = (
        _require_pattern_list(raw["guarded_tools"], "guarded_tools")
        if "guarded_tools" in raw
        else DEFAULT_GUARDED_TOOLS
    )
    if not guarded_tools:
        raise PolicyValidationError("'guarded_tools' must not be empty")

    deny_tools = _require_pattern_list(raw["deny_tools"], "deny_tools") if "deny_tools" in raw else ()
    cron_allow = _require_pattern_list(raw["cron_allow"], "cron_allow") if "cron_allow" in raw else ()
    allow_local_cli = (
        _require_bool(raw["allow_local_cli"], "allow_local_cli") if "allow_local_cli" in raw else False
    )

    raw_rules = raw.get("rules", [])
    if not isinstance(raw_rules, list):
        raise PolicyValidationError(f"'rules' must be a list, got {type(raw_rules).__name__}")
    seen_rule_names: set[str] = set()
    rules = tuple(_parse_rule(item, idx, seen_rule_names) for idx, item in enumerate(raw_rules))

    raw_ceilings = raw.get("chat_ceilings", [])
    if not isinstance(raw_ceilings, list):
        raise PolicyValidationError(
            f"'chat_ceilings' must be a list, got {type(raw_ceilings).__name__}"
        )
    seen_ceiling_names: set[str] = set()
    chat_ceilings = tuple(
        _parse_chat_ceiling(item, idx, seen_ceiling_names) for idx, item in enumerate(raw_ceilings)
    )

    audit = _require_bool(raw["audit"], "audit") if "audit" in raw else True
    audit_fail_closed = (
        _require_bool(raw["audit_fail_closed"], "audit_fail_closed")
        if "audit_fail_closed" in raw
        else False
    )
    if audit_fail_closed and not audit:
        raise PolicyValidationError("Contradictory config: 'audit_fail_closed: true' requires 'audit: true'")

    audit_max_bytes = (
        _require_int(raw["audit_max_bytes"], "audit_max_bytes", minimum=1024, maximum=MAX_AUDIT_MAX_BYTES)
        if "audit_max_bytes" in raw
        else DEFAULT_AUDIT_MAX_BYTES
    )
    audit_backup_count = (
        _require_int(
            raw["audit_backup_count"],
            "audit_backup_count",
            minimum=0,
            maximum=MAX_AUDIT_BACKUP_COUNT,
        )
        if "audit_backup_count" in raw
        else DEFAULT_AUDIT_BACKUP_COUNT
    )

    return PolicyConfig(
        guarded_tools=guarded_tools,
        deny_tools=deny_tools,
        cron_allow=cron_allow,
        allow_local_cli=allow_local_cli,
        rules=rules,
        chat_ceilings=chat_ceilings,
        audit=audit,
        audit_fail_closed=audit_fail_closed,
        audit_max_bytes=audit_max_bytes,
        audit_backup_count=audit_backup_count,
    )


def _matches_any(tool_name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(tool_name, pat) for pat in patterns)


def _resolve_active_ceilings(
    policy: PolicyConfig, identity: ActorIdentity
) -> tuple[list[ChatCeiling], list[ChatCeiling], str | None]:
    """Return ``(allow_ceilings, deny_ceilings, error_reason)`` for a gateway turn.

    - If no configured ``chat_ceilings`` apply to ``identity.platform``, returns
      ``([], [], None)`` so unrelated platforms (e.g. webhooks with long delivery
      IDs) are not affected by another platform's ceilings.
    - For ``allow``: most specific matching tier wins:
        1. Exact ``platform:chat_id`` ceilings
        2. Group wildcard ``platform:group:*`` ceilings (when ``identity.is_group_chat()``)
        3. Platform wildcard ``platform:*`` ceilings
    - For ``deny``: ALL matching tiers accumulate so a broader ceiling's explicit
      ``deny`` is never silently dropped by a narrower ceiling's ``allow``.
    """
    if not policy.chat_ceilings or identity.source != "gateway":
        return [], [], None
    platform = identity.platform.lower()
    if not _is_valid_platform(platform):
        return [], [], "invalid_chat_platform"
    platform_ceilings = [c for c in policy.chat_ceilings if c.applies_to_platform(platform)]
    if not platform_ceilings:
        return [], [], None
    if not _is_valid_runtime_id(identity.chat_id):
        # Fail closed when chat ceilings are configured for this platform but chat_id is missing/invalid.
        return [], [], "missing_chat_id"

    is_group = identity.is_group_chat()
    exact = [c for c in platform_ceilings if c.matches_exact(platform, identity.chat_id)]
    group_wild = [c for c in platform_ceilings if c.matches_group_wildcard(platform, is_group)]
    all_wild = [c for c in platform_ceilings if c.matches_all_wildcard(platform)]

    if exact:
        allow_ceilings = exact
    elif group_wild:
        allow_ceilings = group_wild
    else:
        allow_ceilings = all_wild

    # Deduplicate while preserving order for cumulative deny checks across all matching tiers.
    seen: set[str] = set()
    deny_ceilings: list[ChatCeiling] = []
    for c in (*exact, *group_wild, *all_wild):
        if c.name not in seen:
            seen.add(c.name)
            deny_ceilings.append(c)

    return allow_ceilings, deny_ceilings, None


def _matches_any_configured_deny(policy: PolicyConfig, tool_name: str) -> str | None:
    """Return the first rule/ceiling name that explicitly denies *tool_name*, if any."""
    for ceiling in policy.chat_ceilings:
        if _matches_any(tool_name, ceiling.deny):
            return ceiling.name
    for rule in policy.rules:
        if _matches_any(tool_name, rule.deny):
            return rule.name
    return None


def evaluate(policy: PolicyConfig, identity: ActorIdentity, tool_name: Any) -> Decision:
    """Evaluate whether *identity* may execute *tool_name* under *policy*."""
    if not isinstance(tool_name, str) or not tool_name or tool_name != tool_name.strip():
        return Decision(
            allowed=False,
            reason="invalid_tool_name",
            guarded=True,
            block_message="BLOCKED by actor-gate: invalid or empty tool name.",
        )

    # 1. Global deny applies regardless of guarded_tools.
    if _matches_any(tool_name, policy.deny_tools):
        return Decision(
            allowed=False,
            reason="global_deny",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: tool '{tool_name}' is denied by global policy.",
        )

    # 2. Resolve active chat ceilings (for gateway turns).
    allow_ceilings, deny_ceilings, ceiling_err = _resolve_active_ceilings(policy, identity)
    ceiling_names = tuple(c.name for c in allow_ceilings)

    # Explicit chat ceiling deny applies across ALL matching tiers even outside guarded_tools.
    for ceiling in deny_ceilings:
        if _matches_any(tool_name, ceiling.deny):
            matched_for_deny = tuple(dict.fromkeys((*ceiling_names, ceiling.name)))
            return Decision(
                allowed=False,
                reason="chat_ceiling_deny",
                guarded=True,
                deciding_rule=ceiling.name,
                matched_ceilings=matched_for_deny,
                block_message=(
                    f"BLOCKED by actor-gate: tool '{tool_name}' is denied in this chat "
                    f"(chat ceiling '{ceiling.name}')."
                ),
            )

    # 3. Per-actor explicit deny ALSO applies even outside guarded_tools.
    principals = identity.candidate_principals()
    matched = [rule for rule in policy.rules if rule.matches_principals(principals)] if principals else []
    matched_names = tuple(rule.name for rule in matched)
    for rule in matched:
        if _matches_any(tool_name, rule.deny):
            return Decision(
                allowed=False,
                reason="rule_deny",
                guarded=True,
                deciding_rule=rule.name,
                matched_rules=matched_names,
                matched_ceilings=ceiling_names,
                block_message=f"BLOCKED by actor-gate: caller is denied access to '{tool_name}'.",
            )

    if not _matches_any(tool_name, policy.guarded_tools):
        # Prevent unverified/degraded turns (unbound, automation, worker, missing chat_id)
        # from bypassing explicit per-actor or per-chat deny entries when guarded_tools is narrowed.
        unverified_turn = (
            ceiling_err is not None
            or identity.source in ("unbound", "automation", "worker")
            or (identity.source == "gateway" and not principals)
        )
        if unverified_turn:
            denied_by = _matches_any_configured_deny(policy, tool_name)
            if denied_by is not None:
                return Decision(
                    allowed=False,
                    reason="unverified_turn_deny",
                    guarded=True,
                    deciding_rule=denied_by,
                    block_message=(
                        f"BLOCKED by actor-gate: tool '{tool_name}' has an explicit deny rule "
                        "and cannot run on an unverified turn."
                    ),
                )
        return Decision(allowed=True, reason="unguarded_tool", guarded=False)

    if identity.source == "cron":
        if _matches_any(tool_name, policy.cron_allow):
            return Decision(allowed=True, reason="cron_allow", guarded=True)
        return Decision(
            allowed=False,
            reason="cron_denied",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: tool '{tool_name}' is not allowed for cron turns.",
        )

    if identity.source == "local_cli":
        if policy.allow_local_cli:
            return Decision(allowed=True, reason="local_cli_allow", guarded=True)
        return Decision(
            allowed=False,
            reason="local_cli_denied",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: tool '{tool_name}' is denied for local CLI turns.",
        )

    if identity.source == "automation":
        return Decision(
            allowed=False,
            reason="automation_denied",
            guarded=True,
            block_message=(
                f"BLOCKED by actor-gate: tool '{tool_name}' is denied for background automation turns "
                f"(origin={identity.turn_origin or 'unknown'})."
            ),
        )

    if identity.source == "worker":
        return Decision(
            allowed=False,
            reason="worker_denied",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: tool '{tool_name}' is denied for worker/kanban turns.",
        )

    if identity.source != "gateway" or not principals:
        return Decision(
            allowed=False,
            reason="unbound_actor",
            guarded=True,
            block_message=(
                f"BLOCKED by actor-gate: tool '{tool_name}' requires a verified sender identity "
                "(unbound or multi-sender turns are denied)."
            ),
        )

    # 4. Enforce chat ceiling upper bound BEFORE or INTERSECTED WITH actor allow.
    if ceiling_err is not None:
        return Decision(
            allowed=False,
            reason=ceiling_err,
            guarded=True,
            matched_rules=matched_names,
            block_message=(
                f"BLOCKED by actor-gate: chat ceilings are configured but chat_id is unavailable "
                f"for '{tool_name}' (fail-closed)."
            ),
        )

    for ceiling in allow_ceilings:
        if not _matches_any(tool_name, ceiling.allow):
            return Decision(
                allowed=False,
                reason="chat_ceiling_denied",
                guarded=True,
                deciding_rule=ceiling.name,
                matched_rules=matched_names,
                matched_ceilings=ceiling_names,
                block_message=(
                    f"BLOCKED by actor-gate: tool '{tool_name}' exceeds this chat's permission ceiling "
                    f"('{ceiling.name}')."
                ),
            )

    if not matched:
        return Decision(
            allowed=False,
            reason="no_matching_rule",
            guarded=True,
            matched_ceilings=ceiling_names,
            block_message=f"BLOCKED by actor-gate: caller is not authorized to use '{tool_name}'.",
        )

    for rule in matched:
        if _matches_any(tool_name, rule.allow):
            return Decision(
                allowed=True,
                reason="rule_allow",
                guarded=True,
                deciding_rule=rule.name,
                matched_rules=matched_names,
                matched_ceilings=ceiling_names,
            )

    return Decision(
        allowed=False,
        reason="default_deny",
        guarded=True,
        matched_rules=matched_names,
        matched_ceilings=ceiling_names,
        block_message=f"BLOCKED by actor-gate: caller is not authorized to use '{tool_name}'.",
    )
