"""Pure, strict policy parsing and evaluation for Actor Gate.

Design invariants:
- Fail closed on any schema, type, or unknown-field error.
- Never grant implicit owner access to empty/unbound identities.
- Only consult ``user_id_alt`` (e.g. Feishu ``union_id``) when ``actor_id`` is
  non-empty and equals the route ``user_id``, preventing cross-user privilege
  bleed in shared threads or queued/interrupted turns.
- Deny always overrides allow; unlisted guarded tools are denied by default.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DEFAULT_GUARDED_TOOLS: tuple[str, ...] = ("mcp__*",)
DEFAULT_AUDIT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_AUDIT_BACKUP_COUNT = 5

_KNOWN_POLICY_KEYS = frozenset(
    {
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
    }
)
_KNOWN_RULE_KEYS = frozenset({"name", "ids", "allow", "deny"})
_PLATFORM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class PolicyValidationError(ValueError):
    """Raised when policy configuration has invalid types, values, or unknown keys."""


@dataclass(frozen=True)
class ActorIdentity:
    """Trusted turn identity snapshot extracted from Hermes ContextVars."""

    source: str  # "gateway" | "cron" | "local_cli" | "unbound"
    platform: str = ""
    actor_id: str = ""
    user_id: str = ""
    user_id_alt: str = ""
    chat_type: str = ""

    def candidate_principals(self) -> tuple[str, ...]:
        """Return ``platform:id`` principals trusted for this turn's actor.

        ``user_id_alt`` belongs to the session route user rather than the turn
        actor. It is included ONLY when ``actor_id`` is non-empty and matches
        ``user_id`` exactly; otherwise a second speaker in a shared thread
        could inherit the original speaker's ``union_id``.
        """
        if self.source != "gateway":
            return ()
        platform = self.platform.strip().lower()
        actor = self.actor_id.strip()
        if not platform or not actor:
            return ()
        principals = [f"{platform}:{actor}"]
        alt = self.user_id_alt.strip()
        if alt and actor == self.user_id.strip() and alt != actor:
            principals.append(f"{platform}:{alt}")
        return tuple(principals)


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
class PolicyConfig:
    """Validated immutable policy configuration."""

    guarded_tools: tuple[str, ...]
    deny_tools: tuple[str, ...]
    cron_allow: tuple[str, ...]
    allow_local_cli: bool
    rules: tuple[ActorRule, ...]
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
    matched_rules: tuple[str, ...] = ()
    block_message: str = ""


def _require_bool(raw: Any, field: str) -> bool:
    if not isinstance(raw, bool):
        raise PolicyValidationError(f"'{field}' must be a boolean, got {type(raw).__name__}")
    return raw


def _require_int(raw: Any, field: str, *, minimum: int) -> int:
    # bool is a subclass of int in Python; reject it explicitly.
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise PolicyValidationError(f"'{field}' must be an integer, got {type(raw).__name__}")
    if raw < minimum:
        raise PolicyValidationError(f"'{field}' must be >= {minimum}, got {raw}")
    return raw


def _require_pattern_list(raw: Any, field: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise PolicyValidationError(f"'{field}' must be a list of tool patterns, got {type(raw).__name__}")
    patterns: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            raise PolicyValidationError(f"'{field}[{idx}]' must be a string, got {type(item).__name__}")
        cleaned = item.strip().lower()
        if not cleaned:
            raise PolicyValidationError(f"'{field}[{idx}]' must not be empty")
        if cleaned.startswith("@"):
            raise PolicyValidationError(
                f"'{field}[{idx}]' uses unsupported group alias {item!r}; list explicit tool names or globs"
            )
        patterns.append(cleaned)
    return tuple(patterns)


def _parse_principal_entry(raw: Any, field: str) -> tuple[str | None, str | None]:
    """Return ``(exact_principal, None)`` or ``(None, wildcard_platform)``."""
    if not isinstance(raw, str):
        raise PolicyValidationError(f"'{field}' must be a string, got {type(raw).__name__}")
    cleaned = raw.strip()
    if not cleaned or ":" not in cleaned:
        raise PolicyValidationError(
            f"'{field}' must use 'platform:id' format (e.g. 'feishu:ou_xxx'), got {raw!r}"
        )
    platform_raw, _, ident = cleaned.partition(":")
    platform = platform_raw.strip().lower()
    ident = ident.strip()
    if not _PLATFORM_RE.match(platform):
        raise PolicyValidationError(f"'{field}' has invalid platform {platform_raw!r}")
    if not ident:
        raise PolicyValidationError(f"'{field}' has empty id after ':'")
    if ident == "*":
        return None, platform
    if "*" in ident or "?" in ident or "[" in ident:
        raise PolicyValidationError(
            f"'{field}' only allows exact IDs or 'platform:*', not partial wildcard {ident!r}"
        )
    return f"{platform}:{ident}", None


def _parse_rule(raw: Any, index: int) -> ActorRule:
    prefix = f"rules[{index}]"
    if not isinstance(raw, Mapping):
        raise PolicyValidationError(f"'{prefix}' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - _KNOWN_RULE_KEYS)
    if unknown:
        raise PolicyValidationError(f"'{prefix}' has unknown key(s): {', '.join(unknown)}")

    raw_name = raw.get("name", f"rule-{index}")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise PolicyValidationError(f"'{prefix}.name' must be a non-empty string")
    name = raw_name.strip()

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


def parse_policy(raw: Any) -> PolicyConfig:
    """Strictly parse and validate a policy mapping.

    Raises :class:`PolicyValidationError` on any unknown key or invalid type so
    the caller fails closed rather than silently weakening enforcement.
    """
    if not isinstance(raw, Mapping):
        raise PolicyValidationError(f"Policy settings must be a mapping, got {type(raw).__name__}")

    unknown = sorted(set(raw.keys()) - _KNOWN_POLICY_KEYS)
    if unknown:
        raise PolicyValidationError(f"Unknown policy key(s): {', '.join(unknown)}")

    if "policy_file" in raw and not isinstance(raw["policy_file"], str):
        raise PolicyValidationError(
            f"'policy_file' must be a string, got {type(raw['policy_file']).__name__}"
        )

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
    rules = tuple(_parse_rule(item, idx) for idx, item in enumerate(raw_rules))

    audit = _require_bool(raw["audit"], "audit") if "audit" in raw else True
    audit_fail_closed = (
        _require_bool(raw["audit_fail_closed"], "audit_fail_closed")
        if "audit_fail_closed" in raw
        else False
    )
    audit_max_bytes = (
        _require_int(raw["audit_max_bytes"], "audit_max_bytes", minimum=1024)
        if "audit_max_bytes" in raw
        else DEFAULT_AUDIT_MAX_BYTES
    )
    audit_backup_count = (
        _require_int(raw["audit_backup_count"], "audit_backup_count", minimum=0)
        if "audit_backup_count" in raw
        else DEFAULT_AUDIT_BACKUP_COUNT
    )

    return PolicyConfig(
        guarded_tools=guarded_tools,
        deny_tools=deny_tools,
        cron_allow=cron_allow,
        allow_local_cli=allow_local_cli,
        rules=rules,
        audit=audit,
        audit_fail_closed=audit_fail_closed,
        audit_max_bytes=audit_max_bytes,
        audit_backup_count=audit_backup_count,
    )


def _matches_any(tool_name_lower: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(tool_name_lower, pat) for pat in patterns)


def evaluate(policy: PolicyConfig, identity: ActorIdentity, tool_name: str) -> Decision:
    """Evaluate whether *identity* may execute *tool_name* under *policy*."""
    normalized_tool = str(tool_name or "").strip().lower()
    if not normalized_tool:
        return Decision(
            allowed=False,
            reason="empty_tool_name",
            guarded=True,
            block_message="BLOCKED by actor-gate: empty tool name.",
        )

    # Global deny applies even if a tool is outside guarded_tools.
    if _matches_any(normalized_tool, policy.deny_tools):
        return Decision(
            allowed=False,
            reason="global_deny",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: tool '{tool_name}' is denied by global policy.",
        )

    if not _matches_any(normalized_tool, policy.guarded_tools):
        return Decision(allowed=True, reason="unguarded_tool", guarded=False)

    if identity.source == "cron":
        if _matches_any(normalized_tool, policy.cron_allow):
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

    if identity.source != "gateway":
        return Decision(
            allowed=False,
            reason="unbound_actor",
            guarded=True,
            block_message=(
                f"BLOCKED by actor-gate: tool '{tool_name}' requires a verified sender identity "
                "(unbound or multi-sender turns are denied)."
            ),
        )

    principals = identity.candidate_principals()
    if not principals:
        return Decision(
            allowed=False,
            reason="missing_actor_id",
            guarded=True,
            block_message=(
                f"BLOCKED by actor-gate: tool '{tool_name}' requires a verified sender identity "
                "(missing actor_id)."
            ),
        )

    matched = [rule for rule in policy.rules if rule.matches_principals(principals)]
    matched_names = tuple(rule.name for rule in matched)
    if not matched:
        return Decision(
            allowed=False,
            reason="no_matching_rule",
            guarded=True,
            block_message=f"BLOCKED by actor-gate: caller is not authorized to use '{tool_name}'.",
        )

    # Deny always overrides allow across all matching rules.
    for rule in matched:
        if _matches_any(normalized_tool, rule.deny):
            return Decision(
                allowed=False,
                reason="rule_deny",
                guarded=True,
                matched_rules=matched_names,
                block_message=f"BLOCKED by actor-gate: caller is denied access to '{tool_name}'.",
            )

    for rule in matched:
        if _matches_any(normalized_tool, rule.allow):
            return Decision(
                allowed=True,
                reason="rule_allow",
                guarded=True,
                matched_rules=matched_names,
            )

    return Decision(
        allowed=False,
        reason="default_deny",
        guarded=True,
        matched_rules=matched_names,
        block_message=f"BLOCKED by actor-gate: caller is not authorized to use '{tool_name}'.",
    )
