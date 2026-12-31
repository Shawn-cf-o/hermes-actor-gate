"""Comprehensive security and correctness tests for hermes-actor-gate."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from actor_gate import register
from actor_gate.audit import AuditLogger
from actor_gate.policy import (
    ActorIdentity,
    PolicyValidationError,
    evaluate,
    parse_policy,
)
from actor_gate.runtime import ActorGateRuntime, read_hermes_identity


def _base_settings(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "guarded_tools": [
            "mcp__*",
            "terminal",
            "execute_code",
            "process_manage",
            "write_file",
            "patch",
            "cronjob_manage",
            "delegate_task",
        ],
        "deny_tools": [],
        "cron_allow": ["mcp__tracker__create_issue"],
        "allow_local_cli": False,
        "rules": [
            {
                "name": "alice-admin",
                "ids": ["feishu:ou_alice", "feishu:on_alice_union"],
                "allow": ["mcp__tracker__*", "terminal"],
                "deny": ["mcp__tracker__delete_*"],
            },
            {
                "name": "feishu-readonly",
                "ids": ["feishu:*"],
                "allow": ["mcp__readonly__*"],
            },
            {
                "name": "blocked-bob",
                "ids": ["feishu:ou_bob"],
                "deny": ["*"],
            },
        ],
        "audit": True,
    }
    cfg.update(overrides)
    return cfg


def _make_runtime(
    settings: dict[str, Any],
    identity: ActorIdentity,
    tmp_path: Path,
) -> tuple[ActorGateRuntime, Path]:
    audit_path = tmp_path / "audit.jsonl"
    rt = ActorGateRuntime(
        settings_loader=lambda: settings,
        identity_reader=lambda: identity,
        audit_logger=AuditLogger(audit_path),
    )
    return rt, audit_path


# ---------------------------------------------------------------------------
# 1. Core actor identity & S1/S2 regression tests
# ---------------------------------------------------------------------------


def test_owner_turn_interrupted_by_guest_steer_clears_actor_and_blocks(tmp_path: Path) -> None:
    """S2 regression: when another sender steers an owner's turn, Hermes clears
    HERMES_SESSION_ACTOR_ID to '' while HERMES_SESSION_USER_ID still holds owner.
    Actor Gate MUST block guarded tools instead of falling back to USER_ID."""
    ident = ActorIdentity(
        source="unbound",
        platform="feishu",
        actor_id="",
        user_id="ou_alice",
        user_id_alt="on_alice_union",
        chat_type="group",
    )
    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    res = rt.pre_tool_call("mcp__tracker__list_issues", {"limit": 10})
    assert res is not None and res["action"] == "block"


def test_queued_guest_in_owner_shared_thread_cannot_borrow_owner_or_union_id(tmp_path: Path) -> None:
    """S2 regression: in a shared thread created by Alice, Bob's queued/interrupt
    message has ACTOR_ID=ou_bob while USER_ID=ou_alice and USER_ID_ALT=on_alice_union.
    Bob MUST NOT inherit Alice's open_id OR Alice's union_id."""
    ident = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="ou_bob",
        user_id="ou_alice",
        user_id_alt="on_alice_union",
        chat_type="group",
    )
    assert ident.candidate_principals() == ("feishu:ou_bob",)

    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"
    assert rt.pre_tool_call("terminal", {"command": "id"})["action"] == "block"
    # Bob also has an explicit deny rule that overrides feishu:* readonly allow.
    assert rt.pre_tool_call("mcp__readonly__query", {})["action"] == "block"


def test_union_id_allowed_only_when_actor_matches_route_user(tmp_path: Path) -> None:
    """When Feishu tenant user_id is enabled, actor_id changes from ou_alice to u_alice.
    If actor_id == user_id, user_id_alt (on_alice_union) IS trusted and matches."""
    ident = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="u_alice_tenant",
        user_id="u_alice_tenant",
        user_id_alt="on_alice_union",
        chat_type="dm",
    )
    assert ident.candidate_principals() == ("feishu:u_alice_tenant", "feishu:on_alice_union")

    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {}) is None
    # Explicit rule deny beats rule allow.
    res = rt.pre_tool_call("mcp__tracker__delete_issue", {"id": "1"})
    assert res is not None and res["action"] == "block"


def test_unbound_gateway_tasks_like_bg_and_kanban_are_blocked(tmp_path: Path) -> None:
    """S1 regression: /bg, kanban workers, and unbound gateway tasks have empty
    platform/actor inside an engaged gateway process. Even with allow_local_cli=True,
    they MUST NOT be treated as local CLI or implicit owner."""
    rt, _ = _make_runtime(
        _base_settings(allow_local_cli=True),
        ActorIdentity(source="unbound", platform="", actor_id=""),
        tmp_path,
    )
    for tool in ("mcp__tracker__list_issues", "terminal", "execute_code"):
        res = rt.pre_tool_call(tool, {})
        assert res is not None and res["action"] == "block"


def test_read_hermes_identity_distinguishes_engaged_gateway_from_local_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate Hermes gateway.session_context to verify /bg vs true local CLI."""
    state: dict[str, Any] = {"engaged": True, "bound": {}, "env": {}}

    fake_pkg = types.ModuleType("gateway")
    fake_mod = types.ModuleType("gateway.session_context")
    fake_mod.session_context_engaged = lambda: state["engaged"]
    fake_mod.bound_session_env = lambda name: state["bound"].get(name, "")
    fake_mod.get_session_env = lambda name, default="": state["bound"].get(
        name, state["env"].get(name, default)
    )
    monkeypatch.setitem(sys.modules, "gateway", fake_pkg)
    monkeypatch.setitem(sys.modules, "gateway.session_context", fake_mod)

    # 1. Gateway engaged + empty bound vars (/bg, kanban) -> unbound (even if os.environ had leftovers)
    state["engaged"] = True
    state["bound"] = {}
    state["env"] = {"HERMES_SESSION_ACTOR_ID": "ou_alice", "HERMES_SESSION_PLATFORM": "feishu"}
    assert read_hermes_identity().source == "unbound"

    # 2. Gateway engaged + cron bound -> cron
    state["bound"] = {"HERMES_CRON_SESSION": "1"}
    assert read_hermes_identity().source == "cron"

    # 3. Gateway engaged + platform & actor -> gateway
    state["bound"] = {
        "HERMES_SESSION_PLATFORM": "feishu",
        "HERMES_SESSION_ACTOR_ID": "ou_alice",
        "HERMES_SESSION_USER_ID": "ou_alice",
        "HERMES_SESSION_USER_ID_ALT": "on_alice_union",
    }
    ident = read_hermes_identity()
    assert ident.source == "gateway"
    assert ident.candidate_principals() == ("feishu:ou_alice", "feishu:on_alice_union")

    # 4. Gateway engaged + guest steered (ACTOR_ID cleared to "") -> unbound
    state["bound"] = {
        "HERMES_SESSION_PLATFORM": "feishu",
        "HERMES_SESSION_ACTOR_ID": "",
        "HERMES_SESSION_USER_ID": "ou_alice",
        "HERMES_SESSION_USER_ID_ALT": "on_alice_union",
    }
    assert read_hermes_identity().source == "unbound"

    # 5. Not engaged (standalone local CLI) + no platform/actor -> local_cli
    state["engaged"] = False
    state["bound"] = {}
    state["env"] = {}
    assert read_hermes_identity().source == "local_cli"


# ---------------------------------------------------------------------------
# 2. Cron, local CLI, MCP double-underscore names, and unguarded tools
# ---------------------------------------------------------------------------


def test_cron_explicit_allowlist_and_default_deny(tmp_path: Path) -> None:
    rt, _ = _make_runtime(_base_settings(), ActorIdentity(source="cron"), tmp_path)
    assert rt.pre_tool_call("mcp__tracker__create_issue", {}) is None
    assert rt.pre_tool_call("mcp__tracker__delete_issue", {})["action"] == "block"
    assert rt.pre_tool_call("terminal", {})["action"] == "block"


def test_local_cli_denied_by_default_and_allowed_when_opted_in(tmp_path: Path) -> None:
    rt_denied, _ = _make_runtime(_base_settings(allow_local_cli=False), ActorIdentity(source="local_cli"), tmp_path)
    assert rt_denied.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    rt_allowed, _ = _make_runtime(_base_settings(allow_local_cli=True), ActorIdentity(source="local_cli"), tmp_path)
    assert rt_allowed.pre_tool_call("mcp__tracker__list_issues", {}) is None


def test_real_hermes_double_underscore_mcp_tool_names_and_case_insensitivity(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_charlie", user_id="ou_charlie")
    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    # Matches feishu:* -> mcp__readonly__*
    assert rt.pre_tool_call("mcp__readonly__p4_query", {}) is None
    assert rt.pre_tool_call("MCP__READONLY__GITLAB_SEARCH", {}) is None
    # Unlisted MCP server is denied by default
    assert rt.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"
    # Unguarded benign tool passes
    assert rt.pre_tool_call("web_search", {"query": "hello"}) is None


def test_global_deny_blocks_even_allowed_actors_and_unguarded_tools(tmp_path: Path) -> None:
    settings = _base_settings(deny_tools=["mcp__tracker__delete_*", "web_search"])
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    rt, _ = _make_runtime(settings, ident, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__delete_issue", {})["action"] == "block"
    assert rt.pre_tool_call("web_search", {})["action"] == "block"


# ---------------------------------------------------------------------------
# 3. Strict config validation (H1 regressions) — all fail closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_settings",
    [
        {"unknown_key": True},
        {"allow_local_cli": "false"},  # string bool MUST fail closed
        {"audit": "true"},
        {"deny_tools": {"mcp__*": True}},  # mapping instead of list
        {"guarded_tools": []},  # empty guarded_tools
        {"guarded_tools": ["@mcp"]},  # unsupported group alias
        {"audit_max_bytes": True},  # bool masquerading as int
        {"audit_max_bytes": 10},  # below minimum
        {"rules": [{"ids": ["ou_no_platform"], "allow": ["mcp__*"]}]},  # missing platform prefix
        {"rules": [{"ids": ["feishu:ou_*"], "allow": ["mcp__*"]}]},  # partial id wildcard
        {"rules": [{"ids": ["feishu:ou_a"], "allow": ["mcp__*"], "extra": 1}]},  # unknown rule key
        {"rules": [{"ids": ["feishu:ou_a"]}]},  # neither allow nor deny
    ],
)
def test_invalid_policy_rejected_strictly(bad_settings: dict[str, Any]) -> None:
    with pytest.raises(PolicyValidationError):
        parse_policy(bad_settings)


def test_corrupt_settings_or_loader_exception_fails_closed(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")

    # 1. Invalid schema in settings
    rt_bad, _ = _make_runtime({"allow_local_cli": "false"}, ident, tmp_path)
    res = rt_bad.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"

    # 2. Settings loader raises exception
    def _boom() -> dict[str, Any]:
        raise RuntimeError("disk error")

    rt_err = ActorGateRuntime(
        settings_loader=_boom,
        identity_reader=lambda: ident,
        audit_logger=AuditLogger(tmp_path / "err_audit.jsonl"),
    )
    res2 = rt_err.pre_tool_call("mcp__tracker__list_issues", {})
    assert res2 is not None and res2["action"] == "block"

    # 3. Identity reader raises exception
    rt_id_err = ActorGateRuntime(
        settings_loader=lambda: _base_settings(),
        identity_reader=lambda: (_ for _ in ()).throw(RuntimeError("ctx error")),
        audit_logger=AuditLogger(tmp_path / "id_err_audit.jsonl"),
    )
    res3 = rt_id_err.pre_tool_call("mcp__tracker__list_issues", {})
    assert res3 is not None and res3["action"] == "block"


def test_policy_file_hot_reload_and_corruption_fails_closed(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(_base_settings()), encoding="utf-8")

    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    rt, _ = _make_runtime({"policy_file": str(policy_path)}, ident, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {}) is None

    # Corrupt the file -> MUST fail closed immediately instead of keeping stale cache
    policy_path.write_text("{not valid json", encoding="utf-8")
    res = rt.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"

    # Relative policy_file path -> rejected fail-closed
    rt_rel, _ = _make_runtime({"policy_file": "relative/policy.json"}, ident, tmp_path)
    assert rt_rel.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"


# ---------------------------------------------------------------------------
# 4. Audit log: records both allow & block, never logs args, rotates cleanly
# ---------------------------------------------------------------------------


def test_audit_records_allow_and_block_without_arguments(tmp_path: Path) -> None:
    ident = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="ou_alice",
        user_id="ou_alice",
        chat_type="group",
    )
    rt, audit_path = _make_runtime(_base_settings(), ident, tmp_path)

    assert rt.pre_tool_call("mcp__tracker__list_issues", {"secret_key": "SUPER_SECRET_VALUE"}) is None
    assert rt.pre_tool_call("mcp__tracker__delete_issue", {"token": "ANOTHER_SECRET"})["action"] == "block"

    raw_text = audit_path.read_text(encoding="utf-8")
    assert "SUPER_SECRET_VALUE" not in raw_text
    assert "secret_key" not in raw_text
    assert "ANOTHER_SECRET" not in raw_text

    records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    assert len(records) == 2
    assert records[0]["decision"] == "allow"
    assert records[0]["tool"] == "mcp__tracker__list_issues"
    assert records[0]["actor_id"] == "ou_alice"
    assert records[1]["decision"] == "block"
    assert records[1]["reason"] == "rule_deny"


def test_audit_rotation_and_fail_closed_option(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    settings = _base_settings(audit_max_bytes=1024, audit_backup_count=2)
    rt, audit_path = _make_runtime(settings, ident, tmp_path)

    for _ in range(30):
        assert rt.pre_tool_call("mcp__tracker__list_issues", {}) is None

    assert audit_path.exists()
    assert Path(f"{audit_path}.1").exists()

    # Point audit path at a directory to force write failure with audit_fail_closed=True
    bad_dir = tmp_path / "dir_as_file"
    bad_dir.mkdir()
    rt_fail = ActorGateRuntime(
        settings_loader=lambda: _base_settings(audit_fail_closed=True),
        identity_reader=lambda: ident,
        audit_logger=AuditLogger(bad_dir),
    )
    res = rt_fail.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"


# ---------------------------------------------------------------------------
# 5. Plugin registration smoke test
# ---------------------------------------------------------------------------


def test_register_hooks_only_pre_tool_call(tmp_path: Path) -> None:
    registered: list[tuple[str, Any]] = []

    class FakeCtx:
        plugin_id = "actor-gate"

        def data_dir(self) -> Path:
            return tmp_path

        def get_config(self, key: str, default: Any = None) -> Any:
            return _base_settings().get(key, default)

        def register_hook(self, name: str, fn: Any) -> None:
            registered.append((name, fn))

    register(FakeCtx())
    assert [name for name, _ in registered] == ["pre_tool_call"]
