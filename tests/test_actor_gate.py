"""Comprehensive security, concurrency, and Hermes-integration tests for hermes-actor-gate v0.2.1."""

from __future__ import annotations

import json
import os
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
from actor_gate.runtime import (
    ActorGateRuntime,
    _extract_plugin_settings_strict,
    read_hermes_identity,
)


def _base_settings(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "guarded_tools": ["*"],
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
    settings: Any,
    identity: ActorIdentity,
    tmp_path: Path,
) -> tuple[ActorGateRuntime, Path]:
    audit_path = tmp_path / f"audit.{os.getpid()}.jsonl"
    rt = ActorGateRuntime(
        settings_loader=lambda: settings,
        identity_reader=lambda: identity,
        audit_logger=AuditLogger(audit_path),
    )
    return rt, audit_path


# ---------------------------------------------------------------------------
# 1. P0-01: register() never throws or does blocking policy I/O
# ---------------------------------------------------------------------------


def test_register_never_raises_even_with_missing_or_corrupt_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-01 regression: register() must not read policy files or crash on startup."""
    registered: list[tuple[str, Any]] = []

    class FakeCtx:
        plugin_id = "actor-gate"

        def data_dir(self) -> Path:
            return tmp_path

        def register_hook(self, name: str, fn: Any) -> None:
            registered.append((name, fn))

    # Even if ConfigStore raises on read, register() still succeeds and installs the fail-closed hook.
    fake_store_mod = types.ModuleType("hermes_cli.config_store")

    class _OnReadError:
        RAISE = "raise"

    class _BoomStore:
        @classmethod
        def active(cls) -> "_BoomStore":
            return cls()

        def read(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("config.yaml unreadable")

    fake_store_mod.ConfigStore = _BoomStore
    fake_store_mod.OnReadError = _OnReadError
    monkeypatch.setitem(sys.modules, "hermes_cli.config_store", fake_store_mod)

    register(FakeCtx())
    assert [name for name, _ in registered] == ["pre_tool_call"]

    hook_fn = registered[0][1]
    res = hook_fn("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"


# ---------------------------------------------------------------------------
# 2. P0-02: Strict config extraction rejects FailedConfigRead, empty, null, bad shapes
# ---------------------------------------------------------------------------


def test_extract_plugin_settings_rejects_failed_config_read(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_err_mod = types.ModuleType("hermes_cli.config_read_errors")

    class FailedConfigRead(dict):
        pass

    fake_err_mod.FailedConfigRead = FailedConfigRead
    monkeypatch.setitem(sys.modules, "hermes_cli.config_read_errors", fake_err_mod)

    fcr = FailedConfigRead({"plugins": {"entries": {"actor-gate": {"settings": _base_settings()}}}})
    with pytest.raises(PolicyValidationError, match="FailedConfigRead"):
        _extract_plugin_settings_strict(fcr, "actor-gate")


@pytest.mark.parametrize(
    "bad_config",
    [
        {},
        {"plugins": None},
        {"plugins": []},
        {"plugins": {"entries": "bad"}},
        {"plugins": {"entries": {}}},
        {"plugins": {"entries": {"actor-gate": None}}},
        {"plugins": {"entries": {"actor-gate": {}}}},
        {"plugins": {"entries": {"actor-gate": {"settings": None}}}},
        {"plugins": {"entries": {"actor-gate": {"settings": []}}}},
    ],
)
def test_extract_plugin_settings_rejects_missing_or_malformed_structure(bad_config: dict[str, Any]) -> None:
    with pytest.raises(PolicyValidationError):
        _extract_plugin_settings_strict(bad_config, "actor-gate")


def test_empty_settings_dict_fails_closed_for_all_tools(tmp_path: Path) -> None:
    """P0-02 regression: empty {} settings must NOT silently fall back to only guarding mcp__*."""
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    rt, _ = _make_runtime({}, ident, tmp_path)
    assert rt.pre_tool_call("terminal", {})["action"] == "block"
    assert rt.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"


# ---------------------------------------------------------------------------
# 3. P1-01 & P1-02: Identity, automation wakes, workers, ImportError, env leakage
# ---------------------------------------------------------------------------


def test_owner_turn_interrupted_by_guest_steer_blocks(tmp_path: Path) -> None:
    ident = ActorIdentity(
        source="unbound",
        platform="feishu",
        actor_id="",
        user_id="ou_alice",
        user_id_alt="on_alice_union",
        chat_type="group",
    )
    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"


def test_queued_guest_cannot_borrow_owner_or_union_id(tmp_path: Path) -> None:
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
    assert rt.pre_tool_call("mcp__readonly__query", {})["action"] == "block"


def test_union_id_only_accepted_when_exact_raw_actor_equals_user(tmp_path: Path) -> None:
    # Exact match -> union_id trusted
    ok = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="u_alice_tenant",
        user_id="u_alice_tenant",
        user_id_alt="on_alice_union",
        chat_type="dm",
    )
    assert ok.candidate_principals() == ("feishu:u_alice_tenant", "feishu:on_alice_union")
    rt, _ = _make_runtime(_base_settings(), ok, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {}) is None
    assert rt.pre_tool_call("mcp__tracker__delete_issue", {})["action"] == "block"

    # Surrounding whitespace difference -> NOT equal, rejected
    padded = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="u_alice_tenant",
        user_id=" u_alice_tenant ",
        user_id_alt="on_alice_union",
    )
    assert padded.candidate_principals() == ("feishu:u_alice_tenant",)


def test_automation_turn_origins_never_inherit_human_permissions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-01 regression: process_notification, delegation_result, kanban_wake must be blocked."""
    state: dict[str, Any] = {
        "engaged": True,
        "origin": "delegation_result",
        "bound": {
            "HERMES_SESSION_PLATFORM": "feishu",
            "HERMES_SESSION_ACTOR_ID": "ou_alice",
            "HERMES_SESSION_USER_ID": "ou_alice",
            "HERMES_SESSION_USER_ID_ALT": "on_alice_union",
        },
    }
    fake_pkg = types.ModuleType("gateway")
    fake_mod = types.ModuleType("gateway.session_context")
    fake_mod.session_context_engaged = lambda: state["engaged"]
    fake_mod.bound_session_env = lambda name: state["bound"].get(name, "")
    fake_mod.get_session_env = lambda name, default="": state["bound"].get(name, default)
    fake_mod.bound_turn_origin = lambda: state["origin"]
    monkeypatch.setitem(sys.modules, "gateway", fake_pkg)
    monkeypatch.setitem(sys.modules, "gateway.session_context", fake_mod)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    for origin in ("process_notification", "delegation_result", "kanban_wake"):
        state["origin"] = origin
        ident = read_hermes_identity()
        assert ident.source == "automation"
        assert ident.turn_origin == origin
        rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
        res = rt.pre_tool_call("mcp__tracker__list_issues", {})
        assert res is not None and res["action"] == "block"


def test_import_error_and_env_leftovers_never_forge_human_or_cron(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-02 regression: ImportError must fail closed even when os.environ has spoofed vars."""
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "feishu")
    monkeypatch.setenv("HERMES_SESSION_ACTOR_ID", "ou_alice")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setitem(sys.modules, "gateway", None)
    monkeypatch.setitem(sys.modules, "gateway.session_context", None)

    ident = read_hermes_identity()
    assert ident.source == "unbound"


def test_non_engaged_env_and_kanban_worker_classification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-02 regression: non-engaged process env never becomes gateway; kanban/worker never becomes local_cli."""
    state: dict[str, Any] = {"engaged": False, "env": {}}

    fake_pkg = types.ModuleType("gateway")
    fake_mod = types.ModuleType("gateway.session_context")
    fake_mod.session_context_engaged = lambda: state["engaged"]
    fake_mod.bound_session_env = lambda name: ""
    fake_mod.get_session_env = lambda name, default="": state["env"].get(name, default)
    fake_mod.bound_turn_origin = lambda: None
    monkeypatch.setitem(sys.modules, "gateway", fake_pkg)
    monkeypatch.setitem(sys.modules, "gateway.session_context", fake_mod)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    # 1. Non-engaged with env platform+actor -> MUST be unbound (not gateway!)
    state["env"] = {"HERMES_SESSION_PLATFORM": "feishu", "HERMES_SESSION_ACTOR_ID": "ou_alice"}
    assert read_hermes_identity().source == "unbound"

    # 2. Non-engaged with HERMES_SESSION_SOURCE=kanban -> worker (not local_cli!)
    state["env"] = {"HERMES_SESSION_SOURCE": "kanban"}
    ident_k = read_hermes_identity()
    assert ident_k.source == "worker"
    rt, _ = _make_runtime(_base_settings(allow_local_cli=True), ident_k, tmp_path)
    assert rt.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    # 3. HERMES_KANBAN_TASK env set -> worker even when clean
    state["env"] = {}
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-123")
    assert read_hermes_identity().source == "worker"
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    # 4. Clean non-engaged standalone CLI -> local_cli
    assert read_hermes_identity().source == "local_cli"


# ---------------------------------------------------------------------------
# 4. P1-03: External policy_file — fresh read, symlink rejection, no inline mix, strict JSON
# ---------------------------------------------------------------------------


def test_policy_file_fresh_read_even_on_same_size_same_mtime(tmp_path: Path) -> None:
    """P1-03 regression: equal-length edits with identical mtime must take effect immediately."""
    policy_path = tmp_path / "policy.json"
    p1 = _base_settings(cron_allow=["mcp__tracker__tool_a"])
    p2 = _base_settings(cron_allow=["mcp__tracker__tool_b"])
    s1 = json.dumps(p1)
    s2 = json.dumps(p2)
    assert len(s1) == len(s2)

    policy_path.write_text(s1, encoding="utf-8")
    st1 = policy_path.stat()

    rt, _ = _make_runtime({"policy_file": str(policy_path)}, ActorIdentity(source="cron"), tmp_path)
    assert rt.pre_tool_call("mcp__tracker__tool_a", {}) is None
    assert rt.pre_tool_call("mcp__tracker__tool_b", {})["action"] == "block"

    # Overwrite with equal length and restore original mtime
    policy_path.write_text(s2, encoding="utf-8")
    os.utime(policy_path, ns=(st1.st_atime_ns, st1.st_mtime_ns))

    assert rt.pre_tool_call("mcp__tracker__tool_a", {})["action"] == "block"
    assert rt.pre_tool_call("mcp__tracker__tool_b", {}) is None


def test_policy_file_rejects_inline_mixing_duplicate_keys_nan_and_symlinks(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(_base_settings()), encoding="utf-8")

    # 1. Mixing policy_file with inline keys -> fail closed
    rt_mix, _ = _make_runtime(
        {"policy_file": str(policy_path), "deny_tools": ["terminal"]}, ident, tmp_path
    )
    assert rt_mix.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    # 2. Duplicate JSON keys -> fail closed
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"guarded_tools": ["*"], "guarded_tools": ["mcp__*"]}', encoding="utf-8")
    rt_dup, _ = _make_runtime({"policy_file": str(dup_path)}, ident, tmp_path)
    assert rt_dup.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    # 3. Non-standard JSON constant (NaN) -> fail closed
    nan_path = tmp_path / "nan.json"
    nan_path.write_text('{"guarded_tools": ["*"], "audit_max_bytes": NaN}', encoding="utf-8")
    rt_nan, _ = _make_runtime({"policy_file": str(nan_path)}, ident, tmp_path)
    assert rt_nan.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    # 4. Symlink rejection (when OS permits symlink creation)
    link_path = tmp_path / "policy-link.json"
    try:
        link_path.symlink_to(policy_path)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    rt_link, _ = _make_runtime({"policy_file": str(link_path)}, ident, tmp_path)
    assert rt_link.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"


# ---------------------------------------------------------------------------
# 5. P1-04, P2-01, P2-02, P2-04, P2-05, P3: Strict matching, re-check, audit
# ---------------------------------------------------------------------------


def test_per_rule_deny_blocks_even_tools_outside_guarded_tools(tmp_path: Path) -> None:
    """P1-04 regression: a user's deny: ['*'] blocks unguarded tools too."""
    settings = _base_settings(guarded_tools=["mcp__*"])
    bob = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_bob", user_id="ou_bob")
    rt, _ = _make_runtime(settings, bob, tmp_path)
    assert rt.pre_tool_call("web_search", {})["action"] == "block"


def test_case_sensitive_tool_matching_and_non_string_tool_rejection(tmp_path: Path) -> None:
    """P2-01 & P2-02 regressions."""
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_charlie", user_id="ou_charlie")
    rt, _ = _make_runtime(_base_settings(), ident, tmp_path)
    assert rt.pre_tool_call("mcp__readonly__p4_query", {}) is None
    # Case mismatch MUST NOT accidentally match
    assert rt.pre_tool_call("MCP__READONLY__p4_query", {})["action"] == "block"
    # Non-string / padded / empty tool names MUST be blocked
    assert rt.pre_tool_call(None, {})["action"] == "block"
    assert rt.pre_tool_call(123, {})["action"] == "block"
    assert rt.pre_tool_call(" mcp__readonly__p4_query", {})["action"] == "block"


def test_identity_changed_mid_evaluation_fails_closed(tmp_path: Path) -> None:
    """P2-05 regression: if identity changes (e.g. steer clears actor) before allow returns, block."""
    calls = [
        ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice"),
        ActorIdentity(source="unbound", platform="feishu", actor_id="", user_id="ou_alice"),
    ]
    idx = {"i": 0}

    def _reader() -> ActorIdentity:
        val = calls[min(idx["i"], len(calls) - 1)]
        idx["i"] += 1
        return val

    rt = ActorGateRuntime(
        settings_loader=_base_settings,
        identity_reader=_reader,
        audit_logger=AuditLogger(tmp_path / "recheck.jsonl"),
    )
    res = rt.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"


@pytest.mark.parametrize(
    "bad_settings",
    [
        {},
        {"unknown_key": True},
        {"allow_local_cli": "false"},
        {"audit": False, "audit_fail_closed": True},  # contradictory
        {"audit_max_bytes": 1000 * 1024 * 1024},  # above cap
        {"audit_backup_count": 999},  # above cap
        {"rules": [{"name": "dup", "ids": ["feishu:ou_1"], "allow": ["a"]}, {"name": "dup", "ids": ["feishu:ou_2"], "allow": ["b"]}]},
        {"rules": [{"ids": ["feishu:ou_1\n"], "allow": ["a"]}]},  # control char in id
        {"guarded_tools": [" mcp__*"]},  # whitespace in pattern
    ],
)
def test_strict_policy_validation_rejects_all_bad_configs(bad_settings: dict[str, Any]) -> None:
    with pytest.raises(PolicyValidationError):
        parse_policy(bad_settings)


def test_audit_records_allow_and_block_per_pid_and_never_logs_args(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")
    rt, audit_path = _make_runtime(_base_settings(), ident, tmp_path)

    assert rt.pre_tool_call("mcp__tracker__list_issues", {"secret_key": "TOP_SECRET"}) is None
    assert rt.pre_tool_call("mcp__tracker__delete_issue", {"token": "ANOTHER_SECRET"})["action"] == "block"

    raw = audit_path.read_text(encoding="utf-8")
    assert "TOP_SECRET" not in raw
    assert "secret_key" not in raw
    assert "ANOTHER_SECRET" not in raw

    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["auth_decision"] == "allow"
    assert rows[0]["deciding_rule"] == "alice-admin"
    assert rows[1]["auth_decision"] == "block"
    assert rows[1]["reason"] == "rule_deny"
    assert rows[1]["deciding_rule"] == "alice-admin"


def test_audit_fail_closed_blocks_when_logger_unavailable_or_write_fails(tmp_path: Path) -> None:
    ident = ActorIdentity(source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice")

    # Logger unavailable
    rt_none = ActorGateRuntime(
        settings_loader=lambda: _base_settings(audit_fail_closed=True),
        identity_reader=lambda: ident,
        audit_logger=None,
    )
    assert rt_none.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"

    # Write failure (directory path)
    bad_dir = tmp_path / "dir_as_file"
    bad_dir.mkdir()
    rt_err = ActorGateRuntime(
        settings_loader=lambda: _base_settings(audit_fail_closed=True),
        identity_reader=lambda: ident,
        audit_logger=AuditLogger(bad_dir),
    )
    assert rt_err.pre_tool_call("mcp__tracker__list_issues", {})["action"] == "block"


# ---------------------------------------------------------------------------
# 6. v0.2.0 Per-Chat Ceilings (effective permission = actor INTERSECT chat)
# ---------------------------------------------------------------------------


def test_chat_ceiling_caps_admin_without_widening_guest(tmp_path: Path) -> None:
    """In a restricted dev group, even an admin is capped by the chat's ceiling,
    while a guest still cannot exceed their own actor rules."""
    settings = _base_settings(
        chat_ceilings=[
            {
                "name": "dev-tech-group",
                "chats": ["feishu:oc_dev_group"],
                "allow": ["mcp__tracker__get_issue", "mcp__readonly__*"],
            },
            {
                "name": "broadcast-only-group",
                "chats": ["feishu:oc_broadcast"],
                "allow": [],
            },
            {
                "name": "ops-home-group",
                "chats": ["feishu:oc_ops_home"],
                "allow": ["*"],
            },
            {
                "name": "unknown-groups-default-zero",
                "chats": ["feishu:group:*"],
                "allow": [],
            },
        ]
    )

    # 1. Admin in dev-tech-group -> get_issue allowed, create_issue & terminal BLOCKED by ceiling
    alice_in_dev = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_dev_group", chat_type="group",
    )
    rt1, audit1 = _make_runtime(settings, alice_in_dev, tmp_path)
    assert rt1.pre_tool_call("mcp__tracker__get_issue", {}) is None
    res = rt1.pre_tool_call("mcp__tracker__create_issue", {})
    assert res is not None and res["action"] == "block" and "dev-tech-group" in res["message"]
    assert rt1.pre_tool_call("terminal", {})["action"] == "block"
    rows = [json.loads(l) for l in audit1.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows[0]["chat_id"] == "oc_dev_group"
    assert rows[1]["reason"] == "chat_ceiling_denied"

    # 2. Guest in dev-tech-group -> chat allows get_issue, BUT guest actor rule does NOT allow tracker -> BLOCKED!
    charlie_in_dev = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_charlie", user_id="ou_charlie",
        chat_id="oc_dev_group", chat_type="group",
    )
    rt2, _ = _make_runtime(settings, charlie_in_dev, tmp_path)
    assert rt2.pre_tool_call("mcp__readonly__p4_query", {}) is None
    assert rt2.pre_tool_call("mcp__tracker__get_issue", {})["action"] == "block"

    # 3. Admin in broadcast-only group (allow: []) -> ZERO guarded tools allowed
    alice_in_bc = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_broadcast", chat_type="group",
    )
    rt3, _ = _make_runtime(settings, alice_in_bc, tmp_path)
    assert rt3.pre_tool_call("mcp__tracker__get_issue", {})["action"] == "block"

    # 4. Admin in ops-home-group -> exact ceiling allow: ["*"] overrides feishu:group:* default zero!
    alice_in_home = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_ops_home", chat_type="group",
    )
    rt4, _ = _make_runtime(settings, alice_in_home, tmp_path)
    assert rt4.pre_tool_call("mcp__tracker__create_issue", {}) is None
    assert rt4.pre_tool_call("terminal", {}) is None
    # Actor's own deny still holds!
    assert rt4.pre_tool_call("mcp__tracker__delete_issue", {})["action"] == "block"

    # 5. Admin accidentally pulled into an unknown group -> hits feishu:group:* (allow: []) -> BLOCKED!
    alice_in_unknown = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_stranger_group", chat_type="group",
    )
    rt5, _ = _make_runtime(settings, alice_in_unknown, tmp_path)
    assert rt5.pre_tool_call("mcp__tracker__get_issue", {})["action"] == "block"

    # 6. Admin in DM -> does NOT match feishu:group:* -> full admin permissions
    alice_in_dm = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_dm_alice", chat_type="dm",
    )
    rt6, _ = _make_runtime(settings, alice_in_dm, tmp_path)
    assert rt6.pre_tool_call("mcp__tracker__create_issue", {}) is None


def test_chat_ceiling_missing_chat_id_fails_closed(tmp_path: Path) -> None:
    settings = _base_settings(
        chat_ceilings=[{"name": "cap", "chats": ["feishu:group:*"], "allow": ["*"]}]
    )
    ident = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="", chat_type="group",
    )
    rt, _ = _make_runtime(settings, ident, tmp_path)
    res = rt.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"


@pytest.mark.parametrize(
    "bad_ceilings",
    [
        "not-a-list",
        [{"name": "bad", "chats": []}],
        [{"name": "bad", "chats": ["oc_missing_platform"], "allow": ["*"]}],
        [{"name": "bad", "chats": ["feishu:oc_*"], "allow": ["*"]}],
        [{"name": "bad", "chats": ["feishu:oc_1"], "allow": ["*"], "extra": 1}],
        # P1-1 regressions: invisible chars, wrong prefixes, non-oc Feishu IDs, newlines
        [{"name": "bad", "chats": ["feishu:oc_1\u200b"], "allow": []}],
        [{"name": "bad", "chats": ["feishu:group:oc_1"], "allow": []}],
        [{"name": "bad", "chats": ["feishu:ou_123"], "allow": []}],
        [{"name": "bad", "chats": ["feishu:OC_123"], "allow": []}],
        [{"name": "bad", "chats": ["feishu:oc_1:omt_1"], "allow": []}],
        [{"name": "bad", "chats": ["telegram:group:123"], "allow": []}],
        [{"name": "bad", "chats": ["feishu\n:oc_1"], "allow": []}],
        [{"name": "bad\nname", "chats": ["feishu:oc_1"], "allow": []}],
        [
            {"name": "dup", "chats": ["feishu:oc_1"], "allow": ["*"]},
            {"name": "dup", "chats": ["feishu:oc_2"], "allow": ["*"]},
        ],
    ],
)
def test_chat_ceilings_strict_validation(bad_ceilings: Any) -> None:
    with pytest.raises(PolicyValidationError):
        parse_policy(_base_settings(chat_ceilings=bad_ceilings))


def test_read_hermes_identity_extracts_chat_id_chat_type_and_empty_requester(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wiring test: read_hermes_identity reads CHAT_ID/CHAT_TYPE and classifies empty turn_requester."""
    state: dict[str, Any] = {
        "requester": "ou_alice",
        "bound": {
            "HERMES_SESSION_PLATFORM": "feishu",
            "HERMES_SESSION_ACTOR_ID": "ou_alice",
            "HERMES_SESSION_USER_ID": "ou_alice",
            "HERMES_SESSION_USER_ID_ALT": "on_alice_union",
            "HERMES_SESSION_CHAT_ID": "oc_dev_group_1",
            "HERMES_SESSION_CHAT_TYPE": "group",
        },
    }
    fake_pkg = types.ModuleType("gateway")
    fake_mod = types.ModuleType("gateway.session_context")
    fake_mod.session_context_engaged = lambda: True
    fake_mod.bound_session_env = lambda name: state["bound"].get(name, "")
    fake_mod.get_session_env = lambda name, default="": state["bound"].get(name, default)
    fake_mod.bound_turn_origin = lambda: None
    fake_mod.turn_requester = lambda: state["requester"]
    monkeypatch.setitem(sys.modules, "gateway", fake_pkg)
    monkeypatch.setitem(sys.modules, "gateway.session_context", fake_mod)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    ident = read_hermes_identity()
    assert ident.source == "gateway"
    assert ident.chat_id == "oc_dev_group_1"
    assert ident.chat_type == "group"
    assert ident.is_group_chat() is True

    # P1-2: empty turn_requester() -> automation (e.g. /goal or /loop unattended turns)
    state["requester"] = ""
    auto_ident = read_hermes_identity()
    assert auto_ident.source == "automation"
    assert auto_ident.turn_origin == "empty_turn_requester"


def test_empty_or_forum_chat_type_fails_closed_into_group_wildcard() -> None:
    """P2-1 regression: empty or forum chat_type must match platform:group:*, while dm does not."""
    pol = parse_policy(
        _base_settings(
            chat_ceilings=[
                {"name": "default-groups-zero", "chats": ["feishu:group:*"], "allow": []},
            ]
        )
    )
    for ct in ("", "forum", "group", "supergroup"):
        ident = ActorIdentity(
            source="gateway",
            platform="feishu",
            actor_id="ou_alice",
            user_id="ou_alice",
            chat_id="oc_unknown_1",
            chat_type=ct,
        )
        d = evaluate(pol, ident, "terminal")
        assert not d.allowed and d.reason == "chat_ceiling_denied"

    dm = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="ou_alice",
        user_id="ou_alice",
        chat_id="oc_dm_1",
        chat_type="dm",
    )
    assert evaluate(pol, dm, "terminal").allowed


def test_broader_ceiling_deny_persists_under_exact_ceiling_allow() -> None:
    """P2-4 regression: broader platform:* / group:* deny cannot be dropped by exact ceiling allow."""
    pol = parse_policy(
        _base_settings(
            chat_ceilings=[
                {"name": "feishu-all-no-terminal", "chats": ["feishu:*"], "allow": ["*"], "deny": ["terminal"]},
                {"name": "trusted-group", "chats": ["feishu:oc_trusted"], "allow": ["*"]},
            ]
        )
    )
    ident = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="ou_alice",
        user_id="ou_alice",
        chat_id="oc_trusted",
        chat_type="group",
    )
    d_term = evaluate(pol, ident, "terminal")
    assert not d_term.allowed and d_term.reason == "chat_ceiling_deny"
    assert d_term.deciding_rule == "feishu-all-no-terminal"
    assert evaluate(pol, ident, "mcp__tracker__list_issues").allowed


def test_narrowed_guarded_tools_cannot_bypass_deny_on_unverified_turns() -> None:
    """P2-2 regression: unbound / missing-chat_id turns still respect explicit deny outside guarded_tools."""
    pol = parse_policy(
        _base_settings(
            guarded_tools=["mcp__*"],
            chat_ceilings=[
                {"name": "no-term-group", "chats": ["feishu:oc_1"], "allow": ["mcp__*"], "deny": ["terminal"]},
            ],
        )
    )
    unbound = ActorIdentity(source="unbound", platform="feishu")
    d1 = evaluate(pol, unbound, "terminal")
    assert not d1.allowed and d1.reason == "unverified_turn_deny"

    missing_chat = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice", chat_id="", chat_type="group"
    )
    d2 = evaluate(pol, missing_chat, "terminal")
    assert not d2.allowed and d2.reason == "unverified_turn_deny"


def test_unrelated_platform_webhook_with_long_chat_id_not_blocked_by_feishu_ceilings() -> None:
    """P2-5 regression: Feishu-only chat_ceilings must not fail-closed webhook turns with long chat_ids."""
    settings = _base_settings(
        chat_ceilings=[
            {"name": "feishu-zero", "chats": ["feishu:group:*"], "allow": []},
        ]
    )
    settings["rules"].append(
        {
            "name": "webhook-inbox",
            "ids": ["webhook:webhook:inbox"],
            "allow": ["mcp__tracker__list_*"],
        }
    )
    pol = parse_policy(settings)
    wh_ident = ActorIdentity(
        source="gateway",
        platform="webhook",
        actor_id="webhook:inbox",
        user_id="webhook:inbox",
        chat_id="delivery-" + "x" * 300,
        chat_type="dm",
    )
    d = evaluate(pol, wh_ident, "mcp__tracker__list_issues")
    assert d.allowed and d.reason == "rule_allow"


def test_multiple_same_tier_ceilings_intersect_and_chat_id_change_blocks(tmp_path: Path) -> None:
    """Same-tier ceilings intersect; mid-evaluation chat_id change triggers identity_changed."""
    pol = parse_policy(
        _base_settings(
            chat_ceilings=[
                {"name": "c1", "chats": ["feishu:oc_shared"], "allow": ["mcp__tracker__*", "terminal"]},
                {"name": "c2", "chats": ["feishu:oc_shared"], "allow": ["mcp__tracker__list_*"]},
            ]
        )
    )
    ident = ActorIdentity(
        source="gateway",
        platform="feishu",
        actor_id="ou_alice",
        user_id="ou_alice",
        chat_id="oc_shared",
        chat_type="group",
    )
    assert evaluate(pol, ident, "mcp__tracker__list_issues").allowed
    d_create = evaluate(pol, ident, "mcp__tracker__create_issue")
    assert not d_create.allowed and d_create.reason == "chat_ceiling_denied"

    # Mid-evaluation chat_id mutation -> identity_changed block
    calls = [0]
    ident_ok = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_ok", chat_type="group",
    )
    ident_mutated = ActorIdentity(
        source="gateway", platform="feishu", actor_id="ou_alice", user_id="ou_alice",
        chat_id="oc_restricted", chat_type="group",
    )

    def flaky_reader() -> ActorIdentity:
        calls[0] += 1
        return ident_ok if calls[0] == 1 else ident_mutated

    audit_path = tmp_path / "audit.change.jsonl"
    rt = ActorGateRuntime(
        settings_loader=lambda: _base_settings(
            chat_ceilings=[{"name": "c-rest", "chats": ["feishu:oc_restricted"], "allow": []}]
        ),
        identity_reader=flaky_reader,
        audit_logger=AuditLogger(audit_path),
    )
    res = rt.pre_tool_call("mcp__tracker__list_issues", {})
    assert res is not None and res["action"] == "block"
    row = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["reason"] == "identity_changed"
    assert row["chat_id"] == "oc_restricted"


