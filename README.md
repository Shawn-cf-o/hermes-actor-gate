# hermes-actor-gate

Fail-closed per-actor tool and MCP access control plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent) (`>=1.0.0`).

`actor-gate` enforces static allow/deny rules in `pre_tool_call` keyed strictly on the verified turn sender (`HERMES_SESSION_ACTOR_ID`). It has zero third-party dependencies, no network calls, no chat-mutable privileges, and no implicit `owner` fallback.

## Security invariants (`v0.2.1`)

- **Per-chat permission ceilings (`chat_ceilings`)**: Effective permission in any gateway chat is `actor_rules INTERSECT chat_ceiling`. Even an admin cannot exceed a chat's configured tool ceiling (including `allow: []` for zero-tool broadcast chats). For `allow`, exact `platform:chat_id` ceilings override `platform:group:*` and `platform:*` defaults; for `deny`, all matching ceiling tiers accumulate so a broader ceiling's `deny` cannot be bypassed. Empty/unknown `chat_type` fails closed into `platform:group:*`. Note: `webhook` and `cron` turns are governed by their own actor rules / `cron_allow` and are not constrained by destination chat ceilings.
- **Hook registration never blocks or throws**: `register()` does no disk I/O or policy parsing, preventing startup timeouts or invalid policies from rolling back hook registration.
- **Strict Hermes config reading**: Uses `ConfigStore.active().read(on_error=OnReadError.RAISE, readonly=True)` and rejects `FailedConfigRead`, missing entries, or empty `{}` settings (fail-closed).
- **Actor-only identity**: Reads `HERMES_SESSION_ACTOR_ID` via `bound_session_env` inside gateway processes (`session_context_engaged() == True`). Never falls back to `HERMES_SESSION_USER_ID` and never trusts `os.environ` on `ImportError` or outside a gateway host.
- **Safe `union_id` (`HERMES_SESSION_USER_ID_ALT`) matching**: Only includes `user_id_alt` when `actor_id` is valid and equals the exact raw `user_id`, preventing cross-user privilege bleed in shared threads or queued/interrupted turns.
- **Explicit separation of non-human sources**: Background automation wakes (`bound_turn_origin()` and empty `turn_requester()` when exposed by Hermes), kanban/managed workers, and unbound gateway tasks (`/bg`) are denied all guarded tools. Cron turns (`HERMES_CRON_SESSION=1`) require explicit `cron_allow`. `allow_local_cli: true` applies only to clean standalone CLI sessions outside a gateway host.
- **Fresh, symlink-safe `policy_file` reads**: Reads external JSON files directly via `O_NOFOLLOW` + regular-file, non-group/world-writable (POSIX `chmod 600`), & size limits + strict JSON (rejecting duplicate keys and `NaN`/`Infinity`). Cannot be combined with inline policy keys.
- **Default-deny & case-sensitive matching**: `guarded_tools` defaults to `["*"]`. Tool matching uses case-sensitive `fnmatchcase` matching Hermes's registry. `deny_tools`, per-actor `deny`, and chat ceiling `deny` override `allow` across all tools.
- **Per-process JSONL audit log**: Writes `audit.<pid>.jsonl` (mode `0600` on POSIX) with rotation to avoid cross-process rotation races. Records both `allow` and `block` authorization decisions (never tool arguments). Optional `audit_fail_closed: true` turns audit write failures into blocks.

## Installation

```bash
hermes plugins install Shawn-cf-o/hermes-actor-gate --enable
```

## Configuration

> **Note on MCP tool names**: Hermes registers MCP tools with **double underscores** (`mcp__<server>__<tool>`, case-sensitive). Tools longer than 64 characters are clamped to 55 chars plus a 9-char hash suffix, so prefer prefix patterns such as `mcp__tracker__delete_*` or exact tool names.

### Option A: External JSON `policy_file` (recommended for live Web UI editing)

In `~/.hermes/config.yaml` (do **not** mix with inline policy keys):

```yaml
plugins:
  enabled:
    - actor-gate
  entries:
    actor-gate:
      settings:
        policy_file: "/absolute/path/to/actor-gate-policy.json"
```

Example `actor-gate-policy.json`:

```json
{
  "guarded_tools": ["*"],
  "deny_tools": [],
  "cron_allow": ["mcp__ops__send_daily_digest"],
  "allow_local_cli": false,
  "rules": [
    {
      "name": "ops-admins",
      "ids": [
        "feishu:ou_example_admin_open_id",
        "feishu:on_example_admin_union_id"
      ],
      "allow": [
        "mcp__tracker__*",
        "mcp__ops__*",
        "read_file",
        "search_files",
        "terminal"
      ],
      "deny": [
        "mcp__tracker__delete_*"
      ]
    },
    {
      "name": "feishu-readonly",
      "ids": ["feishu:*"],
      "allow": [
        "mcp__tracker__list_*",
        "mcp__tracker__get_*",
        "mcp__tracker__search",
        "read_file",
        "search_files"
      ]
    }
  ],
  "chat_ceilings": [
    {
      "name": "build-alert-group",
      "chats": ["feishu:oc_example_alert_group"],
      "allow": []
    },
    {
      "name": "unknown-feishu-groups",
      "chats": ["feishu:group:*"],
      "allow": ["mcp__tracker__list_*", "mcp__tracker__get_*"]
    }
  ],
  "audit": true,
  "audit_fail_closed": false,
  "audit_max_bytes": 10485760,
  "audit_backup_count": 5
}
```

### Option B: Inline in `~/.hermes/config.yaml`

Place the same policy fields directly under `plugins.entries.actor-gate.settings` (omitting `policy_file`).

## Recommended Hermes Gateway Hardening

Pair `actor-gate` with these native Hermes settings:

- Set `terminal.backend: docker` with `docker_network: false`, `docker_mount_cwd_to_workspace: false`, `container_persistent: false` (Hermes defaults `docker_network` to `true`).
- Set `delegation.inherit_mcp_toolsets: false` and `kanban.dispatch_in_gateway: false` unless explicitly needed.
- Set both `group_sessions_per_user: true` and `thread_sessions_per_user: true`.
- Configure both `allow_admin_from` (DMs) and `group_allow_admin_from` (groups) to restrict slash commands (`/bg`, `/kanban`, `/blueprint`, `/suggestions`, `/yolo`, `/approve`).

## Operational Scope & Limits

- `actor-gate` enforces decisions inside Hermes's `pre_tool_call` hook. Any external runtime that executes shell/file actions outside `pre_tool_call`, or a gateway started while `actor-gate` failed to load, is not gated by this plugin. After every gateway restart, verify `pre_tool_call hook registered` in logs and run a probe against a denied tool.
- `chat_ceilings` apply to inbound gateway turns on configured platforms; outbound `cron` and `webhook` turns are governed solely by `cron_allow` and their own `rules`.

## Development & Testing

```bash
pytest
```

## License

MIT
