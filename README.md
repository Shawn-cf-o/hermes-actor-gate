# hermes-actor-gate

Fail-closed per-actor tool and MCP access control plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent) (`>=1.0.0`).

`actor-gate` enforces static allow/deny policies in `pre_tool_call` keyed strictly on the verified turn sender (`HERMES_SESSION_ACTOR_ID`). It has zero third-party dependencies, no network calls, no chat-mutable privileges, and no implicit `owner` fallback.

## Why this plugin exists

Most chat-bot permission plugins fall into two subtle traps in Hermes Agent gateways:

1. **Treating empty identity as local `owner`**: In a gateway process, background turns (`/bg`), kanban workers, and detached tasks run with empty platform/actor variables. Treating empty identity as local CLI lets restricted users bypass tool policies.
2. **Reading `HERMES_SESSION_USER_ID` instead of `HERMES_SESSION_ACTOR_ID`**: In shared group threads or queued/interrupted turns, `HERMES_SESSION_USER_ID` (and `HERMES_SESSION_USER_ID_ALT`) can still refer to the session's route user while another person triggered or steered the turn.

`actor-gate` avoids both:

- **Actor-only identity**: Reads `HERMES_SESSION_ACTOR_ID` via `bound_session_env` inside gateway processes (`session_context_engaged() == True`). Never falls back to `HERMES_SESSION_USER_ID`.
- **Safe `union_id` (`HERMES_SESSION_USER_ID_ALT`) matching**: Only includes `user_id_alt` when `actor_id` is non-empty and equals `user_id`, preventing cross-user privilege bleed in shared threads.
- **No implicit owner**: Unbound gateway turns (`/bg`, kanban, steered multi-sender turns where Hermes clears `ACTOR_ID`) are denied for all guarded tools. `allow_local_cli: true` only applies outside a gateway host (`session_context_engaged() == False`).
- **Explicit cron allowlist**: Cron turns (`HERMES_CRON_SESSION=1`) are denied by default unless explicitly listed in `cron_allow`.
- **Strict config validation & fail-closed**: Unknown keys, wrong types (e.g. `"false"` instead of `false`, mappings instead of lists), corrupt `policy_file`, or unexpected runtime exceptions all block guarded tools and log an error.
- **Full JSONL audit trail**: Records both `allow` and `block` decisions (timestamp, source, platform, actor ID, tool name, decision, reason) with rotation. Tool arguments are never logged.

## Installation

Install directly from GitHub via Hermes CLI:

```bash
hermes plugins install Shawn-cf-o/hermes-actor-gate --enable
```

Or clone into `~/.hermes/plugins/actor-gate` and add `actor-gate` to `plugins.enabled` in `~/.hermes/config.yaml`.

## Configuration

### Option A: Inline in `~/.hermes/config.yaml`

> **Note on MCP tool names**: Hermes registers MCP tools with **double underscores**: `mcp__<server>__<tool>` (for example `mcp__github__create_issue`). Long tool names (>64 chars) are truncated with an 8-char hash suffix, so prefer prefix patterns such as `mcp__github__delete_*` rather than suffix globs like `*_delete`.

```yaml
plugins:
  enabled:
    - actor-gate
  entries:
    actor-gate:
      settings:
        # Guard MCP tools. On hosts using `terminal.backend: local`, ALSO guard
        # shell/file/cron/delegation tools so restricted users cannot bypass MCP
        # via local CLIs or edit config files.
        guarded_tools:
          - "mcp__*"
          - "terminal"
          - "execute_code"
          - "process_manage"
          - "write_file"
          - "patch"
          - "cronjob_manage"
          - "delegate_task"

        # Always blocked for every actor and cron turn.
        deny_tools: []

        # Explicit allowlist for scheduled cron jobs (empty = deny all guarded tools).
        cron_allow:
          - "mcp__tracker__create_issue"

        # Only applies to standalone local CLI sessions outside a gateway host.
        allow_local_cli: false

        # Per-actor static rules. Deny always overrides allow across matching rules.
        rules:
          - name: "ops-admins"
            ids:
              - "feishu:ou_example_admin_open_id"
              - "feishu:on_example_admin_union_id"
            allow:
              - "mcp__tracker__*"
              - "terminal"
            deny:
              - "mcp__tracker__delete_*"

          - name: "feishu-readonly"
            ids:
              - "feishu:*"
            allow:
              - "mcp__readonly__*"

        audit: true
        audit_fail_closed: false
        audit_max_bytes: 10485760
        audit_backup_count: 5
```

### Option B: External JSON `policy_file` (hot-reloaded on change)

```yaml
plugins:
  enabled:
    - actor-gate
  entries:
    actor-gate:
      settings:
        policy_file: "/absolute/path/to/actor-gate-policy.json"
```

Changes to `policy_file` take effect on the next tool call without restarting the gateway. If the file becomes unreadable or invalid JSON, all guarded tools immediately fail closed.

## Recommended Hermes Gateway Hardening

Regardless of which access-control plugin you run, pair it with these native Hermes settings:

- Configure both `allow_admin_from` (DMs) and `group_allow_admin_from` (groups) so slash commands such as `/bg`, `/kanban`, `/blueprint`, `/suggestions`, `/yolo`, and `/approve` are restricted to admins.
- Set `thread_sessions_per_user: true` alongside `group_sessions_per_user: true` so shared chat topics isolate user sessions.
- Set `kanban.dispatch_in_gateway: false` if you do not use Kanban workers.

## Development & Testing

```bash
pytest
```

## License

MIT
