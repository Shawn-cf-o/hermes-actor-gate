"""Actor Gate: fail-closed per-actor tool and MCP access control for Hermes Agent.

Enforces static allow/deny rules in ``pre_tool_call`` keyed strictly on
``HERMES_SESSION_ACTOR_ID`` (never falling back to ``HERMES_SESSION_USER_ID``
and never granting implicit owner privileges to unbound gateway turns such as
``/bg`` or kanban workers).
"""

from __future__ import annotations

import logging
from typing import Any

__all__ = ["register"]

logger = logging.getLogger("hermes_actor_gate")


def register(ctx: Any) -> None:
    """Register the ``pre_tool_call`` gate hook with Hermes."""
    from .runtime import ActorGateRuntime

    runtime = ActorGateRuntime.from_context(ctx)
    ctx.register_hook("pre_tool_call", runtime.pre_tool_call)
    runtime.log_startup_status()
