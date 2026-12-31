"""Actor Gate: fail-closed per-actor tool and MCP access control for Hermes Agent.

Enforces static allow/deny rules in ``pre_tool_call`` keyed strictly on
``HERMES_SESSION_ACTOR_ID`` (never falling back to ``HERMES_SESSION_USER_ID``,
never trusting process env for human identity, and blocking unbound/automation
turns such as ``/bg``, kanban workers, and delegation/process wakes).
"""

from __future__ import annotations

import logging
from typing import Any

__all__ = ["register"]

logger = logging.getLogger("hermes_actor_gate")


def register(ctx: Any) -> None:
    """Register the ``pre_tool_call`` gate hook with Hermes.

    Never performs blocking disk I/O or policy parsing inside ``register()`` so
    a slow filesystem or invalid policy file can never abort plugin loading and
    roll back hook registration.
    """
    from .runtime import ActorGateRuntime

    runtime = ActorGateRuntime.from_context(ctx)
    ctx.register_hook("pre_tool_call", runtime.pre_tool_call)
    logger.info("actor-gate: pre_tool_call hook registered (audit_path=%s)", runtime.audit_path_display)
