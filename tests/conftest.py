"""Load the plugin directory as an importable package ``actor_gate`` for pytest."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if "actor_gate" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "actor_gate",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["actor_gate"] = module
    spec.loader.exec_module(module)
