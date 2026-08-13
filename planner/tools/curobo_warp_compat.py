"""Compatibility shim: restore ``warp.torch`` for cuRobo 0.7.8 on warp >= 1.15.

cuRobo's mesh collision checker does ``wp.torch.device_from_torch(...)``
(curobo/geom/sdf/world_mesh.py:67), but warp 1.15 -- the version pinned in the
`bodex` env -- moved that module to ``warp._src.torch`` and no longer re-exports it
as ``warp.torch``, so building any MotionGen with the default (mesh) collision
checker raises ``AttributeError: module 'warp' has no attribute 'torch'``.

Importing this module before touching cuRobo's collision checkers puts the
attribute back. It is a no-op on warp versions that still expose ``warp.torch``.
"""

from __future__ import annotations

import importlib
import sys


def install() -> bool:
    """Return True if the shim was needed and applied."""
    import warp as wp

    if hasattr(wp, "torch"):
        return False
    module = importlib.import_module("warp._src.torch")
    wp.torch = module
    sys.modules.setdefault("warp.torch", module)
    return True


APPLIED = install()
