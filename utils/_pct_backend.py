"""C++ backend (pct_core) loader with graceful fallback.

If the compiled extension is unavailable, downstream callers can check
``HAS_CPP_BACKEND`` and fall back to the pure-Python implementation.

Set the ``PCT_FORCE_PYTHON=1`` environment variable to disable the C++
backend even when it is installed (useful for benchmarking / debugging).
"""
from __future__ import annotations

import os

HAS_CPP_BACKEND: bool = False
pct_core = None  # type: ignore[assignment]

if os.environ.get("PCT_FORCE_PYTHON", "0") not in {"1", "true", "True"}:
    try:
        import pct_core as _pct_core  # type: ignore[import-not-found]

        pct_core = _pct_core
        HAS_CPP_BACKEND = True
    except ImportError:
        HAS_CPP_BACKEND = False
        pct_core = None


__all__ = ["HAS_CPP_BACKEND", "pct_core"]
