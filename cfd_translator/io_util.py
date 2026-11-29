"""io_util.py — pure-stdlib leaf helpers: atomic JSON I/O and shared validation primitives.
Version: 2026.11.29.1

Zero internal imports so every module in cfd_translator can depend on it without cycles.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

_UNSET = object()


def read_json(path: str | Path, default=_UNSET):
    """Read and parse JSON from `path`. If `default` is given, return it on OSError or ValueError."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        if default is _UNSET:
            raise
        return default


def write_json(path: str | Path, data, *, indent: int | None = None, default=None, atomic: bool = True) -> Path:
    """Serialize `data` as JSON to `path`, using a temp file + os.replace when `atomic` is True."""
    p = Path(path)
    text = json.dumps(data, indent=indent, default=default)
    if atomic:
        tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
        tmp.write_text(text)
        os.replace(tmp, p)
    else:
        p.write_text(text)
    return p


def is_num(v, finite: bool = False) -> bool:
    """True for int or float, False for bool and other types (optionally requiring finite)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    return (not finite) or math.isfinite(float(v))


def is_vec(v, n: int = 3, finite: bool = False) -> bool:
    """True for a list or tuple of `n` numbers (excluding bool)."""
    return isinstance(v, (list, tuple)) and len(v) == n and all(is_num(x, finite=finite) for x in v)
