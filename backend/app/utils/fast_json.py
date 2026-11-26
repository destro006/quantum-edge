"""Ultra-fast C-level JSON serialization helpers backed by `orjson` with stdlib fallback."""

from __future__ import annotations

import json
from typing import Any

try:
    import orjson  # type: ignore
except ImportError:  # pragma: no cover
    orjson = None  # type: ignore

_ORJSON_OPTS = (
    (getattr(orjson, "OPT_SERIALIZE_NUMPY", 0) | getattr(orjson, "OPT_NON_STR_KEYS", 0))
    if orjson is not None
    else 0
)


def dumps_bytes(obj: Any) -> bytes:
    """Serialize `obj` to UTF-8 JSON bytes using C-level `orjson` when available."""
    if orjson is not None:
        try:
            return orjson.dumps(obj, option=_ORJSON_OPTS, default=str)
        except Exception:
            pass
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def dumps_str(obj: Any) -> str:
    """Serialize `obj` to a compact JSON string."""
    return dumps_bytes(obj).decode("utf-8")


def loads(raw: str | bytes) -> Any:
    """Parse JSON `str` or `bytes` rapidly."""
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw)
