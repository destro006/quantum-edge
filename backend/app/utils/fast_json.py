"""Ultra-fast C-level JSON serialization & shared HTTP/2 connection pool helpers."""

from __future__ import annotations

import json
from typing import Any

from fastapi.responses import JSONResponse
import httpx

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


class SafeORJSONResponse(JSONResponse):
    """FastAPI response class backed by C-level `orjson` with graceful stdlib JSON fallback."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return dumps_bytes(content)


def create_shared_http_client(
    *,
    timeout: float = 2.5,
    max_keepalive_connections: int = 30,
    max_connections: int = 60,
    follow_redirects: bool = True,
) -> httpx.AsyncClient:
    """Create a persistent keep-alive `httpx.AsyncClient` with HTTP/2 multiplexing when `h2` is installed."""
    limits = httpx.Limits(
        max_keepalive_connections=max_keepalive_connections,
        max_connections=max_connections,
        keepalive_expiry=45.0,
    )
    try:
        return httpx.AsyncClient(
            http2=True,
            limits=limits,
            timeout=timeout,
            follow_redirects=follow_redirects,
        )
    except ImportError:
        return httpx.AsyncClient(
            limits=limits,
            timeout=timeout,
            follow_redirects=follow_redirects,
        )
