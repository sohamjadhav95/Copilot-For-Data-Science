"""Lightweight Turso / libSQL Hrana HTTP v2 adapter backed by httpx."""
from __future__ import annotations

import base64
import sqlite3
import threading
from typing import Any

import httpx

_POOL_LOCK = threading.Lock()
_SHARED_CLIENT: httpx.Client | None = None


def shared_client() -> httpx.Client:
    """Return a shared keep-alive httpx.Client pool for Turso HTTP calls."""
    global _SHARED_CLIENT
    with _POOL_LOCK:
        if _SHARED_CLIENT is None or _SHARED_CLIENT.is_closed:
            _SHARED_CLIENT = httpx.Client(
                timeout=30.0,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return _SHARED_CLIENT


def normalize_url(raw_url: str) -> str:
    """Convert libsql:// or wss:// URLs into an https:// base URL without trailing /v2/pipeline."""
    url = raw_url.strip()
    if url.startswith("libsql://"):
        url = "https://" + url[len("libsql://"):]
    elif url.startswith("wss://"):
        url = "https://" + url[len("wss://"):]
    elif url.startswith("ws://"):
        url = "http://" + url[len("ws://"):]
    url = url.rstrip("/")
    if url.endswith("/v2/pipeline"):
        url = url[: -len("/v2/pipeline")]
    return url.rstrip("/")


def _encode_arg(value: Any) -> dict[str, Any]:
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "integer", "value": str(int(value))}
    if isinstance(value, int):
        return {"type": "integer", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "blob", "base64": base64.b64encode(bytes(value)).decode("ascii")}
    return {"type": "text", "value": str(value)}


def _decode_cell(cell: dict[str, Any]) -> Any:
    ctype = cell.get("type")
    if ctype == "null":
        return None
    if ctype == "integer":
        return int(cell["value"])
    if ctype == "float":
        return float(cell["value"])
    if ctype == "blob":
        b64 = cell["base64"]
        return base64.b64decode(b64 + "=" * (-len(b64) % 4))
    return cell.get("value")


class _Row(dict):
    """Dict-like row also supporting integer positional indexing like sqlite3.Row."""

    def __init__(self, columns: list[str], values: list[Any]):
        super().__init__(zip(columns, values))
        self._values = tuple(values)

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


class _Cursor:
    """Cursor holding decoded rows from one Hrana execute response."""

    def __init__(self, columns: list[str], rows: list[_Row], rowcount: int = -1, lastrowid: int | None = None):
        self._rows = rows
        self._index = 0
        self.description = tuple((col, None, None, None, None, None, None) for col in columns) if columns else None
        self.rowcount = rowcount
        self.lastrowid = lastrowid

    def fetchone(self) -> _Row | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[_Row]:
        rest = self._rows[self._index:]
        self._index = len(self._rows)
        return rest

    def fetchmany(self, size: int = 1) -> list[_Row]:
        end = min(len(self._rows), self._index + max(0, size))
        batch = self._rows[self._index:end]
        self._index = end
        return batch

    def __iter__(self):
        return iter(self._rows[self._index:])


class TursoConnection:
    """Minimal sqlite3-compatible connection speaking Turso Hrana HTTP /v2/pipeline."""

    def __init__(self, url: str, auth_token: str = "", timeout: float = 30.0, client: httpx.Client | None = None):
        self._base_url = normalize_url(url)
        self._token = auth_token
        self._baton: str | None = None
        self._in_tx = False
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    def _pipeline(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        payload = {"baton": self._baton, "requests": requests}
        can_retry = self._baton is None and not self._in_tx
        for attempt in range(2):
            try:
                resp = self._client.post(f"{self._base_url}/v2/pipeline", headers=headers, json=payload)
                break
            except httpx.TransportError:
                if attempt == 0 and can_retry:
                    continue
                raise
        resp.raise_for_status()
        data = resp.json()
        self._baton = data.get("baton")
        if data.get("base_url"):
            self._base_url = str(data["base_url"]).rstrip("/")
        results = data.get("results") or []
        for item in results:
            if item.get("type") == "error":
                msg = (item.get("error") or {}).get("message") or "Turso query failed."
                if "constraint failed" in msg.lower() or "unique" in msg.lower():
                    raise sqlite3.IntegrityError(msg)
                raise sqlite3.OperationalError(msg)
        return results

    def execute(self, sql: str, params: Any = ()) -> _Cursor:
        low = sql.strip().lower()
        if low.startswith("pragma journal_mode"):
            return _Cursor([], [])
        if low.startswith("begin"):
            if self._in_tx:
                return _Cursor([], [])
            self._pipeline([{"type": "execute", "stmt": {"sql": sql}}])
            self._in_tx = True
            return _Cursor([], [])

        stmt: dict[str, Any] = {"sql": sql}
        if params:
            stmt["args"] = [_encode_arg(p) for p in params]
        results = self._pipeline([{"type": "execute", "stmt": stmt}])
        result = ((results[0].get("response") or {}).get("result")) or {}
        cols = [c["name"] for c in (result.get("cols") or [])]
        raw_rows = result.get("rows") or []
        rows = [_Row(cols, [_decode_cell(cell) for cell in raw_row]) for raw_row in raw_rows]
        rowcount = result.get("affected_row_count", -1)
        lastrowid = result.get("last_insert_rowid")
        if lastrowid is not None:
            lastrowid = int(lastrowid)
        return _Cursor(cols, rows, rowcount=rowcount, lastrowid=lastrowid)

    def commit(self) -> None:
        if self._in_tx:
            self.execute("COMMIT")
            self._in_tx = False

    def rollback(self) -> None:
        if self._in_tx:
            try:
                self.execute("ROLLBACK")
            except Exception:
                pass
            self._in_tx = False

    def close(self) -> None:
        try:
            if self._baton:
                try:
                    self._pipeline([{"type": "close"}])
                except Exception:
                    pass
                self._baton = None
        finally:
            if self._owns_client:
                self._client.close()
