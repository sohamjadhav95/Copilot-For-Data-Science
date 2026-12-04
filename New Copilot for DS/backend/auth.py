"""Multi-user cookie authentication, password hashing, and per-user rate limiting."""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time

from fastapi import Depends, HTTPException, Request, Response

from . import storage

COOKIE_NAME = "copilot_session"
SESSION_TTL_SECONDS = 14 * 24 * 3600
_FALLBACK_SECRET = secrets.token_bytes(32)
_WARNED_SECRET = False
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
LOCAL_USER = {"id": storage.LOCAL_USER_ID, "email": "local@localhost", "name": "Local", "role": "admin", "status": "active", "token_version": 1, "rate_limit_day": None}


def auth_required() -> bool:
    return os.getenv("AUTH_REQUIRED", "0").strip().lower() in ("1", "true", "yes")


def cookie_secure(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if forwarded == "https":
        return True
    return os.getenv("COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes")


def cookie_samesite() -> str:
    val = os.getenv("COOKIE_SAMESITE", "lax").strip().lower()
    return val if val in ("lax", "strict", "none") else "lax"


def session_secret() -> bytes:
    global _WARNED_SECRET
    raw = os.getenv("SESSION_SECRET", "").strip()
    if raw:
        return raw.encode("utf-8")
    if auth_required() and not _WARNED_SECRET:
        _WARNED_SECRET = True
        print("Warning: SESSION_SECRET is unset; using an ephemeral process secret.", file=sys.stderr)
    return _FALLBACK_SECRET


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes | None:
    try:
        pad = "=" * (-len(text) % 4)
        return base64.urlsafe_b64decode(text + pad)
    except Exception:
        return None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    n, r, p = 16384, 8, 1
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${_b64u_encode(salt)}${_b64u_encode(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n_s, r_s, p_s, salt_s, dk_s = stored.split("$")
        if algo != "scrypt":
            return False
        salt = _b64u_decode(salt_s)
        expected = _b64u_decode(dk_s)
        if not salt or not expected:
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def sign_token(user_id: str, token_version: int = 1) -> str:
    payload = json.dumps({"uid": user_id, "tv": int(token_version), "exp": int(time.time()) + SESSION_TTL_SECONDS}, separators=(",", ":")).encode("utf-8")
    body = _b64u_encode(payload)
    sig = hmac.new(session_secret(), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64u_encode(sig)}"


def verify_token_info(token: str) -> tuple[str, int] | None:
    if not token or "." not in token:
        return None
    body, sig_s = token.split(".", 1)
    provided_sig = _b64u_decode(sig_s)
    if not provided_sig:
        return None
    expected_sig = hmac.new(session_secret(), body.encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    raw = _b64u_decode(body)
    if not raw:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
        if int(data.get("exp", 0)) <= time.time():
            return None
        uid = data.get("uid")
        tv = int(data.get("tv", 1))
        return (uid, tv) if isinstance(uid, str) and uid else None
    except Exception:
        return None


def verify_token(token: str) -> str | None:
    info = verify_token_info(token)
    return info[0] if info else None


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.fullmatch(cleaned):
        raise HTTPException(422, "Enter a valid email address.")
    return cleaned


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128:
        raise HTTPException(422, "Password must be between 8 and 128 characters.")


def set_session_cookie(response: Response, request: Request, user_id: str, token_version: int = 1) -> None:
    samesite = cookie_samesite()
    secure = True if samesite == "none" else cookie_secure(request)
    response.set_cookie(
        key=COOKIE_NAME,
        value=sign_token(user_id, token_version=token_version),
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=secure,
        samesite=samesite,
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    samesite = cookie_samesite()
    secure = True if samesite == "none" else cookie_secure(request)
    response.delete_cookie(
        key=COOKIE_NAME,
        httponly=True,
        secure=secure,
        samesite=samesite,
        path="/",
    )


def optional_user(request: Request) -> dict | None:
    if not auth_required():
        return dict(LOCAL_USER)
    token = request.cookies.get(COOKIE_NAME)
    info = verify_token_info(token) if token else None
    if not info:
        return None
    uid, tv = info
    with storage.connect() as db:
        row = db.execute("SELECT id, email, name, role, status, token_version, rate_limit_day FROM users WHERE id=?", (uid,)).fetchone()
    if not row or row["status"] != "active" or int(row["token_version"] or 1) != tv:
        return None
    return dict(row)


def current_user(request: Request) -> dict:
    user = optional_user(request)
    if not user:
        raise HTTPException(401, "Sign in to access your workspace.")
    return user


def _derive_keys() -> tuple[bytes, bytes]:
    secret = session_secret()
    enc_key = hashlib.sha256(b"enc:" + secret).digest()
    mac_key = hashlib.sha256(b"mac:" + secret).digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:length])


def encrypt_secret(plaintext: str) -> str:
    enc_key, mac_key = _derive_keys()
    nonce = secrets.token_bytes(16)
    raw = plaintext.encode("utf-8")
    stream = _keystream(enc_key, nonce, len(raw))
    ct = bytes(a ^ b for a, b in zip(raw, stream))
    mac = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    return f"enc1${_b64u_encode(nonce)}${_b64u_encode(ct)}${_b64u_encode(mac)}"


def decrypt_secret(stored: str) -> str:
    if not stored:
        return ""
    if not stored.startswith("enc1$"):
        return stored
    try:
        _, nonce_s, ct_s, mac_s = stored.split("$", 3)
        nonce = _b64u_decode(nonce_s)
        ct = _b64u_decode(ct_s)
        mac = _b64u_decode(mac_s)
        if nonce is None or ct is None or mac is None:
            return ""
        enc_key, mac_key = _derive_keys()
        expected = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected):
            return ""
        stream = _keystream(enc_key, nonce, len(ct))
        return bytes(a ^ b for a, b in zip(ct, stream)).decode("utf-8")
    except Exception:
        return ""


def is_admin(user: dict | None) -> bool:
    if not user:
        return False
    if not auth_required():
        return True
    raw = os.getenv("ADMIN_EMAIL", "").strip()
    if raw:
        allowed = {e.strip().lower() for e in raw.split(",") if e.strip()}
        return user.get("email", "").lower() in allowed
    if user.get("role") == "admin":
        return True
    with storage.connect() as db:
        if db.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone():
            return False
        first = db.execute("SELECT id FROM users ORDER BY rowid ASC LIMIT 1").fetchone()
    return bool(first and first["id"] == user.get("id"))


def require_admin(user: dict = Depends(current_user)) -> dict:
    if not is_admin(user):
        raise HTTPException(403, "Admin access required.")
    return user


class RateLimiter:
    """In-memory per-user sliding window limiter for LLM endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def _limits(self) -> tuple[int, int]:
        default_min = "6" if auth_required() else "0"
        default_day = "60" if auth_required() else "0"
        db_cfg = storage.get_settings(("rate_limit_per_min", "rate_limit_per_day"))
        raw_min = db_cfg.get("rate_limit_per_min") or os.getenv("RATE_LIMIT_PER_MIN", default_min)
        raw_day = db_cfg.get("rate_limit_per_day") or os.getenv("RATE_LIMIT_PER_DAY", default_day)
        try:
            per_min = int(raw_min)
        except ValueError:
            per_min = int(default_min)
        try:
            per_day = int(raw_day)
        except ValueError:
            per_day = int(default_day)
        return max(0, per_min), max(0, per_day)

    def check(self, user_id: str, user_daily_limit: int | None = None) -> None:
        per_min, per_day = self._limits()
        if user_daily_limit is not None:
            per_day = max(0, int(user_daily_limit))
        if per_min == 0 and per_day == 0:
            return
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(user_id, deque())
            day_cutoff = now - 86400.0
            while q and q[0] < day_cutoff:
                q.popleft()
            if per_min > 0:
                min_cutoff = now - 60.0
                recent = sum(1 for ts in q if ts >= min_cutoff)
                if recent >= per_min:
                    raise HTTPException(429, "Rate limit reached. Please wait a minute before sending another message.")
            if per_day > 0 and len(q) >= per_day:
                raise HTTPException(429, "Daily message limit reached. Please try again tomorrow.")
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


class AuthRateLimiter:
    """Per-IP sliding-window brute-force protection for auth endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._login_hits: dict[str, deque[float]] = {}
        self._reg_hits: dict[str, deque[float]] = {}

    def _prune_and_check(self, buckets: dict[str, deque[float]], key: str, limit: int, window_s: float, detail: str) -> None:
        if not auth_required() or limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - window_s
        with self._lock:
            q = buckets.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, detail)
            q.append(now)

    def check_login(self, ip: str) -> None:
        self._prune_and_check(self._login_hits, ip, 20, 600.0, "Too many sign-in attempts. Please wait a few minutes.")

    def check_register(self, ip: str) -> None:
        self._prune_and_check(self._reg_hits, ip, 10, 3600.0, "Too many registration attempts from this network. Please try again later.")

    def reset(self) -> None:
        with self._lock:
            self._login_hits.clear()
            self._reg_hits.clear()


auth_limiter = AuthRateLimiter()
