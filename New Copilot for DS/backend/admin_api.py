"""Admin Workstation endpoints for telemetry, user controls, key rotation, and quota management."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
import httpx
from pydantic import BaseModel, Field

from . import agent, auth, data, mailer, storage

router = APIRouter(prefix="/api/admin", dependencies=[Depends(auth.require_admin)])

_LLM_EVENTS = ("chat", "dashboard_built", "dataset_edit", "repair", "llm_error")


def _mask_key(key: str) -> str:
    if not key:
        return ""
    return "••••" + key[-4:] if len(key) >= 4 else "••••"


def _csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


class UserPatchInput(BaseModel):
    status: Literal["active", "suspended"] | None = None
    role: Literal["admin", "user"] | None = None
    rate_limit_day: int | None = Field(default=None, ge=0, le=10000)
    clear_rate_limit: bool = False
    force_logout: bool = False
    verify_email: bool = False
    new_password: str | None = Field(default=None, min_length=8, max_length=128)


class KeyCreateInput(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    base_url: str = Field(min_length=8, max_length=300)
    model: str = Field(min_length=1, max_length=160)
    api_key: str = Field(min_length=1, max_length=300)
    priority: int = Field(default=100, ge=1, le=10000)
    enabled: bool = True


class KeyPatchInput(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=80)
    base_url: str | None = Field(default=None, min_length=8, max_length=300)
    model: str | None = Field(default=None, min_length=1, max_length=160)
    api_key: str | None = Field(default=None, max_length=300)
    priority: int | None = Field(default=None, ge=1, le=10000)
    enabled: bool | None = None
    make_primary: bool = False


class LimitsInput(BaseModel):
    rate_limit_per_min: int = Field(ge=0, le=120)
    rate_limit_per_day: int = Field(ge=0, le=5000)
    max_upload_mb: int = Field(ge=1, le=50)


@router.get("/overview")
def overview():
    with storage.connect() as db:
        u_row = db.execute("""
            SELECT COUNT(*) AS total_users,
                   COALESCE(SUM(CASE WHEN status='suspended' THEN 1 ELSE 0 END), 0) AS suspended_users,
                   COALESCE(SUM(CASE WHEN last_seen >= datetime('now','-1 day') THEN 1 ELSE 0 END), 0) AS active_24h,
                   COALESCE(SUM(CASE WHEN last_seen >= datetime('now','-7 day') THEN 1 ELSE 0 END), 0) AS active_7d
            FROM users
        """).fetchone()
        w_row = db.execute("""
            SELECT (SELECT COUNT(*) FROM sessions) AS total_sessions,
                   (SELECT COUNT(*) FROM datasets) AS total_datasets,
                   (SELECT COALESCE(SUM(LENGTH(original) + LENGTH(rows_json)), 0) FROM datasets) AS storage_bytes
        """).fetchone()
        today_row = db.execute("""
            SELECT COALESCE(SUM(CASE WHEN event_type IN ('chat','dashboard_built','dataset_edit','repair','llm_error') THEN 1 ELSE 0 END), 0) AS calls_today,
                   COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens_today,
                   COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0) AS errors_today,
                   COUNT(*) AS events_today
            FROM activity_events
            WHERE substr(created, 1, 10) = date('now')
        """).fetchone()
        daily_rows = db.execute("""
            SELECT substr(created, 1, 10) AS day,
                   COALESCE(SUM(CASE WHEN event_type IN ('chat','dashboard_built','dataset_edit','repair','llm_error') THEN 1 ELSE 0 END), 0) AS calls,
                   COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                   COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0) AS errors
            FROM activity_events
            WHERE created >= datetime('now', '-13 day')
            GROUP BY substr(created, 1, 10)
            ORDER BY day ASC
        """).fetchall()
        top_models = [
            dict(r)
            for r in db.execute("""
                SELECT model,
                       COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                       CAST(ROUND(AVG(latency_ms)) AS INTEGER) AS avg_latency_ms,
                       COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0) AS errors
                FROM activity_events
                WHERE model IS NOT NULL AND model != ''
                GROUP BY model
                ORDER BY calls DESC, tokens DESC
                LIMIT 10
            """)
        ]
        enabled_keys = db.execute("SELECT COUNT(*) AS n FROM llm_keys WHERE enabled=1").fetchone()["n"]

    daily_map = {r["day"]: dict(r) for r in daily_rows}
    today = datetime.now(timezone.utc).date()
    daily = []
    for offset in range(13, -1, -1):
        d = (today - timedelta(days=offset)).isoformat()
        row = daily_map.get(d) or {"day": d, "calls": 0, "tokens": 0, "errors": 0}
        daily.append(row)

    events_today = today_row["events_today"] or 0
    errors_today = today_row["errors_today"] or 0
    error_rate_pct = round((100.0 * errors_today / events_today), 1) if events_today else 0.0
    fallback_cfg = agent._single_configuration()
    active_keys = enabled_keys if enabled_keys > 0 else (1 if fallback_cfg["key"] else 0)

    return {
        "total_users": u_row["total_users"],
        "suspended_users": u_row["suspended_users"],
        "active_24h": u_row["active_24h"],
        "active_7d": u_row["active_7d"],
        "total_sessions": w_row["total_sessions"],
        "total_datasets": w_row["total_datasets"],
        "storage_bytes": w_row["storage_bytes"],
        "calls_today": today_row["calls_today"],
        "tokens_today": today_row["tokens_today"],
        "errors_today": errors_today,
        "error_rate_pct": error_rate_pct,
        "active_keys": active_keys,
        "daily": daily,
        "top_models": top_models,
    }


@router.get("/users")
def list_users(q: str = Query("", max_length=120)):
    needle = f"%{q.strip().lower()}%"
    with storage.connect() as db:
        rows = db.execute("""
            SELECT u.id, u.email, u.name, u.role, u.status, u.email_verified, u.rate_limit_day, u.created, u.last_seen,
                   (SELECT COUNT(*) FROM sessions s WHERE s.user_id = u.id) AS workspaces,
                   (SELECT COUNT(*) FROM datasets d JOIN sessions s ON s.id = d.session_id WHERE s.user_id = u.id) AS datasets,
                   (SELECT COALESCE(SUM(LENGTH(d.original) + LENGTH(d.rows_json)), 0)
                      FROM datasets d JOIN sessions s ON s.id = d.session_id WHERE s.user_id = u.id) AS storage_bytes,
                   (SELECT COALESCE(SUM(CASE WHEN a.event_type IN ('chat','dashboard_built','dataset_edit','repair','llm_error')
                                             AND substr(a.created,1,10)=date('now') THEN 1 ELSE 0 END), 0)
                      FROM activity_events a WHERE a.user_id = u.id) AS calls_today,
                   (SELECT COALESCE(SUM(CASE WHEN a.event_type IN ('chat','dashboard_built','dataset_edit','repair','llm_error') THEN 1 ELSE 0 END), 0)
                      FROM activity_events a WHERE a.user_id = u.id) AS calls_total,
                   (SELECT COALESCE(SUM(a.prompt_tokens + a.completion_tokens), 0)
                      FROM activity_events a WHERE a.user_id = u.id) AS tokens_total
            FROM users u
            WHERE (? = '%%' OR LOWER(u.email) LIKE ? OR LOWER(u.name) LIKE ?)
            ORDER BY u.rowid ASC
        """, (needle, needle, needle)).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.patch("/users/{uid}")
def patch_user(uid: str, body: UserPatchInput, admin: dict = Depends(auth.require_admin)):
    with storage.connect() as db:
        db.execute("begin immediate")
        target = db.execute("SELECT id, email, name, role, status, token_version, rate_limit_day FROM users WHERE id=?", (uid,)).fetchone()
        if not target:
            raise HTTPException(404, "User not found.")
        if uid == admin["id"] and (body.status == "suspended" or body.role == "user"):
            raise HTTPException(400, "You cannot suspend or demote your own admin account.")

        updates: list[str] = []
        params: list = []
        bump_token = False
        notes: list[str] = []

        if body.status is not None and body.status != target["status"]:
            updates.append("status=?")
            params.append(body.status)
            notes.append(f"status={body.status}")
            if body.status == "suspended":
                bump_token = True
        if body.role is not None and body.role != target["role"]:
            updates.append("role=?")
            params.append(body.role)
            notes.append(f"role={body.role}")
        if body.clear_rate_limit:
            updates.append("rate_limit_day=NULL")
            notes.append("rate_limit_day=default")
        elif body.rate_limit_day is not None:
            updates.append("rate_limit_day=?")
            params.append(body.rate_limit_day)
            notes.append(f"rate_limit_day={body.rate_limit_day}")
        if body.verify_email:
            updates.append("email_verified=1")
            notes.append("email_verified")
        if body.new_password:
            auth.validate_password(body.new_password)
            updates.append("password_hash=?")
            params.append(auth.hash_password(body.new_password))
            notes.append("password_reset")
            bump_token = True
        if body.force_logout or bump_token:
            updates.append("token_version=token_version+1")
            notes.append("sessions_revoked")

        if updates:
            params.append(uid)
            db.execute(f"UPDATE users SET {', '.join(updates)} WHERE id=?", tuple(params))

        row = db.execute(
            "SELECT id, email, name, role, status, email_verified, rate_limit_day, created, last_seen FROM users WHERE id=?",
            (uid,),
        ).fetchone()
    if notes:
        storage.log_event(admin["id"], "admin_user_update", detail=f"{target['email']}: {', '.join(notes)}")
    return {"user": dict(row)}


@router.get("/activity")
def activity(
    user_id: str | None = None,
    event_type: str | None = None,
    status: str | None = None,
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    clauses = ["1=1"]
    params: list = []
    if user_id:
        clauses.append("a.user_id=?")
        params.append(user_id)
    if event_type:
        clauses.append("a.event_type=?")
        params.append(event_type)
    if status:
        clauses.append("a.status=?")
        params.append(status)
    where = " AND ".join(clauses)
    with storage.connect() as db:
        total = db.execute(f"SELECT COUNT(*) AS n FROM activity_events a WHERE {where}", tuple(params)).fetchone()["n"]
        rows = db.execute(
            f"""SELECT a.*, COALESCE(u.email, a.user_id) AS user_email, COALESCE(u.name, '') AS user_name
                FROM activity_events a
                LEFT JOIN users u ON u.id = a.user_id
                WHERE {where}
                ORDER BY a.id DESC
                LIMIT ? OFFSET ?""",
            (*params, limit, offset),
        ).fetchall()
    return {"items": [dict(r) for r in rows], "total": total}


@router.get("/activity/export")
def export_activity(user_id: str | None = None, event_type: str | None = None, status: str | None = None):
    clauses = ["1=1"]
    params: list = []
    if user_id:
        clauses.append("a.user_id=?")
        params.append(user_id)
    if event_type:
        clauses.append("a.event_type=?")
        params.append(event_type)
    if status:
        clauses.append("a.status=?")
        params.append(status)
    where = " AND ".join(clauses)
    with storage.connect() as db:
        rows = db.execute(
            f"""SELECT a.created, COALESCE(u.email, a.user_id) AS user_email, a.event_type, a.status,
                       a.model, a.prompt_tokens, a.completion_tokens, a.latency_ms, a.session_id, a.detail
                FROM activity_events a
                LEFT JOIN users u ON u.id = a.user_id
                WHERE {where}
                ORDER BY a.id DESC
                LIMIT 2000""",
            tuple(params),
        ).fetchall()
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    cols = ["created", "user_email", "event_type", "status", "model", "prompt_tokens", "completion_tokens", "latency_ms", "session_id", "detail"]
    writer.writerow(cols)
    for r in rows:
        writer.writerow([_csv_cell(r[c]) for c in cols])
    return Response(
        stream.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=activity-log.csv"},
    )


def _public_key_row(row: dict) -> dict:
    raw_key = auth.decrypt_secret(row.get("api_key_enc", ""))
    return {
        "id": row["id"],
        "label": row["label"],
        "base_url": row["base_url"],
        "model": row["model"],
        "api_key_hint": _mask_key(raw_key),
        "priority": row["priority"],
        "enabled": bool(row["enabled"]),
        "requests_count": row["requests_count"],
        "tokens_total": row["tokens_total"],
        "last_used": row["last_used"],
        "last_error": row["last_error"],
        "created": row["created"],
    }


def _keys_payload() -> dict:
    with storage.connect() as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM llm_keys ORDER BY priority ASC, created ASC")]
    items = [_public_key_row(r) for r in rows]
    fb = agent._single_configuration()
    overrides = storage.get_settings()
    return {
        "items": items,
        "fallback": {
            "base_url": fb["base"],
            "model": fb["model"],
            "has_api_key": bool(fb["key"]),
            "api_key_hint": _mask_key(fb["key"]),
            "source": "database" if any(overrides.values()) else "env",
        },
    }


@router.get("/keys")
def list_keys():
    return _keys_payload()


@router.post("/keys", status_code=201)
def create_key(body: KeyCreateInput, admin: dict = Depends(auth.require_admin)):
    base_url = body.base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise HTTPException(422, "Enter a valid http:// or https:// provider Base URL.")
    model = body.model.strip()
    raw_key = body.api_key.strip()
    if not model or not raw_key:
        raise HTTPException(422, "Model and API key are required.")
    kid = storage.uid()
    enc = auth.encrypt_secret(raw_key)
    with storage.connect() as db:
        db.execute("begin immediate")
        db.execute(
            "INSERT INTO llm_keys(id, label, base_url, model, api_key_enc, priority, enabled) VALUES(?,?,?,?,?,?,?)",
            (kid, body.label.strip(), base_url, model, enc, body.priority, 1 if body.enabled else 0),
        )
    storage.invalidate_caches()
    storage.log_event(admin["id"], "admin_key_add", model=model, key_id=kid, detail=body.label.strip())
    return _keys_payload()


@router.patch("/keys/{kid}")
def patch_key(kid: str, body: KeyPatchInput, admin: dict = Depends(auth.require_admin)):
    with storage.connect() as db:
        db.execute("begin immediate")
        row = db.execute("SELECT * FROM llm_keys WHERE id=?", (kid,)).fetchone()
        if not row:
            raise HTTPException(404, "Provider key not found.")
        updates: list[str] = []
        params: list = []
        notes: list[str] = []
        if body.label is not None:
            updates.append("label=?")
            params.append(body.label.strip())
        if body.base_url is not None:
            base_url = body.base_url.strip().rstrip("/")
            if not base_url.startswith(("https://", "http://")):
                raise HTTPException(422, "Enter a valid http:// or https:// provider Base URL.")
            updates.append("base_url=?")
            params.append(base_url)
        if body.model is not None:
            updates.append("model=?")
            params.append(body.model.strip())
        if body.api_key and body.api_key.strip():
            updates.append("api_key_enc=?")
            params.append(auth.encrypt_secret(body.api_key.strip()))
            updates.append("last_error=NULL")
            notes.append("rotated")
        if body.make_primary:
            min_p = db.execute("SELECT COALESCE(MIN(priority), 100) AS p FROM llm_keys WHERE id != ?", (kid,)).fetchone()["p"]
            updates.append("priority=?")
            params.append(max(1, min(100, min_p) - 10) if min_p > 1 else 1)
            updates.append("enabled=1")
            if min_p <= 1:
                db.execute("UPDATE llm_keys SET priority = priority + 10 WHERE id != ?", (kid,))
            notes.append("primary")
        elif body.priority is not None:
            updates.append("priority=?")
            params.append(body.priority)
        if body.enabled is not None and not body.make_primary:
            updates.append("enabled=?")
            params.append(1 if body.enabled else 0)
            notes.append("enabled" if body.enabled else "disabled")
        if updates:
            params.append(kid)
            db.execute(f"UPDATE llm_keys SET {', '.join(updates)} WHERE id=?", tuple(params))
    storage.invalidate_caches()
    storage.log_event(admin["id"], "admin_key_update", key_id=kid, detail=", ".join(notes) or row["label"])
    return _keys_payload()


@router.delete("/keys/{kid}")
def delete_key(kid: str, admin: dict = Depends(auth.require_admin)):
    with storage.connect() as db:
        db.execute("begin immediate")
        row = db.execute("SELECT label FROM llm_keys WHERE id=?", (kid,)).fetchone()
        if not row:
            raise HTTPException(404, "Provider key not found.")
        db.execute("DELETE FROM llm_keys WHERE id=?", (kid,))
    storage.invalidate_caches()
    storage.log_event(admin["id"], "admin_key_delete", key_id=kid, detail=row["label"])
    return _keys_payload()


@router.post("/keys/{kid}/test")
async def test_key(kid: str):
    with storage.connect() as db:
        row = db.execute("SELECT * FROM llm_keys WHERE id=?", (kid,)).fetchone()
    if not row:
        raise HTTPException(404, "Provider key not found.")
    raw_key = auth.decrypt_secret(row["api_key_enc"]).strip()
    if not raw_key:
        return {"ok": False, "status": 500, "detail": "Stored key could not be decrypted with current SESSION_SECRET."}
    base = row["base_url"].rstrip("/")
    payload: dict = {"model": row["model"], "messages": [{"role": "user", "content": "ping"}]}
    if base.startswith("https://api.groq.com/") and row["model"].startswith("openai/gpt-oss-"):
        payload.update(reasoning_effort="low", max_completion_tokens=32)
    else:
        payload["max_tokens"] = 16
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=8)) as client:
            resp = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
        latency_ms = int((time.monotonic() - started) * 1000)
        if resp.is_success:
            storage.record_key_usage(kid, tokens=0, error=None)
            return {"ok": True, "latency_ms": latency_ms, "model": row["model"]}
        detail = f"HTTP {resp.status_code}"
        storage.record_key_usage(kid, tokens=0, error=detail)
        return {"ok": False, "status": resp.status_code, "detail": detail}
    except Exception as exc:
        detail = str(exc)[:140]
        storage.record_key_usage(kid, tokens=0, error=detail)
        return {"ok": False, "status": 503, "detail": detail}


def _limits_payload() -> dict:
    per_min, per_day = auth.limiter._limits()
    max_mb = int(round(data.max_bytes() / (1024 * 1024)))
    return {
        "rate_limit_per_min": per_min,
        "rate_limit_per_day": per_day,
        "max_upload_mb": max_mb,
    }


@router.get("/limits")
def get_limits():
    return _limits_payload()


@router.post("/limits")
def set_limits(body: LimitsInput, admin: dict = Depends(auth.require_admin)):
    storage.set_settings({
        "rate_limit_per_min": str(body.rate_limit_per_min),
        "rate_limit_per_day": str(body.rate_limit_per_day),
        "max_upload_mb": str(body.max_upload_mb),
    })
    storage.log_event(
        admin["id"],
        "admin_limits_update",
        detail=f"{body.rate_limit_per_min}/min, {body.rate_limit_per_day}/day, {body.max_upload_mb} MB",
    )
    return _limits_payload()


class EmailSettingsInput(BaseModel):
    brevo_api_key: str | None = Field(default=None, max_length=240)
    smtp_host: str = Field(default="", max_length=160)
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_user: str = Field(default="", max_length=160)
    smtp_pass: str | None = Field(default=None, max_length=240)
    resend_api_key: str | None = Field(default=None, max_length=240)
    email_from: str = Field(default="", max_length=160)
    require_verification: bool = False


def _email_payload() -> dict:
    cfg = mailer.email_config()
    return {
        "configured": mailer.is_configured(cfg),
        "verification_enabled": mailer.verification_enabled(),
        "brevo_hint": _mask_key(cfg["brevo_api_key"]),
        "smtp_host": cfg["smtp_host"],
        "smtp_port": cfg["smtp_port"],
        "smtp_user": cfg["smtp_user"],
        "smtp_pass_hint": _mask_key(cfg["smtp_pass"]),
        "resend_hint": _mask_key(cfg["resend_api_key"]),
        "email_from": cfg["email_from"],
    }


@router.get("/email")
def get_email_settings():
    return _email_payload()


@router.post("/email")
def set_email_settings(body: EmailSettingsInput, admin: dict = Depends(auth.require_admin)):
    updates: dict[str, str | None] = {
        "smtp_host": body.smtp_host.strip() or None,
        "smtp_port": str(body.smtp_port),
        "smtp_user": body.smtp_user.strip() or None,
        "email_from": body.email_from.strip() or None,
        "email_verify_required": "1" if body.require_verification else "0",
    }
    if body.brevo_api_key is not None and body.brevo_api_key.strip():
        updates["brevo_api_key"] = auth.encrypt_secret(body.brevo_api_key.strip())
    if body.smtp_pass is not None and body.smtp_pass.strip():
        updates["smtp_pass"] = auth.encrypt_secret(body.smtp_pass.strip())
    if body.resend_api_key is not None and body.resend_api_key.strip():
        updates["resend_api_key"] = auth.encrypt_secret(body.resend_api_key.strip())
    storage.set_settings(updates)
    if body.require_verification and not mailer.is_configured():
        storage.set_settings({"email_verify_required": "0"})
        raise HTTPException(422, "Add a Brevo or Resend API key (or SMTP settings) before requiring email verification.")
    storage.log_event(admin["id"], "admin_email_update", detail=f"verify={'on' if body.require_verification else 'off'}")
    return _email_payload()


@router.post("/email/test")
async def test_email_delivery(admin: dict = Depends(auth.require_admin)):
    try:
        await run_in_threadpool(mailer.send_verification_code, admin["email"], "123456")
        return {"ok": True, "to": admin["email"]}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)[:180]}
