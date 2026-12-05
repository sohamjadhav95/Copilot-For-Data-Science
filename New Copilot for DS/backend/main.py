"""HTTP routes for the Copilot for DS workspace (local single-user or hosted multi-user)."""
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
import time
import traceback
from urllib.parse import quote
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import mistune
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import admin_api, agent, auth, data, editor_api, edits, frames, mailer, memory, sample, storage, trading_sample

load_dotenv(storage.ROOT / ".env")
markdown = mistune.create_markdown(escape=True, plugins=["table", "strikethrough"])


def _allowed_hosts() -> list[str]:
    raw = os.getenv("ALLOWED_HOSTS", "").strip()
    if raw:
        return [h.strip() for h in raw.split(",") if h.strip()]
    return ["127.0.0.1", "localhost", "[::1]", "testserver"]


def _valid_origin(request: Request, origin: str) -> bool:
    origin = origin.rstrip("/")
    allowed = {str(request.base_url).rstrip("/")}
    f_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    f_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() or request.headers.get("host", "").strip()
    if f_proto and f_host:
        allowed.add(f"{f_proto}://{f_host}".rstrip("/"))
    elif f_host:
        allowed.add(f"{request.url.scheme}://{f_host}".rstrip("/"))
    for extra in os.getenv("PUBLIC_ORIGIN", "").split(","):
        cleaned = extra.strip().rstrip("/")
        if cleaned:
            allowed.add(cleaned)
    return origin in allowed


@asynccontextmanager
async def lifespan(_app):
    storage.init()
    if not auth.auth_required():
        sample.seed()
        trading_sample.seed()
    yield


app = FastAPI(title="Copilot for DS", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
app.include_router(editor_api.router)
app.include_router(admin_api.router)


@app.middleware("http")
async def local_boundaries(request: Request, call_next):
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        if request.headers.get("x-workspace-request") != "1" or (origin and not _valid_origin(request, origin)):
            return JSONResponse({"detail": "Use the workspace interface for this action."}, status_code=403)
    response = await call_next(request)
    ancestors = os.getenv("FRAME_ANCESTORS", "'none'").strip() or "'none'"
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        f"frame-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors {ancestors}",
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(data.DataError)
async def data_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(Exception)
async def unhandled_error(_request, exc):
    traceback.print_exc()
    return JSONResponse({"detail": "An internal error occurred. Please try again."}, status_code=500)


class SessionInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class AuthRegisterInput(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(default="", max_length=80)


class AuthLoginInput(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class VerifyEmailInput(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(min_length=6, max_length=12)


class ResendCodeInput(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class AdminLLMInput(BaseModel):
    base_url: str = Field(min_length=8, max_length=300)
    model: str = Field(min_length=1, max_length=160)
    api_key: str | None = Field(default=None, max_length=300)
    clear_api_key: bool = False


class ChatInput(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    dataset_id: str | None = None
    dataset_revision: str | None = None
    revision_id: str | None = None
    refresh_output: bool = False
    reference_session_id: str | None = None


def check_session(db, sid, user_id: str = storage.LOCAL_USER_ID):
    session = db.execute("select * from sessions where id=? and user_id=?", (sid, user_id)).fetchone()
    if not session:
        raise HTTPException(404, "Workspace not found.")
    return session


def require_dataset(db, sid, did, vid=None):
    record = storage.dataset(db, sid, did, vid)
    if not record:
        raise HTTPException(404, "Dataset not found in this workspace.")
    return record


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    try:
        with storage.connect() as db:
            db.execute("select 1").fetchone()
    except Exception as exc:
        return JSONResponse({"status": "error", "detail": str(exc)[:120]}, status_code=503)
    return {"status": "ok", "storage": "turso" if storage.is_turso() else "sqlite"}


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = auth.optional_user(request)
    return {"auth_required": auth.auth_required(), "user": user, "is_admin": auth.is_admin(user)}


def _otp_hash(email: str, code: str) -> str:
    return hashlib.sha256(f"{email}:{code}".encode("utf-8")).hexdigest()


def _issue_otp(email: str) -> str:
    code = f"{secrets.randbelow(1000000):06d}"
    now = int(time.time())
    with storage.connect() as db:
        db.execute("begin immediate")
        db.execute(
            """insert into email_verifications(email, code_hash, attempts, expires_at, sent_at)
               values(?,?,0,?,?)
               on conflict(email) do update set code_hash=excluded.code_hash, attempts=0,
               expires_at=excluded.expires_at, sent_at=excluded.sent_at""",
            (email, _otp_hash(email, code), now + 600, now),
        )
    return code


def _ensure_starter_workspace(user_id: str) -> None:
    with storage.connect() as db:
        db.execute("begin immediate")
        if db.execute("select 1 from sessions where user_id=? limit 1", (user_id,)).fetchone():
            return
        db.execute("insert into sessions(id, name, user_id) values(?,?,?)", (storage.uid(), "My Workspace", user_id))


@app.post("/api/auth/register", status_code=201)
async def auth_register(body: AuthRegisterInput, request: Request):
    auth.auth_limiter.check_register(auth.client_ip(request))
    email = auth.normalize_email(body.email)
    auth.validate_password(body.password)
    display_name = body.name.strip() or email.split("@", 1)[0]
    pw_hash = await run_in_threadpool(auth.hash_password, body.password)
    uid = storage.uid()
    needs_verify = mailer.verification_enabled()
    admin_env = {e.strip().lower() for e in os.getenv("ADMIN_EMAIL", "").split(",") if e.strip()}
    try:
        with storage.connect() as db:
            db.execute("begin immediate")
            has_users = db.execute("select 1 from users limit 1").fetchone()
            role = "admin" if (email in admin_env or (not admin_env and not has_users)) else "user"
            db.execute(
                "insert into users(id, email, name, password_hash, role, status, token_version, email_verified) values(?,?,?,?,?,'active',1,?)",
                (uid, email, display_name, pw_hash, role, 0 if needs_verify else 1),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists.")

    if needs_verify:
        code = _issue_otp(email)
        try:
            await run_in_threadpool(mailer.send_verification_code, email, code)
        except Exception as exc:
            with storage.connect() as db:
                db.execute("begin immediate")
                db.execute("delete from email_verifications where email=?", (email,))
                db.execute("delete from users where id=?", (uid,))
            raise HTTPException(503, f"Could not send verification email: {exc}") from exc
        storage.log_event(uid, "register_pending_verify", detail=email)
        return JSONResponse({"verification_required": True, "email": email}, status_code=202)

    await run_in_threadpool(_ensure_starter_workspace, uid)
    storage.log_event(uid, "register", detail=email)
    resp = JSONResponse({"user": {"id": uid, "email": email, "name": display_name, "role": role}}, status_code=201)
    auth.set_session_cookie(resp, request, uid, token_version=1)
    return resp


@app.post("/api/auth/verify-email")
async def auth_verify_email(body: VerifyEmailInput, request: Request):
    auth.auth_limiter.check_login(auth.client_ip(request))
    email = auth.normalize_email(body.email)
    code = "".join(ch for ch in body.code if ch.isdigit())
    if len(code) != 6:
        raise HTTPException(422, "Enter the 6-digit verification code.")
    now = int(time.time())
    with storage.connect() as db:
        db.execute("begin immediate")
        user_row = db.execute(
            "select id, email, name, role, status, token_version, email_verified from users where email=?",
            (email,),
        ).fetchone()
        ver = db.execute("select * from email_verifications where email=?", (email,)).fetchone()
        if not user_row or not ver or int(ver["expires_at"]) < now or int(ver["attempts"]) >= 5:
            raise HTTPException(400, "Verification code is invalid or expired. Request a new code.")
        if not hmac.compare_digest(ver["code_hash"], _otp_hash(email, code)):
            db.execute("update email_verifications set attempts=attempts+1 where email=?", (email,))
            raise HTTPException(400, "Incorrect verification code.")
        db.execute("update users set email_verified=1 where id=?", (user_row["id"],))
        db.execute("delete from email_verifications where email=?", (email,))
    if user_row["status"] != "active":
        raise HTTPException(403, "This account has been suspended. Contact an administrator.")
    uid = user_row["id"]
    await run_in_threadpool(_ensure_starter_workspace, uid)
    storage.log_event(uid, "email_verified", detail=email)
    tv = int(user_row["token_version"] or 1)
    resp = JSONResponse({"user": {"id": uid, "email": user_row["email"], "name": user_row["name"], "role": user_row["role"]}})
    auth.set_session_cookie(resp, request, uid, token_version=tv)
    return resp


@app.post("/api/auth/resend-code")
async def auth_resend_code(body: ResendCodeInput):
    email = auth.normalize_email(body.email)
    now = int(time.time())
    with storage.connect() as db:
        user_row = db.execute("select id, email_verified from users where email=?", (email,)).fetchone()
        ver = db.execute("select sent_at from email_verifications where email=?", (email,)).fetchone()
    if not user_row or user_row["email_verified"]:
        return {"ok": True}
    if ver and now - int(ver["sent_at"]) < 60:
        raise HTTPException(429, "Please wait a minute before requesting a new verification code.")
    code = _issue_otp(email)
    try:
        await run_in_threadpool(mailer.send_verification_code, email, code)
    except Exception as exc:
        raise HTTPException(503, f"Could not send verification email: {exc}") from exc
    return {"ok": True}


@app.post("/api/auth/login")
async def auth_login(body: AuthLoginInput, request: Request):
    auth.auth_limiter.check_login(auth.client_ip(request))
    email = auth.normalize_email(body.email)
    with storage.connect() as db:
        row = db.execute(
            "select id, email, name, password_hash, role, status, token_version, email_verified from users where email=?",
            (email,),
        ).fetchone()
    if not row:
        raise HTTPException(401, "Invalid email or password.")
    ok = await run_in_threadpool(auth.verify_password, body.password, row["password_hash"])
    if not ok:
        raise HTTPException(401, "Invalid email or password.")
    if row["status"] != "active":
        raise HTTPException(403, "This account has been suspended. Contact an administrator.")
    if mailer.verification_enabled() and not row["email_verified"]:
        return JSONResponse(
            {"detail": "Please verify your email address before signing in.", "verification_required": True, "email": email},
            status_code=403,
        )
    tv = int(row["token_version"] or 1)
    storage.log_event(row["id"], "login")
    resp = JSONResponse({"user": {"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"]}})
    auth.set_session_cookie(resp, request, row["id"], token_version=tv)
    return resp


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    resp = JSONResponse({"ok": True})
    auth.clear_session_cookie(resp, request)
    return resp


@app.get("/api/status")
def status():
    config = agent.configuration()
    return {
        "configured": bool(config["key"]),
        "model": config["model"],
        "auth_required": auth.auth_required(),
        "max_upload_bytes": data.max_bytes(),
    }


def _mask_key(key: str) -> str:
    if not key:
        return ""
    return "••••" + key[-4:] if len(key) >= 4 else "••••"


def _admin_llm_payload() -> dict:
    cfg = agent.configuration()
    overrides = storage.get_settings()
    return {
        "base_url": cfg["base"],
        "model": cfg["model"],
        "has_api_key": bool(cfg["key"]),
        "api_key_hint": _mask_key(cfg["key"]),
        "source": "database" if any(overrides.values()) else "env",
    }


@app.get("/api/admin/llm")
def get_admin_llm(_admin: dict = Depends(auth.require_admin)):
    return _admin_llm_payload()


@app.post("/api/admin/llm")
def update_admin_llm(body: AdminLLMInput, _admin: dict = Depends(auth.require_admin)):
    base_url = body.base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise HTTPException(422, "Enter a valid http:// or https:// provider Base URL.")
    model = body.model.strip()
    if not model:
        raise HTTPException(422, "Enter a model name.")
    updates: dict[str, str | None] = {
        "llm_base_url": base_url,
        "llm_model": model,
    }
    if body.clear_api_key:
        updates["llm_api_key"] = None
    elif body.api_key and body.api_key.strip():
        updates["llm_api_key"] = auth.encrypt_secret(body.api_key.strip())
    storage.set_settings(updates)
    return _admin_llm_payload()


@app.post("/api/admin/llm/reset")
def reset_admin_llm(_admin: dict = Depends(auth.require_admin)):
    storage.set_settings({"llm_base_url": None, "llm_model": None, "llm_api_key": None})
    return _admin_llm_payload()


@app.get("/api/sessions")
def sessions(user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        return [dict(r) for r in db.execute("""
            SELECT s.*,
                   (SELECT d.name FROM datasets d WHERE d.session_id = s.id ORDER BY d.rowid DESC LIMIT 1) AS dataset_name,
                   (SELECT COUNT(*) FROM data_versions v JOIN datasets d ON d.id = v.dataset_id WHERE d.session_id = s.id) AS version_count
            FROM sessions s WHERE s.user_id = ? ORDER BY s.rowid DESC
        """, (user["id"],))]


@app.post("/api/sessions", status_code=201)
def new_session(body: SessionInput, user: dict = Depends(auth.current_user)):
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a workspace name.")
    sid = storage.uid()
    with storage.connect() as db:
        db.execute("insert into sessions(id,name,user_id) values(?,?,?)", (sid, name, user["id"]))
    return {"id": sid}


@app.patch("/api/sessions/{sid}")
def rename_session(sid: str, body: SessionInput, user: dict = Depends(auth.current_user)):
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a workspace name.")
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        db.execute("update sessions set name=? where id=? and user_id=?", (name, sid, user["id"]))
    return {"id": sid, "name": name}


@app.delete("/api/sessions/{sid}")
def remove_session(sid: str, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        if not storage.delete_session(db, sid, user["id"]):
            raise HTTPException(404, "Workspace not found.")
    storage.log_event(user["id"], "session_deleted", session_id=sid)
    return {"deleted": True}


@app.get("/api/sessions/{sid}")
def workspace(sid: str, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        session = check_session(db, sid, user["id"])
        datasets = []
        for row in db.execute("select id,name from datasets where session_id=? order by rowid", (sid,)):
            head = storage.version(db,sid,row["id"])
            history = [dict(v) for v in db.execute("select id,number,title,created,row_count from data_versions where dataset_id=? order by number desc",(row["id"],))]
            datasets.append({"id":row["id"],"name":row["name"],"revision":head["id"],"number":head["number"],
                             "columns":json.loads(head["profile_json"]),"row_count":head["row_count"],"history":history})
        revisions = [dict(r) for r in db.execute("""select r.id,r.artifact_id,v.id as data_revision,
                    v.dataset_id,v.number as data_number,r.title,r.version,r.created,json_extract(r.code,'$.display_label') as display_label,
                    (json_type(r.code,'$.report')='object' or json_type(r.code,'$.analysis')='object') as has_report from revisions r
                    left join data_versions v on v.id=coalesce(r.bound_version,r.data_revision)
                    where r.session_id=? and r.state='ready' order by r.rowid""",(sid,))]
        proposals = [dict(r) for r in db.execute("""select p.id,p.dataset_id,p.title,p.state,p.base,p.affected,
                     v.number as saved_number from proposals p join datasets d on p.dataset_id=d.id
                     left join data_versions v on v.id=p.saved_version where d.session_id=?""",(sid,))]
        messages = []
        for r in db.execute("select * from messages where session_id=? order by id", (sid,)):
            item = dict(r)
            raw_refs = item.pop("refs_json", None)
            item["references"] = json.loads(raw_refs) if raw_refs else []
            if item["role"] == "assistant":
                item["rendered"] = markdown(item["body"])
            messages.append(item)
        return {**dict(session), "datasets":datasets,"revisions":revisions,"messages":messages,"proposals":proposals}


@app.post("/api/sessions/{sid}/datasets", status_code=201)
async def upload(sid: str, request: Request, name: str = Query(min_length=1, max_length=240), user: dict = Depends(auth.current_user)):
    name = PurePosixPath(name.replace("\\", "/")).name
    with storage.connect() as db:
        check_session(db, sid, user["id"])
    limit_bytes = data.max_bytes()
    limit_mb = int(round(limit_bytes / (1024 * 1024)))
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > limit_bytes:
            raise HTTPException(413, f"Choose a file no larger than {limit_mb} MiB.")
        content.extend(chunk)
    def save():
        raw = bytes(content)
        columns, rows = data.parse_file(name, raw)
        stats = data.profile(columns, rows)
        with storage.connect() as db:
            did, _ = storage.add_data(db, sid, name, raw, columns, rows, stats)
            storage.message(db, sid, "event", f"Imported {name} · {len(rows):,} rows")
        storage.log_event(user["id"], "upload", session_id=sid, detail=f"{name} ({max(1, len(raw) // 1024)} KB, {len(rows)} rows)")
        return {"id": did}
    return await run_in_threadpool(save)


@app.get("/api/sessions/{sid}/datasets/{did}/rows")
def dataset_rows(sid: str, did: str, search: str = Query("", max_length=300), sort: str | None = None,
                 descending: bool = False, offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=200),
                 revision: str | None = None, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        record = require_dataset(db,sid,did,revision)
    page = data.page(json.loads(record["columns_json"]),json.loads(record["rows_json"]),search,sort,descending,offset,limit)
    return {**page,"columns":json.loads(record["profile_json"]),"row_count":record["row_count"],"revision":record["revision"]}


@app.get("/api/sessions/{sid}/datasets/{did}/export")
def export_csv(sid: str, did: str, revision: str, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        dataset = require_dataset(db, sid, did, revision)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    def csv_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    writer.writerow([csv_cell(c) for c in json.loads(dataset["columns_json"])])
    writer.writerows([csv_cell(v) for v in row] for row in json.loads(dataset["rows_json"]))
    filename = PurePosixPath(dataset["name"]).stem + f"-v{dataset['version']}.csv"
    return Response(stream.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition":"attachment; filename*=UTF-8''"+quote(filename, safe="")})


@app.post("/api/sessions/{sid}/chat")
async def chat(sid: str, body: ChatInput, user: dict = Depends(auth.current_user)):
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(422, "Enter a message.")
    rate_limited_detail: str | None = None
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        try:
            auth.limiter.check(user["id"], user_daily_limit=user.get("rate_limit_day"))
        except HTTPException as exc:
            if exc.status_code == 429:
                storage.log_event(user["id"], "rate_limited", session_id=sid, status="error", detail=exc.detail, db=db)
                rate_limited_detail = exc.detail
            else:
                raise
        if rate_limited_detail is None:
            dataset = require_dataset(db,sid,body.dataset_id,body.dataset_revision) if body.dataset_id else None
            selected = storage.revision(db, sid, body.revision_id) if body.revision_id else None
            if body.revision_id and (not selected or selected["state"] != "ready"):
                raise HTTPException(404, "Selected output is unavailable.")
            if selected and agent.is_redesign(prompt) and not body.refresh_output:
                bound = selected["bound_version"] or selected["data_revision"]
                if bound:
                    linked = db.execute("select dataset_id from data_versions where id=?", (bound,)).fetchone()
                    dataset = require_dataset(db,sid,linked["dataset_id"],bound)
                else:
                    dataset = None
            if body.refresh_output:
                if not selected or not dataset:
                    raise HTTPException(422,"Choose a dataset and a saved dashboard to update.")
                head = editor_api.require_version(db,sid,dataset["id"])
                if selected["data_revision"] != head["original_revision"] or dataset["revision"] != head["id"]:
                    raise HTTPException(409,"Reopen the linked dataset's current version before updating the dashboard.")
                latest = db.execute("select id from revisions where artifact_id=? and state='ready' order by version desc limit 1",(selected["artifact_id"],)).fetchone()
                if latest["id"] != selected["id"]:
                    raise HTTPException(409,"Select the latest dashboard version to update it.")
            recent = db.execute("select role,body from messages where session_id=? and role in ('user','assistant') order by id desc limit 4", (sid,)).fetchall()[::-1]
            if dataset and dataset.get("version", 1) > 1:
                v1 = db.execute("select id from data_versions where dataset_id=? and number=1", (dataset["id"],)).fetchone()
                if v1:
                    dataset["baseline"] = storage.dataset(db, sid, dataset["id"], v1["id"])
            if body.reference_session_id:
                if body.reference_session_id == sid or not db.execute("select 1 from sessions where id=? and user_id=?", (body.reference_session_id, user["id"])).fetchone():
                    raise HTTPException(404, "Referenced workspace not found.")
            refs = memory.recall(db, sid, prompt, explicit_sid=body.reference_session_id, user_id=user["id"])
            ref_badges = [{"id": r["session_id"], "name": r["workspace_name"]} for r in refs]
            storage.message(db, sid, "user", prompt, refs=ref_badges if body.reference_session_id else None)
    if rate_limited_detail is not None:
        raise HTTPException(429, rate_limited_detail)
    token = memory.CURRENT_REFS.set(refs)
    usage_log: list[dict] = []
    u_token = agent.USAGE_COLLECTOR.set(usage_log)
    try:
        result = await agent.respond(prompt,dataset,selected,recent,refresh_output=body.refresh_output)
        if body.refresh_output:
            if not isinstance(result,agent.Artifact):
                raise agent.ProviderError("The provider did not return an updated dashboard. The saved version is available.")
            result = result.model_copy(update={"intent":"revise"})
        if isinstance(result, edits.Plan):
            if not dataset:
                raise agent.ProviderError("Import or select a dataset before requesting an edit.",422)
            with storage.connect() as db:
                db.execute("begin immediate")
                prepared = editor_api.prepare(db,sid,dataset["id"],dataset["revision"],result.title,result.operations)
            pt = sum(u.get("prompt_tokens", 0) for u in usage_log)
            ct = sum(u.get("completion_tokens", 0) for u in usage_log)
            ms = sum(u.get("latency_ms", 0) for u in usage_log)
            last_u = usage_log[-1] if usage_log else {}
            storage.log_event(
                user["id"], "dataset_edit", session_id=sid,
                model=last_u.get("model"), key_id=last_u.get("key_id"),
                prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, detail=result.title,
            )
            return prepared
        if isinstance(result, agent.Artifact):
            frames.validate(result)
            if result.intent == "revise" and not selected:
                raise agent.ProviderError("Select the output you want to revise and try again.", 422)
    except (agent.ProviderError, ValueError) as exc:
        detail = str(exc)
        pt = sum(u.get("prompt_tokens", 0) for u in usage_log)
        ct = sum(u.get("completion_tokens", 0) for u in usage_log)
        ms = sum(u.get("latency_ms", 0) for u in usage_log)
        last_u = usage_log[-1] if usage_log else {}
        storage.log_event(
            user["id"], "llm_error", session_id=sid,
            model=last_u.get("model"), key_id=last_u.get("key_id"),
            prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, status="error", detail=detail,
        )
        with storage.connect() as db:
            storage.message(db, sid, "error", detail)
        raise HTTPException(getattr(exc, "status", 422), detail) from exc
    finally:
        agent.USAGE_COLLECTOR.reset(u_token)
        memory.CURRENT_REFS.reset(token)
    pt = sum(u.get("prompt_tokens", 0) for u in usage_log)
    ct = sum(u.get("completion_tokens", 0) for u in usage_log)
    ms = sum(u.get("latency_ms", 0) for u in usage_log)
    last_u = usage_log[-1] if usage_log else {}
    with storage.connect() as db:
        if isinstance(result, agent.Reply):
            storage.message(db, sid, "assistant", result.markdown, refs=ref_badges or None)
            storage.log_event(
                user["id"], "chat", session_id=sid,
                model=last_u.get("model"), key_id=last_u.get("key_id"),
                prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, db=db,
            )
            return {"type": "markdown"}
        rid = storage.create_revision(db, sid, dataset["revision"] if dataset else None,
                                      result, selected if result.intent == "revise" else None,
                                      refs=ref_badges or None)
        storage.log_event(
            user["id"], "dashboard_built", session_id=sid,
            model=last_u.get("model"), key_id=last_u.get("key_id"),
            prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, detail=result.title, db=db,
        )
        return {"type": "preview", "revision": rid, "repairable":result.execution in ("draw","analysis")}


@app.get("/api/sessions/{sid}/frames/{rid}", response_class=HTMLResponse)
def frame(sid: str, rid: str, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        rev = storage.revision(db, sid, rid)
        if not rev or rev["state"] not in ("pending", "retry", "ready"):
            raise HTTPException(404, "Output unavailable.")
        ver = db.execute("select dataset_id from data_versions where id=?",(rev["bound_version"] or rev["data_revision"],)).fetchone()
        dataset = require_dataset(db,sid,ver["dataset_id"],rev["bound_version"] or rev["data_revision"]) if ver else None
        original = (require_dataset(db,sid,ver["dataset_id"],rev["data_revision"])
                    if dataset and dataset["version"] > 1 and json.loads(rev["code"]).get("report") else None)
    html, policy = frames.document(rev, dataset, original)
    return HTMLResponse(html, headers={"Content-Security-Policy": policy+"; frame-ancestors 'self'"})


@app.get("/api/sessions/{sid}/outputs/{rid}/code")
def output_code(sid:str,rid:str, user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        check_session(db, sid, user["id"])
        rev = storage.revision(db,sid,rid)
        if not rev or rev["state"] != "ready":
            raise HTTPException(404,"Saved output not found.")
        return json.loads(rev["code"])


class PreviewFailure(BaseModel):
    detail: str = Field(max_length=200)


@app.post("/api/sessions/{sid}/frames/{rid}/repair")
async def repair_preview(sid: str, rid: str, failure: PreviewFailure, user: dict = Depends(auth.current_user)):
    try:
        with storage.connect() as db:
            db.execute("begin immediate")
            check_session(db, sid, user["id"])
            auth.limiter.check(user["id"], user_daily_limit=user.get("rate_limit_day"))
            revision = storage.revision(db,sid,rid)
            if not revision or revision["state"] != "pending" or json.loads(revision["code"]).get("execution") not in ("draw","analysis"):
                raise HTTPException(409,"This preview is no longer eligible for a repair.")
            version = db.execute("select profile_json from data_versions where id=?", (revision["bound_version"],)).fetchone()
            columns = [c["name"] for c in json.loads(version["profile_json"])]
            db.execute("update revisions set state='failed' where id=?",(rid,))
    except HTTPException as exc:
        if exc.status_code == 429:
            storage.log_event(user["id"], "rate_limited", session_id=sid, status="error", detail=exc.detail)
        raise
    usage_log: list[dict] = []
    u_token = agent.USAGE_COLLECTOR.set(usage_log)
    try:
        output = await agent.repair_artifact(revision, failure.detail, columns)
    except (agent.ProviderError, ValueError) as exc:
        pt = sum(u.get("prompt_tokens", 0) for u in usage_log)
        ct = sum(u.get("completion_tokens", 0) for u in usage_log)
        ms = sum(u.get("latency_ms", 0) for u in usage_log)
        last_u = usage_log[-1] if usage_log else {}
        storage.log_event(
            user["id"], "llm_error", session_id=sid,
            model=last_u.get("model"), key_id=last_u.get("key_id"),
            prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, status="error", detail=str(exc),
        )
        raise HTTPException(getattr(exc,"status",422),str(exc)) from exc
    finally:
        agent.USAGE_COLLECTOR.reset(u_token)
    pt = sum(u.get("prompt_tokens", 0) for u in usage_log)
    ct = sum(u.get("completion_tokens", 0) for u in usage_log)
    ms = sum(u.get("latency_ms", 0) for u in usage_log)
    last_u = usage_log[-1] if usage_log else {}
    storage.log_event(
        user["id"], "repair", session_id=sid,
        model=last_u.get("model"), key_id=last_u.get("key_id"),
        prompt_tokens=pt, completion_tokens=ct, latency_ms=ms, detail=failure.detail,
    )
    with storage.connect() as db:
        base = storage.revision(db,sid,revision["base"]) if revision["base"] else None
        rev_refs = json.loads(revision["refs_json"]) if "refs_json" in revision.keys() and revision["refs_json"] else None
        replacement = storage.create_revision(db,sid,revision["bound_version"],output,base,refs=rev_refs)
        db.execute("update revisions set state='retry' where id=?",(replacement,))
    return {"revision":replacement}


@app.post("/api/sessions/{sid}/frames/{rid}/{result}")
def acknowledge(sid: str, rid: str, result: Literal["ready", "error"], user: dict = Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        check_session(db, sid, user["id"])
        rev = storage.revision(db, sid, rid)
        if not rev:
            raise HTTPException(404, "Output not found.")
        if rev["state"] not in ("pending","retry"):
            return {"state": rev["state"]}
        if result == "error":
            db.execute("update revisions set state='failed' where id=?", (rid,))
            storage.message(db, sid, "error", "The generated output failed to initialize. The previous output is still available.")
            return {"state": "failed"}
        latest = db.execute("select id,version from revisions where artifact_id=? and state='ready' order by version desc limit 1", (rev["artifact_id"],)).fetchone()
        if latest and latest["id"] != rev["base"]:
            raise HTTPException(409, "A newer output version exists. Select the latest version before revising it.")
        version = latest["version"] + 1 if latest else 1
        db.execute("update revisions set version=?,state='ready' where id=?", (version, rid))
        rev_refs = json.loads(rev["refs_json"]) if "refs_json" in rev.keys() and rev["refs_json"] else None
        storage.message(db, sid, "assistant", rev["explanation"], rid, refs=rev_refs)
        return {"state": "ready", "version": version}


app.mount("/", StaticFiles(directory=storage.ROOT / "frontend", html=True), name="frontend")
