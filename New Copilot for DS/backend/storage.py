"""Single local SQLite store. A published output points to one immutable import."""
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from . import edits, turso
from .data import profile

ROOT = Path(__file__).resolve().parents[1]
LOCAL_USER_ID = "local"
_CACHE_LOCK = threading.Lock()
_CACHE_TTL = 10.0
_SETTINGS_CACHE: dict[str, tuple[float, dict[str, str]]] = {}
_KEYS_CACHE: dict[str, tuple[float, list[dict]]] = {}


def _cache_scope() -> str:
    url = os.getenv("TURSO_DATABASE_URL", "").strip()
    if url:
        return "turso:" + url
    return "sqlite:" + str(os.getenv("COPILOT_STORAGE", ROOT / "storage"))


def invalidate_caches() -> None:
    with _CACHE_LOCK:
        _SETTINGS_CACHE.clear()
        _KEYS_CACHE.clear()


def is_turso() -> bool:
    return bool(os.getenv("TURSO_DATABASE_URL", "").strip())


def uid():
    return uuid4().hex


@contextmanager
def connect():
    if is_turso():
        db = turso.TursoConnection(
            os.environ["TURSO_DATABASE_URL"],
            os.getenv("TURSO_AUTH_TOKEN", ""),
            client=turso.shared_client(),
        )
        db.execute("pragma foreign_keys=on")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return

    directory = Path(os.getenv("COPILOT_STORAGE", ROOT / "storage"))
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "workspace.sqlite3", timeout=8)
    db.row_factory = sqlite3.Row
    db.execute("pragma foreign_keys=on")
    try:
        with db:
            yield db
    finally:
        db.close()


def init():
    with connect() as db:
        remote = is_turso()
        if not remote:
            db.execute("pragma journal_mode=wal")
        ddl = [
            """CREATE TABLE IF NOT EXISTS users(
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            """CREATE TABLE IF NOT EXISTS sessions(
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                user_id TEXT NOT NULL DEFAULT 'local',
                created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            """CREATE TABLE IF NOT EXISTS datasets(
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                revision TEXT NOT NULL UNIQUE, name TEXT NOT NULL, original BLOB NOT NULL,
                columns_json TEXT NOT NULL, rows_json TEXT NOT NULL, profile_json TEXT NOT NULL,
                row_count INTEGER NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            "CREATE INDEX IF NOT EXISTS dataset_session ON datasets(session_id)",
            """CREATE TABLE IF NOT EXISTS messages(
                id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL, body TEXT NOT NULL, revision_id TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            "CREATE INDEX IF NOT EXISTS message_session ON messages(session_id,id)",
            """CREATE TABLE IF NOT EXISTS revisions(
                id TEXT PRIMARY KEY, artifact_id TEXT NOT NULL, session_id TEXT NOT NULL REFERENCES sessions(id),
                data_revision TEXT REFERENCES datasets(revision), title TEXT NOT NULL, code TEXT NOT NULL,
                explanation TEXT NOT NULL, base TEXT, version INTEGER, state TEXT NOT NULL,
                created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(artifact_id,version)
            )""",
            "CREATE INDEX IF NOT EXISTS revision_session ON revisions(session_id,state)",
            """CREATE TABLE IF NOT EXISTS app_settings(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            """CREATE TABLE IF NOT EXISTS activity_events(
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT,
                event_type TEXT NOT NULL,
                model TEXT,
                key_id TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ok',
                detail TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            "CREATE INDEX IF NOT EXISTS activity_created ON activity_events(created)",
            "CREATE INDEX IF NOT EXISTS activity_user ON activity_events(user_id,id)",
            """CREATE TABLE IF NOT EXISTS llm_keys(
                id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                base_url TEXT NOT NULL,
                model TEXT NOT NULL,
                api_key_enc TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 100,
                enabled INTEGER NOT NULL DEFAULT 1,
                requests_count INTEGER NOT NULL DEFAULT 0,
                tokens_total INTEGER NOT NULL DEFAULT 0,
                last_used TEXT,
                last_error TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP
            )""",
            """CREATE TABLE IF NOT EXISTS email_verifications(
                email TEXT PRIMARY KEY,
                code_hash TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                expires_at INTEGER NOT NULL,
                sent_at INTEGER NOT NULL
            )""",
        ]
        for stmt in ddl:
            db.execute(stmt)
        if not remote and getattr(db, "in_transaction", False):
            db.commit()
        db.execute("begin immediate")
        user_cols = {r["name"] for r in db.execute("pragma table_info(users)")}
        if "role" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
        if "status" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
        if "token_version" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1")
        if "rate_limit_day" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN rate_limit_day INTEGER")
        if "last_seen" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN last_seen TEXT")
        if "email_verified" not in user_cols:
            db.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 1")
        if "user_id" not in {r["name"] for r in db.execute("pragma table_info(sessions)")}:
            db.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'local'")
        db.execute("CREATE INDEX IF NOT EXISTS session_user ON sessions(user_id)")
        db.execute("""CREATE TABLE IF NOT EXISTS data_versions(
            id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id), number INTEGER NOT NULL,
            title TEXT NOT NULL, patch TEXT, checkpoint TEXT, profile_json TEXT NOT NULL, row_count INTEGER NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(dataset_id,number))""")
        db.execute("""INSERT OR IGNORE INTO data_versions(id,dataset_id,number,title,profile_json,row_count)
            SELECT revision,id,1,'Original upload',profile_json,row_count FROM datasets""")
        if "bound_version" not in {r["name"] for r in db.execute("pragma table_info(revisions)")}:
            db.execute("ALTER TABLE revisions ADD COLUMN bound_version TEXT REFERENCES data_versions(id)")
        if "refs_json" not in {r["name"] for r in db.execute("pragma table_info(messages)")}:
            db.execute("ALTER TABLE messages ADD COLUMN refs_json TEXT")
        if "refs_json" not in {r["name"] for r in db.execute("pragma table_info(revisions)")}:
            db.execute("ALTER TABLE revisions ADD COLUMN refs_json TEXT")
        db.execute("""CREATE TABLE IF NOT EXISTS proposals(
            id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id), base TEXT NOT NULL REFERENCES data_versions(id),
            title TEXT NOT NULL, patch TEXT, affected INTEGER NOT NULL, state TEXT NOT NULL,
            saved_version TEXT REFERENCES data_versions(id), created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("CREATE INDEX IF NOT EXISTS proposal_dataset ON proposals(dataset_id)")
        # A stopped browser can leave an uncommitted preview.
        db.execute("delete from revisions where state in ('pending','retry') and created < datetime('now','-1 day')")
        db.execute("delete from activity_events where created < datetime('now','-90 day')")
    invalidate_caches()


def add_data(db, sid, name, raw, columns, rows, stats):
    did, revision = uid(), uid()
    db.execute("insert into datasets(id,session_id,revision,name,original,columns_json,rows_json,profile_json,row_count) values(?,?,?,?,?,?,?,?,?)",
               (did, sid, revision, name, raw, json.dumps(columns), json.dumps(rows, allow_nan=False), json.dumps(stats), len(rows)))
    db.execute("""insert into data_versions(id,dataset_id,number,title,profile_json,row_count)
               values(?,?,1,'Original upload',?,?)""", (revision,did,json.dumps(stats),len(rows)))
    return did, revision


def message(db, sid, role, body, revision=None, refs=None):
    refs_val = json.dumps(refs) if refs else None
    db.execute("insert into messages(session_id,role,body,revision_id,refs_json) values(?,?,?,?,?)",
               (sid, role, body, revision, refs_val))



def version(db, sid, did, vid=None):
    sql = """select v.*,d.name,d.revision as original_revision from data_versions v
             join datasets d on d.id=v.dataset_id where d.session_id=? and d.id=?"""
    if vid:
        return db.execute(sql+" and v.id=?", (sid,did,vid)).fetchone()
    return db.execute(sql+" order by v.number desc limit 1", (sid,did)).fetchone()


def snapshot(db, ver):
    did, number = ver["dataset_id"], ver["number"]
    checkpoint = db.execute("""select number,checkpoint from data_versions where dataset_id=?
        and number<=? and checkpoint is not null order by number desc limit 1""", (did,number)).fetchone()
    if checkpoint:
        cached = json.loads(checkpoint["checkpoint"])
        sheet = edits.Sheet(cached["columns"],cached["rows"])
        start = checkpoint["number"]
    else:
        original = db.execute("select columns_json,rows_json from datasets where id=?", (did,)).fetchone()
        sheet = edits.Sheet(json.loads(original["columns_json"]),
                            {str(i):row for i,row in enumerate(json.loads(original["rows_json"]),1)})
        start = 1
    for row in db.execute("select patch from data_versions where dataset_id=? and number>? and number<=? order by number", (did,start,number)):
        edits.replay(sheet,json.loads(row["patch"]))
    return sheet


def dataset(db, sid, did, vid=None):
    ver = version(db,sid,did,vid)
    if ver is None:
        return None
    sheet = snapshot(db,ver)
    return {"id":did,"name":ver["name"],"revision":ver["id"],"version":ver["number"],
            "columns_json":json.dumps(sheet.columns),"rows_json":json.dumps(list(sheet.rows.values())),
            "profile_json":ver["profile_json"],"row_count":ver["row_count"]}


def save_version(db, proposal, current, sheet, patch):
    vid, number = uid(), current["number"]+1
    values = list(sheet.rows.values())
    checkpoint = json.dumps({"columns":sheet.columns,"rows":sheet.rows}) if number % 25 == 0 else None
    db.execute("""insert into data_versions(id,dataset_id,number,title,patch,checkpoint,profile_json,row_count)
               values(?,?,?,?,?,?,?,?)""",(vid,current["dataset_id"],number,proposal["title"],patch,checkpoint,
                                            json.dumps(profile(sheet.columns,values)),len(values)))
    return vid


def revision(db, sid, rid):
    return db.execute("select * from revisions where id=? and session_id=?", (rid, sid)).fetchone()


def create_revision(db, sid, data_revision, result, base=None, published=False, refs=None):
    rid = uid()
    root = db.execute("""select d.revision from datasets d join data_versions v on v.dataset_id=d.id
                        where v.id=? and d.session_id=?""",(data_revision,sid)).fetchone() if data_revision else None
    if data_revision and root is None:
        raise ValueError("The linked dataset revision does not exist.")
    refs_val = json.dumps(refs) if refs else None
    db.execute("""insert into revisions(id,artifact_id,session_id,data_revision,bound_version,title,code,explanation,base,version,state,refs_json)
                  values(?,?,?,?,?,?,?,?,?,?,?,?)""",
               (rid, base["artifact_id"] if base else uid(), sid, root[0] if root else None, data_revision, result.title,
                json.dumps(result.model_dump(include={"html", "css", "javascript", "report", "styling", "design_brief", "execution", "analysis"}, exclude_none=True)),
                result.markdown, base["id"] if base else None, 1 if published else None, "ready" if published else "pending", refs_val))
    return rid


def delete_session(db, sid: str, user_id: str) -> bool:
    if not db.execute("select 1 from sessions where id=? and user_id=?", (sid, user_id)).fetchone():
        return False
    db.execute("delete from proposals where dataset_id in (select id from datasets where session_id=?)", (sid,))
    db.execute("delete from revisions where session_id=?", (sid,))
    db.execute("delete from messages where session_id=?", (sid,))
    db.execute("delete from data_versions where dataset_id in (select id from datasets where session_id=?)", (sid,))
    db.execute("delete from datasets where session_id=?", (sid,))
    db.execute("delete from sessions where id=? and user_id=?", (sid, user_id))
    return True


def _db_ready() -> bool:
    if is_turso():
        return True
    directory = Path(os.getenv("COPILOT_STORAGE", ROOT / "storage"))
    return (directory / "workspace.sqlite3").exists()


def get_settings(keys: tuple[str, ...] | None = ("llm_base_url", "llm_model", "llm_api_key")) -> dict[str, str]:
    if not _db_ready():
        return {}
    scope = _cache_scope()
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _SETTINGS_CACHE.get(scope)
        if cached and cached[0] > now:
            all_rows = cached[1]
            return dict(all_rows) if keys is None else {k: v for k, v in all_rows.items() if k in keys}
    try:
        with connect() as db:
            rows = db.execute("select key, value from app_settings").fetchall()
        all_rows = {r["key"]: r["value"] for r in rows}
        with _CACHE_LOCK:
            _SETTINGS_CACHE[scope] = (now + _CACHE_TTL, all_rows)
        if keys is None:
            return dict(all_rows)
        return {k: v for k, v in all_rows.items() if k in keys}
    except Exception:
        return {}


def set_settings(values: dict[str, str | None]) -> None:
    with connect() as db:
        db.execute("begin immediate")
        for key, value in values.items():
            if value is None or value == "":
                db.execute("delete from app_settings where key=?", (key,))
            else:
                db.execute(
                    "insert into app_settings(key, value, updated) values(?, ?, CURRENT_TIMESTAMP) "
                    "on conflict(key) do update set value=excluded.value, updated=CURRENT_TIMESTAMP",
                    (key, value),
                )
    invalidate_caches()


def log_event(
    user_id: str,
    event_type: str,
    session_id: str | None = None,
    model: str | None = None,
    key_id: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: int = 0,
    status: str = "ok",
    detail: str | None = None,
    db=None,
) -> None:
    if not _db_ready():
        return
    note = detail[:200] if detail else None
    params = (
        user_id,
        session_id,
        event_type,
        model,
        key_id,
        int(prompt_tokens or 0),
        int(completion_tokens or 0),
        int(latency_ms or 0),
        status,
        note,
    )
    sql = """insert into activity_events
             (user_id, session_id, event_type, model, key_id, prompt_tokens, completion_tokens, latency_ms, status, detail)
             values(?,?,?,?,?,?,?,?,?,?)"""
    try:
        if db is not None:
            db.execute(sql, params)
            if user_id and user_id != LOCAL_USER_ID:
                db.execute("update users set last_seen=CURRENT_TIMESTAMP where id=?", (user_id,))
            return
        with connect() as conn:
            conn.execute(sql, params)
            if user_id and user_id != LOCAL_USER_ID:
                conn.execute("update users set last_seen=CURRENT_TIMESTAMP where id=?", (user_id,))
    except Exception:
        pass


def list_active_llm_keys() -> list[dict]:
    if not _db_ready():
        return []
    scope = _cache_scope()
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _KEYS_CACHE.get(scope)
        if cached and cached[0] > now:
            return [dict(r) for r in cached[1]]
    try:
        with connect() as db:
            rows = [dict(r) for r in db.execute("select * from llm_keys where enabled=1 order by priority asc, created asc")]
        with _CACHE_LOCK:
            _KEYS_CACHE[scope] = (now + _CACHE_TTL, rows)
        return [dict(r) for r in rows]
    except Exception:
        return []


def record_key_usage(key_id: str | None, tokens: int = 0, error: str | None = None) -> None:
    if not key_id or not _db_ready():
        return
    try:
        err_msg = error[:240] if error else None
        with connect() as db:
            db.execute(
                """update llm_keys
                   set requests_count = requests_count + 1,
                       tokens_total = tokens_total + ?,
                       last_used = CURRENT_TIMESTAMP,
                       last_error = ?
                   where id = ?""",
                (max(0, int(tokens or 0)), err_msg, key_id),
            )
        invalidate_caches()
    except Exception:
        pass
