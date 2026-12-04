"""Deterministic, strictly gated cross-session recall using SQLite FTS5 and compact session cards."""
from __future__ import annotations

from contextlib import closing
from contextvars import ContextVar
import json
import re
import sqlite3

from . import storage

CURRENT_REFS: ContextVar[list[dict] | None] = ContextVar("current_refs", default=None)

_GENERIC_NAMES = {"workspace", "session", "analysis", "untitled", "edits", "verification"}
_CROSS_SESSION_RE = re.compile(
    r"\b(?:other|previous|earlier|prior|past|another|across)\s+(?:workspaces?|sessions?|analyses|projects?|datasets?)\b"
    r"|\bcompare\s+(?:this\s+)?(?:with|to|against)\s+(?:my\s+)?(?:earlier|previous|other|prior)\b",
    re.I,
)
_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "what", "how",
    "compare", "show", "build", "make", "same", "use", "using", "across", "all",
    "other", "previous", "earlier", "prior", "past", "another", "workspace",
    "workspaces", "session", "sessions", "dataset", "datasets", "analysis",
    "analyses", "project", "projects", "dashboard", "chart", "data",
}


def matched_mentions(prompt: str, sessions: list[dict]) -> list[str]:
    """Return session IDs explicitly referenced by @mention or workspace name."""
    if not prompt:
        return []
    hits: list[str] = []
    for row in sessions:
        raw_name = (row["name"] or "").strip()
        if len(raw_name) < 4:
            continue
        escaped = re.escape(raw_name)
        is_generic = raw_name.lower() in _GENERIC_NAMES
        if is_generic:
            pattern = rf"(?:@|(?:workspace|session)\s+){escaped}(?=\W|$)"
        else:
            pattern = rf"(?:@|\b){escaped}(?=\W|$)"
        if re.search(pattern, prompt, re.I):
            hits.append(row["id"])
    return hits


def wants_cross_session(prompt: str) -> bool:
    """Return True only when the user explicitly asks about other/prior workspaces."""
    return bool(prompt and _CROSS_SESSION_RE.search(prompt))


def _query_tokens(prompt: str) -> list[str]:
    tokens = []
    seen = set()
    for tok in re.findall(r"[A-Za-z0-9_]{3,}", prompt.lower()):
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
    return tokens[:12]


def _session_index_text(db, sid: str, name: str) -> tuple[str, str, str, str]:
    ds_parts: list[str] = []
    for ds in db.execute("SELECT name, profile_json FROM datasets WHERE session_id=?", (sid,)):
        cols = [c.get("name", "") for c in json.loads(ds["profile_json"])]
        ds_parts.append(f"{ds['name']} {' '.join(cols)}")
    art_parts: list[str] = []
    for rev in db.execute(
        "SELECT title, code FROM revisions WHERE session_id=? AND state='ready' ORDER BY rowid DESC LIMIT 3",
        (sid,),
    ):
        brief = ""
        try:
            brief = json.loads(rev["code"]).get("design_brief") or ""
        except (ValueError, TypeError):
            brief = ""
        art_parts.append(f"{rev['title']} {brief[:180]}")
    note_parts = [
        m["body"][:220]
        for m in db.execute(
            "SELECT body FROM messages WHERE session_id=? AND role='assistant' ORDER BY id DESC LIMIT 3",
            (sid,),
        )
    ]
    return name, " ".join(ds_parts), " ".join(art_parts), " ".join(note_parts)


def _rank_sessions(db, candidates: list[dict], prompt: str) -> list[str]:
    """Rank candidate sessions via SQLite FTS5 BM25 (with token-overlap fallback)."""
    tokens = _query_tokens(prompt)
    if not tokens or not candidates:
        return []
    docs = [(c["id"], *_session_index_text(db, c["id"], c["name"])) for c in candidates]
    try:
        with closing(sqlite3.connect(":memory:")) as idx:
            idx.execute("CREATE VIRTUAL TABLE docs USING fts5(sid UNINDEXED, name, datasets, artifacts, notes)")
            idx.executemany("INSERT INTO docs VALUES (?,?,?,?,?)", docs)
            fts_query = " OR ".join(f'"{t}"' for t in tokens)
            rows = idx.execute("SELECT sid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs)", (fts_query,)).fetchall()
            return [r[0] for r in rows]
    except sqlite3.Error:
        scored: list[tuple[int, str]] = []
        for sid, name, ds, art, notes in docs:
            blob = f"{name} {ds} {art} {notes}".lower()
            hits = sum(1 for t in tokens if t in blob)
            if hits:
                scored.append((hits, sid))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [sid for _, sid in scored]


def build_card(db, sid: str) -> dict | None:
    """Build a compact, raw-row-free summary card for one session."""
    session = db.execute("SELECT id, name FROM sessions WHERE id=?", (sid,)).fetchone()
    if not session:
        return None

    datasets: list[dict] = []
    for drow in db.execute("SELECT id FROM datasets WHERE session_id=? ORDER BY rowid DESC LIMIT 2", (sid,)):
        rec = storage.dataset(db, sid, drow["id"])
        if not rec:
            continue
        columns = json.loads(rec["columns_json"])
        rows = json.loads(rec["rows_json"])
        prof = json.loads(rec["profile_json"])
        col_idx = {name: i for i, name in enumerate(columns)}
        col_summaries: list[dict] = []
        for entry in prof[:15]:
            cname = entry["name"]
            ctype = entry.get("type", "text")
            summary: dict = {"name": cname, "type": ctype, "missing": entry.get("missing", 0)}
            idx = col_idx.get(cname)
            if idx is not None:
                if ctype == "number":
                    nums = [r[idx] for r in rows if type(r[idx]) in (int, float)]
                    if nums:
                        total = sum(nums)
                        summary.update(
                            sum=round(total, 2),
                            mean=round(total / len(nums), 2),
                            min=min(nums),
                            max=max(nums),
                        )
                elif ctype == "text":
                    summary["distinct"] = len({r[idx] for r in rows if r[idx] is not None})
            col_summaries.append(summary)
        datasets.append({
            "name": rec["name"],
            "version": rec["version"],
            "row_count": rec["row_count"],
            "columns": col_summaries,
        })

    artifacts: list[dict] = []
    for rev in db.execute(
        "SELECT title, version, code FROM revisions WHERE session_id=? AND state='ready' ORDER BY rowid DESC LIMIT 2",
        (sid,),
    ):
        art: dict = {"title": rev["title"], "version": rev["version"]}
        try:
            code = json.loads(rev["code"])
        except (ValueError, TypeError):
            code = {}
        brief = (code.get("design_brief") or "").strip()
        if brief:
            art["design_brief"] = brief[:180]
        tables = ((code.get("analysis") or {}).get("data") or {}).get("tables") or {}
        if isinstance(tables, dict) and tables:
            tname = "summary" if "summary" in tables else next(iter(tables))
            tbl = tables[tname]
            tcols = tbl.get("columns") or []
            trows = tbl.get("rows") or []
            if tcols and trows:
                art["summary_table"] = {
                    "name": tname,
                    "rows": [dict(zip(tcols, row)) for row in trows[:5]],
                }
        artifacts.append(art)

    findings = [
        m["body"][:220]
        for m in db.execute(
            "SELECT body FROM messages WHERE session_id=? AND role='assistant' ORDER BY id DESC LIMIT 2",
            (sid,),
        )
    ]

    return {
        "session_id": sid,
        "workspace_name": session["name"],
        "datasets": datasets,
        "artifacts": artifacts,
        "findings": findings,
    }


def _cap_cards(cards: list[dict], max_chars: int = 2400) -> list[dict]:
    def size(items: list[dict]) -> int:
        return len(json.dumps(items, ensure_ascii=False, separators=(",", ":")))

    kept = list(cards)
    while kept and size(kept) > max_chars:
        trimmed = False
        for card in reversed(kept):
            if card.get("findings"):
                card["findings"] = []
                trimmed = True
                break
            for art in reversed(card.get("artifacts") or []):
                if "summary_table" in art:
                    art.pop("summary_table", None)
                    trimmed = True
                    break
            if trimmed:
                break
        if not trimmed:
            if len(kept) > 1:
                kept.pop()
            else:
                # Last resort: shrink columns on single card
                for ds in kept[0].get("datasets") or []:
                    ds["columns"] = ds.get("columns", [])[:6]
                if size(kept) > max_chars:
                    kept[0]["artifacts"] = kept[0].get("artifacts", [])[:1]
                break
    return kept


def recall(
    db,
    current_sid: str,
    prompt: str,
    explicit_sid: str | None = None,
    limit: int = 3,
    user_id: str = storage.LOCAL_USER_ID,
) -> list[dict]:
    """Return compact summary cards from other sessions owned by user_id when explicitly requested."""
    candidates = [
        dict(r)
        for r in db.execute(
            "SELECT id, name FROM sessions WHERE id != ? AND user_id = ? ORDER BY rowid DESC",
            (current_sid, user_id),
        )
    ]
    if not candidates:
        return []
    valid_ids = {c["id"] for c in candidates}

    chosen: list[str] = []
    if explicit_sid and explicit_sid in valid_ids:
        chosen.append(explicit_sid)

    direct_hits = matched_mentions(prompt, candidates)
    for sid in direct_hits:
        if sid not in chosen:
            chosen.append(sid)

    general_trigger = wants_cross_session(prompt)
    if not chosen and not general_trigger:
        return []

    if general_trigger:
        for sid in _rank_sessions(db, candidates, prompt):
            if sid not in chosen:
                chosen.append(sid)
        for c in candidates:
            if len(chosen) >= limit:
                break
            if c["id"] not in chosen:
                chosen.append(c["id"])

    cards = [card for sid in chosen[:limit] if (card := build_card(db, sid))]
    return _cap_cards(cards)
