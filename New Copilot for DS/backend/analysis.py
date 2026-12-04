"""Execute the analytical stage against one pinned dataset and hand complete result tables to the page designer."""
import json
import math
import sqlite3
import statistics
import time
from contextlib import closing

from pydantic import BaseModel, ConfigDict, Field


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    sql: str = Field(min_length=1, max_length=4000)


class AnalysisPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    design: str = Field(min_length=1, max_length=1500)
    queries: list[Query] = Field(min_length=1, max_length=6)


class Table(BaseModel):
    columns: list[str]
    rows: list[list[str | int | float | None]]


class Results(BaseModel):
    dataset: str
    version: int
    source_rows: int
    tables: dict[str, Table]
    baseline_version: int | None = None
    baseline_source_rows: int | None = None
    baseline_tables: dict[str, Table] | None = None

    def for_page(self):
        payload = {
            "dataset": self.dataset,
            "version": self.version,
            "source_rows": self.source_rows,
            "columns": {name: t.columns for name, t in self.tables.items()},
            "tables": {name: [dict(zip(t.columns, row)) for row in t.rows] for name, t in self.tables.items()},
        }
        if self.baseline_tables:
            payload["baseline"] = {
                "version": self.baseline_version or 1,
                "source_rows": self.baseline_source_rows if self.baseline_source_rows is not None else 0,
                "tables": {
                    name: [dict(zip(t.columns, row)) for row in t.rows]
                    for name, t in self.baseline_tables.items()
                },
            }
        return payload


class Analysis(BaseModel):
    plan: AnalysisPlan
    data: Results


class Median:
    def __init__(self):
        self.values = []

    def step(self, value):
        if isinstance(value, (int, float)):
            self.values.append(value)

    def finalize(self):
        return statistics.median(self.values) if self.values else None


FUNCTIONS = set(("abs avg ceil coalesce count date datetime dense_rank first_value floor ifnull instr julianday "
                 "lag last_value lead length lower ltrim max median min nth_value ntile nullif percent_rank "
                 "rank replace round row_number rtrim strftime substr sum total trim unixepoch upper like "
                 "cume_dist sqrt pow sign mod iif printf typeof").split())


def authorize(action, arg1, arg2, database, trigger):
    allowed = (action == sqlite3.SQLITE_SELECT or
               action == sqlite3.SQLITE_READ and arg1 == "data" or
               action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in FUNCTIONS)
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def _open_snapshot_db(columns, rows):
    quoted = ['"' + c.replace('"', '""') + '"' for c in columns]
    db = sqlite3.connect(":memory:")
    db.execute("create table data (" + ",".join(quoted) + ")")
    if rows:
        db.executemany("insert into data values (" + ",".join("?" for _ in columns) + ")", rows)
    db.create_aggregate("median", 1, Median)
    if hasattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML"):
        db.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
    db.execute("pragma query_only=on")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 256_000)
    db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 128)
    db.set_authorizer(authorize)
    deadline = time.monotonic() + 5
    db.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
    return db


def _run_single_query(db, sql):
    cursor = db.execute(sql)
    if not cursor.description:
        raise ValueError("Each analysis query must return a table.")
    labels = [c[0] for c in cursor.description]
    if len(set(labels)) != len(labels):
        raise ValueError("Use unique aliases for all result columns.")
    batch = cursor.fetchmany(401)
    if len(batch) > 400:
        raise ValueError("Return complete aggregated tables under 400 rows each. Group the data or explicitly rank a requested top subset.")
    if any(isinstance(v, float) and not math.isfinite(v) for row in batch for v in row):
        raise ValueError("A calculation produced a non-finite value. Check the numeric scale.")
    return Table(columns=labels, rows=batch)


def execute(plan, dataset, baseline=None):
    columns = json.loads(dataset["columns_json"])
    rows = json.loads(dataset["rows_json"])
    # SQLite folds column names case-insensitively. Keep the original names where possible.
    if len({s.casefold() for s in columns}) != len(columns):
        raise ValueError("This analysis needs column names that differ by more than letter case.")
    result = Results(dataset=dataset["name"], version=dataset["version"], source_rows=len(rows), tables={})
    with closing(_open_snapshot_db(columns, rows)) as db:
        for query in plan.queries:
            if query.name in result.tables:
                raise ValueError("Give each result table a different name.")
            try:
                result.tables[query.name] = _run_single_query(db, query.sql)
                if len(json.dumps(result.for_page(), ensure_ascii=False, separators=(",", ":")).encode()) > 18000:
                    raise ValueError("Aggregate the tables further so the full design handoff fits in 18 KB.")
            except sqlite3.Error as exc:
                msg = str(exc)
                if "no such column" in msg.lower():
                    msg += (
                        f" (Available columns in table data: {', '.join(columns)}. "
                        "Use single quotes '...' for string literals and only reference columns exposed by a CTE/subquery.)"
                    )
                raise ValueError(f"Query {query.name}: {msg}") from exc

    if baseline and dataset.get("version", 1) > baseline.get("version", 1):
        b_cols = json.loads(baseline["columns_json"])
        b_rows = json.loads(baseline["rows_json"])
        if len({s.casefold() for s in b_cols}) == len(b_cols):
            b_tables = {}
            with closing(_open_snapshot_db(b_cols, b_rows)) as bdb:
                for query in plan.queries:
                    try:
                        b_tables[query.name] = _run_single_query(bdb, query.sql)
                    except (sqlite3.Error, ValueError):
                        continue
            if b_tables:
                candidate = result.model_copy(update={
                    "baseline_version": baseline.get("version", 1),
                    "baseline_source_rows": len(b_rows),
                    "baseline_tables": b_tables,
                })
                if len(json.dumps(candidate.for_page(), ensure_ascii=False, separators=(",", ":")).encode()) <= 28000:
                    result = candidate
    return Analysis(plan=plan, data=result)
