"""File parsing and deterministic statistics. Imported row order is stable."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import zipfile
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS, MAX_COLUMNS, MAX_CELLS = 30_000, 120, 600_000
MAX_CELL = 16_384


def max_bytes() -> int:
    from . import storage

    raw = (storage.get_settings(("max_upload_mb",)).get("max_upload_mb") or os.getenv("MAX_UPLOAD_MB", "")).strip()
    if not raw:
        return MAX_BYTES
    try:
        mb = max(1.0, min(50.0, float(raw)))
        return int(mb * 1024 * 1024)
    except ValueError:
        return MAX_BYTES


class DataError(ValueError):
    pass


def scalar(value):
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise DataError("Non-finite numbers cannot be imported.")
        if isinstance(value, int) and abs(value) > 2**53 - 1:
            return str(value)
        return value
    if isinstance(value, str) and len(value) <= MAX_CELL:
        return value if value != "" else None
    raise DataError("Use flat scalar values with at most 16,384 characters per cell.")


def csv_value(value):
    # Preserve identifiers such as 0017 and integers beyond browser precision.
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", value) and len(value) < 80:
        return scalar(float(value) if re.search(r"[.eE]", value) else int(value))
    return scalar(value)


def table(headers, source, convert=scalar):
    columns = [str(c).strip() if c is not None else "" for c in headers]
    if not 1 <= len(columns) <= MAX_COLUMNS:
        raise DataError(f"Use 1 to {MAX_COLUMNS} columns.")
    if any(not c or len(c) > 150 for c in columns) or len(set(columns)) != len(columns):
        raise DataError("Each column needs a unique, nonempty header of at most 150 characters.")
    rows = []
    for index, raw in enumerate(source):
        if len(raw) == 0:
            continue
        if len(raw) != len(columns):
            raise DataError(f"Row {index + 2} has {len(raw)} cells. Expected {len(columns)}.")
        if len(rows) >= min(MAX_ROWS, MAX_CELLS // len(columns)):
            raise DataError("This sheet exceeds the 30,000-row or 600,000-cell import limit.")
        rows.append([convert(v) for v in raw])
    return columns, rows


def unique_fields(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise DataError("JSON rows must have unique field names.")
        record[key] = value
    return record


def parse_file(name, raw):
    limit = max_bytes()
    if not raw or len(raw) > limit:
        limit_mb = int(round(limit / (1024 * 1024)))
        raise DataError(f"Choose a nonempty file no larger than {limit_mb} MiB.")
    ext = Path(name).suffix.lower()
    try:
        if ext == ".csv":
            reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
            return table(next(reader, []), reader, csv_value)
        if ext == ".json":
            records = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_fields)
            if not isinstance(records, list) or not records or not all(isinstance(x, dict) for x in records):
                raise DataError("JSON must be a nonempty array of row objects.")
            keys = list(dict.fromkeys(k for record in records for k in record))
            return table(keys, ([record.get(k) for k in keys] for record in records))
        if ext == ".xlsx":
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(f.file_size for f in archive.infolist()) > 64 * 1024 * 1024:
                    raise DataError("The expanded workbook exceeds the 64 MiB limit.")
            book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
            try:
                sheet = book.worksheets[0]
                if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_ROWS + 1:
                    raise DataError("The first worksheet exceeds the import limits.")
                cells = sheet.values
                return table(next(cells, []), cells)
            finally:
                book.close()
        if ext == ".xls":
            import xlrd
            book = xlrd.open_workbook(file_contents=raw, on_demand=True)
            try:
                sheet = book.sheet_by_index(0)
                def cells(i):
                    values = []
                    for cell in sheet.row(i):
                        if cell.ctype == xlrd.XL_CELL_DATE:
                            values.append(xlrd.xldate.xldate_as_datetime(cell.value, book.datemode))
                        else:
                            values.append(cell.value)
                    return values
                return table(cells(0), (cells(i) for i in range(1, sheet.nrows)))
            finally:
                book.release_resources()
    except DataError:
        raise
    except Exception as exc:
        raise DataError(f"Could not read this {ext.lstrip('.').upper()} file. Check its format, headers and encoding.") from exc
    raise DataError("Choose a CSV, XLSX, XLS or JSON file.")


def profile(columns, rows):
    result = []
    for i, name in enumerate(columns):
        values = [row[i] for row in rows if row[i] is not None]
        entry = {"name": name, "missing": len(rows) - len(values), "type": "empty"}
        if values and all(type(v) in (int, float) for v in values):
            entry.update(type="number", min=min(values), max=max(values))
        elif values and all(type(v) is bool for v in values):
            entry["type"] = "boolean"
        elif values:
            entry["type"] = "text"
        result.append(entry)
    return result


class Calculation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["count", "sum", "mean", "min", "max", "median"]
    column: str | None = None
    group_by: str | list[str] | None = None
    filter_column: str | None = None
    equals: str | int | float | bool | None = None
    limit: int = Field(default=40, ge=1, le=200)


def _resolve_column(name: str, columns: list[str]) -> str | None:
    """Resolve an exact, case-insensitive, or separator-normalized column name."""
    if name in columns:
        return name
    needle = name.strip().casefold()
    if not needle:
        return None
    ci_matches = [c for c in columns if c.strip().casefold() == needle]
    if len(ci_matches) == 1:
        return ci_matches[0]
    norm_needle = re.sub(r"[\s\-_]+", "", needle)
    if norm_needle:
        norm_matches = [c for c in columns if re.sub(r"[\s\-_]+", "", c.casefold()) == norm_needle]
        if len(norm_matches) == 1:
            return norm_matches[0]
    return None


def _normalize_group_by(raw: str | list[str] | None, columns: list[str]) -> list[str]:
    if raw is None:
        return []
    candidates: list[str] = []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        direct = _resolve_column(text, columns)
        if direct is not None:
            return [direct]
        if "," in text:
            candidates = [part.strip() for part in text.split(",") if part.strip()]
        else:
            raise DataError(f"Unknown column '{text}'. Available columns: {', '.join(columns)}.")
    else:
        candidates = [str(item).strip() for item in raw if str(item).strip()]
    if len(candidates) > 3:
        raise DataError("Group by at most 3 columns.")
    resolved: list[str] = []
    for item in candidates:
        match = _resolve_column(item, columns)
        if match is None:
            raise DataError(f"Unknown column '{item}'. Available columns: {', '.join(columns)}.")
        if match not in resolved:
            resolved.append(match)
    return resolved


def calculate(columns, rows, query: Calculation):
    col_name = None
    if query.column is not None and query.column.strip():
        col_name = _resolve_column(query.column, columns)
        if col_name is None:
            raise DataError(f"Unknown column '{query.column}'. Available columns: {', '.join(columns)}.")
    filter_col = None
    if query.filter_column is not None and query.filter_column.strip():
        filter_col = _resolve_column(query.filter_column, columns)
        if filter_col is None:
            raise DataError(f"Unknown column '{query.filter_column}'. Available columns: {', '.join(columns)}.")
    group_cols = _normalize_group_by(query.group_by, columns)

    df = pd.DataFrame(rows, columns=columns)
    if filter_col is not None:
        field = df[filter_col]
        df = df[field.isna() if query.equals is None else field.eq(query.equals)]
    if query.operation != "count":
        if col_name is None:
            raise DataError("Choose a numeric column for this calculation.")
        series = df[col_name].dropna()
        if not all(type(v) in (int, float) for v in series.tolist()):
            raise DataError(f"'{col_name}' contains nonnumeric values.")
    def aggregate(frame):
        if query.operation == "count":
            return len(frame)
        series = pd.to_numeric(frame[col_name]).dropna().astype(float)
        if series.empty:
            return None
        value = float(getattr(series, query.operation)())
        if not math.isfinite(value):
            raise DataError("The calculation exceeds numeric precision.")
        return value
    if not group_cols:
        return {"value": aggregate(df), "matched_rows": len(df)}
    if len(group_cols) == 1:
        groups = df.groupby(group_cols[0], sort=False, dropna=False)
        values = [{"group": None if pd.isna(k) else k, "value": aggregate(g)} for k, g in groups]
        return {"groups": values[:query.limit], "group_count": len(values), "matched_rows": len(df)}
    groups = df.groupby(group_cols, sort=False, dropna=False)
    values = [
        {"group": {c: (None if pd.isna(v) else v) for c, v in zip(group_cols, k)}, "value": aggregate(g)}
        for k, g in groups
    ]
    return {"groups": values[:query.limit], "group_by": group_cols, "group_count": len(values), "matched_rows": len(df)}


def page(columns, rows, search, sort, descending, offset, limit):
    selected = list(enumerate(rows, 1))
    if search:
        needle = search.casefold()
        selected = [(i, row) for i, row in selected if any(needle in str(v).casefold() for v in row if v is not None)]
    if sort is not None:
        if sort not in columns:
            raise DataError("Unknown sort column.")
        col = columns.index(sort)
        def sort_key(record):
            value = record[1][col]
            if type(value) in (int, float):
                return 0, value
            return 1, str(value).casefold()
        filled = [record for record in selected if record[1][col] is not None]
        missing = [record for record in selected if record[1][col] is None]
        selected = sorted(filled, key=sort_key, reverse=descending) + missing
    return {"total": len(selected), "rows": [{"index": i, "cells": row} for i, row in selected[offset:offset + limit]]}
