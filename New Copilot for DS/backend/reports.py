"""Auditable measures for generated artifacts. Code and layout remain model-authored."""
import json
import math
import statistics
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Metric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(pattern=r"^[a-z][a-z0-9_]{0,35}$")
    label: str = Field(min_length=1, max_length=80)
    op: Literal["sum", "mean", "median", "min", "max", "count", "distinct", "ratio", "weighted_mean"]
    column: str | None = None
    denominator: str | None = None
    format: Literal["number", "fraction", "percent_points"] = "number"
    currency: str | None = Field(default=None, pattern="^[A-Z]{3}$")


class ReportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: list[Metric] = Field(min_length=1, max_length=6)
    groups: list[str] = Field(default_factory=list, max_length=2)
    bound_groups: bool = False
    filter: str | None = None


def typed(value):
    return (type(value).__name__, value)


def evidence(dataset):
    profile = json.loads(dataset["profile_json"])
    rows = json.loads(dataset["rows_json"])
    for index, entry in enumerate(profile):
        entry["distinct_nonmissing"] = len({typed(r[index]) for r in rows if r[index] is not None})
    return profile


def validate(spec, dataset):
    if not dataset:
        raise ValueError("A metric report requires a dataset.")
    profile = {c["name"]: c for c in json.loads(dataset["profile_json"])}
    if len({m.key for m in spec.metrics}) != len(spec.metrics):
        raise ValueError("Metric keys must be unique.")
    if len(set(spec.groups)) != len(spec.groups):
        raise ValueError("Choose different grouping columns.")
    for column in [*spec.groups, *([spec.filter] if spec.filter else [])]:
        if column not in profile:
            raise ValueError(f"Unknown grouping or filter column {column}.")
    if spec.filter:
        idx = list(profile).index(spec.filter)
        if len({typed(r[idx]) for r in json.loads(dataset["rows_json"])}) > 32:
            raise ValueError("Choose a filter with at most 32 distinct values, including missing values.")
    for m in spec.metrics:
        if m.op == "count":
            if m.column or m.denominator:
                raise ValueError("Count counts rows and takes no column.")
        elif m.column not in profile:
            raise ValueError(f"Choose an existing column for {m.label}.")
        elif m.op != "distinct" and profile[m.column]["type"] not in ("number", "empty"):
            raise ValueError(f"{m.column} is not numeric.")
        if m.op in ("weighted_mean", "ratio"):
            if profile.get(m.denominator, {}).get("type") not in ("number", "empty"):
                raise ValueError(f"{m.label} requires a numeric denominator or weight column.")
        elif m.denominator is not None:
            raise ValueError("Only ratios and weighted means use a denominator.")
        if m.currency and m.format != "number":
            raise ValueError("Currency and percentage formatting cannot be combined.")


def measure(m, rows, index):
    if m.op == "count":
        return len(rows)
    if m.column not in index:
        return None
    i = index[m.column]
    values = [r[i] for r in rows if r[i] is not None]
    if m.op == "distinct":
        return len({typed(v) for v in values})
    if not values or any(type(v) not in (int, float) for v in values):
        return None
    if m.op in ("ratio", "weighted_mean"):
        if m.denominator not in index:
            return None
        j = index[m.denominator]
        pairs = [(r[i], r[j]) for r in rows if type(r[i]) in (int, float) and type(r[j]) in (int, float)]
        denom = math.fsum(y for _, y in pairs)
        if not denom:
            return None
        return math.fsum(x*y if m.op == "weighted_mean" else x for x,y in pairs) / denom
    return {"sum": math.fsum, "mean": statistics.mean, "median": statistics.median,
            "min": min, "max": max}[m.op](values)


def totals(spec, rows, index):
    result = {}
    for m in spec.metrics:
        try:
            n = measure(m, rows, index)
            result[m.key] = n if n is None or math.isfinite(n) else None
        except (OverflowError, ValueError):
            result[m.key] = None
    return result


def partition(rows, index):
    groups = defaultdict(list)
    for row in rows:
        groups[typed(row[index])].append(row)
    return groups


def view(spec, rows, index):
    groups = {}
    primary = spec.metrics[0].key
    for column in spec.groups:
        entries = [{"label": value, "values": totals(spec, members, index)}
                   for (_, value), members in partition(rows, index[column]).items()]
        entries.sort(key=lambda item: (item["values"][primary] is None, -(item["values"][primary] or 0), str(item["label"])))
        groups[column] = {"items": entries[:30], "totalGroups": len(entries)}
    return {"rows": len(rows), "values": totals(spec, rows, index), "groups": groups}


def compile_views(spec, dataset, original=None):
    validate(spec, dataset)
    index = {c:i for i,c in enumerate(json.loads(dataset["columns_json"]))}
    rows = json.loads(dataset["rows_json"])
    baseline = json.loads(original["rows_json"]) if original else []
    base_index = {c:i for i,c in enumerate(json.loads(original["columns_json"]))} if original else {}
    def build(members, previous):
        current = view(spec, members, index)
        current["baseline"] = totals(spec, previous, base_index) if previous is not None else None
        return current
    options = []
    if spec.filter:
        previous = partition(baseline, base_index[spec.filter]) if spec.filter in base_index else {}
        grouped = partition(rows, index[spec.filter])
        for key in sorted(grouped, key=lambda k:(k[1] is None, str(k[1]), k[0])):
            options.append({"label":key[1], "view":build(grouped[key], previous.get(key))})
    return {"spec":spec.model_dump(), "name":dataset["name"], "version":dataset["version"], "all":build(rows, baseline if original else None),
            "options":options}
