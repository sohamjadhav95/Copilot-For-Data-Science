"""Validated sheet operations and sparse, replayable changesets."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .data import DataError, MAX_CELLS, MAX_COLUMNS, MAX_ROWS, profile, scalar

Cell = str | int | float | bool | None


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Predicate(Strict):
    column: str
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "missing"] = "eq"
    value: Cell = None


class Target(Strict):
    row: int | None = Field(default=None, ge=1)
    where: Predicate | None = None
    all: bool = False

    @model_validator(mode="after")
    def explicit_scope(self):
        if sum([self.row is not None, self.where is not None, self.all]) != 1:
            raise ValueError("Specify exactly one row, where clause, or all=true.")
        return self


class Update(Target):
    action: Literal["set", "multiply", "add"]
    column: str
    value: Cell


class Remove(Target):
    action: Literal["delete", "keep"]


class Append(Strict):
    action: Literal["append"]
    values: dict[str, Cell]


class Derive(Strict):
    action: Literal["derive"]
    column: str
    left: str
    operator: Literal["+", "-", "*", "/"]
    right: str | float | int


class Sort(Strict):
    action: Literal["sort"]
    column: str
    descending: bool = False


Operation = Annotated[Update | Remove | Append | Derive | Sort, Field(discriminator="action")]


class Plan(Strict):
    type: Literal["edit"] = "edit"
    title: str = Field(min_length=1, max_length=120)
    operations: list[Operation] = Field(min_length=1, max_length=16)


@dataclass
class Sheet:
    columns: list
    rows: dict  # Insertion order defines the sheet order. Keys survive sorting and deletion.

    def clone(self):
        return Sheet(self.columns.copy(), {key: row.copy() for key, row in self.rows.items()})

    def index(self, name):
        try:
            return self.columns.index(name)
        except ValueError:
            raise DataError(f"Unknown column '{name}'.") from None


def numeric(value):
    return type(value) in (int, float)


def arithmetic(left, op, right):
    if not numeric(left) or not numeric(right):
        raise DataError("Arithmetic requires numeric values. Check the selected column and rows.")
    a, b = Decimal(str(left)), Decimal(str(right))
    if op == "/" and not b:
        raise DataError("A calculated cell would divide by zero.")
    try:
        value = {"+": Decimal.__add__, "-": Decimal.__sub__, "*": Decimal.__mul__, "/": Decimal.__truediv__}[op](a, b)
        result = float(value)
        if value == value.to_integral_value():
            if abs(value) > 2**53 - 1:
                raise DataError("The result exceeds safe integer precision.")
            return int(value)
        return scalar(result)
    except (InvalidOperation, OverflowError) as exc:
        raise DataError("The result exceeds numeric precision.") from exc


def typed(value, kind, column):
    value = scalar(value)
    if value is not None and ((kind == "number" and not numeric(value)) or
                              (kind == "boolean" and type(value) is not bool)):
        raise DataError(f"'{column}' expects a {kind} value.")
    return value


def matches(value, condition):
    target, op = condition.value, condition.op
    if op == "missing":
        return value is None
    if op in ("eq", "ne"):
        equal = (type(value) is type(target) or (numeric(value) and numeric(target))) and value == target
        return equal if op == "eq" else not equal
    if op == "contains":
        if not isinstance(target, str):
            raise DataError("Contains needs a text search value.")
        return isinstance(value, str) and target.casefold() in value.casefold()
    if value is None:
        return False
    if not ((numeric(value) and numeric(target)) or (isinstance(value, str) and isinstance(target, str))):
        raise DataError("This comparison requires compatible values.")
    return {"gt": value > target, "gte": value >= target, "lt": value < target, "lte": value <= target}[op]


def targets(sheet, operation):
    if operation.all:
        return list(sheet.rows)
    if operation.row is not None:
        keys = list(sheet.rows)
        if operation.row > len(keys):
            raise DataError(f"Row {operation.row} does not exist.")
        return [keys[operation.row-1]]
    col = sheet.index(operation.where.column)
    return [key for key, row in sheet.rows.items() if matches(row[col], operation.where)]


def execute(original, operations):
    sheet = original.clone()
    for op in operations:
        kinds = {s["name"]:s["type"] for s in profile(sheet.columns, list(sheet.rows.values()))}
        if isinstance(op, Update):
            i = sheet.index(op.column)
            if op.action!="set" and (not numeric(op.value) or kinds[op.column] not in ("number","empty")):
                raise DataError("Arithmetic requires a numeric column and a numeric operand.")
            for key in targets(sheet, op):
                old = sheet.rows[key][i]
                if op.action == "set":
                    sheet.rows[key][i] = typed(op.value, kinds[op.column], op.column)
                elif old is not None:
                    sheet.rows[key][i] = arithmetic(old, "+" if op.action == "add" else "*", op.value)
        elif isinstance(op, Remove):
            keys = set(targets(sheet, op))
            sheet.rows = {key:row for key,row in sheet.rows.items() if (key in keys) == (op.action == "keep")}
        elif isinstance(op, Append):
            if not op.values or op.values.keys() - set(sheet.columns):
                raise DataError("A new row needs values for known columns.")
            sheet.rows[uuid4().hex] = [typed(op.values.get(c), kinds[c], c) for c in sheet.columns]
        elif isinstance(op, Derive):
            if not op.column.strip() or len(op.column)>150 or op.column in sheet.columns:
                raise DataError("Choose a unique name for the calculated column.")
            left = sheet.index(op.left)
            right = sheet.index(op.right) if isinstance(op.right, str) else None
            sheet.columns.append(op.column)
            for row in sheet.rows.values():
                second = row[right] if right is not None else op.right
                row.append(None if row[left] is None or second is None else arithmetic(row[left], op.operator, second))
        else:
            i = sheet.index(op.column)
            filled = [(key,row) for key,row in sheet.rows.items() if row[i] is not None]
            empty = [(key,row) for key,row in sheet.rows.items() if row[i] is None]
            filled.sort(key=lambda item: (0,item[1][i]) if numeric(item[1][i]) else (1,str(item[1][i]).casefold()), reverse=op.descending)
            sheet.rows = dict(filled + empty)
        if len(sheet.rows)>MAX_ROWS or len(sheet.columns)>MAX_COLUMNS or len(sheet.rows)*len(sheet.columns)>MAX_CELLS:
            raise DataError("This change exceeds the workspace sheet limits.")
    return sheet


def delta(before, after):
    """Store only changed cells, row insertions/removals and requested structural changes."""
    old = {name:i for i,name in enumerate(before.columns)}
    added, removed, cells = {}, [], {}
    for key in before.rows:
        if key not in after.rows:
            removed.append(key)
    for key, row in after.rows.items():
        if key not in before.rows:
            added[key] = row
            continue
        change = {}
        for i, col in enumerate(after.columns):
            prior = before.rows[key][old[col]] if col in old else None
            if type(prior) is not type(row[i]) or prior != row[i]:
                change[col] = row[i]
        if change:
            cells[key] = change
    natural = [k for k in before.rows if k in after.rows] + list(added)
    return {"columns":after.columns if before.columns != after.columns else None,
            "added":added, "removed":removed, "cells":cells,
            "order":list(after.rows) if natural != list(after.rows) else None}


def replay(sheet, patch):
    for key in patch["removed"]:
        del sheet.rows[key]
    if patch["columns"] is not None:
        idx = {name:i for i,name in enumerate(sheet.columns)}
        sheet.columns = patch["columns"]
        sheet.rows = {key:[row[idx[c]] if c in idx else None for c in sheet.columns] for key,row in sheet.rows.items()}
    idx = {name:i for i,name in enumerate(sheet.columns)}
    for key, cells in patch["cells"].items():
        for col, value in cells.items():
            sheet.rows[key][idx[col]] = value
    sheet.rows.update(patch["added"])
    if patch["order"] is not None:
        sheet.rows = {key:sheet.rows[key] for key in patch["order"]}
    return sheet


def differences(before, after, offset=0, limit=40, include_unchanged=False):
    columns = after.columns + [c for c in before.columns if c not in after.columns]
    old_col, new_col = ({c:i for i,c in enumerate(s.columns)} for s in (before,after))
    old_pos, new_pos = ({k:i for i,k in enumerate(s.rows,1)} for s in (before,after))
    # Compare relative order only among surviving rows. Deletions must not mark all later rows as moved.
    old_rank = {k:i for i,k in enumerate(k for k in before.rows if k in after.rows)}
    new_rank = {k:i for i,k in enumerate(k for k in after.rows if k in before.rows)}
    # Interleave removed rows at their original relative position instead of dumping them at the end.
    removed_after: dict[str | None, list[str]] = {}
    last_surviving: str | None = None
    for key in before.rows:
        if key in after.rows:
            last_surviving = key
        else:
            removed_after.setdefault(last_surviving, []).append(key)
    ordered: list[str] = list(removed_after.get(None, ()))
    for key in after.rows:
        ordered.append(key)
        if key in removed_after:
            ordered.extend(removed_after[key])
    count = total = 0
    rows = []
    for key in ordered:
        old, new = before.rows.get(key), after.rows.get(key)
        if old is None: status = "added"
        elif new is None: status = "removed"
        elif before.columns != after.columns or old != new or any(type(a) is not type(b) for a,b in zip(old,new)): status = "changed"
        elif old_rank[key] != new_rank[key]: status = "moved"
        else: status = "unchanged"
        if status != "unchanged": count += 1
        elif not include_unchanged: continue
        if offset <= total < offset + limit:
            rows.append({"status":status,"old_row":old_pos.get(key),"new_row":new_pos.get(key),
                         "before":[old[old_col[c]] if old is not None and c in old_col else None for c in columns],
                         "after":[new[new_col[c]] if new is not None and c in new_col else None for c in columns]})
        total += 1
    return {"columns":columns,"old_columns":before.columns,"new_columns":after.columns,"rows":rows,
            "affected":count,"total":total,"offset":offset}
