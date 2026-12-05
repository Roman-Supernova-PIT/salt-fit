"""The output: one row per object, with the same columns and types in every part."""

from __future__ import annotations

from typing import Literal

ColumnType = Literal["string", "float", "int"]

# Status of an object's row.
OK = "ok"
FAILED = "failed"
SKIPPED_FEW_POINTS = "skipped_few_points"
SKIPPED_FEW_BANDS = "skipped_few_bands"
SKIPPED_NO_Z = "skipped_no_z"
STATUSES = (OK, FAILED, SKIPPED_FEW_POINTS, SKIPPED_FEW_BANDS, SKIPPED_NO_Z)

FIT_PARAMETERS = ("t0", "x0", "x1", "c")
COVARIANCE_PAIRS = (
    ("t0", "x0"),
    ("t0", "x1"),
    ("t0", "c"),
    ("x0", "x1"),
    ("x0", "c"),
    ("x1", "c"),
    ("z", "t0"),
    ("z", "x0"),
    ("z", "x1"),
    ("z", "c"),
)


def covariance_column(first: str, second: str) -> str:
    return f"cov_{first}_{second}"


COLUMNS: dict[str, ColumnType] = {
    "object_id": "string",
    "source_file": "string",
    "status": "string",
    "message": "string",
    "z": "float",
    "z_source": "string",  # "input" or "fit"
    "z_err": "float",
    "mwebv": "float",
    **{name: "float" for parameter in FIT_PARAMETERS for name in (parameter, f"{parameter}_err")},
    **{covariance_column(a, b): "float" for a, b in COVARIANCE_PAIRS},
    "mb": "float",
    "mb_err": "float",
    "chisq": "float",
    "ndof": "int",
    "n_points": "int",
    "n_bands": "int",
    "bands": "string",
    "bands_dropped": "string",
    "n_dropped_rows": "int",
    "phase_min": "float",
    "phase_max": "float",
    "n_points_pre_peak": "int",
    "model": "string",
    "model_version": "string",
    "sncosmo_version": "string",
}

Row = dict[str, str | float | int | None]


def empty_row(source_file: str, status: str, message: str, object_id: str | None = None) -> Row:
    """A row with every column, all null but the given ones."""
    if status not in STATUSES:
        raise ValueError(f"status={status!r} is not one of {STATUSES}")
    row: Row = dict.fromkeys(COLUMNS)
    row.update(object_id=object_id, source_file=source_file, status=status, message=message)
    return row


def check_row(row: Row) -> None:
    """A row must have exactly the output's columns (a misspelt key fails here, not downstream)."""
    unknown = sorted(set(row) - set(COLUMNS))
    missing = sorted(set(COLUMNS) - set(row))
    if unknown or missing:
        raise ValueError(f"row columns do not match: unknown {unknown}, missing {missing}")
