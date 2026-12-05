"""Reading a light-curve file and writing an output part, on local disk or s3:// (with s3fs)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table

from salt_fit.results import COLUMNS, ColumnType, Row, check_row

_ARROW_TYPES: dict[ColumnType, pa.DataType] = {
    "string": pa.string(),
    "float": pa.float64(),
    "int": pa.int64(),
}
SCHEMA = pa.schema([pa.field(name, _ARROW_TYPES[kind]) for name, kind in COLUMNS.items()])


def _is_remote(path: str) -> bool:
    return "://" in path and not path.startswith("file://")


def read_lightcurve(path: str) -> Table:
    """The file's table, with its metadata in `table.meta` (as astropy wrote it)."""
    if not _is_remote(path):
        return Table.read(path, format="parquet")
    with fsspec.open(path, "rb") as handle:
        return Table.read(handle, format="parquet")


# The key of the output file's metadata that records how it was made (a JSON object).
RUN_METADATA_KEY = "salt_fit"


def write_rows(rows: Sequence[Row], path: str, run_metadata: Mapping[str, object]) -> None:
    """Write the rows as one parquet file with the fixed schema (also when there are none).

    `run_metadata` (the package version, the settings given, the shard) is stored as JSON under
    the file metadata key `salt_fit`.
    """
    for row in rows:
        check_row(row)
    columns = {name: [row[name] for row in rows] for name in COLUMNS}
    metadata = {RUN_METADATA_KEY: json.dumps(dict(run_metadata), sort_keys=True)}
    table = pa.Table.from_pydict(columns, schema=SCHEMA.with_metadata(metadata))
    filesystem, target = fsspec.core.url_to_fs(path)
    parent = target.rsplit("/", 1)[0] if "/" in target else ""
    if parent and not _is_remote(path):
        filesystem.makedirs(parent, exist_ok=True)
    with filesystem.open(target, "wb") as handle:
        pq.write_table(table, handle)
