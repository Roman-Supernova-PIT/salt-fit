"""One shard of a run: read each of its files, fit the object, write one output part."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from salt_fit import __version__
from salt_fit.results import FAILED, Row, empty_row
from salt_fit.settings import FitSettings, changed_settings
from salt_fit.shard import files_of_shard, part_name

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSummary:
    output: str
    n_files: int
    statuses: dict[str, int]


def output_path(out: str, shard_index: int, n_shards: int) -> str:
    """Where this shard writes: `out` itself for a single .parquet file, else a part inside `out`.

    Locally, `--out fits.parquet` gives one file. On AWS every shard is given the same folder
    and writes part-NNNNN-of-MMMMM.parquet in it, so a run has one layout whatever its size.
    """
    if n_shards == 1 and out.endswith(".parquet"):
        return out
    return f"{out.rstrip('/')}/{part_name(shard_index, n_shards)}"


def fit_file(path: str, settings: FitSettings) -> Row:
    """The row of one file; any error becomes a `failed` row with the reason, never a crash."""
    # Imported here so that the package's pure parts load without astropy and sncosmo.
    from salt_fit.fit import fit_object
    from salt_fit.io import read_lightcurve
    from salt_fit.lightcurve import prepare
    from salt_fit.metadata import object_info

    object_id: str | None = None
    try:
        table = read_lightcurve(path)
        info = object_info(table.meta, settings)
        object_id = info.object_id
        return fit_object(prepare(table, settings), info, settings, path)
    except Exception as error:  # one bad object must not stop the others; it is recorded
        log.warning("object %s in %s failed: %s", object_id, path, error)
        return empty_row(path, FAILED, f"{type(error).__name__}: {error}", object_id)


def run_shard(
    paths: Sequence[str], out: str, settings: FitSettings, shard_index: int, n_shards: int
) -> RunSummary:
    """Fit this shard's files and write its part; the part is written even if every fit failed."""
    from salt_fit.io import write_rows

    mine = files_of_shard(paths, shard_index, n_shards)
    destination = output_path(out, shard_index, n_shards)
    log.info("shard %d of %d: %d of %d files", shard_index, n_shards, len(mine), len(paths))
    rows = [fit_file(path, settings) for path in mine]
    run_metadata = {
        "version": __version__,
        # Only the settings given that differ from the defaults (the defaults are the version's).
        "settings": changed_settings(settings),
        "shard_index": shard_index,
        "n_shards": n_shards,
    }
    write_rows(rows, destination, run_metadata)
    statuses = Counter(str(row["status"]) for row in rows)
    return RunSummary(output=destination, n_files=len(mine), statuses=dict(statuses))
