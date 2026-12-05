"""The command `salt-fit-plot`: one PNG per fitted object, to inspect the fits by eye.

For each row of a `salt-fit-run` output it reads the input file named in `source_file` and plots,
one panel per band, the data as the fit saw them (the zero point of `--zp`, unusable rows and
dropped bands removed) and the fitted model. Needs matplotlib: `pip install -e ".[plot]"`.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from salt_fit.results import OK, Row
from salt_fit.settings import FitSettings

log = logging.getLogger(__name__)


def _number(value: object) -> float | None:
    raw = getattr(value, "value", value)
    try:
        number = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def caption(row: Row) -> str:
    """The text above the panels: object, status, chi-square and redshift."""
    chisq, ndof = row.get("chisq"), row.get("ndof")
    fit = f"chi2/ndof = {chisq:.3g}/{ndof}" if chisq is not None else str(row["message"])
    z = row.get("z")
    redshift = f"z = {z:.5f} ({row.get('z_source')})" if z is not None else "z: none"
    return f"{row['object_id']}  status={row['status']}\n{fit}\n{redshift}"


def output_name(row: Row, index: int) -> str:
    """`<object_id>.png`, or the row's index when the object has no id (its file was unreadable)."""
    object_id = row.get("object_id")
    stem = str(object_id) if object_id else f"row{index:05d}"
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in stem) + ".png"


def _model(
    settings: FitSettings, source: str, mwebv: float, z: float, parameters: Mapping[str, float]
) -> Any:
    from dataclasses import replace

    from salt_fit.fit import make_model

    model = make_model(replace(settings, model=source), mwebv)
    model.set(z=z, **parameters)
    return model


def plot_row(row: Row, settings: FitSettings, destination: Path) -> bool:
    """Write the plot of one row; False (with the reason logged) when its data cannot be plotted."""
    import sncosmo

    from salt_fit.io import read_lightcurve
    from salt_fit.lightcurve import keep_bands, prepare

    try:
        table = read_lightcurve(str(row["source_file"]))
    except Exception as error:  # an unreadable input is reported, the other plots go on
        log.warning("%s: cannot read %s: %s", row.get("object_id"), row["source_file"], error)
        return False
    lc = prepare(table, settings)
    dropped = {band for band in str(row.get("bands_dropped") or "").split(",") if band}
    lc = keep_bands(lc, [band for band in lc.bands if band not in dropped])
    if lc.n_points == 0:
        log.warning("%s: no usable data to plot", row.get("object_id"))
        return False

    models: list[Any] = []
    labels: list[str] = []
    mwebv = _number(row.get("mwebv")) or 0.0
    source = str(row.get("model") or settings.model)
    z = _number(row.get("z"))
    if row["status"] == OK and z is not None:
        fitted = {name: _number(row.get(name)) for name in ("t0", "x0", "x1", "c")}
        if all(value is not None for value in fitted.values()):
            parameters = {name: float(value or 0.0) for name, value in fitted.items()}
            models.append(_model(settings, source, mwebv, z, parameters))
            labels.append(f"fit ({source})")

    destination.parent.mkdir(parents=True, exist_ok=True)
    sncosmo.plot_lc(
        lc.table,
        model=models or None,
        model_label=labels or None,
        figtext=caption(row),
        fname=str(destination),
    )
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="salt-fit-plot",
        description="Plot each object of salt-fit-run outputs: data and fit.",
    )
    parser.add_argument("fits", nargs="+", help="output files of salt-fit-run")
    parser.add_argument("--out-dir", required=True, help="folder for the PNG files")
    parser.add_argument("--zp", type=float, default=None, help="as given to salt-fit-run, if any")
    parser.add_argument("--zpsys", default=None, help="as given to salt-fit-run, if any")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when every row was plotted, 1 when some could not be (see the warnings)."""
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import pyarrow.parquet as pq

    args = build_parser().parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    settings = FitSettings(zp=args.zp, zpsys=args.zpsys)
    out_dir = Path(args.out_dir)
    written = failed = 0
    for fits in args.fits:
        rows: list[Row] = pq.read_table(fits).to_pylist()
        for index, row in enumerate(rows):
            if plot_row(row, settings, out_dir / output_name(row, index)):
                written += 1
            else:
                failed += 1
    print(f"{written} plots written to {out_dir}, {failed} not plotted", file=sys.stderr)
    return 0 if failed == 0 else 1
