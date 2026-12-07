"""The command `salt-fit-run`: fit SALT to light-curve files, one object per file."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence

from salt_fit import __version__
from salt_fit.inputs import expand_inputs
from salt_fit.settings import FitSettings

# AWS Batch gives each child of an array job its index in this variable.
SHARD_INDEX_VARIABLE = "AWS_BATCH_JOB_ARRAY_INDEX"


def build_parser() -> argparse.ArgumentParser:
    defaults = FitSettings()
    parser = argparse.ArgumentParser(
        prog="salt-fit-run",
        description=(
            "Fit a SALT model with sncosmo to light-curve parquet files, one object per file, and "
            "write one row per object. The redshift is fixed when the file gives it and fitted "
            "when it does not."
        ),
    )
    parser.add_argument("lightcurves", nargs="*", help="light-curve files (local or s3://)")
    parser.add_argument(
        "--file-list",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "a file naming one light-curve file per line (any name; local or s3://); "
            "may be given more than once and mixed with files"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output: a .parquet file (one shard), or a folder that receives this shard's part",
    )
    parser.add_argument("--n-shards", type=int, default=1, help="number of shards (default 1)")
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help=f"this shard's index (default: ${SHARD_INDEX_VARIABLE}, else 0)",
    )
    keys = parser.add_argument_group("metadata keys of the input files")
    keys.add_argument("--id-key", default=defaults.id_key)
    keys.add_argument("--z-key", default=defaults.z_key)
    keys.add_argument("--mwebv-key", default=defaults.mwebv_key)
    fit = parser.add_argument_group("fit")
    fit.add_argument("--model", default=defaults.model)
    fit.add_argument(
        "--zp",
        type=float,
        default=None,
        help="replace the file's zero-point column with this value (default: use the file's)",
    )
    fit.add_argument(
        "--zpsys",
        default=None,
        help="replace the file's zero-point system column, e.g. ab (default: use the file's)",
    )
    fit.add_argument(
        "--no-fit-missing-z",
        dest="fit_missing_z",
        action="store_false",
        help="skip objects without a redshift instead of fitting it",
    )
    fit.add_argument("--z-bounds", type=float, nargs=2, default=defaults.z_bounds)
    fit.add_argument("--x1-bounds", type=float, nargs=2, default=defaults.x1_bounds)
    fit.add_argument("--c-bounds", type=float, nargs=2, default=defaults.c_bounds)
    fit.add_argument("--t0-window-days", type=float, default=defaults.t0_window_days)
    fit.add_argument("--phase-range", type=float, nargs=2, default=defaults.phase_range)
    fit.add_argument("--min-points", type=int, default=defaults.min_points)
    fit.add_argument("--min-bands", type=int, default=defaults.min_bands)
    fit.add_argument("--min-bands-fit-z", type=int, default=defaults.min_bands_fit_z)
    fit.add_argument(
        "--modelcov",
        action="store_true",
        help="include the SALT model's uncertainty in the fit (off by default)",
    )
    fit.add_argument("--r-v", type=float, default=defaults.r_v)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def settings_from(args: argparse.Namespace) -> FitSettings:
    return FitSettings(
        model=args.model,
        id_key=args.id_key,
        z_key=args.z_key,
        mwebv_key=args.mwebv_key,
        zp=args.zp,
        zpsys=args.zpsys,
        fit_missing_z=args.fit_missing_z,
        z_bounds=tuple(args.z_bounds),
        x1_bounds=tuple(args.x1_bounds),
        c_bounds=tuple(args.c_bounds),
        t0_window_days=args.t0_window_days,
        phase_range=tuple(args.phase_range),
        min_points=args.min_points,
        min_bands=args.min_bands,
        min_bands_fit_z=args.min_bands_fit_z,
        modelcov=args.modelcov,
        r_v=args.r_v,
    )


def shard_index_from(given: int | None, environment: Mapping[str, str]) -> int:
    """The index given on the command line, else Batch's variable, else 0."""
    if given is not None:
        return given
    text = environment.get(SHARD_INDEX_VARIABLE, "").strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError as error:
        raise ValueError(f"{SHARD_INDEX_VARIABLE}={text!r} is not a whole number") from error


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when the part was written (some objects may have failed: see their rows), else 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = settings_from(args)
        shard_index = shard_index_from(args.shard_index, os.environ)
        paths = expand_inputs(args.lightcurves, args.file_list)
        from salt_fit.run import run_shard

        summary = run_shard(paths, args.out, settings, shard_index, args.n_shards)
    except (ValueError, OSError) as error:  # bad arguments, or a list file that cannot be read
        print(f"salt-fit-run: error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"output": summary.output, "n_files": summary.n_files, **summary.statuses}))
    return 0
