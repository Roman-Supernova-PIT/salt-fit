"""Catastrophic-failure checks on the SNANA test light curves.

Those files carry, in their metadata, the solution of SNANA's own fit (`pkmjd`, `x1`, `c` and
their errors). Real data will not; this test exists only to catch fits that go badly wrong, such
as an upside-down model (x0 <= 0) or a chi-square near zero with huge errors. The thresholds are
deliberately loose.

The files are not in the repository. Point the variable at their folder to run the test:

    SALT_FIT_TEST_DATA=~/Projects/Roman/sncosmo/output_parquet pytest tests/test_snana_files.py

Every `*.parquet` there is fitted except the spectra (`*_spec.parquet`), with zero point 27.5 AB
(their fluxes are SNANA FLUXCAL).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest

DATA_VARIABLE = "SALT_FIT_TEST_DATA"

# Limits beyond which a fit counts as a catastrophic failure.
MAX_CHISQ_PER_DOF = 3.0
MAX_T0_OFFSET_DAYS = 5.0
MAX_PULL = 5.0  # difference over the combined error, for x1 and c
MAX_X1_ERR = 2.0
MAX_C_ERR = 0.5


def _data_folder() -> Path:
    folder = os.environ.get(DATA_VARIABLE, "").strip()
    if not folder:
        pytest.skip(f"{DATA_VARIABLE} is not set: no SNANA test files to fit")
    path = Path(folder).expanduser()
    if not path.is_dir():
        pytest.fail(f"{DATA_VARIABLE}={folder!r} is not a folder")
    return path


def _light_curve_files() -> list[Path]:
    files = sorted(
        path for path in _data_folder().glob("*.parquet") if not path.stem.endswith("_spec")
    )
    if not files:
        pytest.fail(f"no light-curve *.parquet files in {_data_folder()}")
    return files


@pytest.fixture(scope="module")
def fitted() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(output row, input metadata) for every test file, fitted once for all the checks."""
    pytest.importorskip("sncosmo")
    from astropy.table import Table

    from salt_fit.run import fit_file
    from salt_fit.settings import FitSettings

    settings = FitSettings(zp=27.5, zpsys="ab")
    pairs = []
    for path in _light_curve_files():
        row = fit_file(str(path), settings)
        meta = dict(Table.read(path, format="parquet").meta)
        pairs.append((row, meta))
    return pairs


def _number(value: object) -> float:
    return float(getattr(value, "value", value))  # type: ignore[arg-type]


def _problems(row: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """What is catastrophically wrong with one fit, compared with the file's own solution."""
    if row["status"] != "ok":
        return [f"status {row['status']}: {row['message']}"]
    problems = []
    if row["x0"] <= 0:
        problems.append(f"x0 = {row['x0']:.3g} <= 0 (upside-down model)")
    if row["ndof"] <= 0 or row["chisq"] / row["ndof"] > MAX_CHISQ_PER_DOF:
        problems.append(f"chi2/ndof = {row['chisq']:.3g}/{row['ndof']}")
    if row["x1_err"] > MAX_X1_ERR or row["c_err"] > MAX_C_ERR:
        problems.append(f"errors too large: x1_err {row['x1_err']:.3g}, c_err {row['c_err']:.3g}")
    t0_offset = abs(row["t0"] - _number(meta["pkmjd"]))
    if t0_offset > MAX_T0_OFFSET_DAYS:
        problems.append(f"t0 is {t0_offset:.1f} days from pkmjd")
    for name in ("x1", "c"):
        sigma = math.hypot(row[f"{name}_err"], _number(meta[f"{name}_err"]))
        pull = (row[name] - _number(meta[name])) / sigma
        if abs(pull) > MAX_PULL:
            problems.append(f"{name} is {pull:+.1f} sigma from the file's value")
    return problems


def test_no_test_file_has_a_catastrophic_fit(
    fitted: list[tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    failures = {
        str(row["object_id"] or row["source_file"]): problems
        for row, meta in fitted
        if (problems := _problems(row, meta))
    }
    assert not failures, "\n".join(f"{name}: {'; '.join(p)}" for name, p in failures.items())


def _good_row() -> dict[str, Any]:
    return {
        "status": "ok",
        "message": "",
        "x0": 1.5e-5,
        "chisq": 120.0,
        "ndof": 128,
        "t0": 62098.07,
        "t0_err": 0.6,
        "x1": 1.0,
        "x1_err": 0.26,
        "c": 0.055,
        "c_err": 0.015,
    }


META = {"pkmjd": 62098.19, "x1": 1.04, "x1_err": 0.34, "c": 0.048, "c_err": 0.022}


def test_the_checks_pass_a_good_fit() -> None:
    assert _problems(_good_row(), META) == []


@pytest.mark.parametrize(
    ("change", "found"),
    [
        ({"x0": -2.0e-5}, "upside-down"),
        ({"chisq": 500.0}, "chi2/ndof"),
        ({"x1_err": 5.7, "c_err": 1.0}, "errors too large"),
        ({"t0": 62120.0}, "days from pkmjd"),
        ({"c": 0.5}, "c is"),
        ({"status": "failed", "message": "fit did not converge"}, "status failed"),
    ],
)
def test_the_checks_catch_the_catastrophic_cases(change: dict[str, Any], found: str) -> None:
    problems = _problems({**_good_row(), **change}, META)
    assert any(found in problem for problem in problems), problems
