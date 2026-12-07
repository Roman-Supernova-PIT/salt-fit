"""Fits of light curves simulated from the model itself (need astropy, sncosmo and pyarrow).

The first run of sncosmo downloads the SALT3-NIR model and the Roman bandpasses.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
sncosmo = pytest.importorskip("sncosmo")
table_module = pytest.importorskip("astropy.table")
pq = pytest.importorskip("pyarrow.parquet")

from salt_fit.cli import main  # noqa: E402
from salt_fit.fit import fit_object  # noqa: E402
from salt_fit.lightcurve import prepare  # noqa: E402
from salt_fit.metadata import object_info  # noqa: E402
from salt_fit.settings import FitSettings  # noqa: E402

BANDS = ("F087", "F106", "F129", "F158")  # upper case, as in the test files
TRUTH = {"z": 1.0, "t0": 62500.0, "x0": 2.0e-6, "x1": 0.5, "c": 0.05}
MWEBV = 0.02


def simulated_table(
    truth: dict[str, float], zpt: float = 27.5, zpsys: str | None = "ab", seed: int = 1
) -> Any:
    """Fluxes on zero point 27.5 AB every 5 days in four bands, with 2% noise.

    The file's zero-point column holds `zpt` and its system column `zpsys` (none if None), so a
    test can give the file a wrong or missing zero point and check how the options handle it.
    """
    model = sncosmo.Model(
        source="salt3-nir", effects=[sncosmo.F99Dust()], effect_names=["mw"], effect_frames=["obs"]
    )
    model.set(mwebv=MWEBV, **truth)
    times = np.arange(truth["t0"] - 20, truth["t0"] + 70, 5.0)
    rng = np.random.default_rng(seed)
    rows: dict[str, list[Any]] = {"mjd": [], "band": [], "flux": [], "flux_err": [], "zpt": []}
    for band in BANDS:
        flux = model.bandflux(band.lower(), times, zp=27.5, zpsys="ab")
        error = 0.02 * flux.max() * np.ones_like(flux)
        rows["mjd"].extend(times)
        rows["band"].extend([band] * len(times))
        rows["flux"].extend(flux + rng.normal(0, error))
        rows["flux_err"].extend(error)
        rows["zpt"].extend([zpt] * len(times))
    if zpsys is not None:
        rows["zpsys"] = [zpsys] * len(rows["mjd"])
    table = table_module.Table(rows)
    table.meta = {"name": "sim1", "redshift_helio": truth["z"], "mwebv": MWEBV}
    return table


def fit(table: Any, settings: FitSettings) -> Any:
    info = object_info(table.meta, settings)
    return fit_object(prepare(table, settings), info, settings, "sim1.parquet")


def test_a_fit_with_the_redshift_given_recovers_the_parameters() -> None:
    row = fit(simulated_table(TRUTH), FitSettings())
    assert row["status"] == "ok", row["message"]
    assert row["z_source"] == "input"
    assert row["z"] == TRUTH["z"]
    for name in ("t0", "x1", "c"):
        assert abs(row[name] - TRUTH[name]) < 4 * row[f"{name}_err"], name


def test_a_fit_without_a_redshift_fits_it() -> None:
    table = simulated_table(TRUTH)
    table.meta["redshift_helio"] = float("nan")
    row = fit(table, FitSettings(z_bounds=(0.5, 1.5)))
    assert row["status"] == "ok", row["message"]
    assert row["z_source"] == "fit"
    assert abs(row["z"] - TRUTH["z"]) < 4 * row["z_err"]


def test_without_fit_missing_z_the_object_is_skipped() -> None:
    table = simulated_table(TRUTH)
    del table.meta["redshift_helio"]
    row = fit(table, FitSettings(fit_missing_z=False))
    assert row["status"] == "skipped_no_z"


def test_a_missing_mwebv_is_fitted_with_zero_and_noted() -> None:
    table = simulated_table(TRUTH)
    del table.meta["mwebv"]
    row = fit(table, FitSettings())
    assert row["status"] == "ok", row["message"]
    assert row["mwebv"] == 0.0
    assert "E(B-V) = 0" in row["message"]


def test_the_files_own_zero_point_is_used_by_default() -> None:
    # A zero point 1 mag lower in the file makes the same fluxes 1 mag brighter
    # (m = zp - 2.5 log10(flux)), and the fit follows it: x0 is larger by 10**0.4.
    right = fit(simulated_table(TRUTH), FitSettings())
    brighter = fit(simulated_table(TRUTH, zpt=26.5), FitSettings())
    assert right["status"] == brighter["status"] == "ok"
    expected = 10 ** (0.4 * 1.0)
    assert abs(brighter["x0"] / right["x0"] - expected) < 0.05 * expected


def test_the_options_replace_the_files_zero_point_and_system() -> None:
    table = simulated_table(TRUTH, zpt=26.0, zpsys=None)
    row = fit(table, FitSettings(zp=27.5, zpsys="ab"))
    assert row["status"] == "ok", row["message"]
    assert abs(row["x1"] - TRUTH["x1"]) < 4 * row["x1_err"]


def test_a_file_without_a_zero_point_system_needs_the_option() -> None:
    from salt_fit.run import fit_file

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "sim1.parquet")
        simulated_table(TRUTH, zpsys=None).write(path, format="parquet")
        row = fit_file(path, FitSettings())
    assert row["status"] == "failed"
    assert "--zpsys" in str(row["message"])


def test_too_few_points_are_skipped_not_fitted() -> None:
    row = fit(simulated_table(TRUTH), FitSettings(min_points=1000))
    assert row["status"] == "skipped_few_points"


def test_the_command_writes_one_row_per_file_and_records_a_bad_file(tmp_path: Path) -> None:
    good = tmp_path / "sim1.parquet"
    simulated_table(TRUTH).write(good, format="parquet")
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not parquet")
    out = tmp_path / "fits.parquet"
    assert main([str(good), str(bad), "--out", str(out), "--zp", "27.5"]) == 0
    table = pq.read_table(out)
    assert sorted(row["status"] for row in table.to_pylist()) == ["failed", "ok"]
    # How the file was made: the version and only the settings that were changed.
    made = json.loads(table.schema.metadata[b"salt_fit"])
    assert made["settings"] == {"zp": 27.5}
    assert (made["shard_index"], made["n_shards"]) == (0, 1)
    assert "version" in made


def test_the_plot_command_writes_one_png_per_readable_object(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from salt_fit.plot import main as plot_main

    good = tmp_path / "sim1.parquet"
    simulated_table(TRUTH).write(good, format="parquet")
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not parquet")
    fits = tmp_path / "fits.parquet"
    assert main([str(good), str(bad), "--out", str(fits)]) == 0
    # The bad file has no data to plot, so the command reports one plot missing.
    assert plot_main([str(fits), "--out-dir", str(tmp_path / "plots")]) == 1
    assert [path.name for path in (tmp_path / "plots").iterdir()] == ["sim1.png"]


def test_the_command_reads_a_file_list(tmp_path: Path) -> None:
    for name, seed in (("sim1", 1), ("sim2", 2)):
        table = simulated_table(TRUTH, seed=seed)
        table.meta["name"] = name
        table.write(tmp_path / f"{name}.parquet", format="parquet")
    (tmp_path / "objects.lst").write_text("# two objects\nsim1.parquet\nsim2.parquet\n")
    out = tmp_path / "fits.parquet"
    assert main(["--file-list", str(tmp_path / "objects.lst"), "--out", str(out)]) == 0
    rows = pq.read_table(out).to_pylist()
    assert sorted(row["object_id"] for row in rows) == ["sim1", "sim2"]
    assert all(row["status"] == "ok" for row in rows)
