"""Tests of the parts that need neither astropy nor sncosmo."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from salt_fit.bands import covered_bands
from salt_fit.cli import build_parser, settings_from, shard_index_from
from salt_fit.metadata import MetadataError, object_info
from salt_fit.results import COLUMNS, FAILED, check_row, empty_row
from salt_fit.run import output_path
from salt_fit.settings import FitSettings, changed_settings
from salt_fit.shard import files_of_shard, part_name

SETTINGS = FitSettings()
META = {"name": "871971", "redshift_helio": 1.08111, "mwebv": 0.0127283}


# Shards


def test_every_file_goes_to_exactly_one_shard_whatever_the_input_order() -> None:
    paths = [f"lc_{i}.parquet" for i in range(10)]
    shards = [files_of_shard(paths, index, 3) for index in range(3)]
    assert sorted(path for shard in shards for path in shard) == sorted(paths)
    assert files_of_shard(list(reversed(paths)), 1, 3) == shards[1]


@pytest.mark.parametrize(("index", "n"), [(3, 3), (-1, 3), (0, 0), (0, 10_001)])
def test_a_shard_outside_the_range_is_refused(index: int, n: int) -> None:
    with pytest.raises(ValueError):
        files_of_shard(["a.parquet"], index, n)


def test_a_file_listed_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="more than once"):
        files_of_shard(["a.parquet", "a.parquet"], 0, 1)


def test_part_names_and_where_a_shard_writes() -> None:
    assert part_name(3, 10) == "part-00003-of-00010.parquet"
    assert output_path("fits.parquet", 0, 1) == "fits.parquet"
    assert (
        output_path("s3://b/salt_output/p/r/", 0, 1)
        == "s3://b/salt_output/p/r/part-00000-of-00001.parquet"
    )
    assert output_path("out", 2, 4) == "out/part-00002-of-00004.parquet"


# Metadata


def test_the_object_is_read_with_the_default_keys_of_the_test_files() -> None:
    info = object_info(META, SETTINGS)
    assert (info.object_id, info.z, info.mwebv) == ("871971", 1.08111, 0.0127283)


@pytest.mark.parametrize("z", [None, "", math.nan])
def test_a_missing_or_nan_redshift_means_fit_it(z: object) -> None:
    meta = {**META, "redshift_helio": z}
    assert object_info(meta, SETTINGS).z is None
    assert object_info({k: v for k, v in META.items() if k != "redshift_helio"}, SETTINGS).z is None


@pytest.mark.parametrize("z", ["one", -0.5, 0.0, math.inf, True])
def test_a_redshift_that_is_present_but_unusable_is_an_error(z: object) -> None:
    with pytest.raises(MetadataError, match="redshift_helio"):
        object_info({**META, "redshift_helio": z}, SETTINGS)


def test_other_key_names_can_be_given() -> None:
    settings = FitSettings(id_key="snid", z_key="zcmb", mwebv_key="ebv")
    info = object_info({"snid": 7, "zcmb": "0.5", "ebv": 0.01}, settings)
    assert (info.object_id, info.z, info.mwebv) == ("7", 0.5, 0.01)


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"redshift_helio": 1.0, "mwebv": 0.0}, "no object id"),
        ({"name": "x", "mwebv": -0.1}, ">= 0"),
        ({"name": "x", "mwebv": "high"}, "not a number"),
    ],
)
def test_missing_or_bad_metadata_is_explained(meta: dict[str, object], message: str) -> None:
    with pytest.raises(MetadataError, match=message):
        object_info(meta, SETTINGS)


@pytest.mark.parametrize("mwebv", [None, "", math.nan])
def test_a_missing_milky_way_extinction_is_zero_and_flagged(mwebv: object) -> None:
    for meta in ({**META, "mwebv": mwebv}, {k: v for k, v in META.items() if k != "mwebv"}):
        info = object_info(meta, SETTINGS)
        assert (info.mwebv, info.mwebv_missing) == (0.0, True)
    assert object_info(META, SETTINGS).mwebv_missing is False


def test_a_value_with_a_unit_is_read_by_its_number() -> None:
    class Quantity:  # the shape of an astropy Quantity
        value = 0.02

    assert object_info({**META, "mwebv": Quantity()}, SETTINGS).mwebv == 0.02


# Bands


def test_a_band_is_kept_only_if_the_model_covers_it_over_the_whole_redshift_range() -> None:
    bands = {"blue": (4000.0, 5000.0), "red": (15000.0, 20000.0)}
    model = (2000.0, 10000.0)
    assert covered_bands(bands, model, 1.0, 1.0) == (["blue", "red"], [])
    # At z = 0.1 the model ends at 11000 A, so the red band is not covered there.
    assert covered_bands(bands, model, 0.1, 1.0) == (["blue"], ["red"])
    # At z = 2 the model starts at 6000 A, so the blue band is not covered there.
    assert covered_bands(bands, model, 1.0, 2.0) == (["red"], ["blue"])


# Output rows


def test_an_empty_row_has_every_column_and_a_known_status() -> None:
    row = empty_row("a.parquet", FAILED, "why", "id1")
    check_row(row)
    assert list(row) == list(COLUMNS)
    with pytest.raises(ValueError, match="status"):
        empty_row("a.parquet", "maybe", "")


def test_a_misspelt_column_is_caught() -> None:
    row = empty_row("a.parquet", FAILED, "why")
    row["chi2"] = 1.0
    with pytest.raises(ValueError, match="chi2"):
        check_row(row)


# Settings and the command line


def test_the_zero_point_and_system_are_the_files_unless_given() -> None:
    assert (SETTINGS.zp, SETTINGS.zpsys) == (None, None)
    args = build_parser().parse_args(["a.parquet", "--out", "o", "--zp", "27.5", "--zpsys", "ab"])
    assert (settings_from(args).zp, settings_from(args).zpsys) == (27.5, "ab")
    with pytest.raises(ValueError, match="zpsys"):
        FitSettings(zpsys=" ")


def test_only_the_settings_that_differ_from_the_defaults_are_recorded() -> None:
    assert changed_settings(FitSettings()) == {}
    changed = changed_settings(FitSettings(zp=27.5, zpsys="ab", z_bounds=(0.2, 2.0)))
    assert changed == {"zp": 27.5, "zpsys": "ab", "z_bounds": [0.2, 2.0]}


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="z_bounds"):
        FitSettings(z_bounds=(2.0, 1.0))
    with pytest.raises(ValueError, match="min_points"):
        FitSettings(min_points=0)


def test_the_command_line_defaults_are_the_settings_defaults() -> None:
    args = build_parser().parse_args(["a.parquet", "--out", "fits.parquet"])
    assert settings_from(args) == FitSettings()
    assert args.n_shards == 1


def test_the_command_line_sets_the_keys_and_switches() -> None:
    args = build_parser().parse_args(
        [
            *("a.parquet", "--out", "o", "--z-key", "zcmb"),
            *("--no-fit-missing-z", "--z-bounds", "0.2", "2"),
        ]
    )
    settings = settings_from(args)
    assert settings.z_key == "zcmb"
    assert settings.fit_missing_z is False
    assert settings.z_bounds == (0.2, 2.0)


def test_the_shard_index_comes_from_the_argument_then_batch_then_zero() -> None:
    assert shard_index_from(4, {"AWS_BATCH_JOB_ARRAY_INDEX": "7"}) == 4
    assert shard_index_from(None, {"AWS_BATCH_JOB_ARRAY_INDEX": "7"}) == 7
    assert shard_index_from(None, {}) == 0
    with pytest.raises(ValueError, match="whole number"):
        shard_index_from(None, {"AWS_BATCH_JOB_ARRAY_INDEX": "x"})


# Plot helpers (matplotlib and sncosmo are only imported when a plot is drawn)


def test_plot_names_and_captions() -> None:
    from salt_fit.plot import caption, output_name

    row = empty_row("a.parquet", FAILED, "no file", "SN 2026/a")
    assert output_name(row, 3) == "SN_2026_a.png"
    assert output_name(empty_row("a.parquet", FAILED, "x"), 3) == "row00003.png"
    assert "status=failed" in caption(row)
    assert "no file" in caption(row)


# Inputs: light-curve files and file lists


def test_a_file_list_names_light_curves_relative_to_itself() -> None:
    from salt_fit.inputs import parse_list

    text = "# run 7\n\na.parquet\n  sub/b.parquet  \n/abs/c.parquet\ns3://other/d.parquet\n"
    assert parse_list(text, "/data/lists/run7.lst") == [
        "/data/lists/a.parquet",
        "/data/lists/sub/b.parquet",
        "/abs/c.parquet",
        "s3://other/d.parquet",
    ]
    assert parse_list("a.parquet\n", "s3://bucket/salt_input/objects") == [
        "s3://bucket/salt_input/a.parquet"
    ]


def test_an_empty_file_list_is_refused() -> None:
    from salt_fit.inputs import parse_list

    with pytest.raises(ValueError, match="names no light-curve files"):
        parse_list("# only a comment\n\n", "run.lst")


def test_files_and_file_lists_can_be_mixed() -> None:
    from salt_fit.inputs import expand_inputs

    lists = {"s3://b/run": "x.parquet\ny.parquet\n"}
    got = expand_inputs(["one.parquet"], ["s3://b/run"], read=lists.__getitem__)
    assert got == ["one.parquet", "s3://b/x.parquet", "s3://b/y.parquet"]


def test_no_files_and_no_list_is_refused() -> None:
    from salt_fit.inputs import expand_inputs

    with pytest.raises(ValueError, match="no light-curve files"):
        expand_inputs([], [], read=lambda path: "")


def test_a_file_both_given_and_listed_is_refused_once_expanded() -> None:
    from salt_fit.inputs import expand_inputs

    paths = expand_inputs(["a.parquet"], ["l"], read=lambda path: "a.parquet\n")
    with pytest.raises(ValueError, match="more than once"):
        files_of_shard(paths, 0, 1)


def test_the_command_line_takes_several_file_lists() -> None:
    args = build_parser().parse_args(
        ["--file-list", "a.lst", "--file-list", "s3://b/c", "--out", "o.parquet"]
    )
    assert (args.lightcurves, args.file_list) == ([], ["a.lst", "s3://b/c"])


def test_a_local_file_list_is_read(tmp_path: Path) -> None:
    from salt_fit.inputs import expand_inputs

    (tmp_path / "objects").write_text("a.parquet\nb.parquet\n")
    assert expand_inputs([], [str(tmp_path / "objects")]) == [
        str(tmp_path / "a.parquet"),
        str(tmp_path / "b.parquet"),
    ]


def test_a_missing_file_list_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from salt_fit.cli import main

    missing = str(tmp_path / "missing.lst")
    assert main(["--file-list", missing, "--out", str(tmp_path / "o.parquet")]) == 2
    assert "missing.lst" in capsys.readouterr().err
