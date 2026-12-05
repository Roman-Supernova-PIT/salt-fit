"""Which observed bands the model covers over a range of redshifts."""

from __future__ import annotations

from collections.abc import Mapping


def covered_bands(
    band_ranges: Mapping[str, tuple[float, float]],
    model_range: tuple[float, float],
    z_low: float,
    z_high: float,
) -> tuple[list[str], list[str]]:
    """Split bands into (covered, dropped) for every redshift in [z_low, z_high].

    `band_ranges` gives each band's observer-frame wavelength range and `model_range` the model's
    rest-frame range, in the same unit. At redshift z the model covers
    [model_min * (1 + z), model_max * (1 + z)]; a band is kept only if it lies inside that range
    at both ends of the redshift range, so that every trial redshift of a free-z fit sees the same
    data and their chi-squares compare. For a fixed redshift, z_low == z_high.
    """
    if z_low > z_high:
        raise ValueError(f"z_low={z_low} must not exceed z_high={z_high}")
    model_min, model_max = model_range
    covered: list[str] = []
    dropped: list[str] = []
    for band, (band_min, band_max) in sorted(band_ranges.items()):
        inside = band_min >= model_min * (1 + z_high) and band_max <= model_max * (1 + z_low)
        (covered if inside else dropped).append(band)
    return covered, dropped
