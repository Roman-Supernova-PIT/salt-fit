"""One object's observations made ready for sncosmo: the zero point set, bad rows dropped."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from astropy.table import Table

from salt_fit.settings import FitSettings

# The column names sncosmo accepts for each quantity (sncosmo.photdata), lower case.
TIME_ALIASES = ("time", "date", "jd", "mjd", "mjdobs", "mjd_obs")
BAND_ALIASES = ("band", "bandpass", "filter", "flt")
FLUX_ALIASES = ("flux", "f")
FLUXERR_ALIASES = ("fluxerr", "fluxerror", "flux_error", "flux_err", "dflux")
ZP_ALIASES = ("zp", "zpt", "zeropoint", "zero_point")
ZPSYS_ALIASES = ("zpsys", "zpmagsys", "magsys")


@dataclass(frozen=True)
class PreparedLightCurve:
    table: Table
    time_column: str
    band_column: str
    flux_column: str
    zp_column: str
    n_dropped: int

    @property
    def bands(self) -> list[str]:
        return sorted({str(band) for band in self.table[self.band_column]})

    @property
    def n_points(self) -> int:
        return len(self.table)


def find_column(colnames: Iterable[str], aliases: tuple[str, ...], quantity: str) -> str:
    """The one column that sncosmo would read as `quantity`; none or several is an error."""
    found = [name for name in colnames if name.lower() in aliases]
    if len(found) != 1:
        raise ValueError(
            f"expected one {quantity} column (one of {', '.join(aliases)}), found {found or 'none'}"
        )
    return found[0]


def _replace_column(lc: Table, aliases: tuple[str, ...], name: str, value: object) -> None:
    """Remove every column sncosmo would read for this quantity and add one with the value."""
    lc.remove_columns([column for column in lc.colnames if column.lower() in aliases])
    lc[name] = np.full(len(lc), value)


def prepare(table: Table, settings: FitSettings) -> PreparedLightCurve:
    """A copy of the table with its zero point and system, and only usable rows.

    By default the file's own zero-point and zero-point-system columns are used as they are; a
    file without them is an error that names the option to give. A zero point or system in the
    settings replaces the file's column for every row (the SNANA test files: 27.5, "ab").
    A row is usable when its time, flux and error are finite and the error is positive.
    """
    time_column = find_column(table.colnames, TIME_ALIASES, "time")
    band_column = find_column(table.colnames, BAND_ALIASES, "band")
    flux_column = find_column(table.colnames, FLUX_ALIASES, "flux")
    fluxerr_column = find_column(table.colnames, FLUXERR_ALIASES, "flux error")

    lc = table.copy(copy_data=True)
    lc.meta = {}  # the object's information is read separately; sncosmo needs none of it
    if settings.zp is None:
        zp_column = _given_column(lc.colnames, ZP_ALIASES, "zero point", "--zp")
    else:
        _replace_column(lc, ZP_ALIASES, "zp", settings.zp)
        zp_column = "zp"
    if settings.zpsys is None:
        _given_column(lc.colnames, ZPSYS_ALIASES, "zero-point system", "--zpsys")
    else:
        _replace_column(lc, ZPSYS_ALIASES, "zpsys", settings.zpsys)

    flux = np.asarray(lc[flux_column], dtype=float)
    fluxerr = np.asarray(lc[fluxerr_column], dtype=float)
    usable = np.isfinite(flux) & np.isfinite(fluxerr) & (fluxerr > 0)
    usable &= np.isfinite(np.asarray(lc[time_column], dtype=float))
    usable &= np.isfinite(np.asarray(lc[zp_column], dtype=float))
    return PreparedLightCurve(
        table=lc[usable],
        time_column=time_column,
        band_column=band_column,
        flux_column=flux_column,
        zp_column=zp_column,
        n_dropped=int((~usable).sum()),
    )


def _given_column(colnames: list[str], aliases: tuple[str, ...], quantity: str, option: str) -> str:
    """The file's own column for a quantity; none is an error that says which option to give."""
    found = [name for name in colnames if name.lower() in aliases]
    if not found:
        raise ValueError(f"no {quantity} column ({', '.join(aliases)}) in the file; give {option}")
    return find_column(colnames, aliases, quantity)


def brightest_time(lc: PreparedLightCurve) -> float:
    """The time of the brightest observation, with every flux scaled to one zero point."""
    if lc.n_points == 0:
        raise ValueError("the light curve has no usable observations")
    flux = np.asarray(lc.table[lc.flux_column], dtype=float)
    zp = np.asarray(lc.table[lc.zp_column], dtype=float)
    common = flux * 10 ** (-0.4 * (zp - 25.0))
    return float(lc.table[lc.time_column][int(np.argmax(common))])


def keep_bands(lc: PreparedLightCurve, bands: Iterable[str]) -> PreparedLightCurve:
    """The light curve with only the observations in the given bands."""
    wanted = set(bands)
    mask = np.array([str(band) in wanted for band in lc.table[lc.band_column]], dtype=bool)
    return PreparedLightCurve(
        table=lc.table[mask],
        time_column=lc.time_column,
        band_column=lc.band_column,
        flux_column=lc.flux_column,
        zp_column=lc.zp_column,
        n_dropped=lc.n_dropped,
    )
