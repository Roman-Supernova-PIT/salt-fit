"""The SALT fit of one object with sncosmo: the redshift fixed when known, fitted when not."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sncosmo

from salt_fit.bands import covered_bands
from salt_fit.lightcurve import PreparedLightCurve, brightest_time, keep_bands
from salt_fit.metadata import ObjectInfo
from salt_fit.results import (
    COVARIANCE_PAIRS,
    FAILED,
    OK,
    SKIPPED_FEW_BANDS,
    SKIPPED_FEW_POINTS,
    SKIPPED_NO_Z,
    Row,
    covariance_column,
    empty_row,
)
from salt_fit.settings import FitSettings

# mb's error from x0's alone: d(-2.5 log10 x0) = 2.5 / ln(10) * dx0 / x0.
_MAG_PER_LN = 2.5 / math.log(10)


def make_model(settings: FitSettings, mwebv: float) -> sncosmo.Model:
    """The SALT model with Milky Way dust (F99) in the observer frame."""
    model = sncosmo.Model(
        source=settings.model,
        effects=[sncosmo.F99Dust(r_v=settings.r_v)],
        effect_names=["mw"],
        effect_frames=["obs"],
    )
    model.set(mwebv=mwebv)
    return model


def band_ranges(bands: list[str]) -> dict[str, tuple[float, float]]:
    """Each band's wavelength range (Angstrom), from sncosmo's registry."""
    ranges: dict[str, tuple[float, float]] = {}
    for band in bands:
        bandpass = sncosmo.get_bandpass(band)
        ranges[band] = (float(bandpass.minwave()), float(bandpass.maxwave()))
    return ranges


def fit_object(
    lc: PreparedLightCurve, info: ObjectInfo, settings: FitSettings, source_file: str
) -> Row:
    """One output row for the object: fitted, skipped (with the reason) or failed."""
    fit_z = info.z is None
    if fit_z and not settings.fit_missing_z:
        reason = "no redshift and fit_missing_z is off"
        if info.mwebv_missing:
            reason += f"; no {settings.mwebv_key} in the file"
        return _skipped(info, source_file, SKIPPED_NO_Z, reason)

    model = make_model(settings, info.mwebv)
    z_low, z_high = settings.z_bounds if info.z is None else (info.z, info.z)
    source = model.source
    covered, dropped = covered_bands(
        band_ranges(lc.bands), (float(source.minwave()), float(source.maxwave())), z_low, z_high
    )
    lc = keep_bands(lc, covered)
    notes = [f"bands outside the model dropped: {','.join(dropped)}"] if dropped else []
    if info.mwebv_missing:
        notes.insert(0, f"no {settings.mwebv_key} in the file: Milky Way E(B-V) = 0 used")
    common: Row = {"bands_dropped": ",".join(dropped), "n_dropped_rows": lc.n_dropped}

    min_bands = settings.min_bands_fit_z if fit_z else settings.min_bands
    if lc.n_points < settings.min_points:
        reason = f"{lc.n_points} usable points, fewer than {settings.min_points}"
        row = _skipped(info, source_file, SKIPPED_FEW_POINTS, "; ".join([reason, *notes]))
        return {**row, **common}
    if len(lc.bands) < min_bands:
        reason = f"{len(lc.bands)} usable bands, fewer than {min_bands}"
        row = _skipped(info, source_file, SKIPPED_FEW_BANDS, "; ".join([reason, *notes]))
        return {**row, **common}

    if info.z is not None:
        model.set(z=info.z)
    vparams = (["z"] if fit_z else []) + ["t0", "x0", "x1", "c"]
    peak = brightest_time(lc)
    bounds = {
        "t0": (peak - settings.t0_window_days, peak + settings.t0_window_days),
        "x1": settings.x1_bounds,
        "c": settings.c_bounds,
        **({"z": settings.z_bounds} if fit_z else {}),
    }
    result, fitted = sncosmo.fit_lc(
        lc.table,
        model,
        vparams,
        bounds=bounds,
        phase_range=settings.phase_range,
        modelcov=settings.modelcov,
    )
    if not result.success:
        message = "; ".join([f"fit did not converge: {result.message}", *notes])
        failed = empty_row(source_file, FAILED, message, info.object_id)
        failed.update(mwebv=info.mwebv, model=settings.model, **common)
        return failed
    return {**_fitted_row(result, fitted, lc, info, settings, source_file, notes), **common}


def _skipped(info: ObjectInfo, source_file: str, status: str, message: str) -> Row:
    row = empty_row(source_file, status, message, info.object_id)
    row.update(mwebv=info.mwebv, z=info.z, z_source=None if info.z is None else "input")
    return row


def _fitted_row(
    result: Any,
    fitted: sncosmo.Model,
    lc: PreparedLightCurve,
    info: ObjectInfo,
    settings: FitSettings,
    source_file: str,
    notes: list[str],
) -> Row:
    """The row of a finished fit: values, errors, covariances, chi-square and data coverage."""
    values = dict(zip(result.param_names, result.parameters, strict=True))
    errors = dict(result.errors)
    message = "; ".join([str(result.message), *notes]) if notes else str(result.message)
    row = empty_row(source_file, OK, message, info.object_id)
    row.update(
        z=float(values["z"]),
        z_source="input" if info.z is not None else "fit",
        z_err=float(errors["z"]) if "z" in errors else None,
        mwebv=info.mwebv,
        chisq=float(result.chisq),
        ndof=int(result.ndof),
        model=settings.model,
        model_version=str(fitted.source.version),
        sncosmo_version=str(sncosmo.__version__),
    )
    for parameter in ("t0", "x0", "x1", "c"):
        row[parameter] = float(values[parameter])
        row[f"{parameter}_err"] = float(errors[parameter])
    row.update(_covariances(result))
    row.update(_magnitude(fitted, values["x0"], errors["x0"]))
    row.update(_coverage(result, lc, float(values["t0"]), float(values["z"])))
    return row


def _covariances(result: Any) -> Row:
    """The off-diagonal covariances of the fitted parameters (null for a pair not fitted)."""
    names = list(result.vparam_names)
    covariance = result.covariance
    out: Row = {}
    for first, second in COVARIANCE_PAIRS:
        column = covariance_column(first, second)
        if covariance is None or first not in names or second not in names:
            out[column] = None
        else:
            out[column] = float(covariance[names.index(first), names.index(second)])
    return out


def _magnitude(fitted: sncosmo.Model, x0: float, x0_err: float) -> Row:
    """The peak rest-frame Bessell B magnitude (AB) of the fitted source, and its error from x0."""
    mb = float(fitted.source_peakmag("bessellb", "ab"))
    mb_err = _MAG_PER_LN * x0_err / x0 if x0 > 0 else None
    return {"mb": mb, "mb_err": mb_err}


def _coverage(result: Any, lc: PreparedLightCurve, t0: float, z: float) -> Row:
    """What data the fit used: points, bands and rest-frame phases (after sncosmo's phase cut)."""
    mask = getattr(result, "data_mask", None)
    used = lc.table if mask is None else lc.table[np.asarray(mask, dtype=bool)]
    phases = (np.asarray(used[lc.time_column], dtype=float) - t0) / (1 + z)
    bands = sorted({str(band) for band in used[lc.band_column]})
    return {
        "n_points": len(used),
        "n_bands": len(bands),
        "bands": ",".join(bands),
        "phase_min": float(phases.min()) if len(phases) else None,
        "phase_max": float(phases.max()) if len(phases) else None,
        "n_points_pre_peak": int((phases < 0).sum()),
    }
