"""The object's information, read from the metadata of its light-curve file."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from salt_fit.settings import FitSettings


class MetadataError(ValueError):
    """A required key of the file's metadata is missing or has an unusable value."""


@dataclass(frozen=True)
class ObjectInfo:
    object_id: str
    # None when the file gives no usable redshift: the redshift is then fitted (or skipped).
    z: float | None
    mwebv: float
    # True when the file gives no Milky Way E(B-V): the fit then uses 0, and its row says so.
    mwebv_missing: bool = False


def _as_float(value: object) -> float:
    """A metadata value as a float; astropy may give a number, a numpy scalar or a Quantity."""
    raw = getattr(value, "value", value)  # an astropy Quantity keeps its number in .value
    if isinstance(raw, bool) or (not isinstance(raw, str) and not hasattr(raw, "__float__")):
        raise TypeError(f"{value!r} is not a number")
    return float(raw)  # a numeric string such as "1.08" is accepted too


def _available(meta: Mapping[str, object]) -> str:
    return ", ".join(sorted(map(str, meta))) or "(none)"


def object_info(meta: Mapping[str, object], settings: FitSettings) -> ObjectInfo:
    """The id, redshift and Milky Way E(B-V) of an object, from the keys the settings name."""
    if settings.id_key not in meta:
        raise MetadataError(
            f"no object id: metadata key {settings.id_key!r} is missing "
            f"(keys present: {_available(meta)})"
        )
    object_id = str(meta[settings.id_key]).strip()
    if not object_id:
        raise MetadataError(f"metadata key {settings.id_key!r} is empty")
    mwebv = _mwebv(meta, settings, object_id)
    return ObjectInfo(
        object_id=object_id,
        z=_redshift(meta, settings, object_id),
        mwebv=0.0 if mwebv is None else mwebv,
        mwebv_missing=mwebv is None,
    )


def _redshift(meta: Mapping[str, object], settings: FitSettings, object_id: str) -> float | None:
    """The redshift, or None when the key is missing, empty or NaN (the redshift is then fitted).

    A value that is present but not a usable redshift is an error, not a reason to fit it: a typo
    in the file must not silently turn a known redshift into a fitted one.
    """
    value = meta.get(settings.z_key)
    if value is None or value == "":
        return None
    try:
        z = _as_float(value)
    except (TypeError, ValueError) as error:
        raise MetadataError(
            f"object {object_id}: {settings.z_key}={value!r} is not a number"
        ) from error
    if math.isnan(z):
        return None
    if not math.isfinite(z) or z <= 0:
        raise MetadataError(f"object {object_id}: {settings.z_key}={z} must be a positive redshift")
    return z


def _mwebv(meta: Mapping[str, object], settings: FitSettings, object_id: str) -> float | None:
    """The Milky Way E(B-V), or None when the key is missing, empty or NaN.

    A value that is present but unusable is an error, as for the redshift.
    """
    value = meta.get(settings.mwebv_key)
    if value is None or value == "":
        return None
    try:
        mwebv = _as_float(value)
    except (TypeError, ValueError) as error:
        raise MetadataError(
            f"object {object_id}: {settings.mwebv_key}={value!r} is not a number"
        ) from error
    if math.isnan(mwebv):
        return None
    if not math.isfinite(mwebv) or mwebv < 0:
        raise MetadataError(f"object {object_id}: {settings.mwebv_key}={mwebv} must be >= 0")
    return mwebv
