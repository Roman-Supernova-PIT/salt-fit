"""The settings of a fit run: where the object's information is, the model, the bounds and cuts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class FitSettings:
    """Everything that decides how an object is fitted; recorded as the run's parameters."""

    # sncosmo's name of the SALT model; SALT3-NIR reaches the rest-frame near-infrared.
    model: str = "salt3-nir"
    # Metadata keys of an input file (the defaults are the keys of the test files).
    id_key: str = "name"
    z_key: str = "redshift_helio"
    mwebv_key: str = "mwebv"
    # The zero point and its system. None (the default): use the file's own columns as they are.
    # A value replaces the file's column for every row; the SNANA test files need zp 27.5 and
    # zpsys "ab", because their fluxes are FLUXCAL (m_AB = 27.5 - 2.5 log10(flux)).
    zp: float | None = None
    zpsys: str | None = None
    # When an object has no redshift, fit it within these bounds (sncosmo guesses a start);
    # when this is off, such an object is skipped.
    fit_missing_z: bool = True
    z_bounds: tuple[float, float] = (0.1, 3.0)
    x1_bounds: tuple[float, float] = (-5.0, 5.0)
    c_bounds: tuple[float, float] = (-0.5, 1.0)
    # t0 is bounded to this many days either side of the brightest observation.
    t0_window_days: float = 45.0
    # Rest-frame phases of the data used, applied by sncosmo after its first guess of t0.
    phase_range: tuple[float, float] = (-15.0, 45.0)
    min_points: int = 5
    min_bands: int = 2
    min_bands_fit_z: int = 3
    # Include the SALT model's own uncertainty in the fit. Off by default: with it on, a fit can
    # inflate the errors with a large negative x0 and drive the chi-square towards zero.
    modelcov: bool = False
    # Galactic extinction law parameter of the Milky Way dust (F99).
    r_v: float = 3.1

    def __post_init__(self) -> None:
        for name in ("z_bounds", "x1_bounds", "c_bounds", "phase_range"):
            low, high = getattr(self, name)
            if not low < high:
                raise ValueError(f"{name}={(low, high)} must be (low, high) with low < high")
        if self.z_bounds[0] < 0:
            raise ValueError(f"z_bounds={self.z_bounds} must not be negative")
        if self.t0_window_days <= 0:
            raise ValueError(f"t0_window_days={self.t0_window_days} must be positive")
        for name in ("min_points", "min_bands", "min_bands_fit_z"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name}={getattr(self, name)} must be at least 1")
        for name in ("model", "id_key", "z_key", "mwebv_key"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be blank")
        if self.zpsys is not None and not self.zpsys.strip():
            raise ValueError("zpsys must not be blank (use None to keep the file's column)")
        if self.zp is not None and not math.isfinite(self.zp):
            raise ValueError(f"zp={self.zp} must be a finite number")


def changed_settings(settings: FitSettings) -> dict[str, object]:
    """The settings that differ from the defaults, as JSON-ready values (tuples become lists)."""
    defaults = FitSettings()
    values = asdict(settings)
    return {
        field.name: list(value) if isinstance(value, tuple) else value
        for field in fields(FitSettings)
        if (value := values[field.name]) != getattr(defaults, field.name)
    }
