"""The residual-stress pipeline, simulated measurements and scan parsing.

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from pytex.diffraction._residual_stress_elasticity import DiffractionElasticConstants
from pytex.diffraction._residual_stress_geometry import (
    _COMPONENT_INDEX,
    _PER_TPA_TO_PER_MPA,
    PeakLocationMethod,
    StressState,
    TiltGeometry,
    measurement_direction,
)
from pytex.diffraction._residual_stress_peaks import (
    Sin2PsiMeasurement,
    StressPeak,
    StressScan,
    locate_stress_peak,
    lpa_factor,
)
from pytex.diffraction._residual_stress_tensor import (
    ResidualStressResult,
    determine_residual_stress,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern
from pytex.diffraction.xrd_peaks import (
    kalpha_doublet_parameters,
    pseudo_voigt_profile,
)

# ---------------------------------------------------------------------------
# Pipeline, synthetic data and table readers
# ---------------------------------------------------------------------------


def residual_stress_pipeline(
    measurement: Sin2PsiMeasurement,
    *,
    d0_angstrom: float,
    dec: DiffractionElasticConstants,
    expected_two_theta_deg: float | None = None,
    window_deg: float | None = None,
    peak_method: PeakLocationMethod = "pseudo_voigt",
    expected_fwhm_deg: float = 1.0,
    lpa_correction: bool = True,
    strip_doublet: bool = True,
    stress_state: StressState = "biaxial",
    d0_uncertainty_angstrom: float = 0.0,
    refine_d0: bool = False,
    monte_carlo_draws: int = 0,
    seed: int = 0,
    reflection_label: str = "",
    phase_name: str | None = None,
    excluded: Iterable[int] = (),
) -> ResidualStressResult:
    """Locate every peak of a measurement and determine the stress.

    The one call a routine evaluation makes: :func:`locate_stress_peak` on each
    scan, then :func:`determine_residual_stress`. Both halves stay available
    separately for the evaluation that needs to edit the peak list between
    them. ``expected_two_theta_deg`` defaults to the Bragg angle of ``d0``.
    """

    wavelength = measurement.radiation.wavelength_angstrom
    if expected_two_theta_deg is None:
        ratio = wavelength / (2.0 * d0_angstrom)
        if not 0.0 < ratio < 1.0:
            raise ValueError("The reflection is beyond the Ewald limit at this wavelength.")
        expected_two_theta_deg = float(np.rad2deg(2.0 * np.arcsin(ratio)))
    peaks = tuple(
        locate_stress_peak(
            scan,
            radiation=measurement.radiation,
            method=peak_method,
            expected_two_theta_deg=expected_two_theta_deg,
            window_deg=window_deg,
            expected_fwhm_deg=expected_fwhm_deg,
            lpa_correction=lpa_correction,
            geometry=measurement.geometry,
            strip_doublet=strip_doublet,
        )
        for scan in measurement.scans
    )
    return determine_residual_stress(
        peaks,
        wavelength_angstrom=wavelength,
        d0_angstrom=d0_angstrom,
        dec=dec,
        stress_state=stress_state,
        d0_uncertainty_angstrom=d0_uncertainty_angstrom,
        refine_d0=refine_d0,
        monte_carlo_draws=monte_carlo_draws,
        seed=seed,
        reflection_label=reflection_label,
        phase_name=phase_name,
        excluded=excluded,
    )


def _as_stress_tensor(stress: Any) -> np.ndarray:
    if isinstance(stress, Mapping):
        tensor = np.zeros((3, 3))
        for name, value in stress.items():
            if name not in _COMPONENT_INDEX:
                raise ValueError(f"Unknown stress component {name!r}.")
            i, j = _COMPONENT_INDEX[name]
            tensor[i, j] = tensor[j, i] = float(value)
        return tensor
    tensor = np.asarray(stress, dtype=float)
    if tensor.shape != (3, 3) or not np.allclose(tensor, tensor.T):
        raise ValueError("The stress must be a symmetric 3x3 tensor or a component mapping.")
    return tensor


def simulate_sin2psi_measurement(
    *,
    d0_angstrom: float,
    stress_mpa: Any,
    dec: DiffractionElasticConstants,
    phi_deg: Iterable[float] = (0.0, 45.0, 90.0),
    psi_deg: Iterable[float] = (-45.0, -35.3, -24.1, 0.0, 24.1, 35.3, 45.0),
    radiation: RadiationSpec | None = None,
    fwhm_deg: float = 1.2,
    eta: float = 0.5,
    peak_counts: float = 3000.0,
    background_counts: float = 150.0,
    window_half_width_deg: float = 5.0,
    step_deg: float = 0.05,
    geometry: TiltGeometry = "omega",
    apply_lpa: bool = True,
    seed: int = 0,
    name: str = "synthetic sin^2(psi) measurement",
    corrupted: Iterable[tuple[float, float]] = (),
    corruption_shift_deg: float = 0.25,
) -> Sin2PsiMeasurement:
    """Generate a measurement of a known stress, with counting noise.

    Purpose
    -------
    Give the method a case whose answer is known before it runs: every
    estimator and every uncertainty can then be checked against the truth,
    which no real specimen allows.

    Method
    ------
    At each ``(phi, psi)`` the strain is ``1/2 S2 m.sigma.m + S1 tr(sigma)``,
    the spacing ``d0 (1 + epsilon)`` and the K-alpha1 angle from Bragg's law.
    The profile is a pseudo-Voigt doublet (the K-alpha2 partner at its
    Bragg-law position and tabulated ratio), broadened as ``1/cos(psi)`` under
    omega tilting (defocusing), multiplied by :func:`lpa_factor` when
    ``apply_lpa`` is set, on a flat background, then given Poisson noise.

    Parameters
    ----------
    d0_angstrom
        Stress-free spacing.
    stress_mpa
        3x3 tensor or mapping such as ``{"sigma_11": -300.0}``.
    dec
        Diffraction elastic constants used to generate the strain.
    phi_deg, psi_deg
        Azimuths and tilts; every combination is measured.
    radiation
        Defaults to Cr K-alpha, the conventional choice for ferritic steel.
    fwhm_deg, eta, peak_counts, background_counts
        Profile width at ``psi = 0``, Lorentzian fraction, peak height and
        background, in counts.
    window_half_width_deg, step_deg
        Scan range about the peak and step.
    geometry, apply_lpa
        Tilt geometry and whether the LPA factor shapes the profile.
    seed
        Seed of the counting noise.
    name
        Recorded on the measurement.
    corrupted, corruption_shift_deg
        ``(phi, psi)`` pairs at which the peak is displaced by
        ``corruption_shift_deg`` in 2theta -- a bad measurement of the kind a
        specimen-height error at one tilt, or a mis-set goniometer, produces --
        so that finding and excluding an outlier can be practised on data whose
        other points are known to be right.

    Returns
    -------
    Sin2PsiMeasurement
        With ``synthetic=True`` and ``true_stress_mpa`` set.
    """

    radiation = radiation or RadiationSpec.cr_ka()
    stress = _as_stress_tensor(stress_mpa)
    generator = np.random.default_rng(seed)
    phis = [float(value) for value in phi_deg]
    psis = [float(value) for value in psi_deg]
    bad_points = [(float(a), float(b)) for a, b in corrupted]
    ratio = kalpha_doublet_parameters(radiation)
    scans: list[StressScan] = []
    for phi in phis:
        for psi in psis:
            m = measurement_direction(phi, psi)
            strain = (
                dec.half_s2_per_tpa * float(m @ stress @ m)
                + dec.s1_per_tpa * float(np.trace(stress))
            ) * _PER_TPA_TO_PER_MPA
            d = d0_angstrom * (1.0 + strain)
            centre = float(np.rad2deg(2.0 * np.arcsin(radiation.wavelength_angstrom / (2.0 * d))))
            if any(
                abs((phi - bad_phi + 180.0) % 360.0 - 180.0) < 1e-6 and abs(psi - bad_psi) < 1e-6
                for bad_phi, bad_psi in bad_points
            ):
                centre += corruption_shift_deg
            axis = np.arange(
                centre - window_half_width_deg,
                centre + window_half_width_deg + 0.5 * step_deg,
                step_deg,
            )
            width = fwhm_deg / math.cos(math.radians(psi)) if geometry == "omega" else fwhm_deg
            profile = pseudo_voigt_profile(axis, centre_deg=centre, fwhm_deg=width, eta=eta)
            if ratio is not None:
                partner = float(
                    np.rad2deg(2.0 * np.arcsin(ratio[0] * np.sin(np.deg2rad(0.5 * centre))))
                )
                profile = profile + ratio[1] * pseudo_voigt_profile(
                    axis, centre_deg=partner, fwhm_deg=width, eta=eta
                )
            if apply_lpa:
                factor = lpa_factor(
                    axis,
                    psi_deg=psi,
                    geometry=geometry,
                    perpendicular_fraction=radiation.polarization_perpendicular_fraction,
                )
                profile = profile * factor / factor[axis.size // 2]
            expected = peak_counts * profile + background_counts
            counts = generator.poisson(expected).astype(float)
            scans.append(
                StressScan(
                    phi_deg=phi,
                    psi_deg=psi,
                    pattern=MeasuredPowderPattern(
                        name=f"phi {phi:g}, psi {psi:g}",
                        two_theta_deg=axis,
                        intensity=counts,
                        radiation=radiation,
                        synthetic=True,
                    ),
                )
            )
    return Sin2PsiMeasurement(
        name=name,
        scans=tuple(scans),
        radiation=radiation,
        geometry=geometry,
        synthetic=True,
        true_stress_mpa=stress,
        metadata={"d0_angstrom": f"{d0_angstrom:.8f}", "seed": str(seed)},
    )


def _numeric_rows(text: str, *, minimum_columns: int, what: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        fields = stripped.replace(",", " ").replace(";", " ").split()
        try:
            values = [float(item) for item in fields]
        except ValueError:
            if not rows:
                # A header line before the data is common in exported tables.
                continue
            raise ValueError(f"Line {number} of the {what} is not numeric: {stripped!r}.") from None
        if len(values) < minimum_columns:
            raise ValueError(
                f"Line {number} of the {what} has {len(values)} column(s); at least "
                f"{minimum_columns} are needed."
            )
        rows.append(values)
    if not rows:
        raise ValueError(f"The {what} holds no numeric rows.")
    return rows


def parse_stress_scans(
    text: str,
    *,
    radiation: RadiationSpec,
    geometry: TiltGeometry = "omega",
    name: str = "measured sin^2(psi) scans",
) -> Sin2PsiMeasurement:
    """Read scans from a four-column table ``phi psi 2theta intensity``.

    One row per measured point; the rows of one scan share ``(phi, psi)`` and
    need not be contiguous. Whitespace, commas or semicolons separate columns,
    ``#`` starts a comment, and a header line before the data is skipped. The
    long format is what most diffractometer software can export for a whole
    stress measurement in one file.
    """

    rows = np.asarray(_numeric_rows(text, minimum_columns=4, what="scan table"))
    keys = np.round(rows[:, :2], 6)
    scans: list[StressScan] = []
    unique = np.unique(keys, axis=0)
    for phi, psi in unique:
        members = np.all(keys == (phi, psi), axis=1)
        block = rows[members]
        order = np.argsort(block[:, 2])
        block = block[order]
        if block.shape[0] < 10:
            raise ValueError(
                f"The scan at phi = {phi:g}, psi = {psi:g} has {block.shape[0]} points; at least "
                "10 are needed to locate a peak."
            )
        scans.append(
            StressScan(
                phi_deg=float(phi),
                psi_deg=float(psi),
                pattern=MeasuredPowderPattern(
                    name=f"phi {phi:g}, psi {psi:g}",
                    two_theta_deg=block[:, 2],
                    intensity=np.maximum(block[:, 3], 0.0),
                    radiation=radiation,
                ),
            )
        )
    return Sin2PsiMeasurement(name=name, scans=tuple(scans), radiation=radiation, geometry=geometry)


def parse_stress_peak_positions(text: str) -> tuple[StressPeak, ...]:
    """Read located peaks from a table ``phi psi 2theta [u(2theta)]``.

    For peak positions already located by other software. Without a fourth
    column every position gets the same nominal uncertainty of 0.001 degrees,
    so the fit is unweighted and its uncertainties come entirely from the
    scatter (the Birge scaling): they are then external, not propagated.
    """

    rows = _numeric_rows(text, minimum_columns=3, what="peak-position table")
    peaks = []
    for values in rows:
        uncertainty = values[3] if len(values) >= 4 and values[3] > 0.0 else 1e-3
        peaks.append(
            StressPeak(
                phi_deg=values[0],
                psi_deg=values[1],
                two_theta_deg=values[2],
                two_theta_uncertainty_deg=uncertainty,
                method="given",
                uncertainty_is_nominal=not (len(values) >= 4 and values[3] > 0.0),
            )
        )
    return tuple(peaks)
