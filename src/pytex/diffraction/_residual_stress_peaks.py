"""Stress scans, sin-squared-psi measurements and peak location.

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from pytex.diffraction._residual_stress_geometry import (
    PEAK_LOCATION_METHODS,
    TILT_GEOMETRIES,
    PeakLocationMethod,
    TiltGeometry,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_corrections import strip_kalpha2
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern
from pytex.diffraction.xrd_peaks import (
    PeakFit,
    fit_peaks,
    kalpha_doublet_parameters,
)

# ---------------------------------------------------------------------------
# Measurement containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StressScan:
    """One scan of the stress reflection at one specimen orientation.

    Attributes
    ----------
    phi_deg : float
        Azimuth in the specimen surface, from ``S1`` towards ``S2``.
    psi_deg : float
        Tilt of the scattering vector from the surface normal. Its *sign*
        matters when shear stresses are present; see :func:`fit_sin2psi_lines`.
    pattern : MeasuredPowderPattern
        The measured window around the reflection.
    """

    phi_deg: float
    psi_deg: float
    pattern: MeasuredPowderPattern

    def __post_init__(self) -> None:
        if not math.isfinite(self.phi_deg):
            raise ValueError("StressScan.phi_deg must be finite.")
        if not -90.0 < self.psi_deg < 90.0:
            raise ValueError("StressScan.psi_deg must lie strictly inside (-90, 90) degrees.")
        object.__setattr__(self, "phi_deg", float(self.phi_deg))
        object.__setattr__(self, "psi_deg", float(self.psi_deg))


@dataclass(frozen=True, slots=True)
class Sin2PsiMeasurement:
    """A set of scans of one reflection at several ``(phi, psi)``.

    Attributes
    ----------
    name : str
        What was measured.
    scans : tuple of StressScan
        At least three, and at least two distinct tilts.
    radiation : RadiationSpec
        The radiation every scan was taken with.
    geometry : str
        ``"omega"`` (iso-inclination: tilt in the diffraction plane) or
        ``"chi"`` (side-inclination: tilt about the line of the diffraction
        plane and the surface). It changes the absorption factor across the
        profile, and nothing else here.
    synthetic : bool
        Whether the scans were generated rather than measured.
    true_stress_mpa : numpy.ndarray, optional
        The stress a synthetic measurement was generated with, so an analysis
        can be judged against a known answer.
    metadata : mapping
        Free-form provenance.
    """

    name: str
    scans: tuple[StressScan, ...]
    radiation: RadiationSpec
    geometry: TiltGeometry = "omega"
    synthetic: bool = False
    true_stress_mpa: np.ndarray | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Sin2PsiMeasurement.name must be non-empty.")
        scans = tuple(self.scans)
        if len(scans) < 3:
            raise ValueError("A sin^2(psi) measurement needs at least three scans.")
        if len({round(scan.psi_deg, 6) for scan in scans}) < 2:
            raise ValueError("A sin^2(psi) measurement needs at least two distinct tilts.")
        if self.geometry not in TILT_GEOMETRIES:
            raise ValueError(f"geometry must be one of {TILT_GEOMETRIES}.")
        object.__setattr__(self, "scans", scans)
        if self.true_stress_mpa is not None:
            stress = np.asarray(self.true_stress_mpa, dtype=float)
            if stress.shape != (3, 3) or not np.allclose(stress, stress.T):
                raise ValueError("true_stress_mpa must be a symmetric 3x3 tensor.")
            stress = stress.copy()
            stress.setflags(write=False)
            object.__setattr__(self, "true_stress_mpa", stress)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def __len__(self) -> int:
        return len(self.scans)

    @property
    def phi_deg(self) -> np.ndarray:
        """Azimuth of each scan, in degrees."""

        return np.array([scan.phi_deg for scan in self.scans])

    @property
    def psi_deg(self) -> np.ndarray:
        """Tilt of each scan, in degrees."""

        return np.array([scan.psi_deg for scan in self.scans])

    def describe(self) -> str:
        """Return the measurement plan as prose."""

        azimuths = sorted({round(scan.phi_deg % 360.0, 6) for scan in self.scans})
        tilts = sorted({round(scan.psi_deg, 6) for scan in self.scans})
        kind = "Synthetic" if self.synthetic else "Measured"
        return (
            f"{kind} sin^2(psi) data set '{self.name}': {len(self.scans)} scans with "
            f"{self.radiation.name}, {len(azimuths)} azimuth(s) phi = "
            f"{', '.join(f'{value:g}' for value in azimuths)} degrees and {len(tilts)} tilt(s) "
            f"from {tilts[0]:g} to {tilts[-1]:g} degrees ({self.geometry} tilting)."
        )


# ---------------------------------------------------------------------------
# Peak location
# ---------------------------------------------------------------------------


def lpa_factor(
    two_theta_deg: Any,
    *,
    psi_deg: float,
    geometry: TiltGeometry = "omega",
    perpendicular_fraction: float = 0.5,
) -> np.ndarray:
    """Return the Lorentz-polarization-absorption factor across a profile.

    Purpose
    -------
    A stress peak is broad -- often several degrees on a hardened steel -- and
    across that width the Lorentz-polarization factor and, under omega tilting,
    the absorption factor change enough to skew the profile and move its
    fitted centre by an amount that depends on ``psi``. Dividing the measured
    intensity by this factor before locating the peak removes the skew.

    Method
    ------
    ``LP = 2 [f + (1 - f) cos^2(2 theta)] / sin^2(theta)``, the form used for
    broad stress profiles (SAE HS-784), with ``f`` the fraction of the beam
    polarized perpendicular to the scattering plane: ``f = 1/2`` for a tube,
    which gives the familiar ``(1 + cos^2(2 theta)) / sin^2(theta)``, and ``f``
    near 1 for a synchrotron with a vertical scattering plane, where the
    polarization term is constant across the profile. Under omega tilting the absorption factor of
    an infinitely thick specimen is ``A = 1 - tan(psi) cot(theta)``; under chi
    tilting it does not vary across the profile and is omitted.

    Parameters
    ----------
    two_theta_deg
        Angles across the profile.
    psi_deg
        The tilt of the scan.
    geometry
        ``"omega"`` or ``"chi"``.
    perpendicular_fraction
        ``f`` above: the radiation's ``polarization_perpendicular_fraction``.

    Returns
    -------
    numpy.ndarray
        The factor, positive, at each angle.
    """

    theta = np.deg2rad(0.5 * np.asarray(two_theta_deg, dtype=float))
    if not 0.0 <= perpendicular_fraction <= 1.0:
        raise ValueError("perpendicular_fraction must lie in [0, 1].")
    factor = (
        2.0
        * (perpendicular_fraction + (1.0 - perpendicular_fraction) * np.cos(2.0 * theta) ** 2)
        / np.sin(theta) ** 2
    )
    if geometry == "omega":
        absorption = 1.0 - np.tan(np.deg2rad(psi_deg)) / np.tan(theta)
        if np.any(absorption <= 0.0):
            raise ValueError(
                "Under omega tilting this tilt takes the incident or diffracted beam below the "
                "specimen surface (1 - tan(psi) cot(theta) <= 0); use chi tilting or a smaller "
                "tilt."
            )
        factor = factor * absorption
    elif geometry != "chi":
        raise ValueError(f"geometry must be one of {TILT_GEOMETRIES}.")
    result: np.ndarray = factor
    return result


@dataclass(frozen=True, slots=True)
class StressPeak:
    """The located position of the stress reflection at one ``(phi, psi)``.

    Attributes
    ----------
    phi_deg, psi_deg : float
        The specimen orientation.
    two_theta_deg : float
        Peak position; the K-alpha1 position when the doublet was modelled.
    two_theta_uncertainty_deg : float
        Standard uncertainty ``u(2 theta)`` of the position.
    method : str
        One of :data:`PEAK_LOCATION_METHODS`; ``"given"`` for a position read
        from a table rather than located here.
    fwhm_deg : float
        Width of the fitted profile, or ``nan`` when the method measures none.
    height : float
        Peak height above background, or ``nan``.
    reduced_chi_squared : float
        Of the profile fit, or ``nan``.
    point_count : int
        Measured points used to locate the peak; zero for ``"given"``.
    converged : bool
        Whether the location succeeded cleanly.
    lpa_corrected : bool
        Whether the intensities were divided by :func:`lpa_factor` first.
    kalpha2_stripped : bool
        Whether the K-alpha2 line was removed by Rachinger's recursion first.
    uncertainty_is_nominal : bool
        The position came with no uncertainty and carries a placeholder; the
        stress uncertainty is then taken from the scatter alone.
    lpa_reference_deg : float
        The angle at which the LPA factor was normalized to one, so a figure
        can put the corrected counts on the scale the peak was located on.
    peak_fit : PeakFit, optional
        The profile fit, for ``"pseudo_voigt"``.
    """

    phi_deg: float
    psi_deg: float
    two_theta_deg: float
    two_theta_uncertainty_deg: float
    method: PeakLocationMethod
    fwhm_deg: float = float("nan")
    height: float = float("nan")
    reduced_chi_squared: float = float("nan")
    point_count: int = 0
    converged: bool = True
    lpa_corrected: bool = False
    kalpha2_stripped: bool = False
    uncertainty_is_nominal: bool = False
    lpa_reference_deg: float = float("nan")
    peak_fit: PeakFit | None = None

    def __post_init__(self) -> None:
        if self.method not in PEAK_LOCATION_METHODS:
            raise ValueError(f"StressPeak.method must be one of {PEAK_LOCATION_METHODS}.")
        if not 0.0 < self.two_theta_deg < 180.0:
            raise ValueError("StressPeak.two_theta_deg must lie strictly inside (0, 180).")
        if not (
            math.isfinite(self.two_theta_uncertainty_deg) and self.two_theta_uncertainty_deg > 0.0
        ):
            raise ValueError("StressPeak.two_theta_uncertainty_deg must be finite and positive.")
        if not -90.0 < self.psi_deg < 90.0:
            raise ValueError("StressPeak.psi_deg must lie strictly inside (-90, 90) degrees.")

    @property
    def sin2psi(self) -> float:
        """``sin^2(psi)``, the abscissa of the stress plot."""

        return float(np.sin(np.deg2rad(self.psi_deg)) ** 2)

    def d_spacing_angstrom(self, wavelength_angstrom: float) -> float:
        """Return ``d = lambda / (2 sin theta)``."""

        return float(wavelength_angstrom / (2.0 * np.sin(np.deg2rad(0.5 * self.two_theta_deg))))

    def d_spacing_uncertainty_angstrom(self, wavelength_angstrom: float) -> float:
        """Return ``u(d) = d cot(theta) u(theta)``, first-order Bragg propagation."""

        theta = np.deg2rad(0.5 * self.two_theta_deg)
        d = self.d_spacing_angstrom(wavelength_angstrom)
        return float(d / np.tan(theta) * np.deg2rad(0.5 * self.two_theta_uncertainty_deg))

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable form."""

        return {
            "phi_deg": self.phi_deg,
            "psi_deg": self.psi_deg,
            "sin2psi": self.sin2psi,
            "two_theta_deg": self.two_theta_deg,
            "two_theta_uncertainty_deg": self.two_theta_uncertainty_deg,
            "method": self.method,
            "fwhm_deg": None if math.isnan(self.fwhm_deg) else self.fwhm_deg,
            "height": None if math.isnan(self.height) else self.height,
            "reduced_chi_squared": (
                None if math.isnan(self.reduced_chi_squared) else self.reduced_chi_squared
            ),
            "point_count": self.point_count,
            "converged": self.converged,
            "lpa_corrected": self.lpa_corrected,
            "kalpha2_stripped": self.kalpha2_stripped,
            "uncertainty_is_nominal": self.uncertainty_is_nominal,
        }

    def describe(self) -> str:
        """Return the located peak as prose."""

        names = {
            "pseudo_voigt": "a pseudo-Voigt profile fit",
            "parabola": "a parabola through the peak top",
            "centroid": "the centroid above half the net maximum",
            "given": "a supplied position",
        }
        return (
            f"At phi = {self.phi_deg:g} and psi = {self.psi_deg:g} degrees (sin^2(psi) = "
            f"{self.sin2psi:.4f}) the peak lies at 2theta = {self.two_theta_deg:.4f} +/- "
            f"{self.two_theta_uncertainty_deg:.4f} degrees, from {names[self.method]}"
            + (" after the LPA correction." if self.lpa_corrected else ".")
        )


def _window(
    pattern: MeasuredPowderPattern, centre_deg: float | None, width_deg: float | None
) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(pattern.two_theta_deg, dtype=float)
    counts = np.asarray(pattern.intensity, dtype=float)
    if centre_deg is None or width_deg is None:
        return axis, counts
    keep = np.abs(axis - centre_deg) <= 0.5 * width_deg
    if np.count_nonzero(keep) < 7:
        raise ValueError(
            f"Only {np.count_nonzero(keep)} measured points lie within {width_deg:g} degrees of "
            f"{centre_deg:.3f} degrees 2theta; the scan does not cover the reflection."
        )
    return axis[keep], counts[keep]


def _linear_background(axis: np.ndarray, values: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Return the straight line through the mean of each end of the window."""

    count = max(2, round(fraction * axis.size))
    x0, y0 = float(np.mean(axis[:count])), float(np.mean(values[:count]))
    x1, y1 = float(np.mean(axis[-count:])), float(np.mean(values[-count:]))
    slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
    return y0 + slope * (axis - x0)


def locate_stress_peak(
    scan: StressScan,
    *,
    radiation: RadiationSpec | None = None,
    method: PeakLocationMethod = "pseudo_voigt",
    expected_two_theta_deg: float | None = None,
    window_deg: float | None = None,
    expected_fwhm_deg: float = 1.0,
    lpa_correction: bool = True,
    geometry: TiltGeometry = "omega",
    top_fraction: float = 0.8,
    strip_doublet: bool = True,
) -> StressPeak:
    """Locate the stress reflection in one scan, with a standard uncertainty.

    Purpose
    -------
    Turn a measured profile into the one number the stress analysis consumes
    -- the peak position -- together with the uncertainty that weights it.

    Method
    ------
    The window is restricted to ``window_deg`` about ``expected_two_theta_deg``
    when both are given. With ``lpa_correction`` the intensities are divided by
    :func:`lpa_factor` (normalized at the window centre, so the counts keep
    their scale) and their Poisson uncertainties are divided with them. Then:

    ``"pseudo_voigt"``
        :func:`pytex.diffraction.xrd_peaks.fit_peaks` with the K-alpha2
        partner fixed by Bragg's law and a straight local background. The
        position uncertainty is the fit covariance scaled by the window's
        reduced chi-squared. The default, and the only method that models the
        doublet.
    ``"parabola"``
        Weighted least squares of a parabola through the points above
        ``top_fraction`` of the net maximum; the vertex ``-b/(2c)`` and its
        uncertainty from the covariance of ``(b, c)``. The classical method for
        broad peaks. It sees whatever profile it is given, so the K-alpha2 line
        is stripped first (``strip_doublet``) by
        :func:`pytex.diffraction.xrd_corrections.strip_kalpha2`.
    ``"centroid"``
        The first moment of the net intensity above half its maximum, with the
        Poisson propagation of its uncertainty. Robust and biased by any
        asymmetry; offered as a cross-check.

    A constant bias in the position -- a detector zero, a wavelength error --
    moves every tilt alike and leaves the *slope* of ``d`` against
    ``sin^2(psi)`` unchanged to first order, which is why the stress survives
    such a bias and the absolute strain does not.

    Parameters
    ----------
    scan
        The scan to analyse.
    radiation
        Source of the K-alpha1 wavelength and the doublet. Falls back to the
        pattern's own radiation.
    method
        ``"pseudo_voigt"``, ``"parabola"`` or ``"centroid"``.
    expected_two_theta_deg, window_deg
        Where the reflection is expected, and the width of scan to use.
    expected_fwhm_deg
        Starting width for the profile fit.
    lpa_correction, geometry
        Apply :func:`lpa_factor` for this tilt geometry.
    top_fraction
        Fraction of the net maximum above which the parabola is fitted.
    strip_doublet
        For the parabola and the centroid, remove the K-alpha2 line with
        :func:`pytex.diffraction.xrd_corrections.strip_kalpha2` first. The
        profile fit models the doublet instead and ignores this.

    Returns
    -------
    StressPeak

    Raises
    ------
    ValueError
        If the window holds too few points or the location fails outright.
    """

    if method == "given":
        raise ValueError("'given' positions are constructed directly, not located.")
    if method not in PEAK_LOCATION_METHODS:
        raise ValueError(f"method must be one of {PEAK_LOCATION_METHODS}.")
    radiation = radiation or scan.pattern.radiation
    axis, counts, uncertainty = _stress_window(scan, expected_two_theta_deg, window_deg)
    reference = float(axis[axis.size // 2])
    if lpa_correction:
        counts, uncertainty = _lpa_corrected(
            axis, counts, uncertainty, scan=scan, geometry=geometry, radiation=radiation
        )

    if method == "pseudo_voigt":
        return _profile_fit_peak(
            scan,
            axis,
            counts,
            uncertainty,
            radiation=radiation,
            expected_fwhm_deg=expected_fwhm_deg,
            lpa_correction=lpa_correction,
            reference=reference,
        )

    stripped = bool(strip_doublet and kalpha_doublet_parameters(radiation) is not None)
    if stripped:
        counts, uncertainty = _kalpha2_stripped(scan, axis, counts, uncertainty, radiation)
    net, smooth, peak_index, maximum = _net_profile(scan, axis, counts, expected_fwhm_deg)
    if method == "parabola":
        return _parabola_peak(
            scan,
            axis,
            net,
            uncertainty,
            run=_run_containing(smooth >= top_fraction * maximum, peak_index, axis.size - 1),
            peak_index=peak_index,
            lpa_correction=lpa_correction,
            reference=reference,
            stripped=stripped,
        )
    return _centroid_peak(
        scan,
        axis,
        net,
        smooth,
        uncertainty,
        peak_index=peak_index,
        maximum=maximum,
        lpa_correction=lpa_correction,
        reference=reference,
        stripped=stripped,
    )


def _stress_window(
    scan: StressScan, expected_two_theta_deg: float | None, window_deg: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scan's points in the window, with their stated or Poisson uncertainties."""

    axis, counts = _window(scan.pattern, expected_two_theta_deg, window_deg)
    if scan.pattern.standard_uncertainty is not None:
        _, stated = _window(
            MeasuredPowderPattern(
                name="uncertainty",
                two_theta_deg=scan.pattern.two_theta_deg,
                intensity=scan.pattern.standard_uncertainty,
            ),
            expected_two_theta_deg,
            window_deg,
        )
        uncertainty = np.asarray(stated, dtype=float)
    else:
        uncertainty = np.sqrt(np.maximum(counts, 1.0))
    return axis, counts, uncertainty


def _lpa_corrected(
    axis: np.ndarray,
    counts: np.ndarray,
    uncertainty: np.ndarray,
    *,
    scan: StressScan,
    geometry: TiltGeometry,
    radiation: RadiationSpec | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Counts and uncertainties divided by the LPA factor, normalized at the window centre."""

    factor = lpa_factor(
        axis,
        psi_deg=scan.psi_deg,
        geometry=geometry,
        perpendicular_fraction=(
            0.5 if radiation is None else radiation.polarization_perpendicular_fraction
        ),
    )
    factor = factor / factor[axis.size // 2]
    return counts / factor, uncertainty / factor


def _profile_fit_peak(
    scan: StressScan,
    axis: np.ndarray,
    counts: np.ndarray,
    uncertainty: np.ndarray,
    *,
    radiation: RadiationSpec | None,
    expected_fwhm_deg: float,
    lpa_correction: bool,
    reference: float,
) -> StressPeak:
    """The ``"pseudo_voigt"`` location: a profile fit with the doublet and a linear background."""

    corrected = MeasuredPowderPattern(
        name=f"phi {scan.phi_deg:g}, psi {scan.psi_deg:g}",
        two_theta_deg=axis,
        intensity=np.maximum(counts, 0.0),
        standard_uncertainty=np.maximum(uncertainty, 1e-12),
        intensity_unit=scan.pattern.intensity_unit,
        radiation=radiation,
        synthetic=scan.pattern.synthetic,
    )
    background = _linear_background(axis, counts)
    start = float(axis[int(np.argmax(counts - background))])
    half_span = 0.5 * float(axis[-1] - axis[0])
    table = fit_peaks(
        corrected,
        [start],
        radiation=radiation,
        expected_fwhm_deg=expected_fwhm_deg,
        model_doublet=kalpha_doublet_parameters(radiation) is not None,
        window_fwhm=max(1.0, half_span / expected_fwhm_deg),
    )
    if len(table) == 0:
        raise ValueError(
            f"The profile fit at phi = {scan.phi_deg:g}, psi = {scan.psi_deg:g} returned "
            "no peak."
        )
    fit = min(table, key=lambda item: abs(item.two_theta_deg - start))
    return StressPeak(
        phi_deg=scan.phi_deg,
        psi_deg=scan.psi_deg,
        two_theta_deg=float(fit.two_theta_deg),
        two_theta_uncertainty_deg=float(fit.two_theta_standard_uncertainty_deg),
        method="pseudo_voigt",
        fwhm_deg=float(fit.fwhm_deg),
        height=float(fit.height),
        reduced_chi_squared=float(fit.reduced_chi_squared),
        point_count=int(fit.point_count),
        converged=bool(fit.converged),
        lpa_corrected=lpa_correction,
        lpa_reference_deg=reference,
        peak_fit=fit,
    )


def _kalpha2_stripped(
    scan: StressScan,
    axis: np.ndarray,
    counts: np.ndarray,
    uncertainty: np.ndarray,
    radiation: RadiationSpec | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Counts and uncertainties with the K-alpha2 line removed.

    Rachinger's recursion, with the variance carried through it. At the back-reflection angles
    stress work uses, the doublet is blended into a profile whose width grows with tilt, so a
    parabola or a centroid of the blend is biased differently at every tilt and the bias does
    not cancel in the slope: on a Cr K-alpha ferrite (211) measurement it moves the stress by
    more than 100 MPa.
    """

    single = strip_kalpha2(
        MeasuredPowderPattern(
            name="stress window",
            two_theta_deg=axis,
            intensity=np.maximum(counts, 0.0),
            standard_uncertainty=np.maximum(uncertainty, 1e-12),
            intensity_unit=scan.pattern.intensity_unit,
            radiation=radiation,
        ),
        radiation=radiation,
    )
    counts = np.asarray(single.intensity, dtype=float)
    if single.standard_uncertainty is not None:
        uncertainty = np.asarray(single.standard_uncertainty, dtype=float)
    return counts, uncertainty


def _net_profile(
    scan: StressScan, axis: np.ndarray, counts: np.ndarray, expected_fwhm_deg: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Net counts, a lightly smoothed copy, and where and how high the smoothed maximum is.

    Where the peak is and where its edges fall are decided on the smoothed copy; the location
    itself uses the measured points. Decided on the raw points, a single noisy count at the
    threshold moves an edge by a whole step, and the centroid with it, by far more than its
    propagated uncertainty admits.
    """

    net = counts - _linear_background(axis, counts)
    step = float(np.median(np.diff(axis)))
    span = max(3, round(0.25 * expected_fwhm_deg / step) | 1)
    smooth = np.convolve(net, np.ones(span) / span, mode="same")
    peak_index = int(np.argmax(smooth))
    maximum = float(smooth[peak_index])
    if maximum <= 0.0:
        raise ValueError(
            f"No net intensity above background at phi = {scan.phi_deg:g}, psi = {scan.psi_deg:g}."
        )
    return net, smooth, peak_index, maximum


def _run_containing(mask: np.ndarray, index: int, last: int) -> tuple[int, int]:
    """First and last index of the contiguous run of ``mask`` that contains ``index``.

    The run stops at index ``last``, the scan's final point. A stray noise spike elsewhere above
    the threshold must not join the peak.
    """

    lo = index
    while lo > 0 and mask[lo - 1]:
        lo -= 1
    hi = index
    while hi < last and mask[hi + 1]:
        hi += 1
    return lo, hi


def _parabola_peak(
    scan: StressScan,
    axis: np.ndarray,
    net: np.ndarray,
    uncertainty: np.ndarray,
    *,
    run: tuple[int, int],
    peak_index: int,
    lpa_correction: bool,
    reference: float,
    stripped: bool,
) -> StressPeak:
    """The ``"parabola"`` location: a weighted parabola through the run above the threshold."""

    lo, hi = run
    if hi - lo + 1 < 5:
        lo, hi = max(0, peak_index - 2), min(axis.size - 1, peak_index + 2)
    x = axis[lo : hi + 1]
    y = net[lo : hi + 1]
    weight = 1.0 / np.maximum(uncertainty[lo : hi + 1], 1e-12) ** 2
    centre = float(x.mean())
    design = np.stack((np.ones_like(x), x - centre, (x - centre) ** 2), axis=1)
    normal = design.T @ (design * weight[:, None])
    covariance = np.linalg.inv(normal)
    coefficients = covariance @ (design.T @ (weight * y))
    residual = y - design @ coefficients
    dof = max(1, x.size - 3)
    chi2 = float(np.sum(weight * residual**2) / dof)
    covariance = covariance * max(1.0, chi2)
    _, b, c = coefficients
    if c >= 0.0:
        raise ValueError(
            f"The parabola at phi = {scan.phi_deg:g}, psi = {scan.psi_deg:g} opens upward; "
            "the peak top is not resolved. Lower top_fraction or use the profile fit."
        )
    vertex = -b / (2.0 * c)
    gradient = np.array([0.0, -1.0 / (2.0 * c), b / (2.0 * c * c)])
    u_vertex = float(np.sqrt(gradient @ covariance @ gradient))
    return StressPeak(
        phi_deg=scan.phi_deg,
        psi_deg=scan.psi_deg,
        two_theta_deg=float(centre + vertex),
        two_theta_uncertainty_deg=max(u_vertex, 1e-9),
        method="parabola",
        height=float(coefficients[0] - b * b / (4.0 * c)),
        reduced_chi_squared=chi2,
        point_count=int(x.size),
        converged=bool(x[0] <= centre + vertex <= x[-1]),
        lpa_corrected=lpa_correction,
        lpa_reference_deg=reference,
        kalpha2_stripped=stripped,
    )


def _half_maximum_crossing(
    axis: np.ndarray, smooth: np.ndarray, level: float, inner: int, outer: int
) -> float:
    """Where ``smooth`` crosses ``level`` between two neighbouring points, interpolated.

    Interpolating keeps the window width continuous in the data too. Without an outer point, or
    on a flat step, the inner point's angle.
    """

    if outer < 0 or outer >= axis.size:
        return float(axis[inner])
    y_in, y_out = float(smooth[inner]), float(smooth[outer])
    if y_in == y_out:
        return float(axis[inner])
    fraction = (y_in - level) / (y_in - y_out)
    return float(axis[inner] + fraction * (axis[outer] - axis[inner]))


def _iterated_centroid(
    scan: StressScan, axis: np.ndarray, net: np.ndarray, centre: float, half_width: float
) -> tuple[float, np.ndarray, int, float]:
    """The centroid of a window re-centred on it, to 1e-9 degrees or 8 passes.

    Returns the centroid, the last window's functionals, its point count and the last move.
    """

    weights = np.zeros(axis.size)
    for _ in range(8):
        weights, point_count = _window_centroid_weights(axis, centre, half_width)
        numerator = weights[0] @ net
        denominator = weights[1] @ net
        if denominator <= 0.0:
            raise ValueError(
                f"No net intensity inside the centroid window at phi = {scan.phi_deg:g}, "
                f"psi = {scan.psi_deg:g}."
            )
        updated = float(numerator / denominator)
        moved = abs(updated - centre)
        centre = updated
        if moved < 1e-9:
            break
    return centre, weights, point_count, moved


def _centroid_uncertainty(
    axis: np.ndarray,
    net: np.ndarray,
    uncertainty: np.ndarray,
    *,
    weights: np.ndarray,
    centre: float,
    half_width: float,
) -> float:
    """The Poisson-propagated uncertainty of a self-centred centroid.

    At a fixed window the centroid is a ratio of two linear functionals of the intensities,
    F = (a . I)/(b . I), with dF/dI_i = (a_i - F b_i)/(b . I). But the window is centred on the
    answer, so the centroid is the fixed point c = F(I, c), and dc/dI = (dF/dI) / (1 - dF/dc).
    With the edges at half maximum dF/dc is about 0.6: ignoring it understates u by a factor of
    about 2.5, which is exactly what a chi-squared of 6 then reports.
    """

    gradient = (weights[0] - centre * weights[1]) / float(weights[1] @ net)
    shift = 1e-4 * half_width
    ahead, _ = _window_centroid_weights(axis, centre + shift, half_width)
    behind, _ = _window_centroid_weights(axis, centre - shift, half_width)
    feedback = (
        float(ahead[0] @ net) / float(ahead[1] @ net)
        - float(behind[0] @ net) / float(behind[1] @ net)
    ) / (2.0 * shift)
    if feedback < 0.95:
        gradient = gradient / (1.0 - feedback)
    variance = np.maximum(uncertainty, 1e-12) ** 2
    return float(np.sqrt(np.sum(gradient**2 * variance)))


def _centroid_peak(
    scan: StressScan,
    axis: np.ndarray,
    net: np.ndarray,
    smooth: np.ndarray,
    uncertainty: np.ndarray,
    *,
    peak_index: int,
    maximum: float,
    lpa_correction: bool,
    reference: float,
    stripped: bool,
) -> StressPeak:
    """The ``"centroid"`` location: the first moment of the net profile above half maximum."""

    lo, hi = _run_containing(smooth >= 0.5 * maximum, peak_index, axis.size - 1)
    level = 0.5 * maximum
    half_width = 0.5 * (
        _half_maximum_crossing(axis, smooth, level, hi, hi + 1)
        - _half_maximum_crossing(axis, smooth, level, lo, lo - 1)
    )
    centre, weights, point_count, moved = _iterated_centroid(
        scan, axis, net, float(axis[peak_index]), half_width
    )
    u_centroid = _centroid_uncertainty(
        axis, net, uncertainty, weights=weights, centre=centre, half_width=half_width
    )
    return StressPeak(
        phi_deg=scan.phi_deg,
        psi_deg=scan.psi_deg,
        two_theta_deg=centre,
        two_theta_uncertainty_deg=max(u_centroid, 1e-9),
        method="centroid",
        fwhm_deg=2.0 * half_width,
        height=maximum,
        point_count=int(point_count),
        converged=bool(point_count >= 3 and moved < 1e-6),
        lpa_corrected=lpa_correction,
        lpa_reference_deg=reference,
        kalpha2_stripped=stripped,
    )


def _linear_basis_integrals(
    start: float, stop: float, anchor: float, sign: float, width: float
) -> tuple[float, float]:
    """Integrals of ``sign (x - anchor)/width`` and of ``x`` times it over ``[start, stop]``."""

    zeroth = sign * ((stop - anchor) ** 2 - (start - anchor) ** 2) / (2.0 * width)
    moment = sign * ((stop**3 - start**3) / 3.0 - anchor * (stop**2 - start**2) / 2.0) / width
    return zeroth, moment


def _window_centroid_weights(
    axis: np.ndarray, centre: float, half_width: float
) -> tuple[np.ndarray, int]:
    """Return the linear functionals ``(a, b)`` of a continuous windowed centroid.

    The profile is taken as the piecewise-linear interpolant of the measured
    points and integrated exactly over ``[centre - half_width, centre +
    half_width]``: ``a . I`` is the first moment and ``b . I`` the area. Both
    are continuous in ``centre``, so the centroid does not jump when a point
    crosses the window edge -- which a sum over the points inside the window
    does, by a whole step times the edge intensity.
    """

    lower = max(centre - half_width, float(axis[0]))
    upper = min(centre + half_width, float(axis[-1]))
    first = np.zeros(axis.size)
    area = np.zeros(axis.size)
    inside = 0
    for index in range(axis.size - 1):
        x0, x1 = float(axis[index]), float(axis[index + 1])
        left, right = max(x0, lower), min(x1, upper)
        if right <= left:
            continue
        inside += 1
        width = x1 - x0
        # On [x0, x1] the interpolant is I0 (x1 - x)/w + I1 (x - x0)/w; each
        # basis function, and x times it, is integrated over [left, right].
        area0, first0 = _linear_basis_integrals(left, right, x1, -1.0, width)
        area1, first1 = _linear_basis_integrals(left, right, x0, 1.0, width)
        area[index] += area0
        area[index + 1] += area1
        first[index] += first0
        first[index + 1] += first1
    return np.stack((first, area)), inside + 1
