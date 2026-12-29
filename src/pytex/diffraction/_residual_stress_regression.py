"""Lattice-strain regression against sin-squared-psi, one line per azimuth.

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pytex.diffraction._residual_stress_elasticity import DiffractionElasticConstants
from pytex.diffraction._residual_stress_geometry import _PER_TPA_TO_PER_MPA

# ---------------------------------------------------------------------------
# Per-azimuth sin^2(psi) regressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sin2PsiRegression:
    """The classical ``d`` against ``sin^2(psi)`` line at one azimuth.

    Purpose
    -------
    The picture the method is named for, with the numbers read from it. The
    slope is ``d0 1/2 S2 (sigma_phi - sigma_33)``; with both signs of ``psi``
    measured, a ``sin(2 psi)`` term measures the shear ``tau_phi`` that splits
    the two branches; and a curvature test says whether the line is a line.

    Attributes
    ----------
    phi_deg : float
        The azimuth.
    psi_deg, sin2psi, d_angstrom, d_uncertainty_angstrom : numpy.ndarray
        The points, in measurement order.
    intercept_angstrom, intercept_uncertainty_angstrom : float
        ``d`` at ``sin^2(psi) = 0``, the spacing along the surface normal.
    slope_angstrom, slope_uncertainty_angstrom : float
        ``d(d)/d(sin^2 psi)``.
    splitting_angstrom, splitting_uncertainty_angstrom : float
        Coefficient of ``sin(2 psi)``; ``nan`` without both signs of ``psi``.
    curvature_angstrom, curvature_t : float
        Coefficient of an added ``sin^4(psi)`` term and its value in units of its
        own uncertainty. ``|t| > 3`` means ``d`` is not linear in
        ``sin^2(psi)`` -- texture, a steep stress gradient, or a grain-size
        effect -- and the slope is an average of something that is not a slope.
        ``nan`` when too few tilts remain to test it.
    sigma_phi_mpa, sigma_phi_uncertainty_mpa : float
        ``slope / (d0 1/2 S2)``: the normal stress along the azimuth, minus
        ``sigma_33`` (zero under plane stress).
    tau_phi_mpa, tau_phi_uncertainty_mpa : float
        ``splitting / (d0 1/2 S2)``, or ``nan``.
    reduced_chi_squared : float
        Of the line (or line plus splitting).
    r_squared : float
        Weighted coefficient of determination of the line.
    degrees_of_freedom : int
    """

    phi_deg: float
    psi_deg: np.ndarray
    sin2psi: np.ndarray
    d_angstrom: np.ndarray
    d_uncertainty_angstrom: np.ndarray
    intercept_angstrom: float
    intercept_uncertainty_angstrom: float
    slope_angstrom: float
    slope_uncertainty_angstrom: float
    splitting_angstrom: float
    splitting_uncertainty_angstrom: float
    curvature_angstrom: float
    curvature_t: float
    sigma_phi_mpa: float
    sigma_phi_uncertainty_mpa: float
    tau_phi_mpa: float
    tau_phi_uncertainty_mpa: float
    reduced_chi_squared: float
    r_squared: float
    degrees_of_freedom: int

    @property
    def has_splitting_term(self) -> bool:
        """Whether both signs of ``psi`` were measured, so shear was fitted."""

        return math.isfinite(self.splitting_angstrom)

    def fitted_d(self, psi_deg: Any) -> np.ndarray:
        """Evaluate the fitted line (with its splitting term) at tilts ``psi_deg``."""

        psi = np.deg2rad(np.asarray(psi_deg, dtype=float))
        value = self.intercept_angstrom + self.slope_angstrom * np.sin(psi) ** 2
        if self.has_splitting_term:
            value = value + self.splitting_angstrom * np.sin(2.0 * psi)
        result: np.ndarray = value
        return result

    def branch_averages(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(sin2psi, a1, u(a1), a2, u(a2))`` over tilts measured at both signs.

        ``a1 = (d+ + d-)/2`` is free of shear and linear in ``sin^2(psi)``;
        ``a2 = (d+ - d-)/2`` is ``d0 1/2 S2 tau_phi sin|2 psi|``. They are the
        two plots of the Doelle-Hauk evaluation. Empty arrays when no tilt was
        measured at both signs.
        """

        magnitudes = np.round(np.abs(self.psi_deg), 6)
        rows: list[tuple[float, float, float, float, float]] = []
        for value in np.unique(magnitudes[magnitudes > 0.0]):
            plus = (magnitudes == value) & (self.psi_deg > 0.0)
            minus = (magnitudes == value) & (self.psi_deg < 0.0)
            if not (np.any(plus) and np.any(minus)):
                continue
            d_plus = float(np.mean(self.d_angstrom[plus]))
            d_minus = float(np.mean(self.d_angstrom[minus]))
            u_plus = float(np.sqrt(np.sum(self.d_uncertainty_angstrom[plus] ** 2))) / int(
                np.count_nonzero(plus)
            )
            u_minus = float(np.sqrt(np.sum(self.d_uncertainty_angstrom[minus] ** 2))) / int(
                np.count_nonzero(minus)
            )
            u = 0.5 * math.hypot(u_plus, u_minus)
            rows.append(
                (
                    float(np.sin(np.deg2rad(value)) ** 2),
                    0.5 * (d_plus + d_minus),
                    u,
                    0.5 * (d_plus - d_minus),
                    u,
                )
            )
        if not rows:
            empty = np.zeros(0)
            return empty, empty, empty, empty, empty
        table = np.asarray(rows)
        return table[:, 0], table[:, 1], table[:, 2], table[:, 3], table[:, 4]

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable form."""

        def number(value: float) -> float | None:
            return None if not math.isfinite(value) else float(value)

        return {
            "phi_deg": self.phi_deg,
            "psi_deg": self.psi_deg.tolist(),
            "sin2psi": self.sin2psi.tolist(),
            "d_angstrom": self.d_angstrom.tolist(),
            "d_uncertainty_angstrom": self.d_uncertainty_angstrom.tolist(),
            "intercept_angstrom": self.intercept_angstrom,
            "intercept_uncertainty_angstrom": self.intercept_uncertainty_angstrom,
            "slope_angstrom": self.slope_angstrom,
            "slope_uncertainty_angstrom": self.slope_uncertainty_angstrom,
            "splitting_angstrom": number(self.splitting_angstrom),
            "splitting_uncertainty_angstrom": number(self.splitting_uncertainty_angstrom),
            "curvature_angstrom": number(self.curvature_angstrom),
            "curvature_t": number(self.curvature_t),
            "sigma_phi_mpa": self.sigma_phi_mpa,
            "sigma_phi_uncertainty_mpa": self.sigma_phi_uncertainty_mpa,
            "tau_phi_mpa": number(self.tau_phi_mpa),
            "tau_phi_uncertainty_mpa": number(self.tau_phi_uncertainty_mpa),
            "reduced_chi_squared": number(self.reduced_chi_squared),
            "r_squared": number(self.r_squared),
            "degrees_of_freedom": self.degrees_of_freedom,
        }

    def describe(self) -> str:
        """Return the regression as prose."""

        text = (
            f"At phi = {self.phi_deg:g} degrees, d = {self.intercept_angstrom:.6f} + "
            f"{self.slope_angstrom:.3e} sin^2(psi) angstrom over {self.psi_deg.size} tilts, "
            f"giving sigma_phi = {self.sigma_phi_mpa:.1f} +/- "
            f"{self.sigma_phi_uncertainty_mpa:.1f} MPa (reduced chi-squared "
            f"{self.reduced_chi_squared:.2f})."
        )
        if self.has_splitting_term:
            text += (
                f" Both signs of psi were measured; the psi-splitting term gives "
                f"tau_phi = {self.tau_phi_mpa:.1f} +/- {self.tau_phi_uncertainty_mpa:.1f} MPa."
            )
        if math.isfinite(self.curvature_t) and abs(self.curvature_t) > 3.0:
            text += (
                f" The line is curved (curvature at {self.curvature_t:.1f} of its standard "
                "uncertainty): texture or a stress gradient, which this evaluation does not "
                "model."
            )
        return text


def _weighted_least_squares(
    design: np.ndarray, values: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Return ``(coefficients, covariance, chi2, dof)``; covariance unscaled."""

    weight = 1.0 / np.asarray(sigma, dtype=float) ** 2
    normal = design.T @ (design * weight[:, None])
    covariance = np.linalg.inv(normal)
    coefficients = covariance @ (design.T @ (weight * values))
    residual = values - design @ coefficients
    chi2 = float(np.sum(weight * residual**2))
    return coefficients, covariance, chi2, int(values.size - design.shape[1])


def _azimuth_groups(phi_deg: np.ndarray) -> list[tuple[float, np.ndarray]]:
    wrapped = np.round(np.mod(phi_deg, 360.0), 6)
    wrapped[wrapped == 360.0] = 0.0
    return [(float(value), np.flatnonzero(wrapped == value)) for value in np.unique(wrapped)]


def fit_sin2psi_lines(
    phi_deg: Any,
    psi_deg: Any,
    d_angstrom: Any,
    d_uncertainty_angstrom: Any,
    *,
    d0_angstrom: float,
    dec: DiffractionElasticConstants,
) -> tuple[Sin2PsiRegression, ...]:
    """Fit ``d`` against ``sin^2(psi)`` at every azimuth separately.

    Purpose
    -------
    The classical evaluation, kept beside the global tensor fit because it is
    the one a reader can check by eye: at each azimuth the points should lie on
    a straight line, and the two branches ``psi > 0`` and ``psi < 0`` should
    coincide unless there is shear.

    Method
    ------
    Weighted least squares of ``d = c0 + c1 sin^2(psi) [+ c2 sin(2 psi)]`` with
    weights ``1/u(d)^2``; the ``sin(2 psi)`` column only when both signs of
    ``psi`` are present. Uncertainties are scaled by ``sqrt(chi2_nu)`` when
    that exceeds one (the Birge ratio), so scatter beyond counting statistics
    widens them. Then ``sigma_phi - sigma_33 = c1 / (d0 1/2 S2)`` and
    ``tau_phi = c2 / (d0 1/2 S2)``. The curvature test refits with an added
    ``sin^4(psi)`` column.

    Parameters
    ----------
    phi_deg, psi_deg, d_angstrom, d_uncertainty_angstrom
        One entry per measurement.
    d0_angstrom
        Stress-free spacing; it only scales the slope here.
    dec
        Diffraction elastic constants of the reflection.

    Returns
    -------
    tuple of Sin2PsiRegression
        One per distinct azimuth (modulo 360 degrees), in increasing ``phi``.
        Azimuths with fewer than two distinct tilts are skipped.
    """

    phi = np.asarray(phi_deg, dtype=float)
    psi = np.asarray(psi_deg, dtype=float)
    d = np.asarray(d_angstrom, dtype=float)
    u = np.asarray(d_uncertainty_angstrom, dtype=float)
    if not (phi.shape == psi.shape == d.shape == u.shape):
        raise ValueError("phi, psi, d and u(d) must have one entry per measurement.")
    scale = d0_angstrom * dec.half_s2_per_tpa * _PER_TPA_TO_PER_MPA
    regressions: list[Sin2PsiRegression] = []
    for azimuth, members in _azimuth_groups(phi):
        tilts = psi[members]
        if len(np.unique(np.round(np.sin(np.deg2rad(tilts)) ** 2, 9))) < 2:
            continue
        sin2 = np.sin(np.deg2rad(tilts)) ** 2
        columns = [np.ones_like(sin2), sin2]
        split = bool(np.any(tilts > 1e-9) and np.any(tilts < -1e-9) and tilts.size >= 4)
        if split:
            columns.append(np.sin(2.0 * np.deg2rad(tilts)))
        design = np.stack(columns, axis=1)
        coefficients, covariance, chi2, dof = _weighted_least_squares(
            design, d[members], u[members]
        )
        reduced = chi2 / dof if dof > 0 else float("nan")
        birge = max(1.0, reduced) if math.isfinite(reduced) else 1.0
        scaled = covariance * birge
        weight = 1.0 / u[members] ** 2
        mean = float(np.sum(weight * d[members]) / np.sum(weight))
        total = float(np.sum(weight * (d[members] - mean) ** 2))
        r_squared = 1.0 - chi2 / total if total > 0.0 else float("nan")
        curvature, curvature_t = float("nan"), float("nan")
        if tilts.size - design.shape[1] - 1 >= 1 and len(np.unique(np.round(sin2, 9))) >= 3:
            extended = np.column_stack((design, sin2**2))
            ext_coefficients, ext_covariance, ext_chi2, ext_dof = _weighted_least_squares(
                extended, d[members], u[members]
            )
            ext_reduced = ext_chi2 / ext_dof if ext_dof > 0 else 1.0
            ext_u = math.sqrt(ext_covariance[-1, -1] * max(1.0, ext_reduced))
            curvature = float(ext_coefficients[-1])
            curvature_t = curvature / ext_u if ext_u > 0.0 else float("nan")
        splitting = float(coefficients[2]) if split else float("nan")
        u_splitting = math.sqrt(scaled[2, 2]) if split else float("nan")
        regressions.append(
            Sin2PsiRegression(
                phi_deg=azimuth,
                psi_deg=tilts.copy(),
                sin2psi=sin2,
                d_angstrom=d[members].copy(),
                d_uncertainty_angstrom=u[members].copy(),
                intercept_angstrom=float(coefficients[0]),
                intercept_uncertainty_angstrom=math.sqrt(scaled[0, 0]),
                slope_angstrom=float(coefficients[1]),
                slope_uncertainty_angstrom=math.sqrt(scaled[1, 1]),
                splitting_angstrom=splitting,
                splitting_uncertainty_angstrom=u_splitting,
                curvature_angstrom=curvature,
                curvature_t=curvature_t,
                sigma_phi_mpa=float(coefficients[1]) / scale,
                sigma_phi_uncertainty_mpa=math.sqrt(scaled[1, 1]) / scale,
                tau_phi_mpa=splitting / scale if split else float("nan"),
                tau_phi_uncertainty_mpa=u_splitting / scale if split else float("nan"),
                reduced_chi_squared=reduced,
                r_squared=r_squared,
                degrees_of_freedom=dof,
            )
        )
    return tuple(regressions)
