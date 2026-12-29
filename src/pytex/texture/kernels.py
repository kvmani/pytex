"""SO(3) radial kernel functions for ODF estimation.

The de la Vallee Poussin kernel is the MTEX workhorse kernel:
``psi(omega) = C(kappa) * cos^(2*kappa)(omega / 2)`` with the normalization
``C = B(3/2, 1/2) / B(3/2, kappa + 1/2)`` chosen so the kernel integrates to
one over SO(3) with the normalized Haar measure
``d mu = (2 / pi) * sin^2(omega / 2) d omega``.

The Chebyshev (harmonic character) coefficients are the inner products
``A_l = integral psi(omega) * chi_l(omega) d mu`` with the
SO(3) characters ``chi_l(omega) = sin((2l + 1) omega / 2) / sin(omega / 2)``,
so ``A_0 = 1`` exactly for a normalized kernel.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike


def _kappa_from_halfwidth(halfwidth_rad: float) -> float:
    if halfwidth_rad < math.pi / 2:
        # 1 - cos(h/2) = 2 sin²(h/4); retain the difference even at tiny h.
        log_cosine = math.log1p(-2.0 * math.sin(halfwidth_rad / 4.0) ** 2)
    else:
        log_cosine = math.log(math.cos(halfwidth_rad / 2.0))
    if log_cosine == 0.0:
        raise ValueError("Kernel halfwidth is too small to resolve.")
    return math.log(0.5) / (2.0 * log_cosine)


@dataclass(frozen=True)
class DeLaValleePoussinKernel:
    """The de la Vallee Poussin kernel on SO(3), the texture-analysis default.

    Purpose
    -------
    The standard ODF smoothing kernel of quantitative texture analysis. It is
    non-negative and has a finite, exactly zero tail beyond ``pi`` in its
    angular argument, so it never contributes spurious density far from a
    measured orientation — the property that distinguishes it from the
    Gaussian and Abel-Poisson kernels, whose tails only decay.

    Its shape parameter ``kappa`` is solved from the requested halfwidth via
    the defining property ``psi(halfwidth) = psi(0) / 2``, and the kernel is
    normalized over SO(3).

    Attributes
    ----------
    halfwidth_deg : float
        Angle at which the kernel falls to half its peak, in ``(0, 180)``.

    See Also
    --------
    GaussianSO3Kernel : Smoothest kernel for a given halfwidth.
    AbelPoissonKernel : Broader-tailed at equal halfwidth.
    """

    halfwidth_deg: float

    def __post_init__(self) -> None:
        halfwidth = float(self.halfwidth_deg)
        if not 0.0 < halfwidth < 180.0 or not np.isfinite(halfwidth):
            raise ValueError(
                "DeLaValleePoussinKernel.halfwidth_deg must lie in (0, 180) degrees."
            )
        object.__setattr__(self, "halfwidth_deg", halfwidth)

    @property
    def halfwidth_rad(self) -> float:
        """The kernel halfwidth in radians.
        """

        return math.radians(self.halfwidth_deg)

    @cached_property
    def kappa(self) -> float:
        """The shape exponent ``kappa`` of ``cos^(2 kappa)(omega / 2)``.

        Solved in closed form from ``psi(halfwidth) = psi(0) / 2``:
        ``kappa = ln(1/2) / (2 ln cos(halfwidth / 2))``. A narrower kernel has a
        larger ``kappa``.
        """

        return _kappa_from_halfwidth(self.halfwidth_rad)

    @cached_property
    def normalization(self) -> float:
        """The constant ``C = B(3/2, 1/2) / B(3/2, kappa + 1/2)``.

        With it the kernel integrates to one over SO(3) under the normalized Haar
        measure, so ``A_0 = 1``; computed through log-beta functions to stay finite
        for narrow kernels.
        """

        from scipy.special import betaln

        return math.exp(float(betaln(1.5, 0.5) - betaln(1.5, self.kappa + 0.5)))

    def _profile(self, omega: np.ndarray) -> np.ndarray:
        angle = np.clip(omega, -np.pi, np.pi)
        cosine = np.where(np.abs(angle) >= np.pi, 0.0, np.cos(angle / 2.0))
        delta = np.minimum(2.0 * np.sin(angle / 4.0) ** 2, 1.0)
        with np.errstate(divide="ignore"):
            log_cosine = np.where(cosine >= 0.5, np.log1p(-delta), np.log(cosine))
        return np.asarray(np.exp(2.0 * self.kappa * log_cosine), dtype=np.float64)

    def evaluate(self, omega_rad: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in radians.

        Angles must lie in ``[-pi, pi]``; anything outside raises rather than
        being silently wrapped. Returns a read-only array of the same shape.
        """

        omega = np.asarray(omega_rad, dtype=np.float64)
        if np.any(np.abs(omega) > np.pi + 1e-12):
            raise ValueError("Kernel angles must lie in [-pi, pi] radians.")
        values = self.normalization * self._profile(omega)
        values = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        values.setflags(write=False)
        return values

    def evaluate_deg(self, omega_deg: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in degrees.

        Degree-input convenience wrapper over :meth:`evaluate`.
        """

        return self.evaluate(np.deg2rad(np.asarray(omega_deg, dtype=np.float64)))

    def chebyshev_coefficients(self, bandwidth: int) -> np.ndarray:
        """Return the exact character coefficients A_0 .. A_bandwidth.

        Cancelling one sine in the Haar weight gives the difference of the
        cosine integrals of orders ``l`` and ``l+1`` against ``cos(x)**(2*kappa)``
        on ``[0, pi/2]``. The cosine integral at order ``l`` divided by the one
        at ``l-1`` is ``(kappa-l+1)/(kappa+l)``. Taking the difference and
        normalizing at zero gives the product below, without a sampling grid.
        """

        if bandwidth < 0:
            raise ValueError("bandwidth must be non-negative.")
        orders = np.arange(1, bandwidth + 1, dtype=np.float64)
        kappa = self.kappa
        coefficients = np.ones(bandwidth + 1, dtype=np.float64)
        coefficients[1:] = (2.0 * orders + 1.0) * np.cumprod(
            (kappa + 1.0 - orders) / (kappa + 1.0 + orders)
        )
        coefficients.setflags(write=False)
        return coefficients

    def bandwidth(self, *, threshold: float = 1e-3, max_bandwidth: int = 512) -> int:
        """Smallest order whose coefficient magnitude drops below `threshold`."""

        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie in (0, 1).")
        coefficients = self.chebyshev_coefficients(max_bandwidth)
        below = np.nonzero(np.abs(coefficients) < threshold)[0]
        if below.size == 0:
            return max_bandwidth
        return int(below[0])




def _series_evaluate(coefficients: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """``sum_l A_l chi_l(omega)`` with ``chi_l = sin((2l+1) omega/2) / sin(omega/2)``.

    Accepts angles of any shape and returns the same shape. The numerators
    ``x_l = sin((2l+1) h)`` follow the three-term recurrence
    ``x_{l+1} = 2 cos(2h) x_l - x_{l-1}``, so memory stays linear in the number
    of angles; forming every character at once took ``(L + 1)`` times the
    angle array, which an ODF evaluated on a map-sized support cannot afford.
    Where ``sin h`` vanishes the characters take their limit ``2l + 1``.
    """

    angles = np.asarray(omega, dtype=np.float64)
    half = angles.reshape(-1) / 2.0
    sin_half = np.sin(half)
    twice_cos = 2.0 * np.cos(2.0 * half)
    previous = -sin_half  # x_{-1} = sin(-h)
    current = sin_half.copy()  # x_0 = sin(h)
    total = np.zeros_like(half)
    for coefficient in np.asarray(coefficients, dtype=np.float64):
        total += coefficient * current
        previous, current = current, twice_cos * current - previous
    limit = float(np.sum(np.asarray(coefficients) * (2.0 * np.arange(len(coefficients)) + 1.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(np.abs(sin_half) > 1e-12, total / sin_half, limit)
    return np.asarray(values, dtype=np.float64).reshape(angles.shape)


def _truncated_coefficients(
    coefficient_of_order: Callable[[int], float],
    *,
    tail_threshold: float = 1e-10,
    max_order: int = 2048,
) -> np.ndarray:
    values = []
    for order in range(max_order + 1):
        value = float(coefficient_of_order(order))
        values.append(value)
        if order > 4 and abs(value) < tail_threshold:
            break
    return np.asarray(values, dtype=np.float64)


def _solve_halfwidth_parameter(
    halfwidth_rad: float,
    coefficients_for: Callable[[float], np.ndarray],
    *,
    low: float,
    high: float,
    broader_is_larger: bool,
) -> float:
    """Bisection on the defining property psi(halfwidth) = psi(0) / 2."""

    target = np.asarray([0.0, halfwidth_rad], dtype=np.float64)

    def ratio(parameter: float) -> float:
        coefficients = coefficients_for(parameter)
        values = _series_evaluate(coefficients, target)
        return float(values[1] / values[0])

    low_value, high_value = ratio(low), ratio(high)
    if not min(low_value, high_value) <= 0.5 <= max(low_value, high_value):
        raise ValueError("Kernel halfwidth is outside the solvable parameter range.")
    for _ in range(200):
        middle = 0.5 * (low + high)
        middle_value = ratio(middle)
        if (middle_value < 0.5) == (low_value < 0.5):
            low, low_value = middle, middle_value
        else:
            high, high_value = middle, middle_value
        if abs(high - low) < 1e-14 * max(1.0, abs(high)):
            break
    return 0.5 * (low + high)


@dataclass(frozen=True)
class GaussianSO3Kernel:
    """Gauss-Weierstrass kernel on SO(3), defined spectrally.

    Purpose: the "Gaussian" texture kernel — Chebyshev (character)
    coefficients ``A_l = (2l + 1) exp(-l (l + 1) epsilon)`` with the spread
    ``epsilon`` solved from the halfwidth via the defining property
    ``psi(halfwidth) = psi(0) / 2``. Being the heat-kernel spectrum, it is
    the smoothest kernel for a given halfwidth; ``A_0 = 1`` exactly, so the
    kernel is normalized over SO(3).

    Inputs: ``halfwidth_deg`` in (0, 180).

    Output surface mirrors ``DeLaValleePoussinKernel``: ``evaluate`` /
    ``evaluate_deg``, closed-form ``chebyshev_coefficients``, ``bandwidth``.
    """

    halfwidth_deg: float

    def __post_init__(self) -> None:
        halfwidth = float(self.halfwidth_deg)
        if not 0.0 < halfwidth < 180.0 or not np.isfinite(halfwidth):
            raise ValueError("GaussianSO3Kernel.halfwidth_deg must lie in (0, 180) degrees.")
        object.__setattr__(self, "halfwidth_deg", halfwidth)

    @property
    def halfwidth_rad(self) -> float:
        """The kernel halfwidth in radians.
        """

        return math.radians(self.halfwidth_deg)

    @cached_property
    def epsilon(self) -> float:
        """The spread ``epsilon`` of ``A_l = (2l + 1) exp(-l (l + 1) epsilon)``.

        Solved numerically from ``psi(halfwidth) = psi(0) / 2``; a broader kernel
        has a larger ``epsilon``.
        """

        return _solve_halfwidth_parameter(
            self.halfwidth_rad,
            lambda parameter: _truncated_coefficients(
                lambda order: (2 * order + 1) * math.exp(-order * (order + 1) * parameter)
            ),
            low=1e-8,
            high=5.0,
            broader_is_larger=True,
        )

    @cached_property
    def _coefficients(self) -> np.ndarray:
        epsilon = self.epsilon
        values = _truncated_coefficients(
            lambda order: (2 * order + 1) * math.exp(-order * (order + 1) * epsilon)
        )
        values.setflags(write=False)
        return values

    def evaluate(self, omega_rad: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in radians.

        Angles must lie in ``[-pi, pi]``; anything outside raises rather than
        being silently wrapped. Returns a read-only array of the same shape.
        """

        omega = np.asarray(omega_rad, dtype=np.float64)
        if np.any(np.abs(omega) > np.pi + 1e-12):
            raise ValueError("Kernel angles must lie in [-pi, pi] radians.")
        values = _series_evaluate(self._coefficients, omega)
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def evaluate_deg(self, omega_deg: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in degrees.

        Degree-input convenience wrapper over :meth:`evaluate`.
        """

        return self.evaluate(np.deg2rad(np.asarray(omega_deg, dtype=np.float64)))

    def chebyshev_coefficients(self, bandwidth: int) -> np.ndarray:
        """Character (Chebyshev) coefficients ``A_0 .. A_bandwidth``.

        Purpose
        -------
        The spectral representation of the kernel on SO(3). These coefficients
        are what a harmonic ODF convolves with, and their decay rate is what
        :meth:`bandwidth` measures.

        Parameters
        ----------
        bandwidth : int
            Highest order to return; must be non-negative.

        Returns
        -------
        np.ndarray
            ``bandwidth + 1`` coefficients, read-only.
        """

        if bandwidth < 0:
            raise ValueError("bandwidth must be non-negative.")
        orders = np.arange(bandwidth + 1, dtype=np.float64)
        coefficients = (2.0 * orders + 1.0) * np.exp(-orders * (orders + 1.0) * self.epsilon)
        coefficients = np.ascontiguousarray(coefficients)
        coefficients.setflags(write=False)
        return coefficients

    def bandwidth(self, *, threshold: float = 1e-3, max_bandwidth: int = 512) -> int:
        """Smallest harmonic order whose coefficient falls below ``threshold``.

        Purpose
        -------
        The practical truncation order for a harmonic expansion of this kernel:
        beyond it the kernel contributes less than ``threshold``, so carrying
        further orders costs time without changing the result.

        Parameters
        ----------
        threshold : float
            Coefficient magnitude cut-off, in ``(0, 1)``.
        max_bandwidth : int
            Cap on the search; returned unchanged if no coefficient falls below
            the threshold within it, so a narrow kernel reports the cap rather
            than silently truncating.
        """

        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie in (0, 1).")
        coefficients = self.chebyshev_coefficients(max_bandwidth)
        below = np.nonzero(np.abs(coefficients) < threshold)[0]
        if below.size == 0:
            return max_bandwidth
        return int(below[0])


@dataclass(frozen=True)
class AbelPoissonKernel:
    """Abel-Poisson kernel on SO(3), defined spectrally.

    Purpose: the classical Abel-Poisson texture kernel — Chebyshev
    coefficients ``A_l = (2l + 1) kappa^(2l)`` with ``kappa`` in (0, 1)
    solved from the halfwidth via ``psi(halfwidth) = psi(0) / 2``. Its
    geometric coefficient decay makes it broader-tailed than the Gaussian at
    equal halfwidth; ``A_0 = 1`` exactly (normalized over SO(3)).

    Inputs: ``halfwidth_deg`` in (0, 180). Surface mirrors
    ``DeLaValleePoussinKernel``.
    """

    halfwidth_deg: float

    def __post_init__(self) -> None:
        halfwidth = float(self.halfwidth_deg)
        if not 0.0 < halfwidth < 180.0 or not np.isfinite(halfwidth):
            raise ValueError("AbelPoissonKernel.halfwidth_deg must lie in (0, 180) degrees.")
        object.__setattr__(self, "halfwidth_deg", halfwidth)

    @property
    def halfwidth_rad(self) -> float:
        """The kernel halfwidth in radians.
        """

        return math.radians(self.halfwidth_deg)

    @cached_property
    def kappa(self) -> float:
        """The parameter ``kappa`` in (0, 1) of ``A_l = (2l + 1) kappa^(2l)``.

        Solved numerically from ``psi(halfwidth) = psi(0) / 2``; a narrower kernel
        has ``kappa`` closer to one.
        """

        return _solve_halfwidth_parameter(
            self.halfwidth_rad,
            lambda parameter: _truncated_coefficients(
                lambda order: (2 * order + 1) * parameter ** (2 * order)
            ),
            low=1e-6,
            high=1.0 - 1e-9,
            broader_is_larger=False,
        )

    @cached_property
    def _coefficients(self) -> np.ndarray:
        kappa = self.kappa
        values = _truncated_coefficients(
            lambda order: (2 * order + 1) * kappa ** (2 * order)
        )
        values.setflags(write=False)
        return values

    def evaluate(self, omega_rad: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in radians.

        Angles must lie in ``[-pi, pi]``; anything outside raises rather than
        being silently wrapped. Returns a read-only array of the same shape.
        """

        omega = np.asarray(omega_rad, dtype=np.float64)
        if np.any(np.abs(omega) > np.pi + 1e-12):
            raise ValueError("Kernel angles must lie in [-pi, pi] radians.")
        values = _series_evaluate(self._coefficients, omega)
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def evaluate_deg(self, omega_deg: ArrayLike) -> np.ndarray:
        """Kernel value at misorientation angles in degrees.

        Degree-input convenience wrapper over :meth:`evaluate`.
        """

        return self.evaluate(np.deg2rad(np.asarray(omega_deg, dtype=np.float64)))

    def chebyshev_coefficients(self, bandwidth: int) -> np.ndarray:
        """Character (Chebyshev) coefficients ``A_0 .. A_bandwidth``.

        Purpose
        -------
        The spectral representation of the kernel on SO(3). These coefficients
        are what a harmonic ODF convolves with, and their decay rate is what
        :meth:`bandwidth` measures.

        Parameters
        ----------
        bandwidth : int
            Highest order to return; must be non-negative.

        Returns
        -------
        np.ndarray
            ``bandwidth + 1`` coefficients, read-only.
        """

        if bandwidth < 0:
            raise ValueError("bandwidth must be non-negative.")
        orders = np.arange(bandwidth + 1, dtype=np.float64)
        coefficients = (2.0 * orders + 1.0) * self.kappa ** (2.0 * orders)
        coefficients = np.ascontiguousarray(coefficients)
        coefficients.setflags(write=False)
        return coefficients

    def bandwidth(self, *, threshold: float = 1e-3, max_bandwidth: int = 512) -> int:
        """Smallest harmonic order whose coefficient falls below ``threshold``.

        Purpose
        -------
        The practical truncation order for a harmonic expansion of this kernel:
        beyond it the kernel contributes less than ``threshold``, so carrying
        further orders costs time without changing the result.

        Parameters
        ----------
        threshold : float
            Coefficient magnitude cut-off, in ``(0, 1)``.
        max_bandwidth : int
            Cap on the search; returned unchanged if no coefficient falls below
            the threshold within it, so a narrow kernel reports the cap rather
            than silently truncating.
        """

        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie in (0, 1).")
        coefficients = self.chebyshev_coefficients(max_bandwidth)
        below = np.nonzero(np.abs(coefficients) < threshold)[0]
        if below.size == 0:
            return max_bandwidth
        return int(below[0])


__all__ = ["AbelPoissonKernel", "DeLaValleePoussinKernel", "GaussianSO3Kernel"]
