"""The vocabulary of a sin-squared-psi analysis and its measurement geometry.

Stress states, elastic models, components and citations; measurement directions
and the strain design matrix.

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

RESIDUAL_STRESS_SCHEMA = "pytex.diffraction.residual_stress_result"


StressState = Literal["biaxial", "biaxial_shear", "triaxial"]


DecModel = Literal["isotropic", "reuss", "voigt", "hill", "kroener", "user"]


PeakLocationMethod = Literal["pseudo_voigt", "parabola", "centroid", "given"]


TiltGeometry = Literal["omega", "chi"]


STRESS_STATES: tuple[StressState, ...] = ("biaxial", "biaxial_shear", "triaxial")


DEC_MODELS: tuple[DecModel, ...] = ("isotropic", "reuss", "voigt", "hill", "kroener", "user")


PEAK_LOCATION_METHODS: tuple[PeakLocationMethod, ...] = (
    "pseudo_voigt",
    "parabola",
    "centroid",
    "given",
)


TILT_GEOMETRIES: tuple[TiltGeometry, ...] = ("omega", "chi")


#: The six independent stress components, in the order every design matrix,
#: covariance and table of this module uses.
STRESS_COMPONENTS: tuple[str, ...] = (
    "sigma_11",
    "sigma_22",
    "sigma_12",
    "sigma_13",
    "sigma_23",
    "sigma_33",
)


_COMPONENT_INDEX: dict[str, tuple[int, int]] = {
    "sigma_11": (0, 0),
    "sigma_22": (1, 1),
    "sigma_12": (0, 1),
    "sigma_13": (0, 2),
    "sigma_23": (1, 2),
    "sigma_33": (2, 2),
}


_STATE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "biaxial": STRESS_COMPONENTS[:3],
    "biaxial_shear": STRESS_COMPONENTS[:5],
    "triaxial": STRESS_COMPONENTS,
}


#: One per 10^6: a strain in microstrain times a stress in MPa times a
#: compliance in 1/TPa all meet at this factor.
_PER_TPA_TO_PER_MPA = 1.0e-6


#: Single-crystal stiffness constants (GPa) for the materials residual stress is
#: most often measured on, at room temperature. Cubic entries give
#: ``(C11, C12, C44)``; the hexagonal entry ``(C11, C12, C13, C33, C44)``.
#: Sources: Simmons & Wang, *Single Crystal Elastic Constants and Calculated
#: Aggregate Properties*, MIT Press (1971) for the cubic metals; Fisher &
#: Renken, Phys. Rev. 135 (1964) A482, doi:10.1103/PhysRev.135.A482 for
#: alpha-titanium.
SINGLE_CRYSTAL_STIFFNESS_GPA: Mapping[str, tuple[str, tuple[float, ...]]] = MappingProxyType(
    {
        "fe_bcc": ("cubic", (231.4, 134.7, 116.4)),
        "ni_fcc": ("cubic", (246.5, 147.3, 124.7)),
        "al_fcc": ("cubic", (107.3, 60.9, 28.3)),
        "cu_fcc": ("cubic", (168.4, 121.4, 75.4)),
        "w_bcc": ("cubic", (522.4, 204.4, 160.6)),
        "ti_hcp": ("hexagonal", (162.4, 92.0, 69.0, 180.7, 46.7)),
    }
)


_CITATION_MACHERAUCH = "Macherauch & Mueller, Z. angew. Phys. 13 (1961) 305."


_CITATION_NOYAN_COHEN = (
    "Noyan & Cohen, Residual Stress, Springer (1987), doi:10.1007/978-1-4613-9570-6."
)


_CITATION_DOELLE = "Doelle, J. Appl. Cryst. 12 (1979) 489, doi:10.1107/S0021889879013169."


_CITATION_WELZEL = "Welzel et al., J. Appl. Cryst. 38 (2005) 1, doi:10.1107/S0021889804029516."


_CITATION_KROENER = "Kroener, Z. Physik 151 (1958) 504, doi:10.1007/BF01337948."


_CITATION_GUM = "JCGM 100:2008, Guide to the expression of uncertainty in measurement."


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def measurement_direction(phi_deg: Any, psi_deg: Any) -> np.ndarray:
    """Return the specimen-frame scattering-vector directions for ``(phi, psi)``.

    Purpose
    -------
    Fix the one convention every other function of the module depends on: the
    azimuth ``phi`` is measured in the specimen surface from ``S1`` towards
    ``S2``, and the tilt ``psi`` from the surface normal ``S3``.

    Parameters
    ----------
    phi_deg, psi_deg
        Azimuths and tilts in degrees; broadcast against each other.

    Returns
    -------
    numpy.ndarray
        Unit vectors ``(cos phi sin psi, sin phi sin psi, cos psi)``, shape
        ``(..., 3)``.
    """

    phi = np.deg2rad(np.asarray(phi_deg, dtype=float))
    psi = np.deg2rad(np.asarray(psi_deg, dtype=float))
    phi, psi = np.broadcast_arrays(phi, psi)
    return np.stack((np.cos(phi) * np.sin(psi), np.sin(phi) * np.sin(psi), np.cos(psi)), axis=-1)


def _projection_coefficients(phi_deg: np.ndarray, psi_deg: np.ndarray) -> np.ndarray:
    """Return ``m.sigma.m`` coefficients of the six components, shape ``(n, 6)``."""

    phi = np.deg2rad(np.asarray(phi_deg, dtype=float))
    psi = np.deg2rad(np.asarray(psi_deg, dtype=float))
    sin2 = np.sin(psi) ** 2
    return np.stack(
        (
            np.cos(phi) ** 2 * sin2,
            np.sin(phi) ** 2 * sin2,
            np.sin(2.0 * phi) * sin2,
            np.cos(phi) * np.sin(2.0 * psi),
            np.sin(phi) * np.sin(2.0 * psi),
            np.cos(psi) ** 2,
        ),
        axis=-1,
    )


_TRACE_ROW = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])


def strain_design_matrix(
    phi_deg: Any,
    psi_deg: Any,
    *,
    s1_per_tpa: float,
    half_s2_per_tpa: float,
    components: Sequence[str] = STRESS_COMPONENTS,
) -> np.ndarray:
    """Return the matrix that maps stress components (MPa) to measured strain.

    Purpose
    -------
    The fundamental equation ``epsilon = 1/2 S2 m.sigma.m + S1 tr(sigma)`` is
    linear in the stress components, so every measurement is one row of a
    design matrix and the stress tensor is a linear least-squares solution:
    no starting guess, no local minima, and an analytic covariance.

    Parameters
    ----------
    phi_deg, psi_deg
        Azimuth and tilt of each measurement, in degrees.
    s1_per_tpa, half_s2_per_tpa
        Diffraction elastic constants in ``1/TPa`` (``10^-6 / MPa``).
    components
        The free components, a subset of :data:`STRESS_COMPONENTS`, in the
        column order wanted.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, len(components))``; the dimensionless strain produced by
        one MPa of each component.
    """

    phi = np.atleast_1d(np.asarray(phi_deg, dtype=float))
    psi = np.atleast_1d(np.asarray(psi_deg, dtype=float))
    coefficients = _projection_coefficients(phi, psi)
    full = (half_s2_per_tpa * coefficients + s1_per_tpa * _TRACE_ROW) * _PER_TPA_TO_PER_MPA
    try:
        columns = [STRESS_COMPONENTS.index(name) for name in components]
    except ValueError as error:
        raise ValueError(f"Unknown stress component in {tuple(components)}.") from error
    return np.ascontiguousarray(full[:, columns])
