"""Zone-axis estimation and SAED pattern indexing.

Private part of :mod:`pytex.diffraction.models`, which re-exports its public names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pytex.core._arrays import (
    as_int_array,
    normalize_vector,
)
from pytex.core.lattice import (
    ZoneAxis,
)
from pytex.core.orientation import Orientation

if TYPE_CHECKING:
    pass
from pytex.diffraction._diffraction_geometry import _INTENSITY_EPSILON, DetectorAcceptanceMask
from pytex.diffraction._diffraction_patterns import DiffractionPattern, IndexingCandidate
from pytex.diffraction._diffraction_simulation import KinematicSimulation


def _candidate_zone_axes(max_index: int) -> np.ndarray:
    if max_index <= 0:
        raise ValueError("max_index must be strictly positive.")
    rows = [
        (u, v, w)
        for u in range(-max_index, max_index + 1)
        for v in range(-max_index, max_index + 1)
        for w in range(-max_index, max_index + 1)
        if not (u == 0 and v == 0 and w == 0)
    ]
    values = np.asarray(rows, dtype=np.int64)
    gcds = np.gcd.reduce(np.abs(values), axis=1)
    values = values // gcds[:, None]
    signs = np.sign(values[np.arange(values.shape[0]), np.argmax(values != 0, axis=1)])
    values = values * signs[:, None]
    values = np.unique(values, axis=0)
    return as_int_array(values, shape=(values.shape[0], 3))


def estimate_zone_axis(
    pattern: DiffractionPattern,
    *,
    max_index: int = 4,
    min_intensity_fraction: float = 0.0,
) -> ZoneAxis:
    """Estimate the zone axis of a measured diffraction pattern.

    Purpose
    -------
    Recover ``[uvw]`` from spot positions alone, without an orientation
    estimate — the first step in indexing an unknown pattern.

    Method
    ------
    All reflections of a zone lie in the plane perpendicular to the zone
    axis, so their scattering vectors are perpendicular to it. Every
    candidate direction up to ``max_index`` is scored by the mean absolute
    normalized projection of the measured scattering vectors onto it, and
    the smallest-residual candidate wins. Enumeration is exhaustive, so the
    result is deterministic and independent of any starting guess.

    Parameters
    ----------
    pattern : DiffractionPattern
        The observation. Must contain at least one spot.
    max_index : int
        Largest absolute index of the enumerated candidates. Raising it
        admits higher-order zone axes at cubic cost.
    min_intensity_fraction : float
        Discard spots weaker than this fraction of the strongest, in
        ``[0, 1]``. Use it to keep noise out of the fit.

    Returns
    -------
    ZoneAxis
        The best candidate, on the pattern's phase.

    Notes
    -----
    Reports the best candidate unconditionally; it does not decide whether
    the pattern really is a zone-axis pattern. Check the resulting indexing
    residuals before trusting the axis.
    """

    if not 0.0 <= min_intensity_fraction <= 1.0:
        raise ValueError("min_intensity_fraction must lie in [0, 1].")
    scattering_vectors = pattern.geometry.lab_vectors_to_specimen(pattern.scattering_vectors_lab())
    intensities = pattern.intensities
    if intensities.size == 0:
        raise ValueError("pattern must contain at least one spot.")
    if min_intensity_fraction > 0.0:
        threshold = float(np.max(intensities)) * min_intensity_fraction
        mask = intensities >= threshold
        if not np.any(mask):
            raise ValueError("No pattern spots remain after intensity filtering.")
        scattering_vectors = scattering_vectors[mask]
    norms = np.linalg.norm(scattering_vectors, axis=1)
    valid = norms > _INTENSITY_EPSILON
    if not np.any(valid):
        raise ValueError("pattern scattering vectors must contain a non-zero vector.")
    scattering_vectors = scattering_vectors[valid]
    norms = norms[valid]
    direct_basis = pattern.phase.lattice.direct_basis().matrix
    candidates = _candidate_zone_axes(max_index)
    best_axis: np.ndarray | None = None
    best_score = np.inf
    for candidate in candidates:
        direction = normalize_vector(direct_basis @ candidate.astype(np.float64))
        residuals = np.abs(scattering_vectors @ direction) / np.maximum(norms, 1.0)
        score = float(np.mean(residuals))
        if score < best_score:
            best_score = score
            best_axis = candidate
    if best_axis is None:
        raise ValueError("No zone-axis candidate could be estimated.")
    return ZoneAxis(best_axis, phase=pattern.phase)


def index_saed_pattern(
    pattern: DiffractionPattern,
    miller_indices: np.ndarray,
    *,
    orientation: Orientation | None = None,
    zone_axis: ZoneAxis | None = None,
    max_excitation_error_inv_angstrom: float = 5e-2,
    intensity_model: str = "kinematic_proxy",
    excitation_sigma_inv_angstrom: float = 5e-2,
    foil_thickness_angstrom: float | None = None,
    acceptance_mask: DetectorAcceptanceMask | None = None,
    max_distance_px: float = 10.0,
    cluster_radius_px: float = 5.0,
    use_only_accepted: bool = True,
) -> IndexingCandidate:
    """Index a measured SAED pattern against a phase.

    Purpose
    -------
    The single-call route from an observed spot list to an indexed solution:
    determine the zone axis if it was not supplied, simulate the expected
    pattern, and match it to the observation.

    Parameters
    ----------
    pattern : DiffractionPattern
        The observation.
    miller_indices : np.ndarray
        ``(n, 3)`` candidate reflections to simulate.
    orientation : Orientation, optional
        Fixes the in-plane rotation when known.
    zone_axis : ZoneAxis, optional
        Skips the estimation step; supply it when the axis is known.
    max_excitation_error_inv_angstrom : float
        Excitation-error limit; see :meth:`KinematicSimulation.simulate_spots`.
    intensity_model : str
        Spot-intensity policy; see :meth:`KinematicSimulation.simulate_spots`.
    excitation_sigma_inv_angstrom : float
        Excitation envelope width; see :meth:`KinematicSimulation.simulate_spots`.
    foil_thickness_angstrom : float, optional
        Exact finite-thickness shape-factor input; see
        :meth:`KinematicSimulation.simulate_spots`.
    acceptance_mask : DetectorAcceptanceMask, optional
        Detector acceptance; see :meth:`KinematicSimulation.simulate_spots`.
    max_distance_px : float
        Matching radius; see :meth:`KinematicSimulation.associate_to_pattern`.
    cluster_radius_px : float
        Observed-spot clustering radius; see
        :meth:`KinematicSimulation.associate_to_pattern`.
    use_only_accepted : bool
        Whether to match only accepted simulated spots; see
        :meth:`KinematicSimulation.associate_to_pattern`.

    Returns
    -------
    IndexingCandidate
        The solution, with matched and unmatched spots on both sides and a
        per-family breakdown available through
        :meth:`IndexingCandidate.family_reports`.
    """

    selected_zone_axis = zone_axis if zone_axis is not None else estimate_zone_axis(pattern)
    simulation = KinematicSimulation.simulate_spots(
        pattern.geometry,
        pattern.phase,
        miller_indices,
        orientation=orientation,
        zone_axis=selected_zone_axis,
        max_excitation_error_inv_angstrom=max_excitation_error_inv_angstrom,
        intensity_model=intensity_model,
        excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
        foil_thickness_angstrom=foil_thickness_angstrom,
        acceptance_mask=acceptance_mask,
    )
    return simulation.associate_to_pattern(
        pattern,
        max_distance_px=max_distance_px,
        cluster_radius_px=cluster_radius_px,
        use_only_accepted=use_only_accepted,
    )
