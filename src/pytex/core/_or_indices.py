"""Index helpers for orientation relationships: rational indices and parallel correspondences.

Private part of :mod:`pytex.core.transformation`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard
    # parent_reconstruction imports this module, so the catalog type is
    # available for annotations only; the runtime import is local to the one
    # function that needs it.
    pass

from pytex.core.lattice import (
    CrystalDirection,
    CrystalPlane,
    MillerIndex,
    Phase,
    phases_semantically_match,
)
from pytex.core.notation import (
    format_direction_indices,
    format_plane_indices,
)


def _miller_index(values: tuple[int, int, int], *, phase: Phase) -> MillerIndex:
    return MillerIndex(np.asarray(values, dtype=np.int64), phase=phase)


def _crystal_direction(values: tuple[float, float, float], *, phase: Phase) -> CrystalDirection:
    return CrystalDirection(np.asarray(values, dtype=np.float64), phase=phase)


def _index_tuple(values: np.ndarray) -> tuple[int, int, int]:
    array = np.asarray(values, dtype=np.int64).reshape(3)
    return (int(array[0]), int(array[1]), int(array[2]))


def _coerce_parallel_direction(
    entry: CrystalDirection | ArrayLike, *, phase: Phase, role: str
) -> CrystalDirection:
    """Normalize one parallel-direction entry to a phase-checked CrystalDirection.

    Raw 3-vectors are accepted for backward compatibility and are interpreted
    as Cartesian directions in the crystal frame of ``phase``; they are
    converted to direct-basis coordinates so the stored object keeps index
    meaning.
    """

    if isinstance(entry, CrystalDirection):
        if not phases_semantically_match(entry.phase, phase):
            raise ValueError(
                f"OrientationRelationship parallel {role} directions must belong to {role}_phase."
            )
        return entry
    vector = np.asarray(entry, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(
            "OrientationRelationship.parallel_directions entries must each have shape (3,)."
        )
    if np.allclose(vector, 0.0):
        raise ValueError(
            "OrientationRelationship.parallel_directions must not include zero vectors."
        )
    return CrystalDirection.from_cartesian(vector, phase=phase)


#: Bound of the integer-triple search used when rationalizing mapped indices.
#: 17 covers the full standard OR catalog, including the Greninger-Troiano
#: <5 12 17> direction family.
DEFAULT_RATIONALIZATION_MAX_INDEX = 17


@lru_cache(maxsize=8)
def _primitive_integer_triples(max_index: int) -> np.ndarray:
    """All primitive (gcd = 1) signed integer triples with entries in [-max_index, max_index]."""

    if max_index < 1:
        raise ValueError("max_index must be at least 1.")
    axis = np.arange(-max_index, max_index + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    nonzero = grid[np.any(grid != 0, axis=1)]
    primitive = nonzero[np.gcd.reduce(np.abs(nonzero), axis=1) == 1]
    primitive = np.ascontiguousarray(primitive)
    primitive.setflags(write=False)
    return primitive


def _rationalize_components(
    components: np.ndarray, *, basis_matrix: np.ndarray, max_index: int
) -> tuple[np.ndarray, float]:
    """Nearest primitive integer triple to real basis components, by angle.

    Candidate triples are compared with the exact components through their
    Cartesian images under ``basis_matrix`` (direct basis for directions,
    reciprocal basis for plane indices), so the returned residual is the true
    angular deviation in the relevant space. The match is sign-sensitive: the
    triple whose image points closest to the exact image wins.
    """

    target = basis_matrix @ np.asarray(components, dtype=np.float64)
    magnitude = float(np.linalg.norm(target))
    if np.isclose(magnitude, 0.0):
        raise ValueError("Cannot rationalize components with a vanishing Cartesian image.")
    target_unit = target / magnitude
    candidates = _primitive_integer_triples(max_index)
    images = candidates.astype(np.float64) @ basis_matrix.T
    units = images / np.linalg.norm(images, axis=1)[:, None]
    cosines = units @ target_unit
    best = int(np.argmax(cosines))
    # atan2 keeps full precision for near-zero angles where arccos floors out.
    sine = float(np.linalg.norm(np.cross(units[best], target_unit)))
    residual_deg = float(np.degrees(np.arctan2(sine, cosines[best])))
    return candidates[best].copy(), residual_deg


def _index_correspondence(
    components: np.ndarray,
    *,
    rotation: np.ndarray,
    source_basis: np.ndarray,
    target_basis: np.ndarray,
    max_index: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    exact = np.linalg.solve(
        target_basis, rotation @ (source_basis @ np.asarray(components, dtype=np.float64))
    )
    rational, residual_deg = _rationalize_components(
        exact, basis_matrix=target_basis, max_index=max_index
    )
    exact = np.ascontiguousarray(exact)
    exact.setflags(write=False)
    return exact, rational, residual_deg


#: Denominators searched when rationalizing a lattice correspondence, in order.
#:
#: 1 covers the cubic-to-cubic relationships, whose conventional basis vectors
#: map onto child lattice vectors. 2 is needed for reconstructive bcc-to-hcp
#: (Burgers), where the bcc primitive cell is half the hcp one and an atomic
#: shuffle carries the missing half — the correspondence is genuinely
#: half-integer. The list is short on purpose: allowing any denominator would
#: fit numerical noise instead of crystallography.
_CORRESPONDENCE_DENOMINATORS: tuple[int, ...] = (1, 2)


#: How close a correspondence determinant must be to a whole number to count.
#:
#: A lattice correspondence maps one cell of parent lattice points onto a whole
#: number of child cells, so its determinant is an integer — 2 for the
#: fcc-to-bcc family (one fcc cell of four atoms onto two bcc cells), 1 for
#: Burgers in either direction. A candidate whose determinant is fractional is
#: not a lattice correspondence at all, whatever its entry-wise fit, and this is
#: what separates the right denominator from a plausible-looking rounding.
_CORRESPONDENCE_DETERMINANT_TOLERANCE = 1e-6


#: How much better a finer denominator must fit before it is preferred.
#:
#: An integer correspondence is the physically expected case, so a coarser grid
#: wins ties and near-ties. A denominator-2 grid can differ from a
#: denominator-1 grid by at most 0.25 in an entry, so requiring a 0.1 improvement
#: says "only accept the shuffle if it explains a substantial part of the
#: misfit". Without this, a large lattice contraction can make the finer grid fit
#: marginally better with a physically wrong determinant — for a 3.60 to 2.87
#: Bain pair, by 0.009, at determinant 3 instead of 2.
_CORRESPONDENCE_REFINEMENT_MARGIN = 0.1


#: Candidates closer than this (degrees, up to child symmetry) are one variant.
#: Far below any physically distinct pair (the closest KS variants are 10.5°
#: apart) and far above the noise a fitted or typed-in rotation carries.
_VARIANT_MERGE_TOLERANCE_DEG = 1.0e-3


@dataclass(frozen=True, slots=True)
class DirectionCorrespondence:
    """The image of a crystal direction under an orientation relationship.

    ``target_exact_coordinates`` are the generally irrational direct-basis
    components of the mapped direction in the target phase;
    ``rational_indices`` is the nearest primitive integer ``[uvw]`` (the
    coordinates of ``target``), and ``angular_residual_deg`` is the real-space
    angle between the exact image and its rationalization. ``variant_index``
    is set when the mapping went through a specific transformation variant.
    """

    source: CrystalDirection
    target: CrystalDirection
    target_exact_coordinates: np.ndarray
    rational_indices: np.ndarray
    angular_residual_deg: float
    variant_index: int | None = None

    def __post_init__(self) -> None:
        exact = np.asarray(self.target_exact_coordinates, dtype=np.float64)
        rational = np.asarray(self.rational_indices, dtype=np.int64)
        if exact.shape != (3,) or rational.shape != (3,):
            raise ValueError("DirectionCorrespondence components must have shape (3,).")
        if not np.isfinite(self.angular_residual_deg) or self.angular_residual_deg < 0.0:
            raise ValueError("angular_residual_deg must be finite and non-negative.")
        for array in (exact, rational):
            array.setflags(write=False)
        object.__setattr__(self, "target_exact_coordinates", exact)
        object.__setattr__(self, "rational_indices", rational)

    def describe(self) -> str:
        """Prose summary: source direction, exact image, rationalization, residual."""

        source_idx = np.rint(self.source.coordinates).astype(np.int64)
        source_text = (
            format_direction_indices(_index_tuple(source_idx), style="plain")
            if np.allclose(self.source.coordinates, source_idx, atol=1e-8)
            else np.array2string(self.source.coordinates, precision=4)
        )
        variant_text = (
            f" through variant {self.variant_index}" if self.variant_index is not None else ""
        )
        exact = self.target_exact_coordinates
        rational_text = format_direction_indices(
            _index_tuple(self.rational_indices), style="plain"
        )
        return (
            f"Direction correspondence{variant_text}: parent {source_text} maps to exact "
            f"child components [{exact[0]:.4f} {exact[1]:.4f} {exact[2]:.4f}], rationalized "
            f"to {rational_text} with an "
            f"angular residual of {self.angular_residual_deg:.4f} deg (real-space angle; "
            "indices in the target crystal direct basis)."
        )


@dataclass(frozen=True, slots=True)
class PlaneCorrespondence:
    """The image of a crystal plane under an orientation relationship.

    ``target_exact_indices`` are the generally irrational reciprocal-basis
    components ``(hkl)`` of the mapped plane in the target phase;
    ``rational_indices`` is the nearest primitive integer ``(hkl)`` (the
    Miller indices of ``target``), and ``angular_residual_deg`` is the angle
    between the exact and rationalized plane normals. ``variant_index`` is set
    when the mapping went through a specific transformation variant.
    """

    source: CrystalPlane
    target: CrystalPlane
    target_exact_indices: np.ndarray
    rational_indices: np.ndarray
    angular_residual_deg: float
    variant_index: int | None = None

    def __post_init__(self) -> None:
        exact = np.asarray(self.target_exact_indices, dtype=np.float64)
        rational = np.asarray(self.rational_indices, dtype=np.int64)
        if exact.shape != (3,) or rational.shape != (3,):
            raise ValueError("PlaneCorrespondence components must have shape (3,).")
        if not np.isfinite(self.angular_residual_deg) or self.angular_residual_deg < 0.0:
            raise ValueError("angular_residual_deg must be finite and non-negative.")
        for array in (exact, rational):
            array.setflags(write=False)
        object.__setattr__(self, "target_exact_indices", exact)
        object.__setattr__(self, "rational_indices", rational)

    def describe(self) -> str:
        """Prose summary: source plane, exact image, rationalization, residual."""

        variant_text = (
            f" through variant {self.variant_index}" if self.variant_index is not None else ""
        )
        exact = self.target_exact_indices
        source_text = format_plane_indices(
            _index_tuple(self.source.miller.indices), style="plain"
        )
        rational_text = format_plane_indices(_index_tuple(self.rational_indices), style="plain")
        return (
            f"Plane correspondence{variant_text}: parent "
            f"{source_text} maps to exact "
            f"child components ({exact[0]:.4f} {exact[1]:.4f} {exact[2]:.4f}), rationalized "
            f"to {rational_text} with an angular "
            f"residual of {self.angular_residual_deg:.4f} deg (angle between plane normals; "
            "indices in the target crystal reciprocal basis)."
        )


def _require_proper_point_group(
    phase: Phase, expected: str, *, role: str, relationship: str
) -> None:
    if phase.symmetry.proper_point_group != expected:
        family = {"432": "cubic", "622": "hexagonal", "222": "orthorhombic"}.get(
            expected, expected
        )
        raise ValueError(
            f"{relationship} correspondence requires a {family} {role} phase "
            f"with proper point group {expected}."
        )


def _require_cubic_phase_for_bain(phase: Phase, *, role: str) -> None:
    _require_proper_point_group(phase, "432", role=role, relationship="Bain")
