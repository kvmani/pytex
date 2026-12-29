"""Parallelism searches, relationship descriptions and characterization reports.

Private part of :mod:`pytex.core.transformation`; import from there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard
    # parent_reconstruction imports this module, so the catalog type is
    # available for annotations only; the runtime import is local to the one
    # function that needs it.
    from pytex.core.parent_reconstruction import OrientationRelationshipCatalog

from pytex.core._angles import acute_angle_between_unit_vectors_rad
from pytex.core._or_fitting import (
    _double_coset_seed,
    _fit_from_seed,
    _measured_parent_to_child,
    _normalized_pair_weights,
    _symmetry_operator_pair,
    _symmetry_reduced_angle_between_deg,
)
from pytex.core._or_indices import (
    DEFAULT_RATIONALIZATION_MAX_INDEX,
    DirectionCorrespondence,
    PlaneCorrespondence,
    _index_tuple,
    _primitive_integer_triples,
)
from pytex.core._or_model import (
    OrientationRelationship,
    TransformationVariant,
)
from pytex.core.frames import ReferenceFrame
from pytex.core.hexagonal import (
    direction_uvw_to_uvtw,
    is_hexagonal_phase,
    plane_hkl_to_hkil,
)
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
from pytex.core.orientation import (
    OrientationSet,
    Rotation,
)
from pytex.core.provenance import ProvenanceRecord


def _integer_index_orbit(
    indices: np.ndarray, *, phase: Phase, reciprocal: bool
) -> np.ndarray:
    """Symmetry-equivalent integer index triples of one plane or direction.

    Operators act on the Cartesian image (reciprocal basis for planes, direct
    basis for directions); the recovered components must be integers for
    crystallographic operators. Antiparallel members collapse to a canonical
    sign (first nonzero component positive), so each returned row names one
    family member once.
    """

    basis = (
        phase.lattice.reciprocal_basis().matrix
        if reciprocal
        else phase.lattice.direct_basis().matrix
    )
    operators = (
        phase.symmetry.operators
        if phase.symmetry is not None
        else np.eye(3, dtype=np.float64)[None, :, :]
    )
    cartesian = basis @ np.asarray(indices, dtype=np.float64)
    images = np.einsum("oij,j->oi", operators, cartesian, optimize=True)
    recovered = np.linalg.solve(basis, images.T).T
    rounded = np.rint(recovered)
    if not np.allclose(recovered, rounded, atol=1e-8):
        raise ValueError(
            "Symmetry orbit did not recover integer indices; the phase symmetry "
            "operators are inconsistent with the lattice."
        )
    members = rounded.astype(np.int64)
    divisors = np.gcd.reduce(np.abs(members), axis=1)
    members = members // np.maximum(divisors, 1)[:, None]
    canonical: dict[tuple[int, int, int], np.ndarray] = {}
    for row in members:
        signed = row.copy()
        nonzero = np.nonzero(signed)[0]
        if signed[nonzero[0]] < 0:
            signed = -signed
        canonical[(int(signed[0]), int(signed[1]), int(signed[2]))] = signed
    orbit = np.stack(list(canonical.values()), axis=0)
    orbit = np.ascontiguousarray(orbit)
    orbit.setflags(write=False)
    return orbit


@dataclass(frozen=True, slots=True)
class ParallelismMatch:
    """One near-parallelism between a parent family member and its child image."""

    variant_index: int
    parent_indices: np.ndarray
    child_indices: np.ndarray
    angular_deviation_deg: float

    def __post_init__(self) -> None:
        parent = np.asarray(self.parent_indices, dtype=np.int64)
        child = np.asarray(self.child_indices, dtype=np.int64)
        if parent.shape != (3,) or child.shape != (3,):
            raise ValueError("ParallelismMatch indices must have shape (3,).")
        if self.variant_index <= 0:
            raise ValueError("ParallelismMatch.variant_index must be positive.")
        if not np.isfinite(self.angular_deviation_deg) or self.angular_deviation_deg < 0.0:
            raise ValueError("angular_deviation_deg must be finite and non-negative.")
        for array in (parent, child):
            array.setflags(write=False)
        object.__setattr__(self, "parent_indices", parent)
        object.__setattr__(self, "child_indices", child)


@dataclass(frozen=True, slots=True)
class ParallelismReport:
    """Near-parallel plane or direction pairs across transformation variants.

    ``matches`` holds every (variant, parent family member, rationalized child
    image) whose angular deviation is within ``tolerance_deg``, sorted by
    variant then deviation. The general machine behind statements like
    "{111} parent is parallel to {011} child within 0 deg in every variant".
    """

    relationship_name: str
    kind: str
    tolerance_deg: float
    matches: tuple[ParallelismMatch, ...]
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"plane", "direction"}:
            raise ValueError("ParallelismReport.kind must be 'plane' or 'direction'.")
        if not np.isfinite(self.tolerance_deg) or self.tolerance_deg < 0.0:
            raise ValueError("tolerance_deg must be finite and non-negative.")
        object.__setattr__(self, "matches", tuple(self.matches))

    def describe(self) -> str:
        """Prose summary of the parallel plane or direction matches found.

        States the relationship, the tolerance, and each match as a
        variant-indexed parallelism with its angular deviation, using
        crystallographic index notation.
        """

        formatter = format_plane_indices if self.kind == "plane" else format_direction_indices
        noun = "plane" if self.kind == "plane" else "direction"
        lines = [
            f"Parallel {noun} search under orientation relationship "
            f"'{self.relationship_name}': {len(self.matches)} match(es) within "
            f"{self.tolerance_deg:.3f} deg (angles in degrees, indices in the "
            "respective crystal bases)."
        ]
        for match in self.matches[:12]:
            parent_text = formatter(_index_tuple(match.parent_indices), style="plain")
            child_text = formatter(_index_tuple(match.child_indices), style="plain")
            lines.append(
                f"  variant {match.variant_index}: parent {parent_text} || child {child_text} "
                f"(deviation {match.angular_deviation_deg:.4f} deg)"
            )
        if len(self.matches) > 12:
            lines.append(f"  ... and {len(self.matches) - 12} more.")
        return "\n".join(lines)


def _find_parallels(
    relationship: OrientationRelationship,
    indices: np.ndarray,
    *,
    kind: str,
    tolerance_deg: float,
    include_family: bool,
    variants: tuple[TransformationVariant, ...] | None,
    max_index: int,
    provenance: ProvenanceRecord | None,
) -> ParallelismReport:
    reciprocal = kind == "plane"
    members = (
        _integer_index_orbit(indices, phase=relationship.parent_phase, reciprocal=reciprocal)
        if include_family
        else np.asarray(indices, dtype=np.int64)[None, :]
    )
    resolved = relationship.generate_variants() if variants is None else variants
    parent_phase = relationship.parent_phase
    matches: list[ParallelismMatch] = []
    for variant in resolved:
        for member in members:
            if reciprocal:
                result: PlaneCorrespondence | DirectionCorrespondence = (
                    relationship.map_plane_to_child(
                        CrystalPlane(MillerIndex(member, phase=parent_phase), phase=parent_phase),
                        variant=variant,
                        max_index=max_index,
                    )
                )
            else:
                result = relationship.map_direction_to_child(
                    CrystalDirection(member.astype(np.float64), phase=parent_phase),
                    variant=variant,
                    max_index=max_index,
                )
            if result.angular_residual_deg <= tolerance_deg:
                matches.append(
                    ParallelismMatch(
                        variant_index=variant.variant_index,
                        parent_indices=member,
                        child_indices=result.rational_indices,
                        angular_deviation_deg=result.angular_residual_deg,
                    )
                )
    matches.sort(key=lambda match: (match.variant_index, match.angular_deviation_deg))
    return ParallelismReport(
        relationship_name=relationship.name,
        kind=kind,
        tolerance_deg=tolerance_deg,
        matches=tuple(matches),
        provenance=provenance or relationship.provenance,
    )


def find_parallel_planes(
    relationship: OrientationRelationship,
    parent_plane: CrystalPlane,
    *,
    tolerance_deg: float = 0.5,
    include_family: bool = True,
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    provenance: ProvenanceRecord | None = None,
) -> ParallelismReport:
    """Find child planes (near-)parallel to a parent plane family, per variant.

    Purpose: answers "which child (hkl) is parallel to which member of this
    parent plane family, in which variant, and how exactly" — e.g. under
    Kurdjumov-Sachs each of the 24 variants pairs exactly one {111} parent
    member with a {011} child plane at zero deviation (its close-packed
    plane).

    Inputs: the parent ``CrystalPlane`` (its symmetry family is enumerated
    unless ``include_family=False``), an angular ``tolerance_deg``, and
    optionally a variant tuple and rationalization bound.

    Output: a ``ParallelismReport`` (see its ``describe()``).
    """

    if not phases_semantically_match(parent_plane.phase, relationship.parent_phase):
        raise ValueError("parent_plane.phase must match the relationship parent phase.")
    return _find_parallels(
        relationship,
        parent_plane.miller.indices,
        kind="plane",
        tolerance_deg=tolerance_deg,
        include_family=include_family,
        variants=variants,
        max_index=max_index,
        provenance=provenance,
    )


def find_parallel_directions(
    relationship: OrientationRelationship,
    parent_direction: CrystalDirection,
    *,
    tolerance_deg: float = 0.5,
    include_family: bool = True,
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    provenance: ProvenanceRecord | None = None,
) -> ParallelismReport:
    """Find child directions (near-)parallel to a parent direction family, per variant.

    The direction-space counterpart of ``find_parallel_planes``; antiparallel
    family members collapse to one canonical-sign representative. The parent
    direction must have integer (index-like) coordinates, since the family is
    enumerated as an integer orbit.
    """

    if not phases_semantically_match(parent_direction.phase, relationship.parent_phase):
        raise ValueError("parent_direction.phase must match the relationship parent phase.")
    coordinates = np.asarray(parent_direction.coordinates, dtype=np.float64)
    rounded = np.rint(coordinates)
    if not np.allclose(coordinates, rounded, atol=1e-8):
        raise ValueError(
            "find_parallel_directions requires integer direction coordinates."
        )
    return _find_parallels(
        relationship,
        rounded.astype(np.int64),
        kind="direction",
        tolerance_deg=tolerance_deg,
        include_family=include_family,
        variants=variants,
        max_index=max_index,
        provenance=provenance,
    )


def variant_close_packed_groups(
    relationship: OrientationRelationship,
    parent_plane: CrystalPlane,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
) -> np.ndarray:
    """Group variants by the parent family member they carry into exact parallelism.

    Purpose: the packet classification of martensite crystallography — each
    transformation variant maps exactly one member of the defining parent
    plane family onto its low-index child plane (its close-packed / habit
    packet plane). Variants sharing that member form one packet: for
    Kurdjumov-Sachs and the {111} family this yields the four packets of six
    variants of lath martensite (Morito et al.); for Burgers and the {110}
    family, six groups of two.

    Inputs: the relationship, the defining parent ``CrystalPlane`` (its
    symmetry family is enumerated), and optionally a variant tuple.

    Output: a read-only ``(n_variants,)`` int array of 0-based group labels in
    ``generate_variants()`` order, relabeled by first occurrence.
    """

    if not phases_semantically_match(parent_plane.phase, relationship.parent_phase):
        raise ValueError("parent_plane.phase must match the relationship parent phase.")
    resolved = relationship.generate_variants() if variants is None else variants
    members = _integer_index_orbit(
        parent_plane.miller.indices, phase=relationship.parent_phase, reciprocal=True
    )
    parent_phase = relationship.parent_phase
    member_planes = [
        CrystalPlane(MillerIndex(member, phase=parent_phase), phase=parent_phase)
        for member in members
    ]
    raw_labels = np.empty(len(resolved), dtype=np.int64)
    for index, variant in enumerate(resolved):
        residuals = [
            relationship.map_plane_to_child(
                plane, variant=variant, max_index=max_index
            ).angular_residual_deg
            for plane in member_planes
        ]
        raw_labels[index] = int(np.argmin(residuals))
    relabel: dict[int, int] = {}
    labels = np.empty_like(raw_labels)
    for index, raw in enumerate(raw_labels):
        labels[index] = relabel.setdefault(int(raw), len(relabel))
    labels = np.ascontiguousarray(labels)
    labels.setflags(write=False)
    return labels


#: Default angular tolerance for calling two crystallographic objects parallel.
#:
#: Three degrees is the working figure for EBSD-derived orientation relationships:
#: comfortably above the ~0.5 deg orientation-noise floor of a well-calibrated
#: indexed map, and comfortably below the 5.26 deg that separates
#: Kurdjumov-Sachs from Nishiyama-Wassermann, so the two remain distinguishable.
DEFAULT_OR_TOLERANCE_DEG = 3.0


def _canonical_sign_triples(max_index: int) -> np.ndarray:
    """Primitive integer triples with the first nonzero entry positive.

    A plane and its negative describe the same plane, and a direction and its
    reverse the same axis of parallelism, so only one of each antiparallel pair
    is worth testing.
    """

    triples = _primitive_integer_triples(max_index)
    first_nonzero = np.argmax(triples != 0, axis=1)
    leading = triples[np.arange(triples.shape[0]), first_nonzero]
    return np.ascontiguousarray(triples[leading > 0])


def _family_key(
    indices: np.ndarray, *, phase: Phase, reciprocal: bool
) -> tuple[int, int, int]:
    """A deterministic identifier shared by every member of one index family.

    Used to recognize that two parallelism clauses are the same crystallographic
    statement written with different family members, so only one is reported.
    """

    orbit = _integer_index_orbit(
        np.asarray(indices, dtype=np.int64), phase=phase, reciprocal=reciprocal
    )
    return min(_index_tuple(row) for row in orbit)


def _crystallographic_label(indices: np.ndarray, *, phase: Phase, reciprocal: bool) -> str:
    """Format a plane or direction the way the literature writes it for this phase.

    Hexagonal phases take four-index Miller-Bravais labels — three-index
    hexagonal indices hide the symmetry of the family and are not how the
    hcp literature states an orientation relationship — while every other
    system keeps its three-index form.
    """

    triple = _index_tuple(indices)
    if is_hexagonal_phase(phase):
        four = plane_hkl_to_hkil(triple) if reciprocal else direction_uvw_to_uvtw(triple)
        values = tuple(int(value) for value in four)
        return (
            format_plane_indices(values, style="plain")
            if reciprocal
            else format_direction_indices(values, style="plain")
        )
    return (
        format_plane_indices(triple, style="plain")
        if reciprocal
        else format_direction_indices(triple, style="plain")
    )


#: The angle below which two directions are parallel rather than nearly so.
#:
#: A clause that is exactly parallel by construction computes to a deviation of
#: order ``1e-14`` degrees, not to zero, so a bit-exact comparison against the
#: caller's tolerance would refuse it -- and ``tolerance_deg=0.0``, which reads
#: as "only exact parallelism", would accept nothing at all. This is the width
#: of that rounding, five orders below any tolerance a crystallographer would
#: type and far above the residue itself.
_PARALLEL_ROUNDING_DEG = 1e-9


@dataclass(frozen=True, slots=True)
class ORParallelismStatement:
    """One ``(hkl)_p || (hkl)_c`` or ``[uvw]_p || [uvw]_c`` clause of an OR statement.

    This is how the literature states an orientation relationship: a rotation
    matrix is unreadable, but "(111) austenite parallel to (011) ferrite" is the
    working crystallographic fact. ``deviation_deg`` is the angle between the
    exact image of the parent object and the reported child indices; an exact
    defining parallelism reads zero.
    """

    kind: str
    parent_indices: np.ndarray
    child_indices: np.ndarray
    deviation_deg: float
    parent_label: str
    child_label: str

    def __post_init__(self) -> None:
        if self.kind not in {"plane", "direction"}:
            raise ValueError("ORParallelismStatement.kind must be 'plane' or 'direction'.")
        parent = np.asarray(self.parent_indices, dtype=np.int64)
        child = np.asarray(self.child_indices, dtype=np.int64)
        if parent.shape != (3,) or child.shape != (3,):
            raise ValueError("ORParallelismStatement indices must have shape (3,).")
        if not np.isfinite(self.deviation_deg) or self.deviation_deg < 0.0:
            raise ValueError("deviation_deg must be finite and non-negative.")
        for array in (parent, child):
            array.setflags(write=False)
        object.__setattr__(self, "parent_indices", parent)
        object.__setattr__(self, "child_indices", child)

    def as_text(self) -> str:
        """The clause as it would be written in a paper, e.g. ``(111) || (011)``."""

        return f"{self.parent_label} || {self.child_label}"


def _parallelism_statements(
    relationship: OrientationRelationship,
    *,
    kind: str,
    rotation: np.ndarray,
    tolerance_deg: float,
    max_index: int,
    max_statements: int,
    preferred_parent_indices: tuple[np.ndarray, ...] = (),
) -> tuple[ORParallelismStatement, ...]:
    """Extract the best near-parallel index pairs of one kind, vectorized.

    Every canonical-sign primitive parent triple up to ``max_index`` is carried
    through ``rotation`` into the child basis at once, and every candidate child
    triple is compared with every image in a single cosine matrix, rather than
    looping in Python over ~10^2 index pairs and re-running the rationalizer for
    each. Clauses are then deduplicated by index *family*, because the same
    statement written with a different family member is not new information.

    ``preferred_parent_indices`` nominates parent families to report first. This
    matters because a rotation generally satisfies several equally exact
    low-index parallelisms, and which one is *the* statement is a fact about the
    two structures (their close-packed planes and directions), not about the
    rotation — index magnitude alone cannot recover it. When the caller knows
    the relationship is Kurdjumov-Sachs, {111} and <110> are the families worth
    reporting, and the deviations then verify that the fitted rotation really
    does satisfy them.
    """

    reciprocal = kind == "plane"
    parent_phase = relationship.parent_phase
    child_phase = relationship.child_phase
    source_basis = (
        parent_phase.lattice.reciprocal_basis().matrix
        if reciprocal
        else parent_phase.lattice.direct_basis().matrix
    )
    target_basis = (
        child_phase.lattice.reciprocal_basis().matrix
        if reciprocal
        else child_phase.lattice.direct_basis().matrix
    )
    parent_triples = _canonical_sign_triples(max_index)
    child_triples = _canonical_sign_triples(max_index)

    # Cartesian images of every parent triple, rotated into the child frame.
    parent_cartesian = parent_triples.astype(np.float64) @ source_basis.T
    images = parent_cartesian @ rotation.T
    image_units = images / np.linalg.norm(images, axis=1)[:, None]
    # Cartesian images of every candidate child triple, in the same frame.
    child_cartesian = child_triples.astype(np.float64) @ target_basis.T
    child_units = child_cartesian / np.linalg.norm(child_cartesian, axis=1)[:, None]

    # Signed comparison would reject a correct antiparallel description, and the
    # canonical-sign filter has already collapsed each antiparallel pair to one
    # representative, so parallelism is judged on |cos|.
    cosines = np.abs(image_units @ child_units.T)
    best_columns = np.argmax(cosines, axis=1)
    # The winner is found from the cosine matrix, which is what an all-pairs
    # comparison can afford; the deviation itself is then taken from the two
    # vectors. An exactly parallel clause -- which is the whole point of a
    # rational orientation relationship -- must read as zero, and arccos of a
    # cosine cannot report better than about 1e-06 deg. See pytex.core._angles.
    deviations = np.degrees(
        acute_angle_between_unit_vectors_rad(image_units, child_units[best_columns])
    )
    accepted = np.flatnonzero(deviations <= tolerance_deg + _PARALLEL_ROUNDING_DEG)

    parent_keys = {
        int(row): _family_key(parent_triples[row], phase=parent_phase, reciprocal=reciprocal)
        for row in accepted
    }
    preferred_keys = {
        _family_key(np.asarray(indices, dtype=np.int64), phase=parent_phase, reciprocal=reciprocal)
        for indices in preferred_parent_indices
    }
    # Fit quality outranks preference: a nominated family must not promote a
    # visibly worse clause above an exact one. Bucketing the deviation to
    # milli-degrees first lets preference decide among clauses that are equally
    # exact in any meaningful sense, while a genuinely poorer fit still sorts
    # below. The bucket used to have a second job -- absorbing the ~1e-6 deg
    # floor of an arccos-recovered angle -- which it no longer needs.
    ranked = sorted(
        accepted,
        key=lambda row: (
            round(float(deviations[row]), 3),
            0 if parent_keys[int(row)] in preferred_keys else 1,
            round(float(deviations[row]), 9),
            int(np.abs(parent_triples[row]).sum() + np.abs(child_triples[best_columns[row]]).sum()),
            _index_tuple(parent_triples[row]),
        ),
    )
    statements: list[ORParallelismStatement] = []
    seen: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for row in ranked:
        parent_indices = parent_triples[row]
        child_indices = child_triples[best_columns[row]]
        key = (
            parent_keys[int(row)],
            _family_key(child_indices, phase=child_phase, reciprocal=reciprocal),
        )
        if key in seen:
            continue
        seen.add(key)
        statements.append(
            ORParallelismStatement(
                kind=kind,
                parent_indices=parent_indices,
                child_indices=child_indices,
                deviation_deg=float(deviations[row]),
                parent_label=_crystallographic_label(
                    parent_indices, phase=parent_phase, reciprocal=reciprocal
                ),
                child_label=_crystallographic_label(
                    child_indices, phase=child_phase, reciprocal=reciprocal
                ),
            )
        )
        if len(statements) >= max_statements:
            break
    return tuple(statements)


def describe_orientation_relationship(
    relationship: OrientationRelationship,
    *,
    tolerance_deg: float = DEFAULT_OR_TOLERANCE_DEG,
    max_index: int = 3,
    max_statements: int = 4,
    variant: TransformationVariant | None = None,
    preferred_parent_planes: Sequence[ArrayLike] | None = None,
    preferred_parent_directions: Sequence[ArrayLike] | None = None,
) -> tuple[tuple[ORParallelismStatement, ...], tuple[ORParallelismStatement, ...]]:
    """Recover the parallel-plane / parallel-direction statement of an OR.

    Purpose: turns a rotation back into crystallography. Given any orientation
    relationship — named, fitted from measurements, or hand-built — this finds
    which low-index parent planes are parallel to which low-index child planes,
    and likewise for directions, so the relationship can be reported the way the
    literature reports it rather than as a matrix.

    When to use: after fitting an OR to measured data (the statement is the
    interpretable answer), when checking that a constructed relationship
    encodes the parallelisms intended, and when teaching what a named OR means.

    A rotation has three degrees of freedom, so one plane parallelism (two
    constraints) plus one in-plane direction parallelism (the third) determines
    the relationship completely. That pair is exactly the classical form, e.g.
    Kurdjumov-Sachs as ``(111) || (011)`` with ``[10-1] || [11-1]``.

    Inputs: the relationship; ``tolerance_deg``, the angle below which two
    objects count as parallel (see :data:`DEFAULT_OR_TOLERANCE_DEG`);
    ``max_index``, the index bound searched on both sides; ``max_statements``,
    how many clauses of each kind to return; an optional ``variant`` to
    describe one specific variant instead of the base relationship; and
    ``preferred_parent_planes`` / ``preferred_parent_directions``, parent index
    families to report first — which default to the relationship's own recorded
    defining parallelisms when it was built from an explicit correspondence.

    Output: ``(plane_statements, direction_statements)``, each ordered by
    preference, then deviation, then total index magnitude, and deduplicated by
    index family so one crystallographic statement is reported once.

    A rotation typically satisfies *several* exact low-index parallelisms at
    once, all of them true. Which one is quoted in the literature is decided by
    the structures — the close-packed plane and direction of the two phases —
    and index magnitude alone cannot recover that, so nominate the families of
    interest through the ``preferred_*`` arguments when they are known.
    `characterize_orientation_relationship` does this automatically from the
    matching catalog relationship's own defining parallelisms.

    Note also that a relationship has several symmetry-equivalent descriptions,
    and the statement recovered is the one belonging to the stored rotation. A
    different but equivalent description (e.g. ``(1-11)`` in place of ``(111)``)
    states the same relationship.

    See also
    --------
    `find_parallel_planes`, `find_parallel_directions` : the per-variant search
        over one nominated parent family.
    `characterize_orientation_relationship` : fits an OR to measurements and
        reports its statement in one call.
    """

    if max_statements < 1:
        raise ValueError("max_statements must be at least 1.")
    rotation = (
        relationship.parent_to_child_rotation.as_matrix()
        if variant is None
        else variant.parent_to_child_rotation.as_matrix()
    )
    # A relationship built from an explicit correspondence already records the
    # families that define it, and those are the ones worth reporting. Falling
    # back to them makes the default answer the defining statement rather than
    # an arbitrary equally-exact alternative.
    if preferred_parent_planes is None:
        preferred_parent_planes = [
            pair[0].miller.indices for pair in relationship.parallel_planes
        ]
    if preferred_parent_directions is None:
        preferred_parent_directions = [
            pair[0].coordinates for pair in relationship.parallel_directions
        ]
    return (
        _parallelism_statements(
            relationship,
            kind="plane",
            rotation=rotation,
            tolerance_deg=tolerance_deg,
            max_index=max_index,
            max_statements=max_statements,
            preferred_parent_indices=tuple(
                np.asarray(indices, dtype=np.int64).reshape(3)
                for indices in preferred_parent_planes
            ),
        ),
        _parallelism_statements(
            relationship,
            kind="direction",
            rotation=rotation,
            tolerance_deg=tolerance_deg,
            max_index=max_index,
            max_statements=max_statements,
            preferred_parent_indices=tuple(
                np.rint(np.asarray(indices, dtype=np.float64).reshape(3)).astype(np.int64)
                for indices in preferred_parent_directions
            ),
        ),
    )


#: How many candidate clauses of each kind the rationalizer considers.
#:
#: The best plane clause is taken outright, but the direction must also lie
#: in it, so the search needs a bench of direction candidates to pick a
#: zone-consistent one from. Sixteen is far past the point where a further
#: candidate could win: they are ranked by deviation first.
_RATIONALIZATION_CANDIDATES = 16


@dataclass(frozen=True, slots=True)
class RationalizedORResult:
    """A measured orientation relationship restated in integers, **with its cost**.

    Purpose
    -------
    A fitted rotation is a measurement; ``(111)_gamma || (011)_alpha`` with
    ``[-101]_gamma || [-1-11]_alpha`` is a crystallographic statement. Turning
    the first into the second is an *idealization*: the integer statement is a
    nearby exact relationship, not the one measured, and the difference is a
    real angle. This type carries both, because a rational OR handed back
    without its cost is exactly the kind of silent boundary error the library
    exists to prevent.

    Attributes
    ----------
    relationship : OrientationRelationship
        The idealized relationship, built from the integer plane and direction
        pair by ``from_parallel_plane_direction``. It is exact by construction —
        the deviations below say how far it sits from the measurement, not how
        far it is from being a relationship.
    plane_statement, direction_statement : ORParallelismStatement
        The clauses it was built from. Their ``deviation_deg`` is the angle
        between the exact image of the parent object under the *measured*
        rotation and the integer child indices reported — the per-clause cost.
    residual_rotation_deg : float
        The symmetry-reduced angle between the measured rotation and the
        idealized one. This is the number to quote: it is the whole cost of the
        idealization, in the same units as the fit residual it should be
        compared against.
    zone_law_deviation_deg : float
        How far the chosen parent direction departs from lying in the chosen
        parent plane. ``from_parallel_plane_direction`` removes the normal
        component of the direction, so a pair that failed the zone law would
        build a relationship the two labels do not describe. Zero for an
        exact-zone pair, and clauses are selected to keep it so.
    max_index, tolerance_deg : int, float
        The search bounds the statement was found under, carried so a reader can
        tell "no better statement exists" from "none was looked for".

    Notes
    -----
    Compare ``residual_rotation_deg`` against the measurement's own scatter. An
    idealization costing less than the scatter is free — the data cannot tell
    the two relationships apart. One costing several times the scatter is a
    claim the data contradicts, however tidy the integers look.
    """

    relationship: OrientationRelationship
    source_relationship_name: str
    plane_statement: ORParallelismStatement
    direction_statement: ORParallelismStatement
    residual_rotation_deg: float
    zone_law_deviation_deg: float
    max_index: int
    tolerance_deg: float
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        for name in ("residual_rotation_deg", "zone_law_deviation_deg"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.plane_statement.kind != "plane":
            raise ValueError("plane_statement must be a plane clause.")
        if self.direction_statement.kind != "direction":
            raise ValueError("direction_statement must be a direction clause.")

    @property
    def statement(self) -> str:
        """The relationship as a paper would write it."""

        return (
            f"{self.plane_statement.as_text()} with {self.direction_statement.as_text()}"
        )

    def describe(self) -> str:
        """Prose: the integer statement, and what idealizing to it cost.

        The cost is stated in the same sentence as the statement, and never in a
        later one, because the two are only meaningful together.
        """

        zone_text = (
            ""
            if self.zone_law_deviation_deg <= 1e-9
            else (
                f" The chosen direction departs from the chosen plane by "
                f"{self.zone_law_deviation_deg:.4f} deg, so the constructed relationship uses "
                "its in-plane component."
            )
        )
        return (
            f"Rationalized orientation relationship from '{self.source_relationship_name}': "
            f"{self.statement}. This is an **idealization**, not the measurement: the integer "
            f"statement is a nearby exact relationship sitting "
            f"{self.residual_rotation_deg:.3f} deg (symmetry-reduced) from the rotation it was "
            f"derived from. Per clause, the plane pair deviates by "
            f"{self.plane_statement.deviation_deg:.4f} deg and the direction pair by "
            f"{self.direction_statement.deviation_deg:.4f} deg, both measured as the angle "
            "between the exact image of the parent object and the integer child indices "
            f"reported. Indices were searched to |index| <= {self.max_index} within "
            f"{self.tolerance_deg:.3f} deg.{zone_text} Compare the residual against the "
            "scatter of the measurement it came from: an idealization costing less than the "
            "scatter is one the data cannot distinguish, and one costing several times the "
            "scatter is a claim the data contradicts."
        )


@dataclass(frozen=True, slots=True)
class ORCharacterizationReport:
    """What orientation relationship a set of measured parent/child pairs shows.

    The one-call answer to "I measured these orientations by EBSD — what is the
    OR?". It carries four separable things, because a trustworthy answer needs
    all of them:

    - ``relationship``: the rotation fitted to the measurements;
    - ``residuals_deg``: how tightly the pairs agree with it (the scatter);
    - ``catalog_names`` / ``catalog_deviations_deg`` / ``best_catalog_name``:
      which named relationship it is, and by how much it beats the runner-up;
    - ``plane_statements`` / ``direction_statements``: the parallelisms, i.e.
      the crystallographic reading of the fitted rotation.

    ``is_conclusive`` is deliberately conservative: a named match is only
    claimed when the winner both fits within ``catalog_tolerance_deg`` and
    leads the runner-up by more than the data scatter and its own misfit.
    """

    relationship: OrientationRelationship
    pair_count: int
    residuals_deg: np.ndarray
    iterations: int
    converged: bool
    catalog_names: tuple[str, ...]
    catalog_deviations_deg: np.ndarray
    best_catalog_name: str | None
    best_catalog_deviation_deg: float
    margin_deg: float
    catalog_tolerance_deg: float
    plane_statements: tuple[ORParallelismStatement, ...]
    direction_statements: tuple[ORParallelismStatement, ...]
    provenance: ProvenanceRecord | None = None
    pair_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        residuals = np.asarray(self.residuals_deg, dtype=np.float64).reshape(-1)
        deviations = np.asarray(self.catalog_deviations_deg, dtype=np.float64).reshape(-1)
        names = tuple(str(name) for name in self.catalog_names)
        if residuals.size == 0:
            raise ValueError("ORCharacterizationReport requires at least one pair.")
        if self.pair_count != residuals.size:
            raise ValueError("pair_count must equal the number of residuals.")
        if deviations.shape != (len(names),):
            raise ValueError("catalog_deviations_deg must have one entry per catalog name.")
        if self.best_catalog_name is not None and self.best_catalog_name not in names:
            raise ValueError("best_catalog_name must be one of catalog_names.")
        if names and self.best_catalog_name is None:
            raise ValueError("best_catalog_name is required when a catalog was compared.")
        if np.any(~np.isfinite(residuals)) or np.any(residuals < 0.0):
            raise ValueError("residuals_deg must be finite and non-negative.")
        if deviations.size and (np.any(~np.isfinite(deviations)) or np.any(deviations < 0.0)):
            raise ValueError("catalog_deviations_deg must be finite and non-negative.")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive.")
        for array in (residuals, deviations):
            array.setflags(write=False)
        object.__setattr__(self, "residuals_deg", residuals)
        object.__setattr__(self, "catalog_deviations_deg", deviations)
        object.__setattr__(self, "catalog_names", names)
        object.__setattr__(self, "plane_statements", tuple(self.plane_statements))
        object.__setattr__(self, "direction_statements", tuple(self.direction_statements))
        object.__setattr__(self, "pair_weights", _normalized_pair_weights(
            self.pair_weights, residuals.size
        ))

    @property
    def weighted_mean_residual_deg(self) -> float:
        """Mean angular residual in degrees under the declared evidence weights."""
        return float(np.average(self.residuals_deg, weights=self.pair_weights))

    @property
    def effective_pair_count(self) -> float:
        """Weight concentration 1/sum(w**2), without an independence assumption."""
        return float(1.0 / np.sum(np.asarray(self.pair_weights) ** 2))

    @property
    def mean_residual_deg(self) -> float:
        """Mean angular residual of the characterization, in degrees.
        """

        return float(np.mean(self.residuals_deg))

    @property
    def max_residual_deg(self) -> float:
        """Largest angular residual of the characterization, in degrees.
        """

        return float(np.max(self.residuals_deg))

    def as_rational_relationship(
        self,
        *,
        max_index: int = 4,
        tolerance_deg: float = 3.0,
        name: str | None = None,
    ) -> RationalizedORResult:
        """Restate the fitted relationship in integers, and price the idealization.

        Purpose
        -------
        Turns the measurement into the object a paper states: a genuine
        `OrientationRelationship` built from an integer plane pair and an
        integer direction pair. The result carries the cost of doing so, which
        is the point — an idealization reported without its cost cannot be
        judged against the scatter of the data it came from.

        Parameters
        ----------
        max_index : int
            Largest absolute index considered on either side. Four covers every
            statement the martensite literature is written with. The search is
            re-run at these bounds rather than reusing the report's own clauses,
            so widening it here really does widen it.
        tolerance_deg : float
            How far a clause may deviate and still be considered.
        name : str, optional
            Name for the idealized relationship; defaults to the fitted
            relationship's name with a ``_rationalized`` suffix, so an
            idealization is never later mistaken for the measurement.

        Returns
        -------
        RationalizedORResult

        Raises
        ------
        ValueError
            If no plane clause, or no direction clause lying in the chosen
            plane, was found within the bounds. The two messages differ, because
            "no statement" and "no *consistent* statement" call for different
            responses.

        Notes
        -----
        Two selection rules do the work.

        The **families the characterization already chose** are preferred, so
        widening the index bound cannot quietly swap a canonical statement for
        an equally exact alternative with larger indices.

        The direction is then chosen from the clauses satisfying the **zone
        law** against the chosen plane. This is not a refinement:
        ``from_parallel_plane_direction`` removes the normal component of the
        direction, so a plane and a direction that is not in it would build a
        relationship the two printed labels do not describe. Selecting a
        zone-consistent pair keeps the object and its statement the same thing.
        """

        if max_index < 1:
            raise ValueError("max_index must be at least 1.")
        rotation = self.relationship.parent_to_child_rotation.as_matrix()
        preferred_planes = tuple(
            np.asarray(statement.parent_indices, dtype=np.int64)
            for statement in self.plane_statements[:1]
        )
        preferred_directions = tuple(
            np.asarray(statement.parent_indices, dtype=np.int64)
            for statement in self.direction_statements[:1]
        )
        planes = _parallelism_statements(
            self.relationship,
            kind="plane",
            rotation=rotation,
            tolerance_deg=tolerance_deg,
            max_index=max_index,
            max_statements=_RATIONALIZATION_CANDIDATES,
            preferred_parent_indices=preferred_planes,
        )
        directions = _parallelism_statements(
            self.relationship,
            kind="direction",
            rotation=rotation,
            tolerance_deg=tolerance_deg,
            max_index=max_index,
            max_statements=_RATIONALIZATION_CANDIDATES,
            preferred_parent_indices=preferred_directions,
        )
        if not planes:
            raise ValueError(
                f"No plane parallelism within {tolerance_deg:.3f} deg and |index| <= "
                f"{max_index}, so there is nothing to rationalize. Widen the bounds, or "
                "report the rotation instead of a statement."
            )
        plane_statement = planes[0]
        plane_indices = np.asarray(plane_statement.parent_indices, dtype=np.int64)
        zone_consistent = [
            statement
            for statement in directions
            if int(np.dot(plane_indices, np.asarray(statement.parent_indices, dtype=np.int64)))
            == 0
        ]
        if not zone_consistent:
            raise ValueError(
                f"No direction clause lies in {plane_statement.parent_label} within "
                f"{tolerance_deg:.3f} deg and |index| <= {max_index}, so no integer "
                "plane-and-direction statement describes this relationship. Widen "
                "`max_index`, or state the plane parallelism alone."
            )
        direction_statement = zone_consistent[0]

        parent_phase = self.relationship.parent_phase
        child_phase = self.relationship.child_phase
        parent_plane = CrystalPlane(
            MillerIndex(plane_indices, phase=parent_phase), phase=parent_phase
        )
        child_plane = CrystalPlane(
            MillerIndex(
                np.asarray(plane_statement.child_indices, dtype=np.int64), phase=child_phase
            ),
            phase=child_phase,
        )
        parent_direction = CrystalDirection(
            np.asarray(direction_statement.parent_indices, dtype=np.float64), phase=parent_phase
        )
        child_direction = CrystalDirection(
            np.asarray(direction_statement.child_indices, dtype=np.float64), phase=child_phase
        )
        idealized = OrientationRelationship.from_parallel_plane_direction(
            name=name or f"{self.relationship.name}_rationalized",
            parent_plane=parent_plane,
            child_plane=child_plane,
            parent_direction=parent_direction,
            child_direction=child_direction,
            provenance=self.provenance,
        )

        parent_operators, child_operators = _symmetry_operator_pair(self.relationship)
        residual = _symmetry_reduced_angle_between_deg(
            idealized.parent_to_child_rotation.as_matrix(),
            rotation,
            child_operators=child_operators,
            parent_operators=parent_operators,
        )
        # Zero for a zone-consistent pair, but measured rather than asserted:
        # the selection above is an integer test, and this is the geometric
        # consequence a reader can check.
        cosine = abs(float(np.dot(parent_plane.normal, parent_direction.unit_vector)))
        zone_deviation = abs(90.0 - float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
        return RationalizedORResult(
            relationship=idealized,
            source_relationship_name=self.relationship.name,
            plane_statement=plane_statement,
            direction_statement=direction_statement,
            residual_rotation_deg=float(residual),
            zone_law_deviation_deg=float(zone_deviation),
            max_index=int(max_index),
            tolerance_deg=float(tolerance_deg),
            provenance=self.provenance,
        )

    @property
    def matches_catalog(self) -> bool:
        """Whether the fitted OR sits within tolerance of a named relationship."""

        return (
            self.best_catalog_name is not None
            and self.best_catalog_deviation_deg <= self.catalog_tolerance_deg
        )

    @property
    def is_conclusive(self) -> bool:
        """Whether the named identification can be trusted.

        Requires the winner to fit within tolerance *and* to lead the runner-up
        by more than both the measurement scatter and its own misfit — the two
        quantities that could otherwise explain the lead away.
        """

        if not self.converged or not self.matches_catalog:
            return False
        if self.weighted_mean_residual_deg > self.catalog_tolerance_deg:
            return False
        if len(self.catalog_names) == 1:
            return True
        return self.margin_deg > max(
            self.weighted_mean_residual_deg, self.best_catalog_deviation_deg
        )

    def statement_text(self) -> str:
        """The parallelism statement as one line, e.g. ``(111) || (011), [10-1] || [11-1]``."""

        clauses = [statement.as_text() for statement in self.plane_statements[:1]]
        clauses += [statement.as_text() for statement in self.direction_statements[:1]]
        return ", ".join(clauses) if clauses else "no low-index parallelism within tolerance"

    def describe(self) -> str:
        """Prose summary: fitted rotation, scatter, named match, and parallelisms."""

        misorientation = self.relationship.misorientation()
        axis = misorientation.rotation.axis
        lines = [
            f"Orientation relationship characterized from {self.pair_count} measured "
            f"parent/child orientation pair(s). Fitted parent-to-child rotation: "
            f"{misorientation.angle_deg:.3f} deg about "
            f"<{axis[0]:.4f} {axis[1]:.4f} {axis[2]:.4f}> (disorientation representative, "
            f"parent {self.relationship.parent_phase.name} -> child "
            f"{self.relationship.child_phase.name}). Pair scatter about the fit: mean "
            f"{self.mean_residual_deg:.3f} deg, max {self.max_residual_deg:.3f} deg."
        ]
        lines.append(
            f"Weighted mean residual: {self.weighted_mean_residual_deg:.3f} deg; "
            f"effective pair count {self.effective_pair_count:.2f}. Zero-weight pairs "
            "are retained for inspection and excluded from the fit. Weight concentration "
            "is not an uncertainty estimate (Markley et al., 2007, doi:10.2514/1.28949)."
        )
        if not self.converged:
            lines.append("The fit did NOT converge; its catalogue naming is inconclusive.")
        if np.count_nonzero(np.asarray(self.pair_weights)) == 1:
            lines.append(
                "  Only one pair has positive weight, so its scatter is zero by construction and "
                "says nothing about measurement quality; supply several pairs to estimate it."
            )
        if self.catalog_names:
            order = np.argsort(self.catalog_deviations_deg)
            ranking = "; ".join(
                f"{self.catalog_names[int(index)]}: "
                f"{float(self.catalog_deviations_deg[int(index)]):.3f} deg"
                for index in order[:5]
            )
            verdict = (
                f"identified as '{self.best_catalog_name}'"
                if self.is_conclusive
                else (
                    f"closest to '{self.best_catalog_name}' but NOT conclusively identified"
                    if self.matches_catalog
                    else "matches no catalog relationship within "
                    f"{self.catalog_tolerance_deg:.3f} deg"
                )
            )
            lines.append(
                f"  Catalog comparison ({len(self.catalog_names)} candidate(s)): {verdict} "
                f"at {self.best_catalog_deviation_deg:.3f} deg, leading the runner-up by "
                f"{self.margin_deg:.3f} deg. Ranking: {ranking}."
            )
            if not self.is_conclusive:
                lines.append(
                    "  A lead comparable to the scatter or to the winner's own misfit cannot "
                    "separate the candidates; treat the name as provisional."
                )
        else:
            lines.append(
                "  No relationship catalog was available for this phase pair, so the fitted "
                "rotation is reported without a name."
            )
        if self.plane_statements or self.direction_statements:
            lines.append("  Crystallographic statement of the fitted relationship:")
            for statement in self.plane_statements:
                lines.append(
                    f"    plane     {statement.as_text()} "
                    f"(deviation {statement.deviation_deg:.4f} deg)"
                )
            for statement in self.direction_statements:
                lines.append(
                    f"    direction {statement.as_text()} "
                    f"(deviation {statement.deviation_deg:.4f} deg)"
                )
            lines.append(
                "    One plane clause fixes two of the rotation's three degrees of freedom "
                "and one in-plane direction clause fixes the third; the remaining clauses are "
                "consequences. Indices are those of the stored description; a "
                "symmetry-equivalent description states the same relationship."
            )
        else:
            lines.append(
                "  No low-index plane or direction parallelism was found within tolerance, "
                "which is itself informative: the relationship is not of the classical "
                "parallel-planes type at this index bound."
            )
        return "\n".join(lines)

    def to_json_dict(self) -> dict[str, object]:
        """A plain JSON-ready summary, carrying the same facts as ``describe()``.

        This is a one-way report payload for manifests and downstream tooling,
        not a round-trip contract; use `pytex.contracts` for objects that must
        be reconstructed.
        """

        def _statements(items: tuple[ORParallelismStatement, ...]) -> list[dict[str, object]]:
            return [
                {
                    "kind": statement.kind,
                    "parent_indices": _index_tuple(statement.parent_indices),
                    "child_indices": _index_tuple(statement.child_indices),
                    "parent_label": statement.parent_label,
                    "child_label": statement.child_label,
                    "deviation_deg": statement.deviation_deg,
                }
                for statement in items
            ]

        misorientation = self.relationship.misorientation()
        return {
            "schema": "pytex.or_characterization_report/1",
            "parent_phase": self.relationship.parent_phase.name,
            "child_phase": self.relationship.child_phase.name,
            "pair_count": int(self.pair_count),
            "pair_weights": np.asarray(self.pair_weights).tolist(),
            "residuals_deg": self.residuals_deg.tolist(),
            "weighted_mean_residual_deg": self.weighted_mean_residual_deg,
            "effective_pair_count": self.effective_pair_count,
            "rotation_angle_deg": float(misorientation.angle_deg),
            "rotation_axis": [float(value) for value in misorientation.rotation.axis],
            "mean_residual_deg": self.mean_residual_deg,
            "max_residual_deg": self.max_residual_deg,
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "catalog_names": list(self.catalog_names),
            "catalog_deviations_deg": [float(value) for value in self.catalog_deviations_deg],
            "best_catalog_name": self.best_catalog_name,
            "best_catalog_deviation_deg": float(self.best_catalog_deviation_deg),
            "margin_deg": float(self.margin_deg),
            "catalog_tolerance_deg": float(self.catalog_tolerance_deg),
            "matches_catalog": bool(self.matches_catalog),
            "is_conclusive": bool(self.is_conclusive),
            "statement_text": self.statement_text(),
            "plane_statements": _statements(self.plane_statements),
            "direction_statements": _statements(self.direction_statements),
        }


def _require_paired_phases(
    parent_orientations: OrientationSet,
    child_orientations: OrientationSet,
    *,
    max_statements: int,
) -> tuple[Phase, Phase]:
    """Equal, non-empty sets in one specimen frame, both with a phase; the two phases."""

    if len(parent_orientations) != len(child_orientations):
        raise ValueError(
            "parent_orientations and child_orientations must be paired (equal length)."
        )
    if len(parent_orientations) == 0:
        raise ValueError("characterize_orientation_relationship requires at least one pair.")
    if parent_orientations.specimen_frame != child_orientations.specimen_frame:
        raise ValueError("Parent and child orientations must share a specimen frame.")
    parent_phase = parent_orientations.phase
    child_phase = child_orientations.phase
    if parent_phase is None or child_phase is None:
        raise ValueError(
            "characterize_orientation_relationship requires both orientation sets to carry "
            "a phase; the relationship is defined between phases."
        )
    if max_statements < 1:
        raise ValueError("max_statements must be at least 1.")
    return parent_phase, child_phase


def _require_or_tolerances(catalog_tolerance_deg: float, parallelism_tolerance_deg: float) -> None:
    """Both angular tolerances are finite and non-negative."""

    for label, tolerance in (
        ("catalog_tolerance_deg", catalog_tolerance_deg),
        ("parallelism_tolerance_deg", parallelism_tolerance_deg),
    ):
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(f"{label} must be finite and non-negative.")


def _candidate_relationships(
    catalog: OrientationRelationshipCatalog | Sequence[OrientationRelationship] | None,
    parent_phase: Phase,
    child_phase: Phase,
    provenance: ProvenanceRecord | None,
) -> tuple[OrientationRelationship, ...]:
    """The relationships to compare against: the given catalog, or the default for the phases."""

    from pytex.core.parent_reconstruction import (
        OrientationRelationshipCatalog as _Catalog,
    )
    from pytex.core.parent_reconstruction import (
        default_relationship_catalog,
    )

    if catalog is None:
        resolved_catalog = default_relationship_catalog(
            parent_phase=parent_phase, child_phase=child_phase, provenance=provenance
        )
        return () if resolved_catalog is None else resolved_catalog.relationships
    if isinstance(catalog, _Catalog):
        return catalog.relationships
    return tuple(catalog)


def _require_candidates_match(
    candidates: tuple[OrientationRelationship, ...],
    nominal: OrientationRelationship | None,
    parent_phase: Phase,
    child_phase: Phase,
) -> None:
    """Every catalog relationship, and the nominal one, joins the measured parent and child."""

    for candidate in (*candidates, *((nominal,) if nominal is not None else ())):
        if not phases_semantically_match(parent_phase, candidate.parent_phase) or not (
            phases_semantically_match(child_phase, candidate.child_phase)
        ):
            raise ValueError("Catalog and nominal relationships must match the measured phases.")


def _catalog_verdict(
    candidates: tuple[OrientationRelationship, ...],
    deviations: np.ndarray,
    catalog_tolerance_deg: float,
) -> tuple[str | None, float, float, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """The nearest catalog relationship: name, deviation, margin, and its defining families.

    The families (parent planes and directions) are returned only when the nearest relationship
    lies within ``catalog_tolerance_deg``; with no catalog the name is ``None`` and the deviation
    and margin are infinite.
    """

    if not deviations.size:
        return None, float("inf"), float("inf"), (), ()
    preferred_planes: tuple[np.ndarray, ...] = ()
    preferred_directions: tuple[np.ndarray, ...] = ()
    order = np.argsort(deviations)
    winner = candidates[int(order[0])]
    best_deviation = float(deviations[int(order[0])])
    margin = (
        float(deviations[int(order[1])] - deviations[int(order[0])])
        if deviations.size > 1
        else float("inf")
    )
    # The winning relationship already knows which families define it, so
    # its own statement is reported rather than an arbitrary equally-exact
    # low-index alternative. The deviations then verify the statement
    # against the *fitted* rotation instead of asserting it.
    if best_deviation <= catalog_tolerance_deg:
        preferred_planes = tuple(
            np.asarray(pair[0].miller.indices, dtype=np.int64)
            for pair in winner.parallel_planes
        )
        preferred_directions = tuple(
            np.rint(np.asarray(pair[0].coordinates, dtype=np.float64)).astype(np.int64)
            for pair in winner.parallel_directions
        )
    return winner.name, best_deviation, margin, preferred_planes, preferred_directions


def characterize_orientation_relationship(
    parent_orientations: OrientationSet,
    child_orientations: OrientationSet,
    *,
    catalog: OrientationRelationshipCatalog | Sequence[OrientationRelationship] | None = None,
    nominal: OrientationRelationship | None = None,
    catalog_tolerance_deg: float = DEFAULT_OR_TOLERANCE_DEG,
    parallelism_tolerance_deg: float = DEFAULT_OR_TOLERANCE_DEG,
    max_index: int = 3,
    max_statements: int = 4,
    max_iterations: int = 20,
    convergence_tol_deg: float = 1e-8,
    provenance: ProvenanceRecord | None = None,
    pair_weights: ArrayLike | None = None,
) -> ORCharacterizationReport:
    """Determine the orientation relationship shown by measured orientation pairs.

    Purpose: answers "I measured a parent grain and one or more child grains by
    EBSD — what is the orientation relationship?" in one call, and answers it
    the way the question is meant: not only as a rotation, but as a named
    relationship with an honest confidence verdict and the parallel planes and
    directions that define it.

    When to use: on paired parent/child grain-mean orientations from an EBSD map
    of a partially transformed microstructure (retained austenite plus
    martensite, retained beta plus alpha, a precipitate and its matrix). When no
    parent phase survives, use
    `pytex.experimental.identify_orientation_relationship` instead, which works
    from child-child boundary misorientations alone.

    Algorithm: each pair contributes the measured rotation ``V_i = C_i^T P_i``.
    Without a nominal relationship the starting estimate comes from the data
    itself — the first positive-weight ``V_i`` is reduced to its minimum-angle
    representative in the double coset ``G_c V_i G_p``. The other pairs are
    aligned to this seed, avoiding inconsistent choices among tied minimum-angle
    representatives from different variants. The estimate is then
    refined by symmetry-aware rotation averaging (align each measurement to its
    nearest equivalent description, take the quaternion eigen-mean, iterate) —
    the same routine `fit_orientation_relationship` uses. Finally the fit is
    compared with each catalog relationship under both symmetry groups, and its
    parallelisms are extracted by `describe_orientation_relationship`.

    Inputs: paired ``OrientationSet`` objects of equal length sharing a specimen
    frame, one per phase. ``catalog`` accepts an ``OrientationRelationshipCatalog``
    or a tuple of relationships; when omitted, the standard catalog for the two
    crystal systems is used (see `pytex.core.parent_reconstruction.default_relationship_catalog`).
    ``nominal`` overrides the data-derived starting estimate. The two tolerances
    govern the named match and the parallelism search respectively.
    ``pair_weights`` contains one finite non-negative evidence weight per pair,
    with at least one positive value; omitted weights are equal. A zero weight
    excludes a pair from estimation but retains its residual in the report.
    Naming uses weighted scatter, and requires convergence. The ordinary mean
    and maximum still describe all supplied pairs. Weighting is not automatic
    outlier rejection and does not provide a confidence interval.

    Output: an `ORCharacterizationReport` — read its ``describe()``.

    Examples
    --------
    A parent and one child built through Kurdjumov-Sachs variant 1 are
    identified as Kurdjumov-Sachs at zero deviation, and the recovered statement
    is the defining one, ``{111} || {011}`` with ``<10-1> || <11-1>``.

    See also
    --------
    `fit_orientation_relationship` : the refinement step alone, given a nominal.
    `or_deviation` : how far measurements sit from a relationship already known.
    `describe_orientation_relationship` : the parallelism extraction alone.
    """

    parent_phase, child_phase = _require_paired_phases(
        parent_orientations, child_orientations, max_statements=max_statements
    )
    weights = _normalized_pair_weights(pair_weights, len(parent_orientations))
    _require_or_tolerances(catalog_tolerance_deg, parallelism_tolerance_deg)
    candidates = _candidate_relationships(catalog, parent_phase, child_phase, provenance)
    _require_candidates_match(candidates, nominal, parent_phase, child_phase)
    seed_relationship = nominal or OrientationRelationship(
        name="seed",
        parent_phase=parent_phase,
        child_phase=child_phase,
        parent_to_child_rotation=Rotation.identity(),
        provenance=provenance,
    )
    parent_operators, child_operators = _symmetry_operator_pair(seed_relationship)
    measured = _measured_parent_to_child(parent_orientations, child_orientations)
    seed = (
        nominal.parent_to_child_rotation.as_matrix()
        if nominal is not None
        else _double_coset_seed(
            measured[weights > 0.0],
            parent_operators=parent_operators, child_operators=child_operators
        )
    )
    estimate, residuals, iterations, converged = _fit_from_seed(
        measured,
        seed,
        parent_operators=parent_operators,
        child_operators=child_operators,
        max_iterations=max_iterations,
        convergence_tol_deg=convergence_tol_deg,
        pair_weights=weights,
    )
    fitted = OrientationRelationship(
        name=f"{parent_phase.name}_to_{child_phase.name}_fitted",
        parent_phase=parent_phase,
        child_phase=child_phase,
        parent_to_child_rotation=Rotation.from_matrix(estimate).canonicalized(),
        provenance=provenance,
    )
    deviations = np.asarray(
        [
            _symmetry_reduced_angle_between_deg(
                estimate,
                candidate.parent_to_child_rotation.as_matrix(),
                child_operators=child_operators,
                parent_operators=parent_operators,
            )
            for candidate in candidates
        ],
        dtype=np.float64,
    )
    best_name, best_deviation, margin, preferred_planes, preferred_directions = (
        _catalog_verdict(candidates, deviations, catalog_tolerance_deg)
    )
    planes, directions = describe_orientation_relationship(
        fitted,
        tolerance_deg=parallelism_tolerance_deg,
        max_index=max_index,
        max_statements=max_statements,
        preferred_parent_planes=preferred_planes,
        preferred_parent_directions=preferred_directions,
    )
    return ORCharacterizationReport(
        relationship=fitted,
        pair_count=len(parent_orientations),
        residuals_deg=residuals,
        iterations=iterations,
        converged=converged,
        catalog_names=tuple(candidate.name for candidate in candidates),
        catalog_deviations_deg=deviations,
        best_catalog_name=best_name,
        best_catalog_deviation_deg=best_deviation,
        margin_deg=margin,
        catalog_tolerance_deg=float(catalog_tolerance_deg),
        plane_statements=planes,
        direction_statements=directions,
        provenance=provenance,
        pair_weights=weights,
    )


def orientation_relationship_from_euler(
    parent_euler_deg: ArrayLike,
    child_euler_deg: ArrayLike,
    *,
    parent_phase: Phase,
    child_phase: Phase,
    specimen_frame: ReferenceFrame | None = None,
    convention: str = "bunge",
    catalog: OrientationRelationshipCatalog | Sequence[OrientationRelationship] | None = None,
    nominal: OrientationRelationship | None = None,
    catalog_tolerance_deg: float = DEFAULT_OR_TOLERANCE_DEG,
    parallelism_tolerance_deg: float = DEFAULT_OR_TOLERANCE_DEG,
    max_index: int = 3,
    max_statements: int = 4,
    provenance: ProvenanceRecord | None = None,
    pair_weights: ArrayLike | None = None,
) -> ORCharacterizationReport:
    """Determine the OR directly from measured Euler angle triples.

    Purpose: the ergonomic entry point for the common case where the
    measurements are two columns of Euler angles exported from an EBSD system,
    not `OrientationSet` objects. It builds the orientation sets in the given
    convention and defers entirely to `characterize_orientation_relationship`,
    whose options it mirrors.

    Inputs: ``(n, 3)`` parent and child Euler angle arrays **in degrees**, one
    row per parent/child pair and in matching row order; the two phases; and
    optionally the specimen frame the angles refer to (the shared standard
    specimen frame by default) and the Euler ``convention`` (Bunge ZXZ by
    default). The remaining keywords are those of
    `characterize_orientation_relationship`.

    Output: an `ORCharacterizationReport` — read its ``describe()``.
    """

    from pytex.core.frame_catalog import specimen_frame as standard_specimen_frame

    frame = standard_specimen_frame() if specimen_frame is None else specimen_frame
    parent_angles = np.asarray(parent_euler_deg, dtype=np.float64).reshape(-1, 3)
    child_angles = np.asarray(child_euler_deg, dtype=np.float64).reshape(-1, 3)
    parents = OrientationSet.from_euler_angles(
        parent_angles, specimen_frame=frame, phase=parent_phase, convention=convention
    )
    children = OrientationSet.from_euler_angles(
        child_angles, specimen_frame=frame, phase=child_phase, convention=convention
    )
    return characterize_orientation_relationship(
        parents,
        children,
        catalog=catalog,
        nominal=nominal,
        catalog_tolerance_deg=catalog_tolerance_deg,
        parallelism_tolerance_deg=parallelism_tolerance_deg,
        max_index=max_index,
        max_statements=max_statements,
        provenance=provenance,
        pair_weights=pair_weights,
    )
