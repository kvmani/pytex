"""The orientation-relationship model: relationships, variants and transformation records.

Private part of :mod:`pytex.core.transformation`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard
    # parent_reconstruction imports this module, so the catalog type is
    # available for annotations only; the runtime import is local to the one
    # function that needs it.
    pass

from pytex.core._angles import rotation_angle_from_matrix_rad
from pytex.core._arrays import as_int_array
from pytex.core._or_indices import (
    _CORRESPONDENCE_DENOMINATORS,
    _CORRESPONDENCE_DETERMINANT_TOLERANCE,
    _CORRESPONDENCE_REFINEMENT_MARGIN,
    _VARIANT_MERGE_TOLERANCE_DEG,
    DEFAULT_RATIONALIZATION_MAX_INDEX,
    DirectionCorrespondence,
    PlaneCorrespondence,
    _coerce_parallel_direction,
    _crystal_direction,
    _index_correspondence,
    _index_tuple,
    _miller_index,
    _require_cubic_phase_for_bain,
    _require_proper_point_group,
)
from pytex.core._orientation_inputs import _plane_direction_rotation_matrices
from pytex.core.batches import VectorSet
from pytex.core.frames import ReferenceFrame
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
from pytex.core.orientation import Misorientation, Orientation, OrientationSet, Rotation
from pytex.core.provenance import ProvenanceRecord


def _supplied_correspondence(
    correspondence: ArrayLike, exact: np.ndarray
) -> tuple[np.ndarray, int, float]:
    """A literature lattice correspondence: checked, its denominator, and its largest misfit.

    The denominator is 2 when the matrix is half-integer and not integer (a shuffle carrying half
    a cell), else 1; the misfit is the largest component difference from ``exact``.
    """

    supplied = np.asarray(correspondence, dtype=np.float64)
    if supplied.shape != (3, 3):
        raise ValueError("correspondence must have shape (3, 3).")
    if np.isclose(float(np.linalg.det(supplied)), 0.0, atol=1e-12):
        raise ValueError("The supplied lattice correspondence is singular.")
    component_error = float(np.max(np.abs(exact - supplied)))
    is_integer = np.allclose(supplied, np.rint(supplied), atol=1e-9)
    doubled = supplied * 2.0
    is_half_integer = np.allclose(doubled, np.rint(doubled), atol=1e-9)
    denominator = 2 if is_half_integer and not is_integer else 1
    return supplied, denominator, component_error


def _correspondence_candidates(exact: np.ndarray) -> list[tuple[float, int, np.ndarray]]:
    """``exact`` rounded on each bounded denominator, where the result is a whole-cell map.

    Each candidate is ``(largest misfit, denominator, matrix)``; a rounding whose determinant is
    zero or not a whole number is dropped.
    """

    candidates: list[tuple[float, int, np.ndarray]] = []
    for candidate_denominator in _CORRESPONDENCE_DENOMINATORS:
        scaled = np.rint(exact * candidate_denominator) / candidate_denominator
        determinant = float(np.linalg.det(scaled))
        whole = round(determinant)
        if whole == 0:
            continue
        if abs(determinant - whole) > _CORRESPONDENCE_DETERMINANT_TOLERANCE:
            continue
        candidates.append((float(np.max(np.abs(exact - scaled))), candidate_denominator, scaled))
    return candidates


def _searched_correspondence(exact: np.ndarray) -> tuple[np.ndarray, int, float]:
    """The lattice correspondence nearest ``exact``: matrix, denominator and largest misfit."""

    # Magnitudes matter for strain, so ray-based rationalization would be
    # wrong here: the correspondence is the nearest matrix over a bounded
    # denominator. Denominator 1 covers the cubic cases; 2 is needed when
    # a shuffle carries half a cell, as in Burgers bcc-to-hcp.
    # Three filters, because no single one is sufficient:
    #
    #   * the determinant must be a non-zero whole number — a lattice
    #     correspondence maps a cell onto a whole number of cells, so a
    #     candidate with det 1.5 is not one, however well its entries fit;
    #   * a finer denominator must fit substantially better, not merely
    #     better, or a large lattice contraction lets it win by a hair
    #     with a wrong determinant;
    #   * subject to that, take the coarsest grid, because an integer
    #     correspondence is the physically expected case.
    #
    # The reverse hcp-to-bcc relationship needs all three: its
    # denominator-1 rounding is invertible with integer determinant 2,
    # but fits so badly that using it reports a doubled cell and a
    # nonsensical +96% volume change.
    candidates = _correspondence_candidates(exact)
    if not candidates:
        raise ValueError(
            "No non-singular lattice correspondence was found with a denominator "
            f"in {_CORRESPONDENCE_DENOMINATORS}. Pass an explicit "
            "`correspondence=` matrix (child-basis coordinates of the images of "
            "the parent basis vectors) taken from the literature."
        )
    best_deviation = min(item[0] for item in candidates)
    acceptable = [
        item
        for item in candidates
        if item[0] <= best_deviation + _CORRESPONDENCE_REFINEMENT_MARGIN
    ]
    _, denominator, matrix = min(acceptable, key=lambda item: item[1])
    return matrix, denominator, float(np.max(np.abs(exact - matrix)))


@dataclass(frozen=True, slots=True)
class OrientationRelationship:
    """The fixed crystallographic relationship between a parent and a child phase.

    Purpose
    -------
    The flagship object of the transformation subsystem. A phase
    transformation does not produce arbitrary child orientations: the product
    lattice inherits a definite relationship to the parent, stated in the
    literature as a pair of parallelisms — Kurdjumov-Sachs as
    ``(111)_gamma || (011)_alpha`` with ``[-101]_gamma || [-1-11]_alpha``.

    This type holds both the rotation that statement implies *and* the
    statement itself, so reports can restate the relationship in the terms it
    was defined by rather than only as an angle.

    Attributes
    ----------
    name : str
        Non-empty identifier, carried into every derived report.
    parent_phase, child_phase : Phase
        Must be semantically distinct; a relationship between a phase and
        itself is rejected.
    parent_to_child_rotation : Rotation
        The rotation taking parent crystal axes to child crystal axes.
    parallel_directions : tuple of (CrystalDirection, CrystalDirection)
        The direction parallelisms defining the relationship, as typed pairs
        so phase and basis meaning are not lost.
    parallel_planes : tuple of (CrystalPlane, CrystalPlane)
        The plane parallelisms.
    provenance : ProvenanceRecord, optional

    Notes
    -----
    Because both phases carry symmetry, one relationship generates a family
    of symmetry-equivalent :class:`TransformationVariant` realizations — 24
    for Kurdjumov-Sachs, 12 for Nishiyama-Wassermann.
    """

    name: str
    parent_phase: Phase
    child_phase: Phase
    parent_to_child_rotation: Rotation
    parallel_directions: tuple[tuple[CrystalDirection, CrystalDirection], ...] = ()
    parallel_planes: tuple[tuple[CrystalPlane, CrystalPlane], ...] = ()
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("OrientationRelationship.name must be non-empty.")
        if phases_semantically_match(self.parent_phase, self.child_phase):
            raise ValueError("OrientationRelationship requires distinct parent and child phases.")
        direction_pairs: list[tuple[CrystalDirection, CrystalDirection]] = []
        for parent_direction, child_direction in self.parallel_directions:
            direction_pairs.append(
                (
                    _coerce_parallel_direction(
                        parent_direction, phase=self.parent_phase, role="parent"
                    ),
                    _coerce_parallel_direction(
                        child_direction, phase=self.child_phase, role="child"
                    ),
                )
            )
        plane_pairs: list[tuple[CrystalPlane, CrystalPlane]] = []
        for parent_plane, child_plane in self.parallel_planes:
            if not phases_semantically_match(parent_plane.phase, self.parent_phase):
                raise ValueError(
                    "OrientationRelationship parallel parent planes must belong to parent_phase."
                )
            if not phases_semantically_match(child_plane.phase, self.child_phase):
                raise ValueError(
                    "OrientationRelationship parallel child planes must belong to child_phase."
                )
            plane_pairs.append((parent_plane, child_plane))
        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "parallel_directions", tuple(direction_pairs))
        object.__setattr__(self, "parallel_planes", tuple(plane_pairs))

    @property
    def parent_crystal_frame(self) -> ReferenceFrame:
        """Crystal-domain reference frame of the parent phase.
        """

        return self.parent_phase.crystal_frame

    @property
    def child_crystal_frame(self) -> ReferenceFrame:
        """Crystal-domain reference frame of the child (product) phase.
        """

        return self.child_phase.crystal_frame

    @classmethod
    def from_parallel_plane_direction(
        cls,
        *,
        name: str,
        parent_plane: CrystalPlane,
        child_plane: CrystalPlane,
        parent_direction: CrystalDirection,
        child_direction: CrystalDirection,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Build an orientation relationship from the parallelisms that define it.

        Purpose
        -------
        The literature states an OR as a pair of parallelisms — Kurdjumov-Sachs
        as ``(111)_gamma || (011)_alpha`` with ``[-101]_gamma || [-1-11]_alpha``.
        This constructor turns that statement directly into the rotation it
        implies, so a published OR can be reproduced without composing rotations
        by hand.

        Parameters
        ----------
        name : str
            Identifier carried into reports and figures.
        parent_plane, child_plane : CrystalPlane
            The planes made parallel; the child normal is brought onto the
            parent normal.
        parent_direction, child_direction : CrystalDirection
            The in-plane directions made parallel, fixing the remaining
            rotation about the common normal. They need not be exactly
            perpendicular to their plane normals; the normal component is
            removed, so a slightly inconsistent literature statement still
            yields a proper rotation.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        OrientationRelationship
            Carrying both phases, the rotation, and the defining parallelisms —
            which are kept so that reports can restate the OR in the terms it
            was defined by.
        """

        if not phases_semantically_match(parent_plane.phase, parent_direction.phase):
            raise ValueError("parent_plane.phase must match parent_direction.phase.")
        if not phases_semantically_match(child_plane.phase, child_direction.phase):
            raise ValueError("child_plane.phase must match child_direction.phase.")
        matrices = _plane_direction_rotation_matrices(
            crystal_normals=parent_plane.normal[None, :],
            crystal_directions=parent_direction.unit_vector[None, :],
            specimen_normals=child_plane.normal[None, :],
            specimen_directions=child_direction.unit_vector[None, :],
        )
        return cls(
            name=name,
            parent_phase=parent_plane.phase,
            child_phase=child_plane.phase,
            parent_to_child_rotation=Rotation.from_matrix(matrices[0]),
            parallel_directions=((parent_direction, child_direction),),
            parallel_planes=((parent_plane, child_plane),),
            provenance=provenance,
        )

    @classmethod
    def from_bain_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "bain",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """The Bain orientation relationship between two cubic phases.

        Purpose
        -------
        The Bain correspondence is the minimum-strain lattice correspondence for
        the FCC-to-BCC transformation: ``{100}`` planes and ``<100>`` directions
        of the two lattices are held parallel. It is the reference against which
        Kurdjumov-Sachs and Nishiyama-Wassermann are usually described, and the
        starting point for phenomenological martensite theory.

        Both phases must be cubic; this is checked rather than assumed.
        """

        _require_cubic_phase_for_bain(parent_phase, role="parent")
        _require_cubic_phase_for_bain(child_phase, role="child")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(
                _miller_index((0, 0, 1), phase=parent_phase),
                phase=parent_phase,
            ),
            child_plane=CrystalPlane(
                _miller_index((0, 0, 1), phase=child_phase),
                phase=child_phase,
            ),
            parent_direction=_crystal_direction((1.0, 1.0, 0.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 0.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_cube_on_cube_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "cube_on_cube",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Cube-on-cube OR: (001)_p || (001)_c, [100]_p || [100]_c.

        Purpose
        -------
        The parallel-axes relationship: the two cubic lattices share all three
        crystal axes, so the parent-to-child rotation is the identity. It is the
        relationship of a coherent cubic precipitate grown on a cubic matrix --
        gamma-prime in a nickel superalloy, TiN or NbC in ferrite, an epitaxial
        cubic film on a cubic substrate -- and the baseline every other cubic
        pairing is a departure from.

        It is also the degenerate case worth having explicitly: one variant, no
        misorientation, and a composite diffraction pattern in which every child
        reflection lies on a parent reciprocal-lattice row. A superlattice
        reflection in such a pattern therefore comes from the child's *motif*,
        not from any rotation, which is exactly the reading the identity
        rotation makes available.

        Both phases must be cubic (proper point group 432); this is checked
        rather than assumed, because "cube on cube" says nothing about two
        lattices that have no cube to share.
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Cube-on-cube"
        )
        _require_proper_point_group(child_phase, "432", role="child", relationship="Cube-on-cube")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(
                _miller_index((0, 0, 1), phase=parent_phase), phase=parent_phase
            ),
            child_plane=CrystalPlane(
                _miller_index((0, 0, 1), phase=child_phase), phase=child_phase
            ),
            parent_direction=_crystal_direction((1.0, 0.0, 0.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 0.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_fcc_twin_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "fcc_twin",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Coherent FCC twin: (111)_p || (111)_c, [1-10]_p || [-110]_c.

        Purpose
        -------
        The annealing- and deformation-twin relationship of face-centred cubic
        metals, stated as the parallelism it is defined by rather than as the
        angle it comes out as. The statement is the 180 degree rotation about
        the ``<111>`` twin-plane normal -- equivalently, the mirror in the
        composition plane followed by inversion, which is the proper rotation a
        centrosymmetric lattice cannot tell from the mirror.

        Under cubic symmetry that 180 degree rotation reduces to the familiar
        **60 degrees about <111>**, the Sigma 3 coincidence-site boundary, and
        :meth:`misorientation` reports it that way. Four ``{111}`` planes give
        **four variants**, one twin orientation per close-packed plane of the
        parent.

        Why parent and child are two phases
        -----------------------------------
        A twin is not a second material: matrix and twin have the same lattice
        and the same point group. This type requires distinct phases -- an OR
        between a phase and itself is rejected at construction -- so a twin is
        expressed as two phase *objects* differing in name alone, e.g.
        ``Phase("nickel", ...)`` and ``Phase("nickel (twin)", ...)``. That is
        not a workaround: the twin is a distinct orientation domain, it is what
        an EBSD map segments it as, and naming it separately is what lets every
        variant, boundary and composite-diffraction report say which domain a
        quantity belongs to.

        Both phases must be cubic (proper point group 432). The relationship is
        stated for face-centred cubic because that is the structure whose
        stacking makes ``{111}`` the coherent twin plane; the rotation itself is
        a property of the cubic point group, so it applies unchanged to any
        cubic pair whose twin plane is ``{111}``.
        """

        _require_proper_point_group(parent_phase, "432", role="parent", relationship="FCC twin")
        _require_proper_point_group(child_phase, "432", role="child", relationship="FCC twin")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(
                _miller_index((1, 1, 1), phase=parent_phase), phase=parent_phase
            ),
            child_plane=CrystalPlane(
                _miller_index((1, 1, 1), phase=child_phase), phase=child_phase
            ),
            parent_direction=_crystal_direction((1.0, -1.0, 0.0), phase=parent_phase),
            child_direction=_crystal_direction((-1.0, 1.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_nishiyama_wassermann_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "nishiyama_wassermann",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """The Nishiyama-Wassermann orientation relationship between cubic phases.

        Purpose
        -------
        The NW relationship holds ``{111}_fcc || {110}_bcc`` with
        ``<-1-12>_fcc || <-110>_bcc``, and generates 12 variants where
        Kurdjumov-Sachs generates 24. NW and KS differ by only about 5.26
        degrees, which is why distinguishing them from measured data needs the
        residual statistics that
        :func:`characterize_orientation_relationship` reports.

        Both phases must be cubic; this is checked rather than assumed.
        """

        _require_cubic_phase_for_bain(parent_phase, role="parent")
        _require_cubic_phase_for_bain(child_phase, role="child")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(
                _miller_index((1, 1, 1), phase=parent_phase),
                phase=parent_phase,
            ),
            child_plane=CrystalPlane(
                _miller_index((0, 1, 1), phase=child_phase),
                phase=child_phase,
            ),
            parent_direction=_crystal_direction((1.0, -1.0, 0.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 0.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_kurdjumov_sachs_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "kurdjumov_sachs",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Kurdjumov-Sachs OR: {111}_p || {011}_c, <-101>_p || <-1-11>_c.

        The classic fcc->bcc martensite relationship (24 variants). The
        representative pairing matches the Morito et al. V1 convention.
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Kurdjumov-Sachs"
        )
        _require_proper_point_group(
            child_phase, "432", role="child", relationship="Kurdjumov-Sachs"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((1, 1, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((0, 1, 1), phase=child_phase),
                                     phase=child_phase),
            parent_direction=_crystal_direction((-1.0, 0.0, 1.0), phase=parent_phase),
            child_direction=_crystal_direction((-1.0, -1.0, 1.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_greninger_troiano_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "greninger_troiano",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Greninger-Troiano OR: {111}_p || {011}_c, <5 12 17>_p || <7 17 17>_c.

        Sits between Kurdjumov-Sachs and Nishiyama-Wassermann: the
        representative below is 2.40 deg from KS and 2.86 deg from NW (the
        sign assignment was selected numerically so the pairing lands on the
        published GT orbit rather than a symmetry-inequivalent sibling).
        24 variants.
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Greninger-Troiano"
        )
        _require_proper_point_group(
            child_phase, "432", role="child", relationship="Greninger-Troiano"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((1, 1, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((0, 1, 1), phase=child_phase),
                                     phase=child_phase),
            parent_direction=_crystal_direction((-17.0, 5.0, 12.0), phase=parent_phase),
            child_direction=_crystal_direction((-7.0, 17.0, -17.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_pitsch_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "pitsch",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Pitsch OR: {001}_p || {-101}_c, <110>_p || <111>_c.

        The thin-film fcc->bcc relationship (12 variants); its representative
        lies 5.26 deg from Kurdjumov-Sachs, mirroring the KS-NW separation.
        """

        _require_proper_point_group(parent_phase, "432", role="parent", relationship="Pitsch")
        _require_proper_point_group(child_phase, "432", role="child", relationship="Pitsch")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((0, 0, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((-1, 0, 1), phase=child_phase),
                                     phase=child_phase),
            parent_direction=_crystal_direction((1.0, 1.0, 0.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 1.0, 1.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_shoji_nishiyama_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "shoji_nishiyama",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Shoji-Nishiyama OR: {111}_fcc || (0001)_hcp, <-110>_fcc || <11-20>_hcp.

        The fcc->hcp epsilon-martensite relationship (austenite to
        epsilon in high-Mn steels and Co; 4 variants, one per {111}
        close-packed parent plane). The parent must be cubic (proper group
        432) and the child hexagonal (proper group 622).
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Shoji-Nishiyama"
        )
        _require_proper_point_group(
            child_phase, "622", role="child", relationship="Shoji-Nishiyama"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((1, 1, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane.from_miller_bravais((0, 0, 0, 1), phase=child_phase),
            parent_direction=_crystal_direction((-1.0, 1.0, 0.0), phase=parent_phase),
            child_direction=CrystalDirection.from_miller_bravais(
                (1, 1, -2, 0), phase=child_phase
            ),
            provenance=provenance,
        )

    @classmethod
    def from_burgers_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "burgers",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Burgers OR: {110}_bcc || (0001)_hcp, <-111>_bcc || <11-20>_hcp.

        The bcc->hcp transformation relationship (beta->alpha titanium,
        zirconium; 12 variants). The parent must be cubic (proper group 432)
        and the child hexagonal (proper group 622).
        """

        _require_proper_point_group(parent_phase, "432", role="parent", relationship="Burgers")
        _require_proper_point_group(child_phase, "622", role="child", relationship="Burgers")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((1, 1, 0), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane.from_miller_bravais((0, 0, 0, 1), phase=child_phase),
            parent_direction=_crystal_direction((-1.0, 1.0, 1.0), phase=parent_phase),
            child_direction=CrystalDirection.from_miller_bravais(
                (1, 1, -2, 0), phase=child_phase
            ),
            provenance=provenance,
        )

    @classmethod
    def from_pitsch_schrader_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "pitsch_schrader",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Pitsch-Schrader OR: (0001)_hcp || {110}_bcc, <11-20>_hcp || <001>_bcc.

        The hcp->bcc relationship of the ferrite/alpha systems (3 distinct
        variants from one hexagonal parent); its representative sits 5.26 deg
        from the inverse Burgers relationship — the hexagonal analogue of the
        KS-Pitsch separation. The parent must be hexagonal (proper group 622)
        and the child cubic (proper group 432).
        """

        _require_proper_point_group(
            parent_phase, "622", role="parent", relationship="Pitsch-Schrader"
        )
        _require_proper_point_group(
            child_phase, "432", role="child", relationship="Pitsch-Schrader"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane.from_miller_bravais((0, 0, 0, 1), phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((1, 1, 0), phase=child_phase),
                                     phase=child_phase),
            parent_direction=CrystalDirection.from_miller_bravais(
                (1, 1, -2, 0), phase=parent_phase
            ),
            child_direction=_crystal_direction((0.0, 0.0, 1.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_potter_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "potter",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Potter OR: {10-11}_hcp || {110}_bcc, <11-20>_hcp || <111>_bcc.

        The hcp->bcc precipitate/matrix relationship of Potter (V2N/V3N
        nitrides in alpha-vanadium; J. Less-Common Metals 31 (1973) 299).
        The close-packed directions coincide exactly as in the Burgers
        relationship, but the exact plane parallelism is carried by the
        pyramidal {10-11} plane against a cubic {110} plane; the basal plane
        is left a small, c/a-dependent rotation (~2 deg for typical metal
        ratios) from its Burgers {110} partner about the shared close-packed
        direction. The parent must be hexagonal (proper group 622) and the
        child cubic (proper group 432).
        """

        _require_proper_point_group(parent_phase, "622", role="parent", relationship="Potter")
        _require_proper_point_group(child_phase, "432", role="child", relationship="Potter")
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane.from_miller_bravais((0, 1, -1, 1), phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((1, 1, 0), phase=child_phase),
                                     phase=child_phase),
            parent_direction=CrystalDirection.from_miller_bravais(
                (2, -1, -1, 0), phase=parent_phase
            ),
            child_direction=_crystal_direction((1.0, -1.0, 1.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_bagaryatsky_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "bagaryatsky",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Bagaryatsky OR: (0-11)_bcc || (001)_cem, [1-1-1]_bcc || [100]_cem.

        The classical ferrite->cementite tempering/pearlite relationship
        (Bagaryatskii 1950), stated in the Pnma cementite setting
        (b > a > c; Lipson-Petch axes): [100]_theta || [1-1-1]_alpha,
        [010]_theta || [211]_alpha, [001]_theta || [0-11]_alpha. The parent
        must be cubic (proper group 432) and the child orthorhombic (proper
        group 222). Precise measurements suggest observed orientations are
        actually Isaichev (see ``from_isaichev_correspondence``), a ~3.8 deg
        rotation about the cementite a-axis.
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Bagaryatsky"
        )
        _require_proper_point_group(
            child_phase, "222", role="child", relationship="Bagaryatsky"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((0, -1, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((0, 0, 1), phase=child_phase),
                                     phase=child_phase),
            parent_direction=_crystal_direction((1.0, -1.0, -1.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 0.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    @classmethod
    def from_isaichev_correspondence(
        cls,
        *,
        parent_phase: Phase,
        child_phase: Phase,
        name: str = "isaichev",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationRelationship:
        """Isaichev OR: (101)_bcc || (031)_cem, [1-1-1]_bcc || [100]_cem.

        The ferrite->cementite relationship of Isaichev (1947), stated in the
        Pnma cementite setting (b > a > c): it shares the Bagaryatsky
        close-packed direction pairing [100]_theta || [1-1-1]_alpha but pins
        the (031)_theta || (101)_alpha plane parallelism instead, a rotation
        of Bagaryatsky about the cementite a-axis whose magnitude depends on
        the cementite axial ratios (~3.6-3.8 deg for literature lattice
        parameters). Precise diffraction work identifies Isaichev, not
        Bagaryatsky, on tempered martensite. The parent must be cubic (proper
        group 432) and the child orthorhombic (proper group 222).
        """

        _require_proper_point_group(
            parent_phase, "432", role="parent", relationship="Isaichev"
        )
        _require_proper_point_group(
            child_phase, "222", role="child", relationship="Isaichev"
        )
        return cls.from_parallel_plane_direction(
            name=name,
            parent_plane=CrystalPlane(_miller_index((1, 0, 1), phase=parent_phase),
                                      phase=parent_phase),
            child_plane=CrystalPlane(_miller_index((0, 3, 1), phase=child_phase),
                                     phase=child_phase),
            parent_direction=_crystal_direction((1.0, -1.0, -1.0), phase=parent_phase),
            child_direction=_crystal_direction((1.0, 0.0, 0.0), phase=child_phase),
            provenance=provenance,
        )

    def map_parent_vector_to_child(self, vector: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Map a parent-crystal vector into the child crystal frame.

        Applies the parent-to-child rotation. A ``VectorSet`` must carry the
        parent crystal frame — checked, not assumed — and is returned re-framed
        to the child crystal frame.

        This maps *Cartesian directions*. To answer the index question — which
        child ``(hkl)`` or ``[uvw]`` corresponds to a given parent one — use
        the correspondence surfaces, which additionally rationalize to
        low-integer indices and report the angular residual.
        """

        if isinstance(vector, VectorSet):
            if vector.reference_frame != self.parent_crystal_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match OrientationRelationship.parent_phase."
                )
            matrix = self.parent_to_child_rotation.as_matrix()
            return VectorSet(
                values=vector.values @ matrix.T,
                reference_frame=self.child_crystal_frame,
                provenance=vector.provenance,
            )
        return self.parent_to_child_rotation.apply(vector)

    def map_child_vector_to_parent(self, vector: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Map a child-crystal vector into the parent crystal frame.

        The inverse of :meth:`map_parent_vector_to_child`, with the same frame
        checking and the same Cartesian-direction caveat.
        """

        inverse = self.parent_to_child_rotation.inverse()
        if isinstance(vector, VectorSet):
            if vector.reference_frame != self.child_crystal_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match OrientationRelationship.child_phase."
                )
            matrix = inverse.as_matrix()
            return VectorSet(
                values=vector.values @ matrix.T,
                reference_frame=self.parent_crystal_frame,
                provenance=vector.provenance,
            )
        return inverse.apply(vector)

    def _resolve_variant_rotation(
        self, variant: TransformationVariant | None
    ) -> tuple[np.ndarray, int | None]:
        if variant is None:
            return self.parent_to_child_rotation.as_matrix(), None
        relationship = variant.orientation_relationship
        if relationship is not self and not (
            relationship.name == self.name
            and phases_semantically_match(relationship.parent_phase, self.parent_phase)
            and phases_semantically_match(relationship.child_phase, self.child_phase)
        ):
            raise ValueError(
                "variant must belong to this OrientationRelationship "
                "(same name, parent phase, and child phase)."
            )
        return variant.parent_to_child_rotation.as_matrix(), variant.variant_index

    def correspondence_direct(
        self, *, variant: TransformationVariant | None = None
    ) -> np.ndarray:
        """Direction-index correspondence matrix (parent ``[uvw]`` to child ``[uvw]``).

        Purpose: the linear map that carries direct-basis direction components
        across the relationship: ``u_child = M @ u_parent`` with
        ``M = A_child^-1 R A_parent`` built from the phases' direct structure
        matrices and the (variant) parent-to-child rotation. It is generally
        not a rotation matrix and generally irrational; use
        ``map_direction_to_child`` for rationalized indices with residuals.

        Inputs: optionally a ``TransformationVariant`` of this relationship.

        Output: a read-only ``(3, 3)`` float matrix.
        """

        rotation, _ = self._resolve_variant_rotation(variant)
        parent_basis = self.parent_phase.lattice.direct_basis().matrix
        child_basis = self.child_phase.lattice.direct_basis().matrix
        matrix = np.linalg.solve(child_basis, rotation @ parent_basis)
        matrix = np.ascontiguousarray(matrix)
        matrix.setflags(write=False)
        return matrix

    def correspondence_reciprocal(
        self, *, variant: TransformationVariant | None = None
    ) -> np.ndarray:
        """Plane-index correspondence matrix (parent ``(hkl)`` to child ``(hkl)``).

        Purpose: the linear map that carries reciprocal-basis plane components
        across the relationship: ``h_child = M* @ h_parent`` with
        ``M* = B_child^-1 R B_parent`` built from the reciprocal structure
        matrices. It equals the inverse-transpose of
        ``correspondence_direct``, which preserves the zone law
        ``h . u`` across the mapping.

        Inputs: optionally a ``TransformationVariant`` of this relationship.

        Output: a read-only ``(3, 3)`` float matrix.
        """

        rotation, _ = self._resolve_variant_rotation(variant)
        parent_basis = self.parent_phase.lattice.reciprocal_basis().matrix
        child_basis = self.child_phase.lattice.reciprocal_basis().matrix
        matrix = np.linalg.solve(child_basis, rotation @ parent_basis)
        matrix = np.ascontiguousarray(matrix)
        matrix.setflags(write=False)
        return matrix

    def map_direction_to_child(
        self,
        direction: CrystalDirection,
        *,
        variant: TransformationVariant | None = None,
        max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    ) -> DirectionCorrespondence:
        """Map a parent crystal direction to its child-phase counterpart.

        Purpose: answers "which child ``[uvw]`` corresponds to this parent
        direction" for the relationship (or one of its variants), returning
        the exact (irrational) child components, the nearest primitive integer
        indices within ``max_index``, and the angular residual between them.

        Inputs: a ``CrystalDirection`` belonging to the parent phase;
        optionally a variant and the rationalization index bound.

        Output: a ``DirectionCorrespondence``.
        """

        if not phases_semantically_match(direction.phase, self.parent_phase):
            raise ValueError("direction.phase must match the relationship parent phase.")
        rotation, variant_index = self._resolve_variant_rotation(variant)
        return self._map_direction(
            direction,
            rotation=rotation,
            source_phase=self.parent_phase,
            target_phase=self.child_phase,
            max_index=max_index,
            variant_index=variant_index,
        )

    def map_direction_to_parent(
        self,
        direction: CrystalDirection,
        *,
        variant: TransformationVariant | None = None,
        max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    ) -> DirectionCorrespondence:
        """Map a child crystal direction back to its parent-phase counterpart.

        The inverse of ``map_direction_to_child``: use it to interpret
        product-phase measurements against parent-frame stereography.
        """

        if not phases_semantically_match(direction.phase, self.child_phase):
            raise ValueError("direction.phase must match the relationship child phase.")
        rotation, variant_index = self._resolve_variant_rotation(variant)
        return self._map_direction(
            direction,
            rotation=rotation.T,
            source_phase=self.child_phase,
            target_phase=self.parent_phase,
            max_index=max_index,
            variant_index=variant_index,
        )

    def _map_direction(
        self,
        direction: CrystalDirection,
        *,
        rotation: np.ndarray,
        source_phase: Phase,
        target_phase: Phase,
        max_index: int,
        variant_index: int | None,
    ) -> DirectionCorrespondence:
        exact, rational, residual_deg = _index_correspondence(
            direction.coordinates,
            rotation=rotation,
            source_basis=source_phase.lattice.direct_basis().matrix,
            target_basis=target_phase.lattice.direct_basis().matrix,
            max_index=max_index,
        )
        return DirectionCorrespondence(
            source=direction,
            target=CrystalDirection(rational.astype(np.float64), phase=target_phase),
            target_exact_coordinates=exact,
            rational_indices=rational,
            angular_residual_deg=residual_deg,
            variant_index=variant_index,
        )

    def map_plane_to_child(
        self,
        plane: CrystalPlane,
        *,
        variant: TransformationVariant | None = None,
        max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    ) -> PlaneCorrespondence:
        """Map a parent crystal plane to its child-phase counterpart.

        Purpose: answers "which child ``(hkl)`` corresponds to this parent
        plane" for the relationship (or one of its variants), returning the
        exact (irrational) child plane components, the nearest primitive
        integer Miller indices within ``max_index``, and the angular residual
        between the exact and rationalized plane normals.

        Inputs: a ``CrystalPlane`` belonging to the parent phase; optionally a
        variant and the rationalization index bound.

        Output: a ``PlaneCorrespondence``.
        """

        if not phases_semantically_match(plane.phase, self.parent_phase):
            raise ValueError("plane.phase must match the relationship parent phase.")
        rotation, variant_index = self._resolve_variant_rotation(variant)
        return self._map_plane(
            plane,
            rotation=rotation,
            source_phase=self.parent_phase,
            target_phase=self.child_phase,
            max_index=max_index,
            variant_index=variant_index,
        )

    def map_plane_to_parent(
        self,
        plane: CrystalPlane,
        *,
        variant: TransformationVariant | None = None,
        max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    ) -> PlaneCorrespondence:
        """Map a child crystal plane back to its parent-phase counterpart.

        The inverse of ``map_plane_to_child``: use it for habit-plane trace
        analysis and for reading product-phase diffraction against the parent.
        """

        if not phases_semantically_match(plane.phase, self.child_phase):
            raise ValueError("plane.phase must match the relationship child phase.")
        rotation, variant_index = self._resolve_variant_rotation(variant)
        return self._map_plane(
            plane,
            rotation=rotation.T,
            source_phase=self.child_phase,
            target_phase=self.parent_phase,
            max_index=max_index,
            variant_index=variant_index,
        )

    def _map_plane(
        self,
        plane: CrystalPlane,
        *,
        rotation: np.ndarray,
        source_phase: Phase,
        target_phase: Phase,
        max_index: int,
        variant_index: int | None,
    ) -> PlaneCorrespondence:
        exact, rational, residual_deg = _index_correspondence(
            plane.miller.indices.astype(np.float64),
            rotation=rotation,
            source_basis=source_phase.lattice.reciprocal_basis().matrix,
            target_basis=target_phase.lattice.reciprocal_basis().matrix,
            max_index=max_index,
        )
        return PlaneCorrespondence(
            source=plane,
            target=CrystalPlane(
                MillerIndex(rational, phase=target_phase), phase=target_phase
            ),
            target_exact_indices=exact,
            rational_indices=rational,
            angular_residual_deg=residual_deg,
            variant_index=variant_index,
        )

    def describe(self) -> str:
        """Convention-explicit prose summary of the relationship.

        States the parent/child phases and point groups, the defining
        parallelisms, the symmetry-reduced misorientation representative, and
        the distinct-variant count. Angles are in degrees; indices are in the
        respective crystal bases (three-index form).
        """

        parent_group = (
            self.parent_phase.symmetry.point_group
            if self.parent_phase.symmetry is not None
            else "1"
        )
        child_group = (
            self.child_phase.symmetry.point_group
            if self.child_phase.symmetry is not None
            else "1"
        )
        lines = [
            f"Orientation relationship '{self.name}': parent phase "
            f"'{self.parent_phase.name}' ({parent_group}) to child phase "
            f"'{self.child_phase.name}' ({child_group})."
        ]
        for parent_plane, child_plane in self.parallel_planes:
            parent_text = format_plane_indices(
                _index_tuple(parent_plane.miller.indices), style="plain"
            )
            child_text = format_plane_indices(
                _index_tuple(child_plane.miller.indices), style="plain"
            )
            lines.append(
                f"Defining plane parallelism: {parent_text} parent || {child_text} child."
            )
        for parent_direction, child_direction in self.parallel_directions:
            parent_idx = np.rint(parent_direction.coordinates).astype(np.int64)
            child_idx = np.rint(child_direction.coordinates).astype(np.int64)
            if np.allclose(parent_direction.coordinates, parent_idx, atol=1e-8) and np.allclose(
                child_direction.coordinates, child_idx, atol=1e-8
            ):
                parent_text = format_direction_indices(_index_tuple(parent_idx), style="plain")
                child_text = format_direction_indices(_index_tuple(child_idx), style="plain")
                lines.append(
                    f"Defining direction parallelism: {parent_text} parent || {child_text} child."
                )
        misorientation = self.misorientation()
        axis = misorientation.rotation.axis
        lines.append(
            "Misorientation representative (child-symmetry and parent-symmetry "
            f"reduced): {misorientation.angle_deg:.2f} deg about "
            f"<{axis[0]:.3f} {axis[1]:.3f} {axis[2]:.3f}> "
            "(axis components identical in both crystal frames)."
        )
        lines.append(
            f"Variants: {len(self.generate_variants())} crystallographically distinct "
            "child orientations from one parent (child-symmetry reduced)."
        )
        return "\n".join(lines)

    def deformation_gradient(
        self,
        *,
        variant: TransformationVariant | None = None,
        correspondence: ArrayLike | None = None,
    ) -> DeformationGradientReport:
        """Lattice-correspondence deformation gradient (Bain-strain analysis).

        Purpose: the third object of the OR doctrine — the physical lattice
        distortion of the transformation. The exact index correspondence's
        images of the three parent basis vectors are rationalized to the
        integer lattice correspondence; the parent-frame deformation is then
        ``F = R^T A_c M_rat A_p^-1`` (rigid rotation removed), whose
        symmetric right-stretch gives the principal transformation strains.
        For Bain with a_fcc = 3.6 and a_bcc = 2.87 the principal stretches
        are the textbook (1.127, 1.127, 0.797) with a +1.3% volume change;
        every KS/NW/GT variant shares the same principal stretches because
        they differ from Bain only by rigid rotation.

        Reconstructive transformations and the shuffle
            An integer correspondence exists only when the parent's conventional
            basis vectors map onto child *lattice* vectors, which holds for the
            cubic-to-cubic relationships. It fails for bcc to hcp (Burgers): the
            bcc primitive cell has half the volume of the hcp one, so two bcc
            lattice points map onto one hcp lattice point plus one motif atom.
            That missing half is the Burgers **shuffle**, and the correspondence
            is a **half-integer** matrix rather than an integer one.

            The search therefore widens the denominator until it finds a
            non-singular correspondence, and reports which one it used through
            `DeformationGradientReport.correspondence_denominator`: 1 for the
            cubic cases, 2 when a shuffle carries half a cell. Requiring an
            integer would have refused the Burgers case; allowing any rational
            would fit noise, so the denominator is bounded and reported.

            ``correspondence`` may still be supplied explicitly to pin a
            literature lattice correspondence rather than accept the search.

        Inputs: optionally a variant, and optionally an explicit ``(3, 3)``
        lattice ``correspondence``.

        Output: a ``DeformationGradientReport`` (see its ``describe()``).

        Raises
        ------
        ValueError
            If no correspondence is supplied and no correspondence with a
            denominator within the bound is non-singular.
        """

        rotation, variant_index = self._resolve_variant_rotation(variant)
        parent_basis = self.parent_phase.lattice.direct_basis().matrix
        child_basis = self.child_phase.lattice.direct_basis().matrix
        exact = np.linalg.solve(child_basis, rotation @ parent_basis)
        if correspondence is not None:
            matrix, denominator, component_error = _supplied_correspondence(correspondence, exact)
        else:
            matrix, denominator, component_error = _searched_correspondence(exact)
        correspondence = matrix
        gradient = (
            rotation.T
            @ child_basis
            @ np.asarray(correspondence, dtype=np.float64)
            @ np.linalg.inv(parent_basis)
        )
        right_cauchy_green = gradient.T @ gradient
        eigenvalues, eigenvectors = np.linalg.eigh(right_cauchy_green)
        order = np.argsort(eigenvalues)[::-1]
        stretches = np.sqrt(eigenvalues[order])
        directions = eigenvectors[:, order].T
        stretch_tensor = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
        polar_rotation = gradient @ np.linalg.inv(stretch_tensor)
        polar_angle = float(
            _rotation_angles_deg_from_matrices(polar_rotation[None, :, :])[0]
        )
        return DeformationGradientReport(
            relationship_name=self.name,
            variant_index=variant_index,
            deformation_gradient=gradient,
            stretch_tensor=stretch_tensor,
            principal_stretches=stretches,
            principal_directions=directions,
            volume_ratio=float(np.linalg.det(gradient)),
            correspondence=correspondence,
            correspondence_denominator=denominator,
            polar_rotation_deg=polar_angle,
            correspondence_max_component_error=component_error,
            provenance=self.provenance,
        )

    def misorientation(self) -> Misorientation:
        """The relationship as a symmetry-reduced misorientation (disorientation).

        Purpose: expresses the OR the way it is measured and reported in the
        literature — a minimal-angle axis/angle representative reduced by the
        child symmetry (left) and parent symmetry (right). For Kurdjumov-Sachs
        this is the published ~42.85 deg rotation about a <0.968 0.178 0.178>
        axis. The representative's axis components are the same in both
        crystal frames because the axis is the fixed eigenvector of the map.

        Output: a ``Misorientation`` whose ``rotation`` is the deterministic
        fundamental-zone representative; use ``.angle_deg`` and
        ``.rotation.axis`` for reporting, and compare against boundary
        misorientations from EBSD data.
        """

        return Misorientation(
            rotation=self.parent_to_child_rotation,
            left_symmetry=self.child_phase.symmetry,
            right_symmetry=self.parent_phase.symmetry,
            provenance=self.provenance,
        ).disorientation()

    def inverse(self, *, name: str | None = None) -> OrientationRelationship:
        """The relationship with parent and child roles exchanged.

        Purpose
        -------
        Turns a parent-to-child OR into the child-to-parent one, with the
        rotation inverted and every parallelism pair reversed. Use it to reason
        from the product phase back to the parent — the direction
        parent-grain reconstruction works in.

        Parameters
        ----------
        name : str, optional
            Name for the inverted relationship; defaults to
            ``"<child>_to_<parent>"``.
        """

        return OrientationRelationship(
            name=name or f"{self.child_phase.name}_to_{self.parent_phase.name}",
            parent_phase=self.child_phase,
            child_phase=self.parent_phase,
            parent_to_child_rotation=self.parent_to_child_rotation.inverse(),
            parallel_directions=tuple(
                (child_direction, parent_direction)
                for parent_direction, child_direction in self.parallel_directions
            ),
            parallel_planes=tuple(
                (child_plane, parent_plane) for parent_plane, child_plane in self.parallel_planes
            ),
            provenance=self.provenance,
        )

    def generate_variants(
        self, *, reduce_by_child_symmetry: bool = True
    ) -> tuple[TransformationVariant, ...]:
        """Enumerate the transformation variants of this relationship.

        With ``reduce_by_child_symmetry`` (the default), variants are the
        crystallographically distinct child orientations produced from one
        fixed parent orientation: parent symmetry operators generate the
        candidate rotations ``R S_p^T``, and candidates that differ only by a
        child symmetry operator collapse into a single variant. This
        reproduces the literature variant counts (Bain 3; NW, Pitsch, Burgers
        12; KS, GT 24). Set it to ``False`` for the historical raw
        enumeration of distinct operator products ``S_c R S_p^T``, which
        counts every symmetry-equivalent description separately.
        """

        parent_symmetry = self.parent_phase.symmetry
        child_symmetry = self.child_phase.symmetry
        parent_operators = (
            parent_symmetry.operators
            if parent_symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        child_operators = (
            child_symmetry.operators
            if child_symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        base_matrix = self.parent_to_child_rotation.as_matrix()

        def quaternion_key(matrix: np.ndarray) -> tuple[float, float, float, float]:
            # q and -q describe the same rotation: canonicalize by taking the
            # lexicographically larger of the two ROUNDED sign choices. This
            # stays stable for 180-degree rotations (w ~ 0) and for
            # equal-magnitude components, where pivot- or w-based sign
            # conventions flip on floating-point noise.
            quaternion = Rotation.from_matrix(matrix).quaternion
            rounded_pos = np.round(quaternion, 10) + 0.0
            rounded_neg = np.round(-quaternion, 10) + 0.0
            positive = (
                float(rounded_pos[0]),
                float(rounded_pos[1]),
                float(rounded_pos[2]),
                float(rounded_pos[3]),
            )
            negative = (
                float(rounded_neg[0]),
                float(rounded_neg[1]),
                float(rounded_neg[2]),
                float(rounded_neg[3]),
            )
            return max(positive, negative)

        variants: list[TransformationVariant] = []
        seen: set[tuple[float, float, float, float]] = set()
        if reduce_by_child_symmetry:
            # Two candidates are one variant when a child operator carries one
            # onto the other. Compared by rotation angle with a small tolerance,
            # not by rounded quaternion components: a relationship *fitted* to
            # measured grains sits a few 1e-5 degrees off its symmetric ideal,
            # its equivalent candidates then differ in the seventh decimal, and
            # an exact-key comparison counted Burgers' 12 variants as 24.
            cos_half_tolerance = float(np.cos(np.deg2rad(_VARIANT_MERGE_TOLERANCE_DEG) / 2.0))
            orbit_quaternions: list[np.ndarray] = []
            for parent_index, parent_operator in enumerate(parent_operators):
                candidate = base_matrix @ parent_operator.T
                orbit = np.array(
                    [
                        Rotation.from_matrix(child_operator @ candidate).quaternion
                        for child_operator in child_operators
                    ],
                    dtype=np.float64,
                )
                if any(
                    float(np.max(np.abs(orbit @ existing))) >= cos_half_tolerance
                    for existing in orbit_quaternions
                ):
                    continue
                orbit_quaternions.append(
                    np.asarray(Rotation.from_matrix(candidate).quaternion, dtype=np.float64)
                )
                variants.append(
                    TransformationVariant(
                        orientation_relationship=self,
                        variant_index=len(variants) + 1,
                        parent_operator_index=parent_index,
                        child_operator_index=0,
                        parent_to_child_rotation=Rotation.from_matrix(candidate).canonicalized(),
                        provenance=self.provenance,
                    )
                )
            return tuple(variants)
        for parent_index, parent_operator in enumerate(parent_operators):
            for child_index, child_operator in enumerate(child_operators):
                rotation = Rotation.from_matrix(
                    child_operator @ base_matrix @ parent_operator.T
                ).canonicalized()
                key = quaternion_key(rotation.as_matrix())
                if key in seen:
                    continue
                seen.add(key)
                variants.append(
                    TransformationVariant(
                        orientation_relationship=self,
                        variant_index=len(variants) + 1,
                        parent_operator_index=parent_index,
                        child_operator_index=child_index,
                        parent_to_child_rotation=rotation,
                        provenance=self.provenance,
                    )
                )
        return tuple(variants)


def _symmetry_image_plane(plane: CrystalPlane, operator: np.ndarray) -> CrystalPlane:
    """The image of ``plane`` under a crystal-frame symmetry operator.

    The operator acts on Cartesian crystal-frame vectors, while a plane is
    stored as reciprocal-basis Miller indices, so the image is obtained by
    conjugating with the reciprocal basis: ``B*^-1 S B* (hkl)``. A point-group
    operator maps the lattice onto itself, so the result is integral; it is
    rounded, and a non-integral result means the operator did not belong to
    the phase's symmetry and is rejected rather than silently rationalized.
    """

    basis = plane.phase.lattice.reciprocal_basis().matrix
    indices = np.linalg.solve(basis, operator @ (basis @ plane.miller.indices.astype(np.float64)))
    rounded = np.rint(indices)
    if not np.allclose(indices, rounded, atol=1e-6):
        raise ValueError(
            "Symmetry operator does not map the lattice onto itself: "
            f"({plane.miller.indices.tolist()}) maps to non-integral {indices.tolist()}."
        )
    return CrystalPlane(MillerIndex(rounded, phase=plane.phase), phase=plane.phase)


def _symmetry_image_direction(
    direction: CrystalDirection, operator: np.ndarray
) -> CrystalDirection:
    """The image of ``direction`` under a crystal-frame symmetry operator.

    The direct-basis counterpart of :func:`_symmetry_image_plane`:
    ``B^-1 S B [uvw]``. Directions may legitimately carry non-integral
    coordinates, so an integral result is snapped to exact integers and a
    non-integral one is returned as it stands.
    """

    basis = direction.phase.lattice.direct_basis().matrix
    coordinates = np.asarray(direction.coordinates, dtype=np.float64)
    image = np.linalg.solve(basis, operator @ (basis @ coordinates))
    rounded = np.rint(image)
    if np.allclose(image, rounded, atol=1e-8):
        image = rounded
    return CrystalDirection(image, phase=direction.phase)


@dataclass(frozen=True, slots=True)
class TransformationVariant:
    """One symmetry-equivalent realization of an orientation relationship.

    Purpose
    -------
    A parent grain transforming under a given relationship can produce
    several crystallographically equivalent child orientations, one per
    combination of parent and child symmetry operators. These variants are
    what a martensitic or bainitic microstructure is built from, and which
    variants actually appear — variant selection — is the observable
    signature of the transformation mechanism.

    Attributes
    ----------
    orientation_relationship : OrientationRelationship
        The relationship this variant realizes.
    variant_index : int
        One-based index; strictly positive.
    parent_operator_index, child_operator_index : int
        Which symmetry operators generated this variant. Note that the
        numbering is an enumeration-order artefact and does not by itself
        match a published variant table.
    parent_to_child_rotation : Rotation
        This variant's specific rotation.
    habit_plane_pairs : tuple of (CrystalPlane, CrystalPlane)
        Descriptive only. Habit planes are *not* computed here; populating
        this slot requires invariant-line or phenomenological martensite
        theory, which the library does not yet implement.
    provenance : ProvenanceRecord, optional
    """

    orientation_relationship: OrientationRelationship
    variant_index: int
    parent_operator_index: int
    child_operator_index: int
    parent_to_child_rotation: Rotation
    habit_plane_pairs: tuple[tuple[CrystalPlane, CrystalPlane], ...] = ()
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.variant_index <= 0:
            raise ValueError("TransformationVariant.variant_index must be strictly positive.")
        if self.parent_operator_index < 0 or self.child_operator_index < 0:
            raise ValueError("TransformationVariant operator indices must be non-negative.")
        plane_pairs: list[tuple[CrystalPlane, CrystalPlane]] = []
        for parent_plane, child_plane in self.habit_plane_pairs:
            if not phases_semantically_match(
                parent_plane.phase, self.orientation_relationship.parent_phase
            ):
                raise ValueError(
                    "TransformationVariant parent habit planes must belong to parent_phase."
                )
            if not phases_semantically_match(
                child_plane.phase, self.orientation_relationship.child_phase
            ):
                raise ValueError(
                    "TransformationVariant child habit planes must belong to child_phase."
                )
            plane_pairs.append((parent_plane, child_plane))
        object.__setattr__(self, "habit_plane_pairs", tuple(plane_pairs))

    @property
    def parent_symmetry_operator(self) -> np.ndarray:
        """The parent point-group operator ``S_p`` that generated this variant."""

        operators = _parent_operators(self.orientation_relationship)
        return np.asarray(operators[self.parent_operator_index], dtype=np.float64)

    @property
    def child_symmetry_operator(self) -> np.ndarray:
        """The child point-group operator ``S_c`` that generated this variant."""

        operators = _child_operators(self.orientation_relationship)
        return np.asarray(operators[self.child_operator_index], dtype=np.float64)

    @property
    def parallel_planes(self) -> tuple[tuple[CrystalPlane, CrystalPlane], ...]:
        """This variant's own plane parallelisms, not the relationship's.

        Purpose
        -------
        A variant is generated as ``V = S_c R S_p^T``, so the parallelism it
        actually realizes is not the nominal pair the relationship was defined
        by: it is that pair carried by the generating symmetry operators,
        ``(S_p n_parent) || (S_c n_child)``. Substituting the nominal pair
        produces a figure or a report that looks right and is wrong for every
        variant but the first, which is why this is a property of the variant
        rather than something a caller re-derives.

        Returns
        -------
        tuple of (CrystalPlane, CrystalPlane)
            Parent- and child-phase planes, one pair per defining parallelism,
            in the same order as ``OrientationRelationship.parallel_planes``.
            ``V`` maps each parent normal exactly onto its child normal.

        See Also
        --------
        parallel_directions : the direction-space counterpart.
        """

        parent_operator = self.parent_symmetry_operator
        child_operator = self.child_symmetry_operator
        return tuple(
            (
                _symmetry_image_plane(parent_plane, parent_operator),
                _symmetry_image_plane(child_plane, child_operator),
            )
            for parent_plane, child_plane in self.orientation_relationship.parallel_planes
        )

    @property
    def parallel_directions(self) -> tuple[tuple[CrystalDirection, CrystalDirection], ...]:
        """This variant's own direction parallelisms; see :attr:`parallel_planes`."""

        parent_operator = self.parent_symmetry_operator
        child_operator = self.child_symmetry_operator
        return tuple(
            (
                _symmetry_image_direction(parent_direction, parent_operator),
                _symmetry_image_direction(child_direction, child_operator),
            )
            for parent_direction, child_direction in (
                self.orientation_relationship.parallel_directions
            )
        )

    def map_parent_vector_to_child(self, vector: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Map a parent-crystal vector into this variant's child crystal frame.

        Each transformation variant is a distinct symmetry-related realization
        of the orientation relationship, so the same parent direction maps to a
        different child direction in each. A ``VectorSet`` must carry the parent
        crystal frame and is returned re-framed to the child crystal frame.
        """

        if isinstance(vector, VectorSet):
            if vector.reference_frame != self.orientation_relationship.parent_crystal_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match TransformationVariant.parent_phase."
                )
            matrix = self.parent_to_child_rotation.as_matrix()
            return VectorSet(
                values=vector.values @ matrix.T,
                reference_frame=self.orientation_relationship.child_crystal_frame,
                provenance=vector.provenance,
            )
        return self.parent_to_child_rotation.apply(vector)


@dataclass(frozen=True, slots=True)
class IntervariantMisorientation:
    """The symmetry-reduced misorientation between two transformation variants.

    ``axis_child_frame`` is the unit rotation axis of the minimal
    (disorientation) representative, expressed in the child crystal frame.
    """

    variant_a: int
    variant_b: int
    angle_deg: float
    axis_child_frame: np.ndarray

    def __post_init__(self) -> None:
        if self.variant_a <= 0 or self.variant_b <= 0:
            raise ValueError("IntervariantMisorientation variant indices must be positive.")
        axis = np.asarray(self.axis_child_frame, dtype=np.float64)
        if axis.shape != (3,):
            raise ValueError("axis_child_frame must have shape (3,).")
        norm = float(np.linalg.norm(axis))
        if not np.isclose(norm, 1.0, atol=1e-8):
            raise ValueError("axis_child_frame must be a unit vector.")
        axis = np.ascontiguousarray(axis)
        axis.setflags(write=False)
        object.__setattr__(self, "axis_child_frame", axis)


def _child_operators(relationship: OrientationRelationship) -> np.ndarray:
    symmetry = relationship.child_phase.symmetry
    if symmetry is None:
        return np.eye(3, dtype=np.float64)[None, :, :]
    return np.asarray(symmetry.operators, dtype=np.float64)


def _parent_operators(relationship: OrientationRelationship) -> np.ndarray:
    symmetry = relationship.parent_phase.symmetry
    if symmetry is None:
        return np.eye(3, dtype=np.float64)[None, :, :]
    return np.asarray(symmetry.operators, dtype=np.float64)


def _rotation_angles_deg_from_matrices(matrices: np.ndarray) -> np.ndarray:
    return np.asarray(np.degrees(rotation_angle_from_matrix_rad(matrices)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class DeformationGradientReport:
    """Lattice-correspondence deformation of a transformation (Bain-strain family).

    ``deformation_gradient`` is the parent-frame map carrying parent lattice
    vectors onto their corresponding child lattice vectors under the integer
    lattice correspondence (nearest-integer matrix of the exact index
    correspondence); ``stretch_tensor`` is its symmetric right-stretch factor
    with ``principal_stretches`` / ``principal_directions`` (parent crystal
    frame) and ``volume_ratio = det F``. ``polar_rotation_deg`` is the angle
    of the residual rotation in the polar decomposition ``F = R_polar U`` —
    zero when the relationship equals the pure correspondence distortion
    (Bain), and the classic rigid-body rotation relative to Bain for KS-class
    relationships. ``correspondence_max_component_error`` is the largest
    entry-wise distance of the exact correspondence from the integer one.
    """

    relationship_name: str
    variant_index: int | None
    deformation_gradient: np.ndarray
    stretch_tensor: np.ndarray
    principal_stretches: np.ndarray
    principal_directions: np.ndarray
    volume_ratio: float
    correspondence: np.ndarray
    polar_rotation_deg: float
    correspondence_max_component_error: float
    correspondence_denominator: int = 1
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        gradient = np.asarray(self.deformation_gradient, dtype=np.float64)
        stretch = np.asarray(self.stretch_tensor, dtype=np.float64)
        stretches = np.asarray(self.principal_stretches, dtype=np.float64).reshape(-1)
        directions = np.asarray(self.principal_directions, dtype=np.float64)
        # Float, not int: a reconstructive correspondence is genuinely
        # half-integer (the Burgers shuffle), and coercing to int would silence
        # that by rounding the halves away into a singular matrix.
        correspondence = np.asarray(self.correspondence, dtype=np.float64)
        if gradient.shape != (3, 3) or stretch.shape != (3, 3) or correspondence.shape != (3, 3):
            raise ValueError("Deformation matrices must have shape (3, 3).")
        if stretches.shape != (3,) or directions.shape != (3, 3):
            raise ValueError("Principal quantities must have three entries.")
        if np.any(stretches <= 0.0) or self.volume_ratio <= 0.0:
            raise ValueError("Principal stretches and volume ratio must be positive.")
        if self.polar_rotation_deg < 0.0 or self.correspondence_max_component_error < 0.0:
            raise ValueError("Polar rotation and component error must be non-negative.")
        if self.correspondence_denominator < 1:
            raise ValueError("correspondence_denominator must be a positive integer.")
        if np.isclose(float(np.linalg.det(correspondence)), 0.0, atol=1e-9):
            raise ValueError("The lattice correspondence must be non-singular.")
        for array in (gradient, stretch, stretches, directions, correspondence):
            array.setflags(write=False)
        object.__setattr__(self, "deformation_gradient", gradient)
        object.__setattr__(self, "stretch_tensor", stretch)
        object.__setattr__(self, "principal_stretches", stretches)
        object.__setattr__(self, "principal_directions", directions)
        object.__setattr__(self, "correspondence", correspondence)

    def describe(self) -> str:
        """Prose summary: principal strains, volume change, correspondence quality."""

        strains = (self.principal_stretches - 1.0) * 100.0
        variant_text = (
            f" (variant {self.variant_index})" if self.variant_index is not None else ""
        )
        denominator = self.correspondence_denominator
        scaled = np.rint(np.asarray(self.correspondence) * denominator).astype(np.int64)
        suffix = "" if denominator == 1 else f"/{denominator}"
        columns = ", ".join(
            format_direction_indices(_index_tuple(scaled[:, i]), style="plain") + suffix
            for i in range(3)
        )
        if denominator == 1:
            correspondence_text = (
                f"Integer lattice correspondence maps the parent basis to {columns} "
                f"(child indices; largest entry-wise deviation "
                f"{self.correspondence_max_component_error:.3f})."
            )
        else:
            correspondence_text = (
                f"The lattice correspondence is not integer but has denominator "
                f"{denominator}: it maps the parent basis to {columns} (child indices; "
                f"largest entry-wise deviation "
                f"{self.correspondence_max_component_error:.3f}). A non-unit denominator "
                "means the parent lattice does not map onto the child lattice by strain "
                "alone — an atomic shuffle carries the remainder, as in the "
                "reconstructive Burgers bcc-to-hcp transformation."
            )
        return (
            f"Transformation deformation for '{self.relationship_name}'{variant_text}: "
            f"principal strains {strains[0]:+.2f}%, {strains[1]:+.2f}%, {strains[2]:+.2f}% "
            f"(principal directions in the parent crystal frame), volume change "
            f"{(self.volume_ratio - 1.0) * 100.0:+.2f}%. {correspondence_text} "
            f"Residual polar rotation {self.polar_rotation_deg:.2f} deg — zero for the "
            "pure correspondence distortion (Bain), and the rigid-body rotation relative "
            "to it for KS-class relationships."
        )


@dataclass(frozen=True, slots=True)
class PhaseTransformationRecord:
    """A measured parent orientation with its child orientations and their OR.

    Purpose
    -------
    The unit of transformation-crystallography analysis: what transformed
    into what, under which relationship, through which variants. It is the
    input to variant-selection statistics, to deviation analysis, and to
    parent-grain reconstruction.

    Construction cross-checks that the parent and child orientations belong
    to the phases the relationship declares, so a record cannot silently pair
    data with the wrong relationship.

    Attributes
    ----------
    name : str
        Non-empty identifier.
    orientation_relationship : OrientationRelationship
    parent_orientation : Orientation
        Its phase must match the relationship's parent phase.
    child_orientations : OrientationSet
        Their phase must match the relationship's child phase.
    variant_indices : np.ndarray, optional
        One variant index per child, when the assignment has been made.
        ``None`` means unassigned, not "all variant 1".
    notes : tuple of str
        Free-text remarks, including honest limitations of the record.
    provenance : ProvenanceRecord, optional
    """

    name: str
    orientation_relationship: OrientationRelationship
    parent_orientation: Orientation
    child_orientations: OrientationSet
    variant_indices: np.ndarray | None = None
    provenance: ProvenanceRecord | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("PhaseTransformationRecord.name must be non-empty.")
        if not phases_semantically_match(
            self.parent_orientation.phase,
            self.orientation_relationship.parent_phase,
        ):
            raise ValueError(
                "PhaseTransformationRecord.parent_orientation.phase must match "
                "the relationship parent phase."
            )
        if not phases_semantically_match(
            self.child_orientations.phase,
            self.orientation_relationship.child_phase,
        ):
            raise ValueError(
                "PhaseTransformationRecord.child_orientations.phase must match "
                "the relationship child phase."
            )
        if self.parent_orientation.specimen_frame != self.child_orientations.specimen_frame:
            raise ValueError("PhaseTransformationRecord orientations must share a specimen frame.")
        if self.variant_indices is not None:
            indices = as_int_array(self.variant_indices, shape=(None,))
            if indices.shape != (len(self.child_orientations),):
                raise ValueError(
                    "PhaseTransformationRecord.variant_indices must have one "
                    "entry per child orientation."
                )
            if np.any(indices <= 0):
                raise ValueError(
                    "PhaseTransformationRecord.variant_indices must be strictly positive."
                )
            object.__setattr__(self, "variant_indices", indices)
        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "notes", tuple(str(note) for note in self.notes))

    @property
    def variant_count(self) -> int:
        """Number of distinct transformation variants referenced by this record.

        Zero when no variant assignment was made.
        """

        if self.variant_indices is None:
            return 0
        return int(np.unique(self.variant_indices).size)

    def predicted_child_orientations(self) -> OrientationSet:
        """The child orientations this record's OR and variants predict.

        Purpose
        -------
        The forward model of the transformation: apply each assigned variant to
        its parent orientation and report the child orientation it implies.
        Comparing these against the measured child orientations is what makes
        a variant assignment falsifiable.

        Convention
        ----------
        Composed as ``g_child = g_parent . V^T`` in the crystal-to-specimen
        convention. The transpose is not cosmetic: composing as ``V . g_parent``
        is a different, wrong prediction that self-consistent synthetic tests
        cannot detect but real measured orientations expose immediately.

        Returns
        -------
        OrientationSet
            One predicted orientation per child, in record order. When no
            variant indices are present the base relationship is applied to
            every pair.
        """

        child_count = len(self.child_orientations)
        if self.variant_indices is None:
            base = self.orientation_relationship.parent_to_child_rotation.as_matrix()
            variant_matrices = np.repeat(base[None, :, :], child_count, axis=0)
        else:
            variant_lookup = {
                variant.variant_index: variant.parent_to_child_rotation.as_matrix()
                for variant in self.orientation_relationship.generate_variants()
            }
            missing = sorted(
                {
                    int(index)
                    for index in np.unique(self.variant_indices)
                    if int(index) not in variant_lookup
                }
            )
            if missing:
                raise ValueError(
                    "PhaseTransformationRecord.variant_indices contain values not produced by "
                    "OrientationRelationship.generate_variants(): "
                    + ", ".join(str(value) for value in missing)
                )
            variant_indices = np.asarray(self.variant_indices, dtype=np.int64)
            unique_indices, inverse = np.unique(variant_indices, return_inverse=True)
            unique_matrices = np.stack(
                [variant_lookup[int(index)] for index in unique_indices], axis=0
            )
            variant_matrices = unique_matrices[inverse]
        parent_matrix = self.parent_orientation.rotation.as_matrix()
        # Canonical crystal->specimen orientation convention: the child
        # orientation is g_child = g_parent o V^T, i.e. C = P @ V^T.
        predicted = np.einsum("ij,nkj->nik", parent_matrix, variant_matrices, optimize=True)
        return OrientationSet.from_matrices(
            predicted,
            crystal_frame=self.child_orientations.crystal_frame,
            specimen_frame=self.child_orientations.specimen_frame,
            symmetry=self.child_orientations.symmetry,
            phase=self.child_orientations.phase,
            provenance=self.provenance or self.parent_orientation.provenance,
        )
