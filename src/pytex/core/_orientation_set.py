"""Batches of orientations: the vectorized form every map-scale workflow uses.

Private part of :mod:`pytex.core.orientation`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    normalize_quaternions,
    normalize_vectors,
)
from pytex.core._orientation_euler import (
    _matrices_to_repeated_axis_euler,
    specimen_direction_vector,
)
from pytex.core._orientation_inputs import (
    _coerce_direction_array,
    _coerce_plane_direction_vectors,
    _plane_direction_rotation_matrices,
    _resolve_phase_symmetry,
)
from pytex.core._orientation_kernels import (
    _batched_fundamental_representatives,
    _canonicalize_quaternion,
    _deduplicate_orientation_set,
    _deterministic_s3_quaternions,
    _disorientation_medoid_index,
    _grid_axis_values,
    _operator_quaternions,
    _orientation_grid_provenance,
    _reduced_pair_disorientation_angles_from_quaternions,
    _require_grid_spacing,
)
from pytex.core._orientation_model import Orientation, Rotation
from pytex.core.batches import EulerSet, RotationSet, VectorSet
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalDirection, CrystalPlane, Phase
from pytex.core.miller import (
    MillerDirection,
    MillerDirectionSet,
    MillerPlane,
    MillerPlaneSet,
)
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import (
    CANONICAL_HEMISPHERE_DECIMALS,
    canonical_quaternions,
    quaternions_multiply,
    quaternions_to_matrices,
)

# Re-exported so that `from pytex.core.orientation import ...` keeps working
# for the quaternion primitives this module does not call itself.
from pytex.core.quaternions import (
    quaternions_from_axes_angles as quaternions_from_axes_angles,
)
from pytex.core.quaternions import (
    quaternions_to_axes_angles as quaternions_to_axes_angles,
)
from pytex.core.symmetry import SymmetrySpec


@dataclass(frozen=True, slots=True)
class OrientationSet:
    """A batch of crystal orientations sharing frames, symmetry, and phase.

    Purpose
    -------
    The vectorized counterpart of :class:`Orientation`, and the form every
    map-scale calculation should use: an EBSD scan is one ``OrientationSet``,
    not a list of a million ``Orientation`` objects. Symmetry reduction,
    misorientation matrices, means, and spreads are all implemented as array
    operations over the stored quaternions.

    Because frames, symmetry, and phase are shared by the whole set rather
    than repeated per element, they are stated once and cannot drift between
    members.

    Attributes
    ----------
    quaternions : np.ndarray
        ``(n, 4)`` unit quaternions in ``(w, x, y, z)`` order.
    crystal_frame, specimen_frame : ReferenceFrame
        Shared domain-typed frames.
    symmetry : SymmetrySpec, optional
        Shared crystal symmetry.
    phase : Phase, optional
        Shared phase.
    provenance : ProvenanceRecord, optional

    Notes
    -----
    Supports ``len()``, integer indexing (yielding an ``Orientation``), and
    slicing (yielding an ``OrientationSet``).
    """

    quaternions: np.ndarray
    crystal_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    symmetry: SymmetrySpec | None = None
    phase: Phase | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quaternions", normalize_quaternions(self.quaternions))
        if self.crystal_frame.domain is not FrameDomain.CRYSTAL:
            raise ValueError("OrientationSet.crystal_frame must belong to the crystal domain.")
        if self.specimen_frame.domain is not FrameDomain.SPECIMEN:
            raise ValueError("OrientationSet.specimen_frame must belong to the specimen domain.")
        if self.symmetry is not None and self.symmetry.reference_frame != self.crystal_frame:
            raise ValueError(
                "OrientationSet.symmetry.reference_frame must match OrientationSet.crystal_frame."
            )
        if self.phase is not None:
            if self.phase.crystal_frame != self.crystal_frame:
                raise ValueError("OrientationSet.phase.crystal_frame must match crystal_frame.")
            if self.symmetry is not None and self.phase.symmetry != self.symmetry:
                raise ValueError(
                    "OrientationSet.phase.symmetry must match OrientationSet.symmetry."
                )

    @classmethod
    def from_orientations(cls, orientations: list[Orientation]) -> OrientationSet:
        """Build a set from individual :class:`Orientation` objects.

        All members must agree on crystal frame, specimen frame, symmetry, and
        phase; a mismatch raises rather than silently dropping the metadata of
        some members. Use this to collect scattered orientations into the
        vectorized batch form that the texture and EBSD layers expect.
        """

        if not orientations:
            raise ValueError("OrientationSet requires at least one orientation.")
        crystal_frame = orientations[0].crystal_frame
        specimen_frame = orientations[0].specimen_frame
        symmetry = orientations[0].symmetry
        phase = orientations[0].phase
        provenance = orientations[0].provenance
        for orientation in orientations[1:]:
            if orientation.crystal_frame != crystal_frame:
                raise ValueError(
                    "All orientations in an OrientationSet must share a crystal frame."
                )
            if orientation.specimen_frame != specimen_frame:
                raise ValueError(
                    "All orientations in an OrientationSet must share a specimen frame."
                )
            if orientation.symmetry != symmetry:
                raise ValueError("All orientations in an OrientationSet must share symmetry.")
            if orientation.phase != phase:
                raise ValueError("All orientations in an OrientationSet must share phase.")
            if orientation.provenance != provenance:
                raise ValueError(
                    "All orientations in an OrientationSet must share provenance until "
                    "aggregate provenance records are implemented."
                )
        quaternions = np.vstack([orientation.rotation.quaternion for orientation in orientations])
        return cls(
            quaternions=quaternions,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    def __len__(self) -> int:
        return int(self.quaternions.shape[0])

    @overload
    def __getitem__(self, index: int) -> Orientation: ...

    @overload
    def __getitem__(self, index: slice) -> OrientationSet: ...

    def __getitem__(self, index: int | slice) -> Orientation | OrientationSet:
        if isinstance(index, slice):
            return OrientationSet(
                quaternions=self.quaternions[index],
                crystal_frame=self.crystal_frame,
                specimen_frame=self.specimen_frame,
                symmetry=self.symmetry,
                phase=self.phase,
                provenance=self.provenance,
            )
        quaternion = as_float_array(self.quaternions[index], shape=(4,))
        return Orientation(
            rotation=Rotation(quaternion=quaternion),
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    @classmethod
    def from_euler_angles(
        cls,
        angles: ArrayLike | EulerSet,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        convention: str = "bunge",
        degrees: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from an ``(n, 3)`` array of Euler angles.

        Purpose
        -------
        The bulk counterpart of :meth:`Orientation.from_euler`, and the usual
        entry point for a whole EBSD scan or a measured orientation list.

        Parameters
        ----------
        angles : ArrayLike
            ``(n, 3)`` Euler triples in the order the convention names them.
        crystal_frame : ReferenceFrame, optional
            Required unless ``phase`` supplies it.
        specimen_frame : ReferenceFrame
            The specimen-domain frame shared by every member.
        symmetry : SymmetrySpec, optional
            Crystal symmetry; inferred from ``phase`` when omitted.
        phase : Phase, optional
            Supplies crystal frame and symmetry.
        convention : str
            ``"bunge"`` (default), ``"matthies"``, or ``"abg"``.
        degrees : bool
            Interpret the angles as degrees (default).
        provenance : ProvenanceRecord, optional
            Carried onto the set and its derivatives.

        Returns
        -------
        OrientationSet
            ``n`` orientations in input order, not symmetry-reduced.
        """

        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        if isinstance(angles, EulerSet):
            angle_array = angles.angles
            convention = angles.convention
            degrees = angles.degrees
            if provenance is None:
                provenance = angles.provenance
        else:
            angle_array = as_float_array(angles, shape=(None, 3))
        quaternions = RotationSet.from_euler_set(
            EulerSet(
                angles=angle_array,
                convention=convention,
                degrees=degrees,
                provenance=provenance,
            )
        ).quaternions
        return cls(
            quaternions=np.asarray(quaternions, dtype=np.float64),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_quaternions(
        cls,
        quaternions: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from an ``(n, 4)`` array of quaternions in ``(w, x, y, z)``.

        Quaternions are normalized on construction. Signs are left as given, so
        if you need comparable arrays call :meth:`canonicalized` afterwards.
        """

        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        return cls(
            quaternions=np.asarray(quaternions, dtype=np.float64),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_axes_angles(
        cls,
        axes: ArrayLike,
        angles_rad: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from ``(n, 3)`` rotation axes and ``(n,)`` angles in radians.

        Axes need not be normalized. Useful for constructing controlled
        orientation spreads about a fixed axis, and for reproducing
        literature statements of the form "rotated by omega about ``<uvw>``".
        """

        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        return cls(
            quaternions=RotationSet.from_axes_angles(axes, angles_rad).quaternions,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_matrices(
        cls,
        matrices: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from an ``(n, 3, 3)`` stack of crystal-to-specimen matrices.

        Each matrix must be proper orthogonal. This is the natural bridge from
        external code that produces orientation matrices directly.
        """

        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        return cls(
            quaternions=RotationSet.from_matrices(matrices).quaternions,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_rodrigues(
        cls,
        rodrigues: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        frank: bool = False,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from Rodrigues ``(n, 3)`` or Rodrigues-Frank ``(n, 4)`` rows.

        Pass ``frank=True`` for the homogeneous form, which keeps the axis
        separate from the magnitude and so stays exactly invertible at a
        rotation angle of ``pi``.
        """

        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        return cls(
            quaternions=RotationSet.from_rodrigues(
                rodrigues,
                frank=frank,
                provenance=provenance,
            ).quaternions,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_miller(
        cls,
        plane: MillerPlane | MillerPlaneSet | ArrayLike,
        direction: MillerDirection | MillerDirectionSet | ArrayLike,
        *,
        specimen_frame: ReferenceFrame,
        phase: Phase | None = None,
        specimen_plane_normal: str | ArrayLike = "ND",
        specimen_direction: str | ArrayLike = "RD",
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from ``(hkl)[uvw]`` index pairs, the texture-component form.

        The bulk counterpart of :meth:`Orientation.from_miller`: accepts arrays
        of plane and direction indices together with a ``phase``, and accepts
        the specimen axes by name. Use it to instantiate a list of named ideal
        components (copper, brass, cube, Goss, ...) in one call.
        """

        return cls.from_plane_direction(
            plane=plane,
            direction=direction,
            specimen_frame=specimen_frame,
            phase=phase,
            specimen_plane_normal=specimen_direction_vector(specimen_plane_normal),
            specimen_direction=specimen_direction_vector(specimen_direction),
            provenance=provenance,
        )

    @classmethod
    def from_plane_direction(
        cls,
        plane: CrystalPlane
        | MillerPlane
        | MillerPlaneSet
        | list[CrystalPlane]
        | tuple[CrystalPlane, ...]
        | ArrayLike,
        direction: CrystalDirection
        | MillerDirection
        | MillerDirectionSet
        | list[CrystalDirection]
        | tuple[CrystalDirection, ...]
        | ArrayLike,
        *,
        specimen_frame: ReferenceFrame,
        phase: Phase | None = None,
        specimen_plane_normal: ArrayLike = (0.0, 0.0, 1.0),
        specimen_direction: ArrayLike = (1.0, 0.0, 0.0),
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Build a set from crystal plane / in-plane direction pairs.

        The bulk counterpart of :meth:`Orientation.from_plane_direction`. Each
        row aligns its plane normal to ``specimen_plane_normal`` and its
        direction to ``specimen_direction``; the direction's component along the
        normal is removed, so slightly inconsistent index pairs still give
        proper rotations.
        """

        if (
            isinstance(plane, list)
            and isinstance(direction, list)
            and all(isinstance(item, CrystalPlane) for item in plane)
            and all(isinstance(item, CrystalDirection) for item in direction)
        ):
            plane = tuple(plane)
            direction = tuple(direction)
        crystal_normals, crystal_directions, resolved_phase = _coerce_plane_direction_vectors(
            plane,
            direction,
            phase=phase,
        )
        specimen_count = int(crystal_normals.shape[0])
        matrices = _plane_direction_rotation_matrices(
            crystal_normals=crystal_normals,
            crystal_directions=crystal_directions,
            specimen_normals=_coerce_direction_array(
                specimen_plane_normal,
                size=specimen_count,
                name="specimen_plane_normal",
            ),
            specimen_directions=_coerce_direction_array(
                specimen_direction,
                size=specimen_count,
                name="specimen_direction",
            ),
        )
        return cls.from_matrices(
            matrices,
            crystal_frame=resolved_phase.crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=resolved_phase.symmetry,
            phase=resolved_phase,
            provenance=provenance,
        )

    @classmethod
    def from_bunge_grid(
        cls,
        *,
        crystal_frame: ReferenceFrame,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        phi1_range_deg: tuple[float, float] = (0.0, 360.0),
        big_phi_range_deg: tuple[float, float] = (0.0, 90.0),
        phi2_range_deg: tuple[float, float] = (0.0, 90.0),
        phi1_step_deg: float = 15.0,
        big_phi_step_deg: float = 15.0,
        phi2_step_deg: float = 15.0,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """A regular orientation grid in Bunge Euler space.

        Purpose
        -------
        Generate the evaluation support for a discrete ODF, for phi2 sections,
        or for any calculation that needs orientation space sampled on the same
        Euler grid the texture literature plots.

        Parameters
        ----------
        crystal_frame, specimen_frame : ReferenceFrame
            Frames shared by every grid point.
        symmetry, phase : optional
            Crystal symmetry and phase for the grid points.
        phi1_range_deg, big_phi_range_deg, phi2_range_deg : tuple of float
            Inclusive angular ranges in degrees. The defaults cover the
            orthorhombic-specimen cubic-crystal asymmetric domain
            (``0-360``, ``0-90``, ``0-90``).
        phi1_step_deg, big_phi_step_deg, phi2_step_deg : float
            Grid spacing per axis.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        OrientationSet
            The Cartesian product of the three axis grids, flattened in
            ``phi1``-major order. Note that a regular Euler grid is *not*
            equal-volume in SO(3) — cells shrink as ``sin(Phi)`` toward
            ``Phi = 0``. Use :meth:`from_equispaced_so3_grid` when uniform
            sampling density matters.
        """

        phi1_values = _grid_axis_values(
            float(phi1_range_deg[0]),
            float(phi1_range_deg[1]),
            float(phi1_step_deg),
            periodic=True,
        )
        big_phi_values = _grid_axis_values(
            float(big_phi_range_deg[0]),
            float(big_phi_range_deg[1]),
            float(big_phi_step_deg),
            periodic=False,
        )
        phi2_values = _grid_axis_values(
            float(phi2_range_deg[0]),
            float(phi2_range_deg[1]),
            float(phi2_step_deg),
            periodic=True,
        )
        phi1_mesh, big_phi_mesh, phi2_mesh = np.meshgrid(
            phi1_values,
            big_phi_values,
            phi2_values,
            indexing="ij",
        )
        angles = np.column_stack(
            [
                phi1_mesh.reshape(-1),
                big_phi_mesh.reshape(-1),
                phi2_mesh.reshape(-1),
            ]
        )
        return cls.from_euler_angles(
            angles,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            convention="bunge",
            degrees=True,
            provenance=provenance,
        )

    @classmethod
    def from_so2_grid(
        cls,
        axis: str | ArrayLike = "ND",
        spacing_deg: float = 5.0,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """Orientations generated by rotation about a single specimen axis.

        Purpose
        -------
        The one-parameter (fibre) family obtained by spinning the crystal about
        a fixed specimen direction — the support of a fibre texture, and a
        convenient controlled test set.

        Parameters
        ----------
        axis : str or ArrayLike
            Specimen axis, by name (``"ND"`` default, ``"RD"``, ``"TD"``,
            ``"x"``, ``"y"``, ``"z"``) or as a vector.
        spacing_deg : float
            Angular step in degrees over the full ``[0, 360)`` turn.

        Returns
        -------
        OrientationSet
            ``360 / spacing_deg`` orientations, provenance-tagged with the
            generation method and spacing.
        """

        spacing = _require_grid_spacing(spacing_deg)
        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        angles_deg = np.arange(0.0, 360.0, spacing, dtype=np.float64)
        if angles_deg.size == 0:
            raise ValueError("SO2 grid generation produced no support orientations.")
        axis_vector = specimen_direction_vector(axis)
        quaternions = RotationSet.from_axes_angles(
            np.broadcast_to(axis_vector, (angles_deg.shape[0], 3)),
            np.deg2rad(angles_deg),
        ).quaternions
        return cls(
            quaternions=quaternions,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=_orientation_grid_provenance(
                method="so2_axis_grid",
                spacing_deg=spacing,
                note=f"SO2 grid around specimen axis at {spacing:g} degree spacing.",
                provenance=provenance,
            ),
        )

    @classmethod
    def from_regular_so3_grid(
        cls,
        spacing_deg: float,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        phi1_range_deg: tuple[float, float] = (0.0, 360.0),
        big_phi_range_deg: tuple[float, float] = (0.0, 180.0),
        phi2_range_deg: tuple[float, float] = (0.0, 360.0),
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """A regular SO(3) grid at a single angular spacing, built in Euler space.

        Convenience wrapper over :meth:`from_bunge_grid` that applies one
        spacing to all three Euler axes and defaults to the full SO(3) ranges.
        The sampling density is non-uniform in SO(3) for the reason given in
        :meth:`from_bunge_grid`; the provenance record states that the grid is
        MTEX-inspired and is not a parity claim.
        """

        spacing = _require_grid_spacing(spacing_deg)
        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        return cls.from_bunge_grid(
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            phi1_range_deg=phi1_range_deg,
            big_phi_range_deg=big_phi_range_deg,
            phi2_range_deg=phi2_range_deg,
            phi1_step_deg=spacing,
            big_phi_step_deg=spacing,
            phi2_step_deg=spacing,
            provenance=_orientation_grid_provenance(
                method="regular_so3_bunge_grid",
                spacing_deg=spacing,
                note=(
                    "Regular SO3 grid generated in Bunge Euler coordinates; "
                    "MTEX-inspired, not a parity claim."
                ),
                provenance=provenance,
            ),
        )

    @classmethod
    def from_equispaced_so3_grid(
        cls,
        spacing_deg: float,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        reduce_to_fundamental_region: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> OrientationSet:
        """A near-uniform SO(3) grid at the requested angular resolution.

        Purpose
        -------
        Sample orientation space with approximately constant density — what a
        Monte-Carlo integration, a dictionary-indexing search, or an unbiased
        ODF support needs, and what a regular Euler grid cannot provide.

        Method
        ------
        A deterministic low-discrepancy point set on the unit quaternion sphere
        ``S^3``, sized from the requested spacing by the SO(3) volume relation
        ``n ~ 8 * pi^2 / spacing^3``. Deterministic means the same spacing always
        yields the same grid, so results are reproducible.

        Parameters
        ----------
        spacing_deg : float
            Target angular resolution in degrees. Cost grows as the inverse cube.
        crystal_frame, specimen_frame, symmetry, phase : see :meth:`from_euler_angles`.
        reduce_to_fundamental_region : bool
            When ``True`` (default) and a symmetry is known, the grid is
            projected into the fundamental region and deduplicated, so the
            returned count is roughly ``n / |symmetry|``.

        Returns
        -------
        OrientationSet
            Provenance-tagged with the generation method and spacing. The
            construction is MTEX-inspired and is not a parity claim.
        """

        spacing = _require_grid_spacing(spacing_deg)
        if crystal_frame is None:
            if phase is None:
                raise ValueError("crystal_frame is required when phase is not provided.")
            crystal_frame = phase.crystal_frame
        phase, symmetry = _resolve_phase_symmetry(
            phase=phase,
            symmetry=symmetry,
            crystal_frame=crystal_frame,
        )
        spacing_rad = np.deg2rad(spacing)
        count = max(1, int(np.ceil((8.0 * np.pi * np.pi) / (spacing_rad**3))))
        orientations = cls(
            quaternions=_deterministic_s3_quaternions(count),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=_orientation_grid_provenance(
                method="equispaced_so3_quaternion_grid",
                spacing_deg=spacing,
                note=(
                    "Deterministic low-discrepancy SO3 quaternion grid; "
                    "MTEX-inspired, not a parity claim."
                ),
                provenance=provenance,
            ),
        )
        if reduce_to_fundamental_region and symmetry is not None:
            orientations = orientations.projected_to_fundamental_region()
            orientations = _deduplicate_orientation_set(orientations)
        return orientations

    def as_matrices(self) -> np.ndarray:
        """``(n, 3, 3)`` stack of crystal-to-specimen orientation matrices, read-only."""

        matrices = np.ascontiguousarray(quaternions_to_matrices(self.quaternions))
        matrices.setflags(write=False)
        return matrices

    def to_axes_angles(self) -> tuple[np.ndarray, np.ndarray]:
        """Rotation axes and angles of every member.

        Returns
        -------
        tuple of np.ndarray
            ``(n, 3)`` unit axes and ``(n,)`` angles in radians, unreduced by
            symmetry.
        """

        return self.as_rotation_set().to_axes_angles()

    def as_euler(
        self,
        *,
        convention: str = "bunge",
        degrees: bool = True,
    ) -> np.ndarray:
        """``(n, 3)`` Euler angles in a named convention.

        Angles are wrapped into ``[0, 2*pi)`` (or ``[0, 360)`` in degrees). At the
        gimbal-degenerate second angle only the sum or difference of the outer
        angles is determined; PyTex resolves this by setting the third angle to
        zero. See :meth:`Rotation.to_euler`.
        """

        raw = _matrices_to_repeated_axis_euler(self.as_matrices(), convention=convention)
        euler = np.mod(raw, 2.0 * np.pi)
        if degrees:
            euler = np.rad2deg(euler)
        euler = np.ascontiguousarray(euler)
        euler.setflags(write=False)
        return euler

    def as_bunge_euler(self, *, degrees: bool = True) -> np.ndarray:
        """``(n, 3)`` Bunge ZXZ Euler angles ``(phi1, Phi, phi2)``.

        The array form expected by EBSD exporters and by the texture literature.
        """

        return self.as_euler(convention="bunge", degrees=degrees)

    def as_euler_set(
        self,
        *,
        convention: str = "bunge",
        degrees: bool = True,
    ) -> EulerSet:
        """The Euler angles as a typed :class:`~pytex.core.batches.EulerSet`.

        Prefer this over :meth:`as_euler` on stable surfaces: the ``EulerSet``
        carries the convention and the degrees/radians flag with the numbers, so
        the array cannot be reinterpreted under the wrong convention downstream.
        """

        return EulerSet(
            angles=self.as_euler(convention=convention, degrees=degrees),
            convention=convention,
            degrees=degrees,
            provenance=self.provenance,
        )

    def as_rotation_set(self) -> RotationSet:
        """The underlying rotations, stripped of crystal/specimen frame meaning.

        Use this only for frame-agnostic rotation algebra. The result no longer
        knows it maps crystal to specimen, so it will not raise if it is later
        applied in the wrong direction.
        """

        return RotationSet(quaternions=self.quaternions, provenance=self.provenance)

    def map_crystal_directions(self, directions: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Express crystal directions in the specimen frame, for the whole set.

        Purpose
        -------
        The vectorized action behind pole-figure construction: for each
        orientation, where does the given crystal direction point in the
        specimen?

        Parameters
        ----------
        directions : ArrayLike or VectorSet
            Either one ``(3,)`` direction applied to every orientation, or an
            ``(n, 3)`` array applied row-wise (one direction per orientation).
            A ``VectorSet`` must carry :attr:`crystal_frame`.

        Returns
        -------
        np.ndarray or VectorSet
            ``(n, 3)`` unit vectors in the specimen frame. A ``VectorSet`` in
            gives a ``VectorSet`` out, re-framed to the specimen domain.
        """

        matrices = self.as_matrices()
        if isinstance(directions, VectorSet):
            if directions.reference_frame != self.crystal_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match OrientationSet.crystal_frame."
                )
            direction_array = directions.values
        else:
            direction_array = np.asarray(directions, dtype=np.float64)
        if direction_array.shape == (3,):
            mapped = np.einsum("nij,j->ni", matrices, direction_array, optimize=True)
        elif direction_array.ndim == 2 and direction_array.shape[1] == 3:
            if direction_array.shape[0] != len(self):
                raise ValueError(
                    "Direction array must have the same number of rows as the OrientationSet."
                )
            mapped = np.einsum("nij,nj->ni", matrices, direction_array, optimize=True)
        else:
            raise ValueError("Directions must have shape (3,) or (n, 3).")
        mapped = normalize_vectors(mapped)
        if isinstance(directions, VectorSet):
            return VectorSet(
                values=mapped,
                reference_frame=self.specimen_frame,
                provenance=directions.provenance,
            )
        return mapped

    def map_sample_directions_to_crystal(
        self,
        directions: ArrayLike | VectorSet,
    ) -> np.ndarray | VectorSet:
        """Express specimen directions in the crystal frame, for the whole set.

        The inverse of :meth:`map_crystal_directions` and the vectorized action
        behind inverse pole figures: for each orientation, which crystal
        direction lies along the given specimen axis? Accepts one shared
        direction or one direction per orientation, with the same shape rules.
        """

        inverse_matrices = np.swapaxes(self.as_matrices(), -1, -2)
        if isinstance(directions, VectorSet):
            if directions.reference_frame != self.specimen_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match OrientationSet.specimen_frame."
                )
            direction_array = directions.values
        else:
            direction_array = np.asarray(directions, dtype=np.float64)
        if direction_array.shape == (3,):
            mapped = np.einsum("nij,j->ni", inverse_matrices, direction_array, optimize=True)
        elif direction_array.ndim == 2 and direction_array.shape[1] == 3:
            if direction_array.shape[0] != len(self):
                raise ValueError(
                    "Direction array must have the same number of rows as the OrientationSet."
                )
            mapped = np.einsum("nij,nj->ni", inverse_matrices, direction_array, optimize=True)
        else:
            raise ValueError("Directions must have shape (3,) or (n, 3).")
        mapped = normalize_vectors(mapped)
        if isinstance(directions, VectorSet):
            return VectorSet(
                values=mapped,
                reference_frame=self.crystal_frame,
                provenance=directions.provenance,
            )
        return mapped

    def _orbit_operators(
        self, specimen_symmetry: SymmetrySpec | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if (
            specimen_symmetry is not None
            and specimen_symmetry.reference_frame != self.specimen_frame
        ):
            raise ValueError(
                "specimen_symmetry.reference_frame must match OrientationSet.specimen_frame."
            )
        identity = np.eye(3, dtype=np.float64)[None, :, :]
        crystal_operators = self.symmetry.operators if self.symmetry is not None else identity
        specimen_operators = (
            specimen_symmetry.operators if specimen_symmetry is not None else identity
        )
        return crystal_operators, specimen_operators

    def canonicalized(self, specimen_symmetry: SymmetrySpec | None = None) -> OrientationSet:
        """Every member replaced by its sign-canonical symmetry representative.

        Makes quaternion arrays comparable across members and across runs. For
        the geometrically canonical choice — the representative inside the
        fundamental region — use :meth:`projected_to_fundamental_region`.
        """

        crystal_operators, specimen_operators = self._orbit_operators(specimen_symmetry)
        if len(self) == 0:
            return self
        representatives = _batched_fundamental_representatives(
            self.quaternions,
            crystal_operators=crystal_operators,
            specimen_operators=specimen_operators,
        )
        return OrientationSet(
            quaternions=representatives,
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def projected_to_fundamental_region(
        self,
        specimen_symmetry: SymmetrySpec | None = None,
        reference_orientation: Orientation | None = None,
    ) -> OrientationSet:
        """Every member reduced into the orientation fundamental region.

        Purpose
        -------
        Remove the arbitrary symmetry branch from a whole set at once, so that
        averaging, clustering, and plotting see one representative per physical
        orientation. Vectorized over the set.

        Parameters
        ----------
        specimen_symmetry : SymmetrySpec, optional
            Specimen symmetry to include in the orbit, in addition to the crystal
            symmetry the set already carries.

        Returns
        -------
        OrientationSet
            Same length and order, with reduced representatives.
        """

        if len(self) == 0:
            self._orbit_operators(specimen_symmetry)
            return self
        if reference_orientation is None:
            # Same criterion as canonicalisation: the lexicographically-largest
            # canonical quaternion in each orbit, vectorised over the whole set.
            crystal_operators, specimen_operators = self._orbit_operators(specimen_symmetry)
            projected = _batched_fundamental_representatives(
                self.quaternions,
                crystal_operators=crystal_operators,
                specimen_operators=specimen_operators,
            )
        else:
            # Reference-guided selection stays per orientation (rare path).
            projected = np.stack(
                [
                    Orientation(
                        rotation=Rotation(quaternion),
                        crystal_frame=self.crystal_frame,
                        specimen_frame=self.specimen_frame,
                        symmetry=self.symmetry,
                        phase=self.phase,
                        provenance=self.provenance,
                    )
                    .project_to_fundamental_region(
                        specimen_symmetry=specimen_symmetry,
                        reference_orientation=reference_orientation,
                    )
                    .rotation.quaternion
                    for quaternion in self.quaternions
                ],
                axis=0,
            )
        return OrientationSet(
            quaternions=projected,
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def exact_fundamental_region_keys(
        self,
        *,
        specimen_symmetry: SymmetrySpec | None = None,
    ) -> np.ndarray:
        """``(n, 4)`` hashable keys identifying each member's symmetry class.

        Symmetrically equivalent orientations produce identical rows, so the keys
        can be used to group or deduplicate a set. They are keys, not
        coordinates: nearby orientations do not have nearby keys.

        The representative is rounded to 12 decimals, and rounding has
        boundaries: when a component of the representative lies within
        floating-point noise of one, two equivalent inputs can differ by
        ``1e-12`` in that component. Measured on random cubic orientations under
        random symmetry operators, about 0.2% of rows were affected. Where every
        member of a class must be grouped, compare disorientation angles against
        a tolerance instead of keys for equality.
        """

        crystal_operators, specimen_operators = self._orbit_operators(specimen_symmetry)
        if len(self) == 0:
            keys = np.empty((0, 4), dtype=np.float64)
            keys.setflags(write=False)
            return keys
        representatives = _batched_fundamental_representatives(
            self.quaternions,
            crystal_operators=crystal_operators,
            specimen_operators=specimen_operators,
        )
        # The key is the negated, rounded canonical of each representative, i.e.
        # _exact_fundamental_region_key_from_quaternion applied per orientation.
        canonical = canonical_quaternions(representatives)
        keys = -np.round(canonical, CANONICAL_HEMISPHERE_DECIMALS)
        keys = np.ascontiguousarray(keys)
        keys.setflags(write=False)
        return keys

    def fundamental_region_keys(
        self,
        *,
        specimen_symmetry: SymmetrySpec | None = None,
    ) -> np.ndarray:
        """``(n, 4)`` fundamental-region keys; alias of
        :meth:`exact_fundamental_region_keys`.
        """

        return self.exact_fundamental_region_keys(specimen_symmetry=specimen_symmetry)

    def misorientation_angles_to(
        self,
        other: OrientationSet,
        *,
        symmetry_aware: bool = True,
    ) -> np.ndarray:
        """Pairwise misorientation angles between two orientation sets.

        Purpose
        -------
        The core measurement behind misorientation distributions, grain-boundary
        statistics, orientation clustering, and variant assignment.

        Parameters
        ----------
        other : OrientationSet
            Must share crystal frame, specimen frame, and (when both declare one)
            phase.
        symmetry_aware : bool
            When ``True`` (default) each entry is the disorientation angle — the
            minimum over both symmetry groups. When ``False`` the raw relative
            rotation angle is returned.

        Returns
        -------
        np.ndarray
            ``(len(self), len(other))`` angles in **radians**. Computed entirely
            in quaternion algebra, so the full ``(n, m, 3, 3)`` matrix stack is
            never materialized.
        """

        if self.crystal_frame != other.crystal_frame:
            raise ValueError("Misorientation requires the same crystal frame.")
        if self.specimen_frame != other.specimen_frame:
            raise ValueError("Misorientation requires the same specimen frame.")
        if self.phase is not None and other.phase is not None and self.phase != other.phase:
            raise ValueError("Misorientation requires matching phases when both are specified.")
        rows, columns = len(self), len(other)
        if rows == 0 or columns == 0:
            angles = np.zeros((rows, columns), dtype=np.float64)
            angles.setflags(write=False)
            return angles
        # Crystal-frame relative rotation inv(o_i) o_j = conj(q_i) * q_j for every
        # pair. Staying in quaternions avoids materialising an (n*m, 3, 3) array.
        left_quaternions = np.asarray(self.quaternions, dtype=np.float64)
        right_quaternions = np.asarray(other.quaternions, dtype=np.float64)
        conjugates = left_quaternions * np.array([1.0, -1.0, -1.0, -1.0])
        relative = quaternions_multiply(conjugates[:, None, :], right_quaternions[None, :, :])
        identity = np.eye(3, dtype=np.float64)[None, :, :]
        left_operators = (
            self.symmetry.operators if symmetry_aware and self.symmetry is not None else identity
        )
        right_operators = (
            other.symmetry.operators if symmetry_aware and other.symmetry is not None else identity
        )
        angles = _reduced_pair_disorientation_angles_from_quaternions(
            relative.reshape(rows * columns, 4), left_operators, right_operators
        ).reshape(rows, columns)
        angles = np.ascontiguousarray(angles)
        angles.setflags(write=False)
        return angles

    def _crystal_symmetry_quaternions(self) -> np.ndarray:
        if self.symmetry is None:
            return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        return _operator_quaternions(self.symmetry.operators)

    def mean_orientation(
        self,
        *,
        weights: ArrayLike | None = None,
        max_iterations: int = 10,
    ) -> Orientation:
        """The symmetry-aware mean orientation of the set.

        Purpose
        -------
        The representative orientation of a grain or of a cluster — the quantity
        behind grain mean orientations, GROD reference orientations, and
        orientation-relationship fitting.

        Method
        ------
        Quaternion eigenvector averaging: the mean is the dominant eigenvector
        of the weighted outer-product accumulator ``sum w_i q_i q_i^T``, which is
        the maximum-likelihood mean for small dispersions and avoids the bias of
        naive component averaging. Because symmetry-equivalent quaternions would
        otherwise cancel, the iteration re-selects, for every member, the
        symmetry branch and sign closest to the current estimate before
        accumulating. Iteration stops on convergence or at ``max_iterations``.

        Parameters
        ----------
        weights : ArrayLike, optional
            One non-negative weight per orientation, normalized internally.
            Uniform when omitted. Use this to weight by pattern quality or by
            pixel area.
        max_iterations : int
            Cap on the branch-reselection iterations (default 10).

        Returns
        -------
        Orientation
            The mean, canonicalized, carrying the set's frames, symmetry, and
            phase.

        Notes
        -----
        The mean is only meaningful for a unimodal set. A set spanning several
        distinct orientations returns a number with no physical meaning; check
        the dispersion with :meth:`spread_angles_deg` before trusting it.

        The result does not depend on the order of the members. The fixed-point
        iteration can settle on different branch assignments from different
        starting members when the set holds strays (mis-indexed points), so it
        starts at a robust member chosen without reference to storage order:
        the disorientation medoid of up to 256 members picked by a hash of a
        per-member symmetry key.
        """

        return self._mean_orientation_from(
            self._order_independent_start_index(),
            weights=weights,
            max_iterations=max_iterations,
        )

    def _order_independent_start_index(
        self, *, sample_size: int = 256, block_rows: int = 65_536
    ) -> int:
        """A robust member to start the mean iteration at, independent of order.

        Each member is keyed by its symmetry-equivalent quaternion of largest
        scalar part, sign fixed positive, which is a property of that member
        alone (the same for any stored symmetry branch, except at exact ties
        between branches). Hashing the keys orders the set the same way however
        it is stored; the first ``sample_size`` members in that order are a
        pseudo-random sample, not biased towards any region, and their
        disorientation medoid lies in the bulk of the set, not among strays, as
        long as strays are a minority.
        """

        count = len(self)
        if count <= 2:
            return 0
        operators = self._crystal_symmetry_quaternions()
        keys = np.empty((count, 4), dtype=np.float64)
        for start in range(0, count, block_rows):
            stop = min(start + block_rows, count)
            candidates = quaternions_multiply(
                self.quaternions[start:stop, None, :], operators[None, :, :]
            )
            best = np.argmax(np.abs(candidates[:, :, 0]), axis=1)
            chosen = candidates[np.arange(stop - start), best]
            chosen *= np.where(chosen[:, :1] < 0.0, -1.0, 1.0)
            keys[start:stop] = chosen
        digits = np.round(keys * 1e9).astype(np.int64).view(np.uint64)
        # FNV-1a over the four key components; uint64 arrays wrap on overflow.
        hashes = np.full(count, np.uint64(0xCBF29CE484222325), dtype=np.uint64)
        for column in range(4):
            hashes ^= digits[:, column]
            hashes *= np.uint64(0x100000001B3)
        order = np.lexsort((digits[:, 3], digits[:, 2], digits[:, 1], digits[:, 0], hashes))
        sample = order[: min(count, sample_size)]
        local = _disorientation_medoid_index(self.subset(sample))
        return int(sample[local])

    def _mean_orientation_from(
        self,
        start_index: int,
        *,
        weights: ArrayLike | None = None,
        max_iterations: int = 10,
    ) -> Orientation:
        """:meth:`mean_orientation`, with the branch iteration started at one member.

        The fixed-point iteration is not globally convergent: on a set with
        stray members (mis-indexed pixels) different starting members can settle
        on different self-consistent branch assignments, so starting at member
        ``0`` makes the answer depend on storage order. Callers that know a
        robust member, such as a grain's medoid reference, start there instead.
        """

        if len(self) == 0:
            raise ValueError("mean_orientation requires at least one orientation.")
        count = len(self)
        if not 0 <= start_index < count:
            raise ValueError("start_index must index a member of the set.")
        if weights is None:
            weight_values = np.full(count, 1.0 / count, dtype=np.float64)
        else:
            weight_values = np.asarray(weights, dtype=np.float64)
            if weight_values.shape != (count,):
                raise ValueError("weights must provide one value per orientation.")
            if np.any(weight_values < 0.0):
                raise ValueError("weights must be non-negative.")
            total = float(weight_values.sum())
            if np.isclose(total, 0.0):
                raise ValueError("weights must not sum to zero.")
            weight_values = weight_values / total
        symmetry_quaternions = self._crystal_symmetry_quaternions()
        candidates = quaternions_multiply(
            self.quaternions[:, None, :],
            symmetry_quaternions[None, :, :],
        )
        reference = self.quaternions[start_index]
        row_indices = np.arange(count)
        for _ in range(max_iterations):
            dots = candidates @ reference
            best = np.argmax(np.abs(dots), axis=1)
            selected = candidates[row_indices, best]
            signs = np.sign(dots[row_indices, best])
            signs[signs == 0.0] = 1.0
            selected = selected * signs[:, None]
            accumulator = np.einsum("n,ni,nj->ij", weight_values, selected, selected)
            eigenvalues, eigenvectors = np.linalg.eigh(accumulator)
            updated = eigenvectors[:, int(np.argmax(eigenvalues))]
            if float(updated @ reference) < 0.0:
                updated = -updated
            converged = bool(
                np.isclose(abs(float(updated @ reference)), 1.0, rtol=0.0, atol=1e-12)
            )
            reference = updated
            if converged:
                break
        return Orientation(
            rotation=Rotation(quaternion=_canonicalize_quaternion(reference)),
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def spread_angles_deg(
        self,
        *,
        reference: Orientation | None = None,
        symmetry_aware: bool = True,
    ) -> np.ndarray:
        """Angular deviation of each member from a reference orientation.

        Purpose
        -------
        The dispersion measure behind grain orientation spread (GOS) and grain
        reference orientation deviation (GROD): how far each measurement lies
        from the grain's representative orientation.

        Parameters
        ----------
        reference : Orientation, optional
            The reference. Defaults to :meth:`mean_orientation` of this set, so
            the result is a spread about the set's own mean. Must share the set's
            frames.
        symmetry_aware : bool
            Reduce each deviation by symmetry (default ``True``).

        Returns
        -------
        np.ndarray
            ``(n,)`` angles in **degrees**.
        """

        resolved = reference if reference is not None else self.mean_orientation()
        if resolved.crystal_frame != self.crystal_frame:
            raise ValueError("spread reference must share the OrientationSet crystal frame.")
        if resolved.specimen_frame != self.specimen_frame:
            raise ValueError("spread reference must share the OrientationSet specimen frame.")
        reference_set = OrientationSet(
            quaternions=resolved.rotation.quaternion[None, :],
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )
        angles_rad = self.misorientation_angles_to(
            reference_set,
            symmetry_aware=symmetry_aware,
        )[:, 0]
        angles_deg = np.rad2deg(angles_rad)
        angles_deg = np.ascontiguousarray(angles_deg)
        angles_deg.setflags(write=False)
        return angles_deg

    def subset(self, indices: ArrayLike) -> OrientationSet:
        """The orientations at the given indices, as a new set.

        Accepts integer indices or a boolean mask. Frames, symmetry, phase, and
        provenance are preserved, so a masked subset stays fully interpretable.
        """

        return OrientationSet(
            quaternions=self.quaternions[np.asarray(indices)],
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )
