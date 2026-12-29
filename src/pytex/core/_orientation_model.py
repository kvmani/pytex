"""Single rotations, orientations and misorientations.

Private part of :mod:`pytex.core.orientation`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._angles import (
    rotation_angle_from_quaternion_rad,
)
from pytex.core._arrays import (
    as_float_array,
    normalize_quaternion,
    normalize_vector,
)
from pytex.core._orientation_euler import (
    _axis_angle_quaternion_for_axis,
    _euler_axes_for_convention,
    _matrix_to_repeated_axis_euler,
    specimen_direction_vector,
)
from pytex.core._orientation_inputs import (
    _coerce_direction_array,
    _plane_direction_rotation_matrices,
    _resolve_phase_symmetry,
)
from pytex.core._orientation_kernels import (
    _canonical_quaternion_index,
    _canonicalize_quaternion,
    _fundamental_region_key,
)
from pytex.core.batches import VectorSet
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalDirection, CrystalPlane, Phase
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import (
    CANONICAL_HEMISPHERE_DECIMALS,
    canonical_quaternions,
    matrices_to_quaternions,
    matrix_to_quaternion,
    quaternion_conjugate,
    quaternion_from_axis_angle,
    quaternion_multiply,
    quaternion_to_matrix,
    quaternions_from_rodrigues,
    quaternions_to_rodrigues,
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

if TYPE_CHECKING:
    from pytex.core._orientation_set import OrientationSet


@dataclass(frozen=True, slots=True)
class Rotation:
    """A rotation in three dimensions, stored as a unit quaternion.

    Purpose
    -------
    The frame-agnostic rotation primitive of the library. It carries the
    rotation algebra — composition, inversion, axis/angle, Euler, and
    Rodrigues representations — with no crystallographic meaning attached.
    When the rotation *does* relate a crystal to a specimen, use
    :class:`Orientation`, which adds the frames, symmetry, and phase that
    make the rotation interpretable.

    Convention
    ----------
    Quaternions are stored in ``(w, x, y, z)`` order and normalized on
    construction. Rotations act actively: ``as_matrix()`` returns ``R`` with
    ``v' = R v`` in one fixed frame. Because unit quaternions double-cover
    SO(3), ``q`` and ``-q`` are the same rotation; use :meth:`canonicalized`
    when arrays must compare equal.

    Attributes
    ----------
    quaternion : np.ndarray
        Unit quaternion in ``(w, x, y, z)`` order.
    provenance : ProvenanceRecord, optional
        Where the value came from.
    """

    quaternion: np.ndarray
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quaternion", normalize_quaternion(self.quaternion))

    @classmethod
    def identity(cls) -> Rotation:
        """The null rotation, quaternion ``(1, 0, 0, 0)``.

        Useful as the neutral element of :meth:`compose` and as an explicit
        starting point for accumulated rotations.
        """

        return cls(quaternion=np.array([1.0, 0.0, 0.0, 0.0]))

    @classmethod
    def from_matrix(cls, matrix: ArrayLike) -> Rotation:
        """Rotation from a 3x3 proper-orthogonal matrix.

        The matrix is interpreted actively: it is the matrix that
        :meth:`as_matrix` returns and that :meth:`apply` uses as
        ``v -> R v``. Input that is not a proper rotation (``det = +1``,
        orthonormal columns) is rejected.
        """

        return cls(quaternion=matrix_to_quaternion(matrix))

    @classmethod
    def from_axis_angle(cls, axis: ArrayLike, angle_rad: float) -> Rotation:
        """Rotation of ``angle_rad`` radians about ``axis``, right-handed.

        The axis need not be normalized; only its direction is used. This is
        the natural constructor for misorientation descriptions quoted in the
        literature as an angle about a crystal axis (e.g. a Sigma-3 twin as
        60 deg about ``<111>``).
        """

        return cls(quaternion=quaternion_from_axis_angle(axis, angle_rad))

    @classmethod
    def from_rodrigues(cls, rodrigues: ArrayLike, *, frank: bool = False) -> Rotation:
        """Rotation from Rodrigues (or Rodrigues-Frank) parameters.

        Parameters
        ----------
        rodrigues : ArrayLike
            A 3-vector ``tan(omega/2) * n`` when ``frank`` is ``False``, or a
            homogeneous 4-vector ``(n, tan(omega/2))`` when ``frank`` is
            ``True``. The Frank form keeps the axis separate from the
            magnitude, so it stays exactly invertible at ``omega = pi`` — the
            magnitude is the infinite projective coordinate there, which the
            inverse recognizes — whereas the 3-vector loses the axis in an
            overflowing product.
        frank : bool
            Select the homogeneous four-component form.
        """

        quaternions = quaternions_from_rodrigues(rodrigues, frank=frank)
        return cls(quaternion=quaternions[0])

    @classmethod
    def from_euler(
        cls,
        angle1: float,
        angle2: float,
        angle3: float,
        *,
        convention: str = "bunge",
        degrees: bool = True,
    ) -> Rotation:
        """Rotation from three Euler angles in a named convention.

        Purpose
        -------
        Build a rotation from the angle triple a texture measurement or a
        literature table quotes, without the caller having to know which axis
        sequence the convention implies.

        Parameters
        ----------
        angle1, angle2, angle3 : float
            The angle triple, in the order the convention names them.
        convention : str
            ``"bunge"`` (ZXZ, ``phi1, Phi, phi2``; the PyTex default and the
            texture-community standard), or ``"matthies"`` / ``"abg"``
            (both ZYZ, ``alpha, beta, gamma``). Aliases such as ``"zxz"`` and
            ``"zyz"`` are accepted.
        degrees : bool
            Interpret the angles as degrees (default) rather than radians.

        See Also
        --------
        from_bunge_euler, from_matthies_euler, from_abg_euler :
            Convention-specific spellings with named parameters.
        to_euler : The inverse.
        """

        angles = np.array([angle1, angle2, angle3], dtype=np.float64)
        if degrees:
            angles = np.deg2rad(angles)
        axes = _euler_axes_for_convention(convention)
        q1 = _axis_angle_quaternion_for_axis(axes[0], float(angles[0]))
        q2 = _axis_angle_quaternion_for_axis(axes[1], float(angles[1]))
        q3 = _axis_angle_quaternion_for_axis(axes[2], float(angles[2]))
        return cls(quaternion=quaternion_multiply(quaternion_multiply(q1, q2), q3))

    @classmethod
    def from_bunge_euler(
        cls,
        phi1: float,
        Phi: float,  # noqa: N803 - crystallographic notation is intentional
        phi2: float,
        *,
        degrees: bool = True,
    ) -> Rotation:
        """Rotation from Bunge ZXZ Euler angles ``(phi1, Phi, phi2)``.

        The convention of Bunge (1982) and of essentially all texture
        software; use this when reading Euler angles out of an EBSD file or a
        published ODF section.
        """

        return cls.from_euler(phi1, Phi, phi2, convention="bunge", degrees=degrees)

    @classmethod
    def from_matthies_euler(
        cls,
        alpha: float,
        beta: float,
        gamma: float,
        *,
        degrees: bool = True,
    ) -> Rotation:
        """Rotation from Matthies ZYZ Euler angles ``(alpha, beta, gamma)``.

        The convention used by the Matthies/Roe school of quantitative texture
        analysis; provided so data quoted in that convention need not be
        hand-converted to Bunge angles first.
        """

        return cls.from_euler(alpha, beta, gamma, convention="matthies", degrees=degrees)

    @classmethod
    def from_abg_euler(
        cls,
        alpha: float,
        beta: float,
        gamma: float,
        *,
        degrees: bool = True,
    ) -> Rotation:
        """Rotation from ZYZ ``(alpha, beta, gamma)`` Euler angles.

        Shares the ZYZ axis sequence with :meth:`from_matthies_euler` and is
        kept as a separate spelling so imported data can retain the name its
        source system used.
        """

        return cls.from_euler(alpha, beta, gamma, convention="abg", degrees=degrees)

    def as_matrix(self) -> np.ndarray:
        """The 3x3 proper-orthogonal matrix of this rotation.

        Active convention: the returned ``R`` maps a vector to its rotated
        image, ``v' = R v``, in a single fixed frame.
        """

        return quaternion_to_matrix(self.quaternion)

    def to_euler(
        self,
        *,
        convention: str = "bunge",
        degrees: bool = True,
    ) -> tuple[float, float, float]:
        """Euler angles of this rotation in a named convention.

        Purpose
        -------
        Recover the angle triple for reporting, export, or comparison with a
        literature value. The angles are wrapped into ``[0, 2*pi)``; at the
        gimbal-degenerate second angles (``Phi = 0`` or ``pi`` for Bunge) only
        the sum or difference of the outer angles is determined, and PyTex
        resolves the ambiguity by setting the third angle to zero.

        Parameters
        ----------
        convention : str
            ``"bunge"``, ``"matthies"``, or ``"abg"``; see :meth:`from_euler`.
        degrees : bool
            Return degrees (default) rather than radians.

        Returns
        -------
        tuple of float
            The three angles in the order the convention names them.
        """

        matrix = self.as_matrix()
        angles = np.mod(_matrix_to_repeated_axis_euler(matrix, convention=convention), 2.0 * np.pi)
        if degrees:
            angles_deg = np.rad2deg(angles)
            return (
                float(angles_deg[0]),
                float(angles_deg[1]),
                float(angles_deg[2]),
            )
        return (float(angles[0]), float(angles[1]), float(angles[2]))

    def to_bunge_euler(self, *, degrees: bool = True) -> tuple[float, float, float]:
        """Bunge ZXZ Euler angles ``(phi1, Phi, phi2)`` of this rotation."""

        return self.to_euler(convention="bunge", degrees=degrees)

    def to_matthies_euler(self, *, degrees: bool = True) -> tuple[float, float, float]:
        """Matthies ZYZ Euler angles ``(alpha, beta, gamma)`` of this rotation."""

        return self.to_euler(convention="matthies", degrees=degrees)

    def to_abg_euler(self, *, degrees: bool = True) -> tuple[float, float, float]:
        """ZYZ ``(alpha, beta, gamma)`` Euler angles of this rotation."""

        return self.to_euler(convention="abg", degrees=degrees)

    def to_rodrigues(self, *, frank: bool = False) -> np.ndarray:
        """Rodrigues (3-vector) or Rodrigues-Frank (4-vector) parameters.

        Rodrigues space is the natural setting for fundamental-zone geometry,
        because symmetry fundamental zones are convex polyhedra there. Pass
        ``frank=True`` for the homogeneous form, which keeps the axis separate
        from the magnitude and so stays exactly invertible at ``omega = pi``,
        where the 3-vector overflows and loses the axis.
        """

        return as_float_array(
            quaternions_to_rodrigues(self.quaternion[None, :], frank=frank)[0],
            shape=(4 if frank else 3,),
        )

    def compose(self, other: Rotation) -> Rotation:
        """This rotation followed in composition order by ``other``.

        Quaternion multiplication ``q_self * q_other``, so the matrix of the
        result is ``R_self @ R_other``: ``other`` acts on a vector first.
        Composition is not commutative; the order matters and is fixed here.
        """

        return Rotation(quaternion=quaternion_multiply(self.quaternion, other.quaternion))

    def inverse(self) -> Rotation:
        """The inverse rotation (quaternion conjugate).

        ``r.compose(r.inverse())`` is the identity to numerical precision.
        """

        return Rotation(quaternion=quaternion_conjugate(self.quaternion))

    def canonicalized(self) -> Rotation:
        """The same rotation with a sign-canonical quaternion.

        Unit quaternions double-cover SO(3): ``q`` and ``-q`` are the same
        rotation. This picks one representative deterministically, so that
        quaternion arrays can be compared, hashed, or averaged without the
        sign ambiguity leaking into the result.
        """

        return Rotation(quaternion=_canonicalize_quaternion(self.quaternion))

    @property
    def angle_rad(self) -> float:
        """Rotation angle in radians, in ``[0, pi]``.

        Taken from ``|q_w|``, so the double-cover sign never produces an
        angle above ``pi``. This is the raw rotation angle; it is *not*
        symmetry-reduced, so for a crystal misorientation use
        :meth:`Misorientation.disorientation` instead.
        """

        return float(rotation_angle_from_quaternion_rad(self.quaternion))

    @property
    def angle_deg(self) -> float:
        """Rotation angle in degrees, in ``[0, 180]``. See :attr:`angle_rad`."""

        return float(np.rad2deg(self.angle_rad))

    @property
    def axis(self) -> np.ndarray:
        """Unit rotation axis in the frame the rotation acts on.

        For a rotation angle of zero the axis is undefined; ``[0, 0, 1]`` is
        returned by convention so downstream code always receives a unit
        vector.
        """

        # |v| rather than sqrt(1 - w^2), which cancels to zero for rotations
        # under about 1e-8 rad; the threshold is quaternions_to_axes_angles',
        # so the scalar and batched axes agree for small rotations.
        sin_half = float(np.linalg.norm(self.quaternion[1:]))
        if sin_half <= 1e-12:
            return as_float_array([0.0, 0.0, 1.0], shape=(3,))
        return normalize_vector(self.quaternion[1:] / sin_half)

    def distance_to(self, other: Rotation) -> float:
        """Geodesic angle (radians) between two rotations on SO(3).

        The angle of the relative rotation ``other * self^-1``, in
        ``[0, pi]``. This is the bi-invariant Riemannian metric on SO(3) and
        the right notion of "how different" two rotations are. It ignores
        crystal symmetry: for symmetry-aware separation of two crystal
        orientations use :meth:`Orientation.distance_to`.
        """

        return other.compose(self.inverse()).angle_rad

    def apply(self, vectors: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Actively rotate vectors, ``v -> R v``.

        Accepts a single 3-vector, an ``(n, 3)`` array, or a
        :class:`~pytex.core.batches.VectorSet`. A ``VectorSet`` in, a
        ``VectorSet`` out with its reference frame preserved — a bare
        rotation does not change which frame the vectors live in, unlike
        :meth:`Orientation.map_crystal_vector`, which does.
        """

        matrix = self.as_matrix()
        if isinstance(vectors, VectorSet):
            transformed = vectors.values @ matrix.T
            return VectorSet(
                values=transformed,
                reference_frame=vectors.reference_frame,
                provenance=vectors.provenance,
            )
        array = np.asarray(vectors, dtype=np.float64)
        if array.shape[-1] != 3:
            raise ValueError("Input vectors must end with dimension 3.")
        transformed = array @ matrix.T
        transformed = np.ascontiguousarray(transformed)
        transformed.setflags(write=False)
        return transformed

    def apply_inverse(self, vectors: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Rotate vectors by the inverse rotation, ``v -> R^T v``.

        Equivalent to ``rotation.inverse().apply(vectors)`` and provided so
        the round trip reads clearly at call sites.
        """

        return self.inverse().apply(vectors)


@dataclass(frozen=True, slots=True)
class Orientation:
    """A crystal orientation: the rotation taking crystal axes to specimen axes.

    Purpose
    -------
    The central object of texture analysis. It is a :class:`Rotation` that
    additionally knows *which* frames it relates, *what* crystal symmetry
    applies, and *which* phase it belongs to — the information without which
    an orientation cannot be compared, reduced, or averaged correctly.

    Convention
    ----------
    Crystal-to-specimen throughout: ``as_matrix()`` returns ``g`` with
    ``v_specimen = g v_crystal``. Misorientations are formed in the crystal
    frame as ``g_1^-1 g_2``, matching MTEX.

    Attributes
    ----------
    rotation : Rotation
        The underlying rotation.
    crystal_frame : ReferenceFrame
        Must belong to the crystal domain; enforced at construction.
    specimen_frame : ReferenceFrame
        Must belong to the specimen domain; enforced at construction.
    symmetry : SymmetrySpec, optional
        Crystal symmetry. Its reference frame must match ``crystal_frame``.
        Without it, no symmetry reduction is applied and orientations that
        are physically identical will compare as different.
    phase : Phase, optional
        Supplies the lattice for Miller-index work; must be consistent with
        ``crystal_frame`` and ``symmetry``.
    provenance : ProvenanceRecord, optional

    See Also
    --------
    OrientationSet : The vectorized batch form, which every map-scale
        calculation should use.
    """

    rotation: Rotation
    crystal_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    symmetry: SymmetrySpec | None = None
    phase: Phase | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.crystal_frame.domain is not FrameDomain.CRYSTAL:
            raise ValueError("Orientation.crystal_frame must belong to the crystal domain.")
        if self.specimen_frame.domain is not FrameDomain.SPECIMEN:
            raise ValueError("Orientation.specimen_frame must belong to the specimen domain.")
        if self.symmetry is not None and self.symmetry.reference_frame != self.crystal_frame:
            raise ValueError(
                "Orientation.symmetry.reference_frame must match Orientation.crystal_frame."
            )
        if self.phase is not None:
            if self.phase.crystal_frame != self.crystal_frame:
                raise ValueError("Orientation.phase.crystal_frame must match crystal_frame.")
            if self.symmetry is not None and self.phase.symmetry != self.symmetry:
                raise ValueError("Orientation.phase.symmetry must match Orientation.symmetry.")

    @classmethod
    def from_euler(
        cls,
        angle1: float,
        angle2: float,
        angle3: float,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        convention: str = "bunge",
        degrees: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Crystal orientation from Euler angles.

        Purpose
        -------
        The standard entry point for measured orientation data: EBSD vendors,
        LaboTex, MTEX and the texture literature all quote Euler angles, and
        this constructor attaches the frame, symmetry, and phase meaning that
        a bare angle triple lacks.

        Parameters
        ----------
        angle1, angle2, angle3 : float
            The Euler triple in the order ``convention`` names them.
        crystal_frame : ReferenceFrame, optional
            The crystal-domain frame. Optional only when ``phase`` is given,
            in which case the phase's crystal frame is used.
        specimen_frame : ReferenceFrame
            The specimen-domain frame the orientation maps into (RD/TD/ND for
            rolled sheet, for example). Required, because an orientation is
            meaningless without knowing which specimen axes it refers to.
        symmetry : SymmetrySpec, optional
            Crystal symmetry; inferred from ``phase`` when omitted.
        phase : Phase, optional
            Supplies both crystal frame and symmetry, and lets downstream code
            reach the lattice for Miller-index work.
        convention : str
            ``"bunge"`` (default), ``"matthies"``, or ``"abg"``.
        degrees : bool
            Interpret the angles as degrees (default).
        provenance : ProvenanceRecord, optional
            Where the value came from; carried through derived objects.

        Returns
        -------
        Orientation
            The crystal-to-specimen orientation, not symmetry-reduced. Call
            :meth:`project_to_fundamental_region` if you need a canonical
            representative.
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
            rotation=Rotation.from_euler(
                angle1,
                angle2,
                angle3,
                convention=convention,
                degrees=degrees,
            ),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_axis_angle(
        cls,
        axis: str | ArrayLike,
        angle_rad: float,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Crystal orientation from a rotation axis and angle.

        ``axis`` may be a vector in the specimen frame or one of the named
        specimen directions ``"RD"``, ``"TD"``, ``"ND"``, ``"x"``, ``"y"``,
        ``"z"``, which makes rotations about the sheet axes readable at the
        call site. The remaining arguments carry the meaning given in
        :meth:`from_euler`.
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
        axis_vector = specimen_direction_vector(axis) if isinstance(axis, str) else axis
        return cls(
            rotation=Rotation.from_axis_angle(axis_vector, angle_rad),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_matrix(
        cls,
        matrix: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Crystal orientation from a 3x3 crystal-to-specimen rotation matrix.

        Use this when the orientation is already available as the matrix ``g`` —
        from an external tool, or after building it from two pairs of parallel
        directions. The matrix must be proper orthogonal. Remaining arguments
        carry the meaning given in :meth:`from_euler`.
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
            rotation=Rotation.from_matrix(matrix),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_quaternion(
        cls,
        quaternion: ArrayLike,
        *,
        crystal_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame,
        symmetry: SymmetrySpec | None = None,
        phase: Phase | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Crystal orientation from a unit quaternion in ``(w, x, y, z)`` order.

        The storage order is fixed repository-wide; see
        ``docs/standards/notation_and_conventions.md``. The quaternion is
        normalized on construction, and its sign is not canonicalized — ``q``
        and ``-q`` describe the same orientation but store different arrays.
        Remaining arguments carry the meaning given in :meth:`from_euler`.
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
            rotation=Rotation(quaternion=np.asarray(quaternion, dtype=np.float64)),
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
    ) -> Orientation:
        """Crystal orientation from Rodrigues or Rodrigues-Frank parameters.

        Pass ``frank=True`` for the homogeneous 4-vector form, which stays
        finite at a rotation angle of ``pi`` where the 3-vector diverges.
        Remaining arguments carry the meaning given in :meth:`from_euler`.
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
            rotation=Rotation.from_rodrigues(rodrigues, frank=frank),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=symmetry,
            phase=phase,
            provenance=provenance,
        )

    @classmethod
    def from_plane_direction(
        cls,
        plane: CrystalPlane,
        direction: CrystalDirection,
        *,
        specimen_frame: ReferenceFrame,
        specimen_plane_normal: ArrayLike = (0.0, 0.0, 1.0),
        specimen_direction: ArrayLike = (1.0, 0.0, 0.0),
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Orientation from a crystal plane and an in-plane crystal direction.

        Purpose
        -------
        Build the orientation that a rolling-texture component is *named* by:
        ``(hkl)[uvw]`` means the plane ``(hkl)`` lies in the sheet plane and the
        direction ``[uvw]`` points along the rolling direction. This constructor
        turns that statement into a concrete orientation.

        Parameters
        ----------
        plane : CrystalPlane
            The crystal plane whose normal is aligned to ``specimen_plane_normal``.
        direction : CrystalDirection
            An in-plane crystal direction aligned to ``specimen_direction``. It
            need not be exactly perpendicular to the plane normal; the component
            along the normal is removed, so a slightly inconsistent pair still
            yields a proper rotation.
        specimen_frame : ReferenceFrame
            The specimen-domain target frame.
        specimen_plane_normal, specimen_direction : ArrayLike
            The specimen-frame axes that the plane normal and the direction are
            aligned to; the defaults give the usual sheet convention of the plane
            normal along ND and the direction along RD.

        Returns
        -------
        Orientation
            Carrying the phase, symmetry, and crystal frame of ``plane``.

        See Also
        --------
        from_miller : The same construction accepting raw index triples and
            named specimen directions.
        """

        if plane.phase != direction.phase:
            raise ValueError("plane.phase must match direction.phase.")
        matrices = _plane_direction_rotation_matrices(
            crystal_normals=plane.normal[None, :],
            crystal_directions=direction.unit_vector[None, :],
            specimen_normals=_coerce_direction_array(
                specimen_plane_normal,
                size=1,
                name="specimen_plane_normal",
            ),
            specimen_directions=_coerce_direction_array(
                specimen_direction,
                size=1,
                name="specimen_direction",
            ),
        )
        return cls(
            rotation=Rotation.from_matrix(matrices[0]),
            crystal_frame=plane.phase.crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=plane.phase.symmetry,
            phase=plane.phase,
            provenance=provenance,
        )

    @classmethod
    def from_miller(
        cls,
        plane: CrystalPlane | ArrayLike,
        direction: CrystalDirection | ArrayLike,
        *,
        specimen_frame: ReferenceFrame,
        phase: Phase | None = None,
        specimen_plane_normal: str | ArrayLike = "ND",
        specimen_direction: str | ArrayLike = "RD",
        provenance: ProvenanceRecord | None = None,
    ) -> Orientation:
        """Orientation from ``(hkl)[uvw]`` indices, the texture-component spelling.

        Purpose
        -------
        The convenience form of :meth:`from_plane_direction`: it accepts bare
        index triples together with a ``phase``, and accepts the specimen axes
        by name, so a named texture component transcribes directly. The copper
        component ``{112}<111>`` on a cubic phase, for example, is
        ``Orientation.from_miller((1, 1, 2), (1, 1, -1), phase=phase,
        specimen_frame=frame)``.

        Parameters
        ----------
        plane, direction : CrystalPlane / CrystalDirection or ArrayLike
            Either the typed objects, or index triples together with ``phase``.
        specimen_frame : ReferenceFrame
            The specimen-domain target frame.
        phase : Phase, optional
            Required when the indices are passed as raw arrays.
        specimen_plane_normal, specimen_direction : str or ArrayLike
            Specimen axes, by name (``"ND"``, ``"RD"``, ``"TD"``, ``"x"``,
            ``"y"``, ``"z"``) or as vectors. Defaults are ``ND`` and ``RD``.

        Returns
        -------
        Orientation
            The single orientation described by the index pair.
        """

        from pytex.core._orientation_set import OrientationSet
        orientations = OrientationSet.from_plane_direction(
            plane,
            direction,
            specimen_frame=specimen_frame,
            phase=phase,
            specimen_plane_normal=specimen_direction_vector(specimen_plane_normal),
            specimen_direction=specimen_direction_vector(specimen_direction),
            provenance=provenance,
        )
        if len(orientations) != 1:
            raise ValueError("Orientation.from_miller requires scalar plane and direction inputs.")
        return orientations[0]

    def as_matrix(self) -> np.ndarray:
        """The 3x3 crystal-to-specimen orientation matrix ``g``.

        ``g`` maps a vector expressed in the crystal frame to the same physical
        vector expressed in the specimen frame, matching the repository-wide
        orientation-as-crystal-to-specimen convention.
        """

        return self.rotation.as_matrix()

    def map_crystal_vector(self, vector: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Express a crystal-frame vector in the specimen frame.

        Purpose
        -------
        The forward action of the orientation: it answers "where does this
        crystal direction point in the specimen?" — the computation behind
        every pole figure.

        Parameters
        ----------
        vector : ArrayLike or VectorSet
            A 3-vector, or a ``VectorSet`` whose reference frame must equal
            :attr:`crystal_frame` (checked, not assumed).

        Returns
        -------
        np.ndarray or VectorSet
            The same physical vector in :attr:`specimen_frame`. A ``VectorSet``
            in gives a ``VectorSet`` out, re-framed to the specimen domain.

        See Also
        --------
        map_sample_vector_to_crystal : The inverse direction.
        """

        if isinstance(vector, VectorSet):
            if vector.reference_frame != self.crystal_frame:
                raise ValueError("VectorSet.reference_frame must match Orientation.crystal_frame.")
            return VectorSet(
                values=vector.values @ self.rotation.as_matrix().T,
                reference_frame=self.specimen_frame,
                provenance=vector.provenance,
            )
        return as_float_array(
            np.asarray(vector, dtype=np.float64) @ self.rotation.as_matrix().T,
            shape=(3,),
        )

    def map_sample_vector_to_crystal(self, vector: ArrayLike | VectorSet) -> np.ndarray | VectorSet:
        """Express a specimen-frame vector in the crystal frame.

        The inverse of :meth:`map_crystal_vector`, and the computation behind
        every inverse pole figure: it answers "which crystal direction is
        parallel to this specimen axis?". A ``VectorSet`` argument must carry
        :attr:`specimen_frame` and is returned re-framed to the crystal domain.
        """

        if isinstance(vector, VectorSet):
            if vector.reference_frame != self.specimen_frame:
                raise ValueError("VectorSet.reference_frame must match Orientation.specimen_frame.")
            inverse = self.rotation.inverse().as_matrix()
            return VectorSet(
                values=vector.values @ inverse.T,
                reference_frame=self.crystal_frame,
                provenance=vector.provenance,
            )
        inverse = self.rotation.inverse().as_matrix()
        return as_float_array(np.asarray(vector, dtype=np.float64) @ inverse.T, shape=(3,))

    def equivalent_orientations(
        self,
        specimen_symmetry: SymmetrySpec | None = None,
    ) -> OrientationSet:
        """All symmetrically equivalent expressions of this orientation.

        Purpose
        -------
        Enumerate the orbit of ``g`` under the crystal symmetry operators on the
        right and, optionally, the specimen (statistical) symmetry operators on
        the left. Every member describes the same physical crystal; which one a
        measurement happens to report is arbitrary, which is exactly why
        orientation comparisons must be symmetry-aware.

        Parameters
        ----------
        specimen_symmetry : SymmetrySpec, optional
            Specimen symmetry to include on the left (for example orthorhombic
            sample symmetry for a rolled sheet). Its reference frame must match
            :attr:`specimen_frame`. Omitting it means triclinic specimen
            symmetry — the honest default for a single measured orientation.

        Returns
        -------
        OrientationSet
            ``n_specimen * n_crystal`` orientations, unreduced and in
            enumeration order.
        """

        from pytex.core._orientation_set import OrientationSet
        if (
            specimen_symmetry is not None
            and specimen_symmetry.reference_frame != self.specimen_frame
        ):
            raise ValueError(
                "specimen_symmetry.reference_frame must match Orientation.specimen_frame."
            )
        left_operators = (
            specimen_symmetry.operators
            if specimen_symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        right_operators = (
            self.symmetry.operators
            if self.symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        base = self.as_matrix()
        matrices = np.stack(
            [
                left_operator @ base @ right_operator
                for left_operator in left_operators
                for right_operator in right_operators
            ],
            axis=0,
        )
        quaternions = np.stack([matrix_to_quaternion(matrix) for matrix in matrices], axis=0)
        return OrientationSet(
            quaternions=quaternions,
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def canonicalize(self, specimen_symmetry: SymmetrySpec | None = None) -> Orientation:
        """The sign-canonical representative of the symmetry orbit.

        Chooses one member of :meth:`equivalent_orientations` by a fixed
        quaternion-ordering rule, so equal orientations always yield equal
        arrays. Use it for hashing, grouping, or deduplication. For the
        representative that is also *geometrically* canonical — the one lying
        in the fundamental region — use :meth:`project_to_fundamental_region`.
        """

        equivalents = self.equivalent_orientations(specimen_symmetry=specimen_symmetry)
        index = _canonical_quaternion_index(equivalents.quaternions)
        return Orientation(
            rotation=Rotation(equivalents.quaternions[index]),
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def fundamental_region_key(
        self,
        *,
        specimen_symmetry: SymmetrySpec | None = None,
    ) -> tuple[float, float, float, float]:
        """A hashable key identifying the symmetry class of this orientation.

        Two symmetrically equivalent orientations produce the same key, which is
        derived from the quaternion of the fundamental-region representative.
        Intended for grouping and set membership, not for metric comparison —
        nearby orientations do not have nearby keys.
        """

        projected = self.project_to_exact_fundamental_region(specimen_symmetry=specimen_symmetry)
        return _fundamental_region_key(projected.rotation, projected.symmetry)

    def project_to_fundamental_region(
        self,
        specimen_symmetry: SymmetrySpec | None = None,
        reference_orientation: Orientation | None = None,
    ) -> Orientation:
        """The representative of this orientation inside the fundamental region.

        Purpose
        -------
        Reduce the symmetry-equivalent orbit to one canonical member, so that
        orientations can be compared, averaged, or plotted without the arbitrary
        choice of symmetry operator polluting the result.

        Parameters
        ----------
        specimen_symmetry : SymmetrySpec, optional
            Specimen symmetry to include in the orbit; see
            :meth:`equivalent_orientations`.
        reference_orientation : Orientation, optional
            When given, pick the orbit member *closest to this reference* rather
            than the globally canonical one. This is what makes grain reference
            orientation deviation (GROD) and grain averaging behave: every member
            of a grain is expressed in the branch nearest the grain reference, so
            no spurious symmetry jumps appear across the grain.

        Returns
        -------
        Orientation
            The chosen representative, carrying the original frames, symmetry,
            phase, and provenance.
        """

        return self.project_to_exact_fundamental_region(
            specimen_symmetry=specimen_symmetry,
            reference_orientation=reference_orientation,
        )

    def project_to_exact_fundamental_region(
        self,
        specimen_symmetry: SymmetrySpec | None = None,
        reference_orientation: Orientation | None = None,
    ) -> Orientation:
        """Exact fundamental-region projection by explicit orbit enumeration.

        Identical in contract to :meth:`project_to_fundamental_region`, which
        delegates here. The name records that the reduction is exact — every
        symmetry operator is applied and the best member selected — rather than
        approximated by inequality tests on Rodrigues coordinates.
        """

        equivalents = self.equivalent_orientations(specimen_symmetry=specimen_symmetry)
        if reference_orientation is None:
            keys = [
                _fundamental_region_key(Rotation(quaternion), self.symmetry)
                for quaternion in equivalents.quaternions
            ]
            index = int(min(range(len(keys)), key=keys.__getitem__))
        else:
            if reference_orientation.crystal_frame != self.crystal_frame:
                raise ValueError(
                    "reference_orientation.crystal_frame must match Orientation.crystal_frame."
                )
            if reference_orientation.specimen_frame != self.specimen_frame:
                raise ValueError(
                    "reference_orientation.specimen_frame must match Orientation.specimen_frame."
                )
            index = int(
                np.argmin(
                    [
                        Orientation(
                            rotation=Rotation(quaternion),
                            crystal_frame=self.crystal_frame,
                            specimen_frame=self.specimen_frame,
                            symmetry=self.symmetry,
                            phase=self.phase,
                            provenance=self.provenance,
                        ).distance_to(reference_orientation, symmetry_aware=False)
                        for quaternion in equivalents.quaternions
                    ]
                )
            )
        return Orientation(
            rotation=Rotation(equivalents.quaternions[index]),
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=self.symmetry,
            phase=self.phase,
            provenance=self.provenance,
        )

    def is_in_fundamental_region(
        self,
        *,
        specimen_symmetry: SymmetrySpec | None = None,
        atol: float = 1e-10,
    ) -> bool:
        """Whether this orientation already is its own canonical representative.

        Compares the sign-canonical quaternion against the one returned by
        :meth:`project_to_exact_fundamental_region`. Useful as a test-suite
        assertion and to skip redundant reductions.

        Parameters
        ----------
        specimen_symmetry : SymmetrySpec, optional
            Specimen symmetry to include in the orbit.
        atol : float
            Absolute tolerance on the quaternion comparison.
        """

        projected = self.project_to_exact_fundamental_region(specimen_symmetry=specimen_symmetry)
        return bool(
            np.allclose(
                _canonicalize_quaternion(self.rotation.quaternion),
                _canonicalize_quaternion(projected.rotation.quaternion),
                atol=atol,
            )
        )

    def misorientation_to(
        self,
        other: Orientation,
        *,
        reduce_by_symmetry: bool = True,
    ) -> Misorientation:
        """The misorientation from this orientation to ``other``.

        Purpose
        -------
        The crystal-frame rotation relating two grains — the quantity behind
        grain-boundary character, twin identification, and
        orientation-relationship analysis.

        Convention
        ----------
        Computed as ``g_self^-1 . g_other`` in the crystal frame, matching MTEX.
        Both orientations must share crystal frame, specimen frame, and (when
        both declare one) phase; a mismatch raises rather than silently
        producing a meaningless rotation.

        Parameters
        ----------
        other : Orientation
            The second orientation.
        reduce_by_symmetry : bool
            When ``True`` (default) the returned object is reduced to the
            disorientation — the symmetry-equivalent representative with the
            smallest rotation angle. When ``False`` the raw relative rotation is
            kept.

        Returns
        -------
        Misorientation
            Carrying the crystal frame and the symmetry needed to interpret it.
        """

        if self.crystal_frame != other.crystal_frame:
            raise ValueError("Misorientation requires the same crystal frame.")
        if self.specimen_frame != other.specimen_frame:
            raise ValueError("Misorientation requires the same specimen frame.")
        if self.phase is not None and other.phase is not None and self.phase != other.phase:
            raise ValueError("Misorientation requires matching phases when both are specified.")
        # Crystal-frame misorientation (MTEX convention inv(o1) * o2): crystal
        # symmetry then acts as fixed left/right operator products, which is
        # what Misorientation.disorientation() enumerates.
        delta = self.rotation.inverse().compose(other.rotation)
        misorientation = Misorientation(
            rotation=delta,
            left_symmetry=self.symmetry,
            right_symmetry=other.symmetry,
            provenance=self.provenance or other.provenance,
        )
        if reduce_by_symmetry:
            return misorientation.disorientation()
        return misorientation

    def distance_to(self, other: Orientation, *, symmetry_aware: bool = True) -> float:
        """Angular distance in radians between two crystal orientations.

        With ``symmetry_aware=True`` (the default) this is the disorientation
        angle: the smallest rotation angle over all symmetry equivalents, in
        ``[0, pi]`` and bounded by the symmetry's maximum disorientation
        (62.8 degrees for cubic-cubic). With ``symmetry_aware=False`` it is the
        plain SO(3) geodesic angle, which is only meaningful for orientations
        already reduced to a common symmetry branch.
        """

        return self.misorientation_to(other, reduce_by_symmetry=symmetry_aware).angle_rad


@dataclass(frozen=True, slots=True)
class Misorientation:
    """The rotation relating two crystal orientations, in the crystal frame.

    Purpose
    -------
    The quantity behind grain-boundary character, twin identification, CSL
    classification, and orientation-relationship analysis. It carries the
    symmetry groups of both sides, which is what allows it to be reduced to
    the physically meaningful *disorientation*.

    Convention
    ----------
    Formed as ``g_1^-1 g_2`` in the crystal frame. The stored rotation is not
    necessarily reduced; call :meth:`disorientation` for the
    symmetry-minimal representative, which is what
    :meth:`Orientation.misorientation_to` returns by default.

    Attributes
    ----------
    rotation : Rotation
        The relative rotation.
    left_symmetry, right_symmetry : SymmetrySpec, optional
        Symmetry groups of the two crystals. Both are needed for reduction;
        they differ for an interphase misorientation.
    provenance : ProvenanceRecord, optional
    """

    rotation: Rotation
    left_symmetry: SymmetrySpec | None = None
    right_symmetry: SymmetrySpec | None = None
    provenance: ProvenanceRecord | None = None

    def as_matrix(self) -> np.ndarray:
        """The 3x3 matrix of the misorientation, in the crystal frame."""

        return self.rotation.as_matrix()

    @property
    def angle_rad(self) -> float:
        """Misorientation angle in radians, in ``[0, pi]``.

        This is the angle of the *stored* representative. Call
        :meth:`disorientation` first if you need the symmetry-reduced minimum;
        :meth:`Orientation.misorientation_to` already does so by default.
        """

        return self.rotation.angle_rad

    @property
    def angle_deg(self) -> float:
        """Misorientation angle in degrees. See :attr:`angle_rad`."""

        return self.rotation.angle_deg

    def disorientation(self, *, grain_exchange: bool = False) -> Misorientation:
        """The symmetry-reduced representative of this misorientation.

        Purpose
        -------
        A misorientation between two crystals is defined only up to the symmetry
        of both: the physically meaningful quantity is the *disorientation*, the
        orbit member with the smallest rotation angle, which lies in the
        misorientation fundamental zone. Grain-boundary character, twin
        identification, and CSL classification are all statements about the
        disorientation, not about an arbitrary representative.

        Method
        ------
        Enumerates ``S_left . m . S_right^T`` over both symmetry groups and
        selects the member with the canonical fundamental-region key, which for
        equal-angle ties picks a deterministic representative rather than one
        decided by floating-point noise.

        Parameters
        ----------
        grain_exchange : bool
            Also reduce by exchanging the two crystals, ``m -> m^-1``, which
            is a symmetry of a boundary between two grains of the same phase
            (the "grain exchange" or "switching" symmetry of Grimmer and of
            Morawiec; MTEX's ``antipodal`` misorientations). Only allowed when
            both sides carry the same symmetry. The angle is unchanged, and
            ``m`` and ``m^-1`` give the same representative. The axis lands in
            the conventional sector, half the size of the default one: for
            cubic-cubic the standard triangle, ``u >= v >= w >= 0``
            (Mackenzie's zone); for hexagonal, tetragonal and orthorhombic
            groups ``z >= 0`` with the azimuth in ``[0, 30]``, ``[0, 45]`` and
            ``[0, 90]`` degrees. Trigonal and lower groups keep the canonical
            key order (largest ``x``, then ``y``, then ``z``), which does not
            force ``z >= 0``. The returned rotation may then map the second
            crystal to the first, so use it to *report* a boundary, not to
            transform one orientation into the other.

        Returns
        -------
        Misorientation
            The reduced representative, carrying the same symmetry groups. For
            cubic-cubic symmetry its angle never exceeds 62.8 degrees.

        Notes
        -----
        Without ``grain_exchange`` the representative is reduced by the two
        crystal symmetries only, so its axis ranges over twice the
        conventional sector (for cubic-cubic, the standard triangle and its
        ``w < 0`` mirror), and ``m`` and ``m^-1`` may report different axes.
        """

        left_operators = (
            self.left_symmetry.operators
            if self.left_symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        right_operators = (
            self.right_symmetry.operators
            if self.right_symmetry is not None
            else np.eye(3, dtype=np.float64)[None, :, :]
        )
        if grain_exchange and self.left_symmetry != self.right_symmetry:
            raise ValueError(
                "grain_exchange requires the same symmetry on both sides; an interphase "
                "misorientation has no exchange symmetry."
            )
        bases = [self.as_matrix()]
        if grain_exchange:
            bases.append(bases[0].T)
        # Every S_l . m . S_r^T at once, ordered (base, left, right) as the
        # nested enumeration was, so equal keys still resolve to the same member.
        candidates = np.einsum(
            "lij,bjk,rmk->blrim", left_operators, np.stack(bases), right_operators
        ).reshape(-1, 3, 3)
        quaternions = matrices_to_quaternions(candidates)
        # The canonical fundamental-region key of every candidate, the batched
        # form of _exact_fundamental_region_key_from_quaternion; a stable sort
        # keeps the first of equal keys, as min() over the tuples did.
        canonical = canonical_quaternions(quaternions)
        keys = -np.round(canonical, decimals=CANONICAL_HEMISPHERE_DECIMALS)
        index = int(np.lexsort((keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))[0])
        return Misorientation(
            rotation=Rotation(quaternions[index]),
            left_symmetry=self.left_symmetry,
            right_symmetry=self.right_symmetry,
            provenance=self.provenance,
        )
