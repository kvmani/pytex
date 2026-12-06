from __future__ import annotations

from typing import Any, Literal

import numpy as np

from pytex.adapters.orix_miller import _rounded_int_rows, to_orix_phase
from pytex.core.batches import RotationSet
from pytex.core.conventions import BasisKind
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalDirection, CrystalPlane, MillerIndex, Phase
from pytex.core.orientation import Orientation, OrientationSet, Rotation
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec

_PROPER_POINT_GROUP_TO_ORIX = {
    "1": "C1",
    "2": "C2",
    "222": "D2",
    "3": "C3",
    "32": "D3",
    "4": "C4",
    "422": "D4",
    "6": "C6",
    "622": "D6",
    "23": "T",
    "432": "O",
}


def _orix_types() -> tuple[Any, Any, Any, Any, Any]:
    """The orix types this adapter converts to and from.

    orix is a required dependency, so this cannot fail for a reason worth
    recovering from. It is still imported at call time rather than at module
    import, because orix pulls in a substantial stack and `pytex.adapters` must
    not make every PyTex import pay for it.
    """

    from orix.crystal_map import Phase as OrixPhase
    from orix.quaternion import Orientation as OrixOrientation
    from orix.quaternion import Rotation as OrixRotation
    from orix.quaternion import symmetry as orix_symmetry
    from orix.vector import Miller as OrixMiller

    return OrixPhase, OrixOrientation, OrixRotation, orix_symmetry, OrixMiller


def _quaternion_array_from_orix(obj: Any, *, name: str) -> tuple[np.ndarray, bool]:
    source = getattr(obj, "data", obj)
    array = np.asarray(source, dtype=np.float64)
    if array.shape == (4,):
        return np.ascontiguousarray(array[None, :], dtype=np.float64), True
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{name} must expose quaternion data with shape (4,) or (n, 4).")
    return np.ascontiguousarray(array, dtype=np.float64), int(array.shape[0]) == 1


def to_orix_symmetry(symmetry: SymmetrySpec) -> Any:
    """Convert a PyTex symmetry specification to an orix symmetry object.
    """

    _, _, _, orix_symmetry, _ = _orix_types()
    attribute = _PROPER_POINT_GROUP_TO_ORIX[symmetry.proper_point_group]
    return getattr(orix_symmetry, attribute)


def from_orix_symmetry(orix_symmetry: Any, *, reference_frame: ReferenceFrame) -> SymmetrySpec:
    """Convert an orix symmetry to a PyTex specification, attaching a frame.

    The reference frame must be supplied: orix symmetries carry no PyTex
    frame identity, and inventing one would silently assert an alignment.
    """

    point_group = str(getattr(orix_symmetry, "name", "")).strip()
    if not point_group:
        raise ValueError("Unable to derive a point-group name from the orix symmetry object.")
    return SymmetrySpec.from_point_group(point_group, reference_frame=reference_frame)


def to_orix_rotation(rotations: Rotation | RotationSet) -> Any:
    """Convert PyTex rotations to an orix ``Rotation``.

    Accepts a single rotation or a batch.
    """

    _, _, orix_rotation_cls, _, _ = _orix_types()
    quaternions = (
        rotations.quaternion[None, :]
        if isinstance(rotations, Rotation)
        else rotations.quaternions
    )
    return orix_rotation_cls(quaternions)


def from_orix_rotation(
    rotation: Any,
    *,
    provenance: ProvenanceRecord | None = None,
) -> Rotation | RotationSet:
    """Convert an orix ``Rotation`` to PyTex rotations.

    Returns a single rotation for a scalar input and a batch otherwise.
    """

    quaternions, scalar = _quaternion_array_from_orix(rotation, name="orix rotation")
    if scalar:
        return Rotation(quaternion=quaternions[0], provenance=provenance)
    return RotationSet(quaternions=quaternions, provenance=provenance)


def _convert_orientation_direction(
    quaternions: np.ndarray, direction: Literal["lab2crystal", "crystal2lab"]
) -> np.ndarray:
    """Reverse the quaternion mapping when translating between frame conventions."""

    if direction == "lab2crystal":
        converted = quaternions.copy()
        converted[..., 1:] *= -1
        return converted
    if direction == "crystal2lab":
        return quaternions
    raise ValueError("direction must be 'lab2crystal' or 'crystal2lab'.")


def to_orix_orientation(
    orientations: Orientation | OrientationSet,
    *,
    direction: Literal["lab2crystal", "crystal2lab"] = "lab2crystal",
) -> Any:
    """Convert PyTex orientations to an orix ``Orientation``.

    Accepts a single orientation or a batch. The default follows orix's
    specimen-to-crystal convention. Use ``direction="crystal2lab"`` when the
    consumer expects PyTex's crystal-to-specimen mapping. Frame identities
    and the owning phase cannot be attached to an orix orientation.
    """

    _, orix_orientation_cls, _, _, _ = _orix_types()
    if isinstance(orientations, Orientation):
        quaternions = orientations.rotation.quaternion[None, :]
        symmetry = orientations.symmetry
    else:
        quaternions = orientations.quaternions
        symmetry = orientations.symmetry
    orix_orientation = orix_orientation_cls(_convert_orientation_direction(quaternions, direction))
    if symmetry is not None:
        orix_orientation.symmetry = to_orix_symmetry(symmetry)
    return orix_orientation


def from_orix_orientation(
    orientation: Any,
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    direction: Literal["lab2crystal", "crystal2lab"] = "lab2crystal",
    symmetry: SymmetrySpec | None = None,
    phase: Phase | None = None,
    provenance: ProvenanceRecord | None = None,
) -> Orientation | OrientationSet:
    """Convert an orix ``Orientation`` to PyTex orientations.

    The crystal and specimen frames must be supplied, since the orix object
    does not carry PyTex frame identities. The default assumes orix's
    specimen-to-crystal convention. Pass ``direction="crystal2lab"`` if the
    source already maps crystal to specimen.
    """

    quaternions, scalar = _quaternion_array_from_orix(orientation, name="orix orientation")
    quaternions = _convert_orientation_direction(quaternions, direction)
    resolved_symmetry = symmetry
    if resolved_symmetry is None and phase is not None:
        resolved_symmetry = phase.symmetry
    if resolved_symmetry is None and getattr(orientation, "symmetry", None) is not None:
        resolved_symmetry = from_orix_symmetry(
            orientation.symmetry,
            reference_frame=crystal_frame,
        )
    if scalar:
        return Orientation(
            rotation=Rotation(quaternion=quaternions[0], provenance=provenance),
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            symmetry=resolved_symmetry,
            phase=phase,
            provenance=provenance,
        )
    return OrientationSet.from_quaternions(
        quaternions,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        symmetry=resolved_symmetry,
        phase=phase,
        provenance=provenance,
    )


def to_orix_plane(plane: CrystalPlane) -> Any:
    """Convert a PyTex crystal plane to an orix ``Miller`` object.
    """

    _, _, _, _, orix_miller_cls = _orix_types()
    return orix_miller_cls(hkl=plane.miller.indices, phase=to_orix_phase(plane.phase))


def to_orix_direction(direction: CrystalDirection) -> Any:
    """Export a direct or reciprocal vector with its cell metric and basis."""

    _, _, _, _, orix_miller_cls = _orix_types()
    phase = to_orix_phase(direction.phase)
    if direction.basis_kind is BasisKind.RECIPROCAL:
        return orix_miller_cls(hkl=direction.coordinates, phase=phase)
    return orix_miller_cls(uvw=direction.coordinates, phase=phase)


def plane_from_orix_miller(miller: Any, *, phase: Phase) -> CrystalPlane:
    """Convert an orix ``Miller`` object to a PyTex crystal plane on a phase."""

    hkil = getattr(miller, "hkil", None)
    if hkil is not None:
        rows, scalar = _rounded_int_rows(hkil, columns=4, name="orix Miller.hkil")
        if scalar:
            return CrystalPlane.from_miller_bravais(rows[0], phase=phase)
    else:
        rows, scalar = _rounded_int_rows(
            getattr(miller, "hkl", []), columns=3, name="orix Miller.hkl"
        )
        if scalar:
            return CrystalPlane(miller=MillerIndex(rows[0], phase=phase), phase=phase)
    raise ValueError("Expected a single orix Miller plane.")


def direction_from_orix_miller(miller: Any, *, phase: Phase) -> CrystalDirection:
    """Import a single orix vector and preserve its declared basis."""

    reciprocal = getattr(miller, "coordinate_format", None) in {"hkl", "hkil"}
    attribute = "hkl" if reciprocal else "uvw"
    coordinates = np.asarray(getattr(miller, attribute, []), dtype=np.float64)
    if coordinates.shape in {(3,), (1, 3)} and not np.allclose(coordinates, 0.0):
        basis = BasisKind.RECIPROCAL if reciprocal else BasisKind.DIRECT
        return CrystalDirection(coordinates.reshape(3), phase=phase, basis_kind=basis)
    uvtw = getattr(miller, "UVTW", None)
    if not reciprocal and uvtw is not None:
        rows, scalar = _rounded_int_rows(uvtw, columns=4, name="orix Miller.UVTW")
        if scalar:
            return CrystalDirection.from_miller_bravais(rows[0], phase=phase)
    raise ValueError("Expected a single orix Miller direction with hkl, uvw or UVTW coordinates.")
