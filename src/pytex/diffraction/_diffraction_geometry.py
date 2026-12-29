"""Diffraction geometry and the detector's acceptance mask.

Private part of :mod:`pytex.diffraction.models`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    is_rotation_matrix,
    normalize_vector,
    normalize_vectors,
)
from pytex.core.acquisition import (
    AcquisitionGeometry,
    CalibrationRecord,
    MeasurementQuality,
    ScatteringSetup,
    electron_wavelength_angstrom,
)
from pytex.core.conventions import FrameDomain
from pytex.core.frames import FrameTransform, ReferenceFrame
from pytex.core.lattice import (
    CrystalPlane,
    MillerIndex,
    Phase,
    ReciprocalLatticeVector,
)
from pytex.core.provenance import ProvenanceRecord
from pytex.diffraction.shape_factors import FiniteThicknessShapeFactor

if TYPE_CHECKING:
    from pytex.adapters import ExperimentManifest


_DETECTOR_PROJECTION_EPSILON = 1e-12


_BRAGG_ARGUMENT_TOLERANCE = 1e-12


_ZONE_AXIS_ORTHOGONALITY_ATOL = 1e-8


_ZONE_AXIS_ORTHOGONALITY_RTOL = 1e-8


_INTENSITY_EPSILON = 1e-12


class _CandidateSpot(TypedDict):
    miller_indices: np.ndarray
    reciprocal_vector_lab: np.ndarray
    outgoing_direction_lab: np.ndarray
    detector_coordinates_px: np.ndarray
    excitation_error_inv_angstrom: float
    intensity: float
    two_theta_rad: float
    azimuth_rad: float
    on_detector: bool
    accepted_by_mask: bool
    family_key: tuple[float, ...]


def _rotation_matrix_x(angle_rad: float) -> np.ndarray:
    cos_angle = float(np.cos(angle_rad))
    sin_angle = float(np.sin(angle_rad))
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_angle, -sin_angle],
            [0.0, sin_angle, cos_angle],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_y(angle_rad: float) -> np.ndarray:
    cos_angle = float(np.cos(angle_rad))
    sin_angle = float(np.sin(angle_rad))
    return np.array(
        [
            [cos_angle, 0.0, sin_angle],
            [0.0, 1.0, 0.0],
            [-sin_angle, 0.0, cos_angle],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_z(angle_rad: float) -> np.ndarray:
    cos_angle = float(np.cos(angle_rad))
    sin_angle = float(np.sin(angle_rad))
    return np.array(
        [
            [cos_angle, -sin_angle, 0.0],
            [sin_angle, cos_angle, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _kinematic_intensity(
    reciprocal_vector_lab: np.ndarray,
    excitation_error_inv_angstrom: float,
    *,
    model: str,
    excitation_sigma_inv_angstrom: float,
    foil_thickness_angstrom: float | None,
) -> float:
    if model not in {"unit", "kinematic_proxy"}:
        raise ValueError("intensity_model must be either 'unit' or 'kinematic_proxy'.")
    if foil_thickness_angstrom is not None:
        excitation_weight = float(
            FiniteThicknessShapeFactor(foil_thickness_angstrom).intensity_factor(
                excitation_error_inv_angstrom
            )
        )
    elif model == "unit":
        return 1.0
    else:
        excitation_ratio = excitation_error_inv_angstrom / excitation_sigma_inv_angstrom
        excitation_weight = 1.0 / (1.0 + excitation_ratio * excitation_ratio)
    if model == "unit":
        return excitation_weight
    reciprocal_magnitude = float(np.linalg.norm(reciprocal_vector_lab))
    resolution_weight = 1.0 / (1.0 + reciprocal_magnitude * reciprocal_magnitude)
    return float(excitation_weight * resolution_weight)


def _reflection_family_key(miller_indices: np.ndarray, phase: Phase) -> tuple[float, ...]:
    reciprocal_vector = ReciprocalLatticeVector.from_miller_index(
        MillerIndex(miller_indices, phase=phase)
    ).cartesian_vector
    canonical_direction = phase.symmetry.canonicalize_vector(reciprocal_vector, antipodal=False)
    magnitude = float(np.linalg.norm(reciprocal_vector))
    rounded_direction = tuple(float(value) for value in np.round(canonical_direction, decimals=8))
    return (*rounded_direction, float(np.round(magnitude, decimals=8)))


def _require_geometry_frames(geometry: DiffractionGeometry) -> None:
    """Each of the three frames belongs to its own domain."""

    if geometry.detector_frame.domain is not FrameDomain.DETECTOR:
        raise ValueError("DiffractionGeometry.detector_frame must belong to the detector domain.")
    if geometry.specimen_frame.domain is not FrameDomain.SPECIMEN:
        raise ValueError("DiffractionGeometry.specimen_frame must belong to the specimen domain.")
    if geometry.laboratory_frame.domain is not FrameDomain.LABORATORY:
        raise ValueError(
            "DiffractionGeometry.laboratory_frame must belong to the laboratory domain."
        )


def _require_geometry_scales(geometry: DiffractionGeometry) -> None:
    """Energy, camera length, pixel size and detector shape are positive; tilt has 3 angles."""

    if geometry.beam_energy_kev <= 0.0:
        raise ValueError("DiffractionGeometry.beam_energy_kev must be strictly positive.")
    if geometry.camera_length_mm <= 0.0:
        raise ValueError("DiffractionGeometry.camera_length_mm must be strictly positive.")
    if len(geometry.detector_pixel_size_um) != 2:
        raise ValueError("DiffractionGeometry.detector_pixel_size_um must have length 2.")
    if len(geometry.detector_shape) != 2:
        raise ValueError("DiffractionGeometry.detector_shape must have length 2.")
    if any(value <= 0.0 for value in geometry.detector_pixel_size_um):
        raise ValueError(
            "DiffractionGeometry.detector_pixel_size_um values must be strictly positive."
        )
    if any(value <= 0 for value in geometry.detector_shape):
        raise ValueError("DiffractionGeometry.detector_shape values must be strictly positive.")
    if len(geometry.tilt_degrees) != 3:
        raise ValueError("DiffractionGeometry.tilt_degrees must contain exactly three values.")


def _require_pattern_center(pattern_center: np.ndarray) -> None:
    """The pattern centre is finite, its x and y fractions lie in [0, 1] and its z is positive."""

    if np.any(~np.isfinite(pattern_center)):
        raise ValueError("DiffractionGeometry.pattern_center must be finite.")
    if np.any((pattern_center[:2] < 0.0) | (pattern_center[:2] > 1.0)):
        raise ValueError(
            "DiffractionGeometry.pattern_center x and y components must lie in [0, 1]."
        )
    if pattern_center[2] <= 0.0:
        raise ValueError("DiffractionGeometry.pattern_center z component must be positive.")


def _require_acquisition_frames(
    geometry: DiffractionGeometry, acquisition: AcquisitionGeometry
) -> None:
    """The acquisition record names the same specimen, detector and laboratory frames."""

    if acquisition.specimen_frame != geometry.specimen_frame:
        raise ValueError(
            "DiffractionGeometry.acquisition_geometry.specimen_frame must match "
            "DiffractionGeometry.specimen_frame."
        )
    if acquisition.detector_frame != geometry.detector_frame:
        raise ValueError(
            "DiffractionGeometry.acquisition_geometry.detector_frame must match "
            "DiffractionGeometry.detector_frame."
        )
    if acquisition.laboratory_frame != geometry.laboratory_frame:
        raise ValueError(
            "DiffractionGeometry.acquisition_geometry.laboratory_frame must match "
            "DiffractionGeometry.laboratory_frame."
        )


def _require_matching_specimen_transform(
    transform: FrameTransform, specimen_to_lab_matrix: np.ndarray
) -> None:
    """The acquisition's specimen-to-laboratory transform is the same pure rotation."""

    if not np.allclose(transform.translation_vector, np.zeros(3), atol=1e-8):
        raise ValueError(
            "DiffractionGeometry currently requires a zero-translation "
            "specimen_to_laboratory transform."
        )
    if not np.allclose(
        transform.rotation_matrix,
        specimen_to_lab_matrix,
        atol=1e-8,
    ):
        raise ValueError(
            "DiffractionGeometry.specimen_to_lab_matrix must match the "
            "acquisition geometry specimen_to_laboratory transform."
        )


def _require_acquisition_agreement(
    geometry: DiffractionGeometry, acquisition: AcquisitionGeometry
) -> None:
    """The acquisition record agrees with the geometry wherever both state something."""

    _require_acquisition_frames(geometry, acquisition)
    if acquisition.specimen_to_laboratory is not None:
        _require_matching_specimen_transform(
            acquisition.specimen_to_laboratory, geometry.specimen_to_lab_matrix
        )
    if (
        geometry.calibration_record is not None
        and acquisition.calibration_record is not None
        and geometry.calibration_record != acquisition.calibration_record
    ):
        raise ValueError(
            "DiffractionGeometry.calibration_record must match the acquisition "
            "geometry calibration record when both are provided."
        )
    if (
        geometry.measurement_quality is not None
        and acquisition.measurement_quality is not None
        and geometry.measurement_quality != acquisition.measurement_quality
    ):
        raise ValueError(
            "DiffractionGeometry.measurement_quality must match the acquisition "
            "geometry measurement quality when both are provided."
        )


def _require_scattering_agreement(
    geometry: DiffractionGeometry, scattering_setup: ScatteringSetup
) -> None:
    """The scattering setup is an electron (or generic) one with the same beam and frame."""

    if scattering_setup.laboratory_frame != geometry.laboratory_frame:
        raise ValueError(
            "DiffractionGeometry.scattering_setup.laboratory_frame must match "
            "DiffractionGeometry.laboratory_frame."
        )
    if scattering_setup.radiation_type not in {"electron", "generic"}:
        raise ValueError(
            "DiffractionGeometry currently supports only electron or generic "
            "scattering setups."
        )
    if not np.allclose(
        scattering_setup.incident_beam_direction,
        geometry.beam_direction_lab,
        atol=1e-8,
    ):
        raise ValueError(
            "DiffractionGeometry.beam_direction_lab must match the scattering "
            "setup incident beam direction."
        )
    if scattering_setup.beam_energy_kev is not None and not np.isclose(
        scattering_setup.beam_energy_kev,
        geometry.beam_energy_kev,
        atol=1e-8,
    ):
        raise ValueError(
            "DiffractionGeometry.beam_energy_kev must match the scattering setup "
            "beam energy when both are provided."
        )


@dataclass(frozen=True, slots=True)
class DiffractionGeometry:
    """The complete geometry of a diffraction experiment.

    Purpose
    -------
    The single authority on where a diffracted beam lands and what angle it
    corresponds to. Detector position, orientation, pixel size, beam energy,
    and the specimen-to-laboratory relationship are held together so that no
    projection has to re-derive them, and so that frame domains stay
    separate: the detector, specimen, and laboratory frames are distinct and
    are checked as such at construction.

    Attributes
    ----------
    detector_frame, specimen_frame, laboratory_frame : ReferenceFrame
        Must belong to their respective domains; enforced.
    beam_energy_kev : float
        Accelerating voltage, from which the relativistically corrected
        electron wavelength follows.
    camera_length_mm : float
        Specimen-to-detector distance along the detector normal.
    pattern_center : np.ndarray
        ``(x, y, z)``; the in-plane components are fractions of the detector
        extent in ``[0, 1]``, and ``z`` is a positive distance fraction.
    detector_pixel_size_um : tuple of float
        Per-axis pixel size, so non-square pixels are handled correctly.
    detector_shape : tuple of int
        ``(height, width)`` in pixels.
    beam_direction_lab : np.ndarray
        Incident beam direction; normalized on construction.
    specimen_to_lab_matrix : np.ndarray
        Must be a proper rotation; enforced.
    tilt_degrees : tuple of float
        Detector tilt as an X-Y-Z rotation sequence.
    acquisition_geometry, calibration_record, measurement_quality,
    scattering_setup, provenance : optional
        Context records. When supplied they are cross-checked against the
        explicit fields above, so the two cannot disagree silently.
    """

    detector_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    laboratory_frame: ReferenceFrame
    beam_energy_kev: float
    camera_length_mm: float
    pattern_center: np.ndarray
    detector_pixel_size_um: tuple[float, float]
    detector_shape: tuple[int, int]
    beam_direction_lab: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    specimen_to_lab_matrix: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    tilt_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0)
    acquisition_geometry: AcquisitionGeometry | None = None
    calibration_record: CalibrationRecord | None = None
    measurement_quality: MeasurementQuality | None = None
    scattering_setup: ScatteringSetup | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        _require_geometry_frames(self)
        _require_geometry_scales(self)
        object.__setattr__(self, "pattern_center", as_float_array(self.pattern_center, shape=(3,)))
        _require_pattern_center(self.pattern_center)
        object.__setattr__(self, "beam_direction_lab", normalize_vector(self.beam_direction_lab))
        object.__setattr__(
            self,
            "specimen_to_lab_matrix",
            as_float_array(self.specimen_to_lab_matrix, shape=(3, 3)),
        )
        if not is_rotation_matrix(self.specimen_to_lab_matrix):
            raise ValueError(
                "DiffractionGeometry.specimen_to_lab_matrix must be a rotation matrix."
            )
        object.__setattr__(
            self,
            "detector_pixel_size_um",
            tuple(float(value) for value in self.detector_pixel_size_um),
        )
        object.__setattr__(
            self,
            "detector_shape",
            tuple(int(value) for value in self.detector_shape),
        )
        object.__setattr__(
            self,
            "tilt_degrees",
            tuple(float(value) for value in self.tilt_degrees),
        )
        if self.acquisition_geometry is not None:
            _require_acquisition_agreement(self, self.acquisition_geometry)
        if self.scattering_setup is not None:
            _require_scattering_agreement(self, self.scattering_setup)

    @classmethod
    def for_ebsd(
        cls,
        *,
        beam_energy_kev: float = 20.0,
        sample_tilt_deg: float = 70.0,
        detector_elevation_deg: float = 0.0,
        detector_azimuth_deg: float = 0.0,
        pattern_center: ArrayLike = (0.5, 0.5, 0.65),
        detector_shape: tuple[int, int] = (480, 640),
        detector_pixel_size_um: tuple[float, float] = (50.0, 50.0),
        detector_frame: ReferenceFrame | None = None,
        specimen_frame: ReferenceFrame | None = None,
        laboratory_frame: ReferenceFrame | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> DiffractionGeometry:
        r"""Build the geometry of a backscatter-diffraction (EBSD) camera.

        Purpose
        -------
        State an EBSD setup in the terms it is actually configured in — how far
        the stage is tilted, where the camera sits, and where the pattern centre
        falls — and get back the same
        :class:`DiffractionGeometry` every other diffraction surface consumes.
        Without this the caller has to compose the stage rotation and the camera
        placement by hand, which is precisely the kind of private frame model
        this class exists to prevent.

        Convention
        ----------
        The laboratory frame is fixed by the column and the stage, not by the
        camera:

        - :math:`\hat{\mathbf{z}}_{\text{lab}}` is the **beam**, travelling
          from the gun to the specimen.
        - :math:`\hat{\mathbf{x}}_{\text{lab}}` is the **stage tilt axis**.
        - :math:`\hat{\mathbf{y}}_{\text{lab}}` completes the right-handed
          triad and points **away from the camera**, so the camera is on
          :math:`-\hat{\mathbf{y}}_{\text{lab}}`.

        An untilted specimen has its normal along
        :math:`-\hat{\mathbf{z}}_{\text{lab}}`, facing into the beam.
        ``sample_tilt_deg`` rotates the specimen about the tilt axis so that its
        normal tips *towards* the camera — the 70 degrees of a standard EBSD
        stage. ``detector_elevation_deg`` raises the camera's own axis above the
        plane perpendicular to the beam, and ``detector_azimuth_deg`` swings it
        about the beam, so a camera port that is not on the nominal side is
        described rather than approximated.

        Two consequences are worth stating because they are what the geometry is
        checked against:

        - the specimen normal makes an angle of
          :math:`90^\circ - (\sigma - \epsilon)` with the camera axis, so it
          projects at gnomonic radius
          :math:`	an(90^\circ - \sigma + \epsilon)` — about 0.364 at the
          standard 70 degrees, which is why the specimen normal falls on a real
          screen at all;
        - the beam makes :math:`90^\circ - \epsilon` with the camera axis, so
          at zero elevation it is parallel to the screen and has no gnomonic
          image, which is correct: an EBSD screen never sees the beam.

        Parameters
        ----------
        beam_energy_kev : float
            Accelerating voltage. 20 kV is the usual EBSD working point, an
            order of magnitude below TEM, and it is what sets the band widths.
        sample_tilt_deg : float
            Stage tilt, in degrees, about the tilt axis. Must lie in
            ``[0, 90)``: at 90 degrees the specimen surface contains the beam.
        detector_elevation_deg : float
            Elevation of the camera axis above the plane perpendicular to the
            beam, in degrees. Must lie in ``(-90, 90)``.
        detector_azimuth_deg : float
            Rotation of the camera about the beam, in degrees, from the nominal
            port.
        pattern_center : ArrayLike
            ``(x*, y*, z*)``. The in-plane pair are fractions of the detector
            extent, as elsewhere in this class; ``z*`` is the camera distance as
            a fraction of the detector **width**, which is the quantity every
            EBSD calibration reports. Vendors differ over the origin and the
            axis the fractions are taken along, so a value copied from a vendor
            file may need converting; PyTex takes them in its own stated frame
            rather than guessing which vendor wrote them.
        detector_shape : tuple of int
            ``(height, width)`` in pixels.
        detector_pixel_size_um : tuple of float
            Per-axis pixel pitch.
        detector_frame, specimen_frame, laboratory_frame : ReferenceFrame, optional
            Default to the catalogue frames.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        DiffractionGeometry
            Ready for :func:`pytex.diffraction.kikuchi.simulate_kikuchi_pattern`.

        Raises
        ------
        ValueError
            For a tilt or elevation outside its range, or a non-positive
            camera distance.

        See Also
        --------
        pytex.diffraction.kikuchi.simulate_kikuchi_pattern : What consumes it.
        """

        from pytex.core.frame_catalog import (
            DETECTOR_FRAME,
            LABORATORY_FRAME,
            SPECIMEN_FRAME,
        )

        tilt = float(sample_tilt_deg)
        elevation = float(detector_elevation_deg)
        azimuth = float(detector_azimuth_deg)
        if not 0.0 <= tilt < 90.0:
            raise ValueError("sample_tilt_deg must lie in [0, 90).")
        if not -90.0 < elevation < 90.0:
            raise ValueError("detector_elevation_deg must lie in (-90, 90).")
        centre = as_float_array(pattern_center, shape=(3,))
        shape = (int(detector_shape[0]), int(detector_shape[1]))
        width_mm = shape[1] * float(detector_pixel_size_um[1]) / 1000.0
        distance_mm = float(centre[2]) * width_mm
        if distance_mm <= 0.0:
            raise ValueError("pattern_center z component must be strictly positive.")
        return cls(
            detector_frame=detector_frame or DETECTOR_FRAME,
            specimen_frame=specimen_frame or SPECIMEN_FRAME,
            laboratory_frame=laboratory_frame or LABORATORY_FRAME,
            beam_energy_kev=float(beam_energy_kev),
            camera_length_mm=distance_mm,
            pattern_center=centre,
            detector_pixel_size_um=(
                float(detector_pixel_size_um[0]),
                float(detector_pixel_size_um[1]),
            ),
            detector_shape=shape,
            # The specimen normal faces the beam and tips towards the camera:
            # an untilted specimen is the half-turn about the tilt axis, and the
            # stage tilt takes it back from there.
            specimen_to_lab_matrix=_rotation_matrix_x(float(np.deg2rad(180.0 - tilt))),
            # The camera axis starts along the beam and is laid down onto the
            # port: 90 degrees less the elevation, then swung about the beam.
            tilt_degrees=(90.0 - elevation, 0.0, azimuth),
            provenance=provenance,
        )

    def to_experiment_manifest(
        self,
        *,
        source_system: str = "pytex",
        phase: Phase | None = None,
        referenced_files: tuple[str, ...] = (),
        metadata: dict[str, str] | None = None,
    ) -> ExperimentManifest:
        """Export this geometry as a schema-validated experiment manifest.

        Synthesizes a minimal acquisition geometry when none is attached, and
        records camera length, detector shape, and pixel size as metadata. The
        manifest states explicitly that the specimen-to-detector transform was
        taken as the nominal identity when no measured transform was available,
        so a downstream reader is never misled about calibration provenance.
        """

        from pytex.adapters import ExperimentManifest

        acquisition_geometry = self.acquisition_geometry
        if acquisition_geometry is None:
            acquisition_geometry = AcquisitionGeometry(
                specimen_frame=self.specimen_frame,
                modality="tem" if self.scattering_setup is not None else "generic",
                detector_frame=self.detector_frame,
                laboratory_frame=self.laboratory_frame,
                specimen_to_detector=FrameTransform(
                    source=self.specimen_frame,
                    target=self.detector_frame,
                    rotation_matrix=np.eye(3),
                    provenance=self.provenance,
                ),
                specimen_to_laboratory=FrameTransform(
                    source=self.specimen_frame,
                    target=self.laboratory_frame,
                    rotation_matrix=self.specimen_to_lab_matrix,
                    provenance=self.provenance,
                ),
                calibration_record=self.calibration_record,
                measurement_quality=self.measurement_quality,
                provenance=self.provenance,
            )
        merged_metadata = {
            "camera_length_mm": f"{self.camera_length_mm:g}",
            "detector_shape": "x".join(str(value) for value in self.detector_shape),
            "detector_pixel_size_um": ",".join(
                f"{value:g}" for value in self.detector_pixel_size_um
            ),
            "detector_alignment_contract": (
                "nominal_identity_when_no_explicit_specimen_to_detector_transform_is_available"
            ),
        }
        if metadata is not None:
            merged_metadata.update(metadata)
        return ExperimentManifest.from_acquisition_geometry(
            acquisition_geometry,
            source_system=source_system,
            phase=phase,
            scattering_setup=self.scattering_setup,
            referenced_files=referenced_files,
            metadata=merged_metadata,
        )

    @property
    def electron_wavelength_angstrom(self) -> float:
        """Relativistically corrected electron wavelength, in angstroms.

        Computed from the beam kinetic energy using the relativistic de Broglie relation.
        """

        return electron_wavelength_angstrom(self.beam_energy_kev)

    @property
    def ewald_sphere_radius_inv_angstrom(self) -> float:
        """Radius of the Ewald sphere, ``1 / lambda``, in inverse angstroms.

        The scale that decides how nearly flat the sphere is over the pattern —
        the reason electron patterns show a whole zone at once while X-ray
        patterns do not.
        """

        return float(1.0 / self.electron_wavelength_angstrom)

    @property
    def incident_wavevector_lab(self) -> np.ndarray:
        """Incident wavevector ``k_0`` in the laboratory frame, in inverse angstroms.

        Magnitude ``1 / lambda`` along the beam direction. Read-only.
        """

        wavevector = self.beam_direction_lab / self.electron_wavelength_angstrom
        wavevector = np.ascontiguousarray(wavevector)
        wavevector.setflags(write=False)
        return wavevector

    @property
    def pattern_center_px(self) -> np.ndarray:
        """Pattern centre in pixel coordinates, as ``(u, v)``.

        Converted from the stored fractional pattern centre using the detector
        shape. Read-only.
        """

        width_px = self.detector_shape[1]
        height_px = self.detector_shape[0]
        center = np.array(
            [
                self.pattern_center[0] * (width_px - 1),
                self.pattern_center[1] * (height_px - 1),
            ],
            dtype=np.float64,
        )
        center.setflags(write=False)
        return center

    @property
    def detector_basis_lab(self) -> np.ndarray:
        """Detector axes expressed in the laboratory frame, as columns ``(u, v, n)``.

        Purpose
        -------
        The single definition of detector orientation that every projection and
        back-projection in this class goes through, so no other code needs to
        re-derive it.

        The third column is the detector normal. The in-plane axes are
        constructed orthogonal to the beam and then rotated by the configured
        X-Y-Z tilt sequence, so a tilted detector is handled without the caller
        composing rotations by hand. Read-only.
        """

        beam = self.beam_direction_lab
        trial_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if np.isclose(abs(float(np.dot(beam, trial_up))), 1.0, atol=1e-8):
            trial_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_axis = normalize_vector(np.cross(trial_up, beam))
        v_axis = normalize_vector(np.cross(beam, u_axis))
        local_basis = np.column_stack([u_axis, v_axis, beam])
        tilt_rad = np.deg2rad(np.asarray(self.tilt_degrees, dtype=np.float64))
        local_rotation = (
            _rotation_matrix_x(float(tilt_rad[0]))
            @ _rotation_matrix_y(float(tilt_rad[1]))
            @ _rotation_matrix_z(float(tilt_rad[2]))
        )
        basis = local_basis @ local_rotation
        basis = np.ascontiguousarray(basis)
        basis.setflags(write=False)
        return basis

    def specimen_vectors_to_lab(self, vectors: np.ndarray) -> np.ndarray:
        """Map specimen-frame vectors into the laboratory frame.

        Applies the stored specimen-to-laboratory rotation. Accepts any array
        ending in dimension 3 and returns a read-only array.
        """

        array = np.asarray(vectors, dtype=np.float64)
        if array.shape[-1] != 3:
            raise ValueError("Specimen vectors must end with dimension 3.")
        mapped = array @ self.specimen_to_lab_matrix.T
        mapped = np.ascontiguousarray(mapped)
        mapped.setflags(write=False)
        return mapped

    def lab_vectors_to_specimen(self, vectors: np.ndarray) -> np.ndarray:
        """Map laboratory-frame vectors into the specimen frame.

        The inverse of :meth:`specimen_vectors_to_lab`.
        """

        array = np.asarray(vectors, dtype=np.float64)
        if array.shape[-1] != 3:
            raise ValueError("Laboratory vectors must end with dimension 3.")
        mapped = array @ self.specimen_to_lab_matrix
        mapped = np.ascontiguousarray(mapped)
        mapped.setflags(write=False)
        return mapped

    def detector_coordinates_mm(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Detector-plane offsets from the pattern centre, in millimetres.

        Converts pixel coordinates using the per-axis pixel size, so
        non-square pixels are handled correctly. Returns ``(n, 2)``, read-only.
        """

        detector_pixels = as_float_array(coordinates_px, shape=(None, 2))
        pixel_size_mm = np.array(self.detector_pixel_size_um, dtype=np.float64) / 1000.0
        offsets_mm = (detector_pixels - self.pattern_center_px[None, :]) * pixel_size_mm[None, :]
        offsets_mm = np.ascontiguousarray(offsets_mm)
        offsets_mm.setflags(write=False)
        return offsets_mm

    def detector_points_lab_mm(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Laboratory-frame positions of detector pixels, in millimetres.

        Places each pixel on the detector plane at the configured camera length
        along the detector normal, offset by its in-plane coordinates. Returns
        ``(n, 3)``, read-only.
        """

        offsets_mm = self.detector_coordinates_mm(coordinates_px)
        basis = self.detector_basis_lab
        center_lab = basis[:, 2] * self.camera_length_mm
        points_lab = (
            center_lab[None, :]
            + offsets_mm[:, [0]] * basis[:, 0][None, :]
            + offsets_mm[:, [1]] * basis[:, 1][None, :]
        )
        points_lab = np.ascontiguousarray(points_lab)
        points_lab.setflags(write=False)
        return points_lab

    def outgoing_directions_lab(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Unit scattered-beam directions for the given detector pixels.

        The direction from the specimen to each pixel — the geometric input to
        :meth:`scattering_vectors_lab` and :meth:`two_theta_rad`.
        """

        directions = normalize_vectors(self.detector_points_lab_mm(coordinates_px))
        directions = np.ascontiguousarray(directions)
        directions.setflags(write=False)
        return directions

    def project_directions_to_detector_px(
        self, directions_lab: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project laboratory directions onto the detector, in pixels.

        Purpose
        -------
        The forward projection every simulation uses: given a diffracted beam
        direction, where does it land on the detector?

        Parameters
        ----------
        directions_lab : np.ndarray
            ``(n, 3)`` directions in the laboratory frame; normalized
            internally.

        Returns
        -------
        tuple of (np.ndarray, np.ndarray)
            ``(n, 2)`` pixel coordinates and an ``(n,)`` validity mask. Beams
            travelling away from the detector, or parallel to its plane, cannot
            intersect it: those rows are ``NaN`` and are flagged ``False``
            rather than silently projected to a spurious position.
        """

        directions = normalize_vectors(directions_lab)
        basis = self.detector_basis_lab
        detector_normal = basis[:, 2]
        denominators = directions @ detector_normal
        valid = denominators > _DETECTOR_PROJECTION_EPSILON
        scales = np.full(directions.shape[0], np.nan, dtype=np.float64)
        scales[valid] = self.camera_length_mm / denominators[valid]
        intersection = directions * scales[:, None]
        u_offsets = intersection @ basis[:, 0]
        v_offsets = intersection @ basis[:, 1]
        pixel_size_mm = np.array(self.detector_pixel_size_um, dtype=np.float64) / 1000.0
        coordinates_px = np.column_stack(
            [
                u_offsets / pixel_size_mm[0] + self.pattern_center_px[0],
                v_offsets / pixel_size_mm[1] + self.pattern_center_px[1],
            ]
        )
        coordinates_px = np.ascontiguousarray(coordinates_px)
        coordinates_px.setflags(write=False)
        valid = np.ascontiguousarray(valid)
        valid.setflags(write=False)
        return coordinates_px, valid

    def scattering_vectors_lab(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Scattering vectors ``q = k - k_0`` for the given pixels.

        In the laboratory frame and in inverse angstroms. The quantity compared
        against reciprocal-lattice vectors when a pattern is indexed.
        """

        outgoing = self.outgoing_directions_lab(coordinates_px)
        wavelength = self.electron_wavelength_angstrom
        incident_wavevector = self.beam_direction_lab[None, :] / wavelength
        scattered_wavevectors = outgoing / wavelength
        scattering = scattered_wavevectors - incident_wavevector
        scattering = np.ascontiguousarray(scattering)
        scattering.setflags(write=False)
        return scattering

    def two_theta_rad(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Scattering angle ``2*theta`` at the given pixels, in radians.

        Measured from the incident beam direction.
        """

        outgoing = self.outgoing_directions_lab(coordinates_px)
        cos_angles = np.clip(outgoing @ self.beam_direction_lab, -1.0, 1.0)
        angles = np.arccos(cos_angles)
        angles = np.ascontiguousarray(angles)
        angles.setflags(write=False)
        return angles

    def azimuth_rad(self, coordinates_px: np.ndarray) -> np.ndarray:
        """Azimuthal angle of the given pixels about the beam, in radians.

        Measured in the detector plane from the detector ``u`` axis, in
        ``(-pi, pi]``. Together with :meth:`two_theta_rad` this gives the polar
        coordinates used for ring integration and texture-resolved analysis.
        """

        outgoing = self.outgoing_directions_lab(coordinates_px)
        basis = self.detector_basis_lab
        u_coords = outgoing @ basis[:, 0]
        v_coords = outgoing @ basis[:, 1]
        azimuth = np.arctan2(v_coords, u_coords)
        azimuth = np.ascontiguousarray(azimuth)
        azimuth.setflags(write=False)
        return azimuth

    def bragg_two_theta_rad(self, d_spacing_angstrom: float) -> float:
        """Bragg angle ``2*theta`` for a given interplanar spacing, in radians.

        Solves ``lambda = 2 d sin(theta)`` at first order using this geometry's
        electron wavelength. Raises when the spacing is too small to satisfy the
        Bragg condition at this wavelength, rather than returning a clipped
        angle that would look plausible and be wrong.
        """

        if not np.isfinite(d_spacing_angstrom) or d_spacing_angstrom <= 0.0:
            raise ValueError("d_spacing_angstrom must be finite and strictly positive.")
        argument = self.electron_wavelength_angstrom / (2.0 * d_spacing_angstrom)
        if argument > 1.0 + _BRAGG_ARGUMENT_TOLERANCE:
            raise ValueError("Bragg condition cannot be satisfied for the given spacing.")
        return float(2.0 * np.arcsin(np.clip(argument, -1.0, 1.0)))

    def ring_radius_mm(self, two_theta_rad: float) -> float:
        """Detector radius of a diffraction ring at a given ``2*theta``.

        ``L tan(2 theta)`` for camera length ``L``. Note the tangent: the common
        small-angle form ``L * 2 theta`` is an approximation, and this is not
        it. Only rays scattered by less than 90 degrees intersect the forward
        detector plane at a finite radius.
        """

        if not 0.0 <= two_theta_rad < np.pi / 2:
            raise ValueError("A forward detector requires 0 <= two_theta_rad < pi/2.")
        return float(self.camera_length_mm * np.tan(two_theta_rad))

    def ring_radius_mm_for_d_spacing(self, d_spacing_angstrom: float) -> float:
        """Detector ring radius for a given interplanar spacing, in millimetres.

        Composes :meth:`bragg_two_theta_rad` with :meth:`ring_radius_mm` — the
        calculation behind camera-constant calibration, where the product of
        ring radius and d-spacing approaches the camera constant at small angles.
        """

        return self.ring_radius_mm(self.bragg_two_theta_rad(d_spacing_angstrom))

    def ring_radius_mm_for_plane(self, plane: CrystalPlane) -> float:
        """Detector ring radius for a given crystal plane, in millimetres.

        The typed form of :meth:`ring_radius_mm_for_d_spacing`.
        """

        return self.ring_radius_mm_for_d_spacing(plane.d_spacing_angstrom)


@dataclass(frozen=True, slots=True)
class DetectorAcceptanceMask:
    """Which region of a detector counts as usable.

    Purpose
    -------
    A simulated reflection may project outside the physical detector, onto
    its unusable border, or beyond a useful radius. Declaring acceptance once
    means simulation, indexing, and scoring all agree on which spots were
    observable in principle — the distinction between "not predicted" and
    "predicted but unobservable".

    Attributes
    ----------
    inset_px : tuple of float
        Border to exclude on each axis, in pixels.
    max_radius_px : float, optional
        Radial cut-off from the pattern centre. ``None`` means no radial
        limit.
    """

    inset_px: tuple[float, float] = (0.0, 0.0)
    max_radius_px: float | None = None

    def __post_init__(self) -> None:
        if len(self.inset_px) != 2:
            raise ValueError("DetectorAcceptanceMask.inset_px must have length 2.")
        inset = tuple(float(value) for value in self.inset_px)
        if any(not np.isfinite(value) or value < 0.0 for value in inset):
            raise ValueError(
                "DetectorAcceptanceMask.inset_px values must be finite and non-negative."
            )
        if self.max_radius_px is not None:
            radius = float(self.max_radius_px)
            if not np.isfinite(radius) or radius <= 0.0:
                raise ValueError(
                    "DetectorAcceptanceMask.max_radius_px must be finite "
                    "and positive when provided."
                )
            object.__setattr__(self, "max_radius_px", radius)
        object.__setattr__(self, "inset_px", inset)

    def contains(self, geometry: DiffractionGeometry, coordinates_px: np.ndarray) -> np.ndarray:
        """Which detector coordinates the mask accepts.

        Purpose
        -------
        A simulated reflection can project outside the physical detector, onto
        its unusable border, or beyond the useful radius. This decides
        acceptance once so simulation, indexing, and scoring all agree on which
        spots were observable in principle.

        Parameters
        ----------
        geometry : DiffractionGeometry
            Supplies detector shape and pattern centre.
        coordinates_px : np.ndarray
            ``(n, 2)`` pixel coordinates.

        Returns
        -------
        np.ndarray
            ``(n,)`` boolean acceptance mask, read-only. Non-finite coordinates
            — the output of a failed projection — are rejected.
        """

        coordinates = as_float_array(coordinates_px, shape=(None, 2))
        finite = np.all(np.isfinite(coordinates), axis=1)
        inset_u, inset_v = self.inset_px
        min_u = inset_u
        max_u = float(geometry.detector_shape[1] - 1) - inset_u
        min_v = inset_v
        max_v = float(geometry.detector_shape[0] - 1) - inset_v
        within_rectangle = (
            finite
            & (coordinates[:, 0] >= min_u)
            & (coordinates[:, 0] <= max_u)
            & (coordinates[:, 1] >= min_v)
            & (coordinates[:, 1] <= max_v)
        )
        if self.max_radius_px is None:
            accepted = within_rectangle
        else:
            radial_distance = np.linalg.norm(
                coordinates - geometry.pattern_center_px[None, :], axis=1
            )
            accepted = within_rectangle & (radial_distance <= self.max_radius_px)
        accepted = np.ascontiguousarray(accepted)
        accepted.setflags(write=False)
        return accepted
