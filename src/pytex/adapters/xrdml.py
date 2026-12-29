"""PANalytical XRDML files: texture pole-figure scans and powder diffraction scans."""

from __future__ import annotations

import bz2
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal
from xml.etree import ElementTree

if TYPE_CHECKING:
    from pytex.diffraction.xrd_measurement import MeasuredPowderPattern

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalPlane
from pytex.core.orientation import OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.sphere import raster_solid_angle_weights
from pytex.core.symmetry import SymmetrySpec
from pytex.diffraction.stereonets import spherical_angles_to_directions
from pytex.diffraction.xrd import RadiationSpec
from pytex.texture.models import ODF, KernelSpec, ODFInversionReport, PoleFigure

XRDML_NAMESPACE = "http://www.xrdml.com/XRDMeasurement/1.3"
_AXIS_ALIASES = {
    "phi": ("Phi",),
    "psi": ("Psi", "Chi", "Khi"),
    "two_theta": ("2Theta",),
    "omega": ("Omega",),
}
_INTENSITY_NORMALIZATION_MODES = {"none", "max", "sum", "mrd"}


def _open_xrdml_text(path: str | Path) -> str:
    source = Path(path)
    if source.suffix.lower() == ".bz2":
        return bz2.open(source, mode="rt", encoding="utf-8").read()
    return source.read_text(encoding="utf-8")


def _namespace(root: ElementTree.Element) -> str:
    if root.tag.startswith("{") and "}" in root.tag:
        return root.tag[: root.tag.index("}") + 1]
    return ""


_COUNTS_PER_SECOND_UNITS = {"cps", "counts/s", "counts per second", "counts_per_second"}


def _scan_intensities(
    points: ElementTree.Element, namespace: str
) -> tuple[np.ndarray, str, float | np.ndarray] | None:
    """A scan's intensities as recorded, with their unit and counting time.

    XRDML 1.x writes ``<intensities>`` and 2.x writes ``<counts>``; both hold
    detector counts unless their ``unit`` attribute says counts per second.
    The unit is returned as ``"counts"`` or ``"counts_per_second"`` and the
    values are left as written, so the caller converts every scan the same way
    whichever element a file uses. Counting time in seconds is a scalar for
    uniform exposure or an array aligned with the intensities. ``None`` when
    the scan has neither intensity element.
    """

    node = points.find(namespace + "intensities")
    if node is None or not node.text or not node.text.strip():
        node = points.find(namespace + "counts")
    if node is None or node.text is None:
        return None
    values = np.asarray(node.text.split(), dtype=np.float64)
    unit_text = node.attrib.get("unit", "counts").strip().lower()
    unit = "counts_per_second" if unit_text in _COUNTS_PER_SECOND_UNITS else "counts"
    common_time = points.find(namespace + "commonCountingTime")
    point_times = points.find(namespace + "countingTimes")
    if point_times is not None:
        if common_time is not None:
            raise ValueError("XRDML scan declares both commonCountingTime and countingTimes.")
        exposures = np.asarray((point_times.text or "").split(), dtype=np.float64)
        if exposures.size == 0 or exposures.shape != values.shape:
            raise ValueError("XRDML countingTimes must supply one exposure per intensity.")
        if np.any(~np.isfinite(exposures)) or np.any(exposures <= 0.0):
            raise ValueError("XRDML countingTimes must be finite and strictly positive.")
        time = float(exposures[0]) if np.all(exposures == exposures[0]) else exposures
    else:
        # Retain the historical 1 s convention when neither time field is present.
        time = 1.0 if common_time is None else float(common_time.text or "nan")
        if not np.isfinite(time) or time <= 0.0:
            raise ValueError("XRDML commonCountingTime must be finite and strictly positive.")
    return values, unit, time


def _counts_per_second(values: np.ndarray, unit: str, count_time: float | np.ndarray) -> np.ndarray:
    return values if unit == "counts_per_second" else values / count_time


def _format_counting_time(count_time: float | np.ndarray) -> str:
    if isinstance(count_time, np.ndarray):
        return " ".join(map(str, count_time))
    return f"{count_time:g}"


def _find_text(element: ElementTree.Element, query: str) -> str | None:
    child = element.find(query)
    if child is None or child.text is None:
        return None
    value = child.text.strip()
    return value or None


def _normalize_intensity_grid(
    intensities: np.ndarray,
    *,
    mode: str,
    polar_deg: np.ndarray | None = None,
) -> np.ndarray:
    if mode not in _INTENSITY_NORMALIZATION_MODES:
        raise ValueError(
            "intensity_normalization must be one of 'none', 'max', 'sum', or 'mrd'."
        )
    normalized = np.array(intensities, copy=True, dtype=np.float64)
    if mode == "none":
        normalized = np.ascontiguousarray(normalized, dtype=np.float64)
        normalized.setflags(write=False)
        return normalized
    if mode == "mrd":
        if polar_deg is None:  # pragma: no cover - callers always supply the raster
            raise ValueError("The 'mrd' normalization requires the raster polar angles.")
        weights = raster_solid_angle_weights(np.asarray(polar_deg, dtype=np.float64).reshape(-1))
        scale = float(np.sum(weights * normalized.reshape(-1)))
    else:
        scale = float(np.nanmax(normalized)) if mode == "max" else float(np.sum(normalized))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "Cannot normalize XRDML intensities because the selected scale is non-positive."
        )
    normalized /= scale
    normalized = np.ascontiguousarray(normalized, dtype=np.float64)
    normalized.setflags(write=False)
    return normalized


def _scan_position_array(
    position_element: ElementTree.Element,
    *,
    point_count: int,
    namespace: str,
) -> np.ndarray:
    list_positions = position_element.find(namespace + "listPositions")
    if list_positions is not None and list_positions.text:
        values = np.fromstring(list_positions.text, sep=" ", dtype=np.float64)
    else:
        start_position = position_element.find(namespace + "startPosition")
        end_position = position_element.find(namespace + "endPosition")
        common_position = position_element.find(namespace + "commonPosition")
        if (
            start_position is not None
            and start_position.text is not None
            and end_position is not None
            and end_position.text is not None
        ):
            values = np.linspace(
                float(start_position.text),
                float(end_position.text),
                point_count,
                dtype=np.float64,
            )
        elif common_position is not None and common_position.text is not None:
            values = np.full(point_count, float(common_position.text), dtype=np.float64)
        else:
            raise ValueError("Unsupported XRDML positions encoding.")
    if values.shape != (point_count,):
        raise ValueError("XRDML positions arrays must align with the scan point count.")
    values = np.ascontiguousarray(values, dtype=np.float64)
    if np.any(~np.isfinite(values)):
        raise ValueError("XRDML positions arrays must be finite.")
    values.setflags(write=False)
    return values


def _canonicalize_positions(
    positions: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    canonical: dict[str, np.ndarray] = {}
    aliases_used: dict[str, str] = {}
    for canonical_name, aliases in _AXIS_ALIASES.items():
        for alias in aliases:
            if alias in positions:
                canonical[canonical_name] = positions[alias]
                aliases_used[canonical_name] = alias
                break
    return canonical, aliases_used


@dataclass(frozen=True, slots=True)
class XRDMLPoleFigureMeasurement:
    """A parsed Panalytical XRDML pole-figure measurement.

    Purpose
    -------
    The intermediate between the XRDML file and a PyTex pole figure. It holds
    the diffractometer scan positions and intensities as recorded, without
    crystallographic interpretation; attaching a phase and pole is a separate,
    explicit step via :meth:`to_pole_figure`.

    Attributes
    ----------
    phi_deg, psi_deg : np.ndarray
        Azimuth and tilt scan positions.
    intensity_grid : np.ndarray
        Measured intensities on the scan grid.
    two_theta_deg : np.ndarray, optional
        Diffraction angle, identifying the measured reflection.
    omega_deg : np.ndarray, optional
    wavelength_angstrom : float, optional
    source_path, sample_name, sample_mode, measurement_axis : str, optional
        Instrument and sample metadata, retained for traceability.
    """

    phi_deg: np.ndarray
    psi_deg: np.ndarray
    intensity_grid: np.ndarray
    two_theta_deg: np.ndarray | None = None
    omega_deg: np.ndarray | None = None
    wavelength_angstrom: float | None = None
    source_path: str | None = None
    sample_name: str | None = None
    sample_mode: str | None = None
    measurement_axis: str | None = None
    scan_axis: str | None = None
    intensity_normalization: str = "none"
    metadata: Mapping[str, str] = field(default_factory=dict)
    comment_entries: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        phi = as_float_array(self.phi_deg, shape=(None, None))
        psi = as_float_array(self.psi_deg, shape=phi.shape)
        intensities = as_float_array(self.intensity_grid, shape=phi.shape)
        if np.any(~np.isfinite(intensities)) or np.any(intensities < 0.0):
            raise ValueError("XRDML intensities must be finite and non-negative.")
        if self.intensity_normalization not in _INTENSITY_NORMALIZATION_MODES:
            raise ValueError(
                "XRDMLPoleFigureMeasurement.intensity_normalization must be one of "
                "'none', 'max', 'sum', or 'mrd'."
            )
        object.__setattr__(self, "phi_deg", phi)
        object.__setattr__(self, "psi_deg", psi)
        object.__setattr__(self, "intensity_grid", intensities)
        if self.two_theta_deg is not None:
            object.__setattr__(
                self,
                "two_theta_deg",
                as_float_array(self.two_theta_deg, shape=phi.shape),
            )
        if self.omega_deg is not None:
            object.__setattr__(self, "omega_deg", as_float_array(self.omega_deg, shape=phi.shape))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        object.__setattr__(self, "comment_entries", tuple(self.comment_entries))

    @property
    def sample_directions(self) -> np.ndarray:
        """Specimen directions of every measured point, as unit vectors.

        Converts the diffractometer's tilt and rotation positions into the
        Cartesian specimen directions a PyTex pole figure is defined on.
        """

        directions = spherical_angles_to_directions(self.psi_deg, self.phi_deg).reshape(-1, 3)
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        directions.setflags(write=False)
        return directions

    @property
    def flattened_intensities(self) -> np.ndarray:
        """Raw measured intensities as a flat per-point array.
        """

        flattened = np.ascontiguousarray(self.intensity_grid.reshape(-1), dtype=np.float64)
        flattened.setflags(write=False)
        return flattened

    def normalized_intensity_grid(self, *, mode: str | None = None) -> np.ndarray:
        """The measured intensity grid under a chosen normalization.

        ``mode=None`` uses the measurement's own recorded normalization; pass an
        explicit mode to override it. The choice changes every downstream
        density, so it is surfaced rather than hidden.
        """

        return _normalize_intensity_grid(
            self.intensity_grid,
            mode=self.intensity_normalization if mode is None else mode,
            polar_deg=self.psi_deg,
        )

    def normalized_flattened_intensities(self, *, mode: str | None = None) -> np.ndarray:
        """Normalized intensities as a flat per-point array.

        The flat counterpart of :meth:`normalized_intensity_grid`, aligned with
        :meth:`sample_directions`.
        """

        flattened = np.ascontiguousarray(
            self.normalized_intensity_grid(mode=mode).reshape(-1),
            dtype=np.float64,
        )
        flattened.setflags(write=False)
        return flattened

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape of the measurement as ``(n_tilt, n_azimuth)``.
        """

        return (
            int(self.intensity_grid.shape[0]),
            int(self.intensity_grid.shape[1]),
        )

    def to_pole_figure(
        self,
        pole: CrystalPlane,
        *,
        specimen_frame: ReferenceFrame,
        antipodal: bool = True,
        sample_symmetry: SymmetrySpec | None = None,
        intensity_normalization: str | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> PoleFigure:
        """Convert the measurement into a PyTex pole figure.

        Attaches the phase, the pole, and the specimen frame to the measured
        intensities.
        """

        normalization_mode = (
            self.intensity_normalization
            if intensity_normalization is None
            else intensity_normalization
        )
        record = provenance or ProvenanceRecord(
            source_system="xrdml",
            source_path=self.source_path,
            metadata={
                "measurement_axis": self.measurement_axis or "",
                "scan_axis": self.scan_axis or "",
                "sample_mode": self.sample_mode or "",
                "intensity_normalization": normalization_mode,
                "reader": "pytex.adapters.read_xrdml_pole_figure",
                **{
                    f"axis_{key}": value
                    for key, value in self.metadata.items()
                    if key.startswith("axis_")
                },
            },
            notes=self.comment_entries,
        )
        return PoleFigure(
            pole=pole,
            sample_directions=self.sample_directions,
            intensities=self.normalized_flattened_intensities(mode=normalization_mode),
            specimen_frame=specimen_frame,
            antipodal=antipodal,
            sample_symmetry=sample_symmetry,
            # A diffractometer raster measures the pole density at each
            # grid position; the intensities are not per-pole weights.
            sampling="sampled_density",
            provenance=record,
        )


def read_xrdml_pole_figure(path: str | Path) -> XRDMLPoleFigureMeasurement:
    """Parse a Panalytical XRDML pole-figure file into a measurement object.

    Reads the scan positions and converts detector counts to counts per second
    using the common or pointwise exposures. For crystallographic interpretation, use
    :meth:`XRDMLPoleFigureMeasurement.to_pole_figure` to attach phase and
    pole meaning.
    """

    source = Path(path)
    root = ElementTree.fromstring(_open_xrdml_text(source))
    namespace = _namespace(root)
    measurement = root.find(namespace + "xrdMeasurement")
    if measurement is None:
        raise ValueError("XRDML file does not contain an xrdMeasurement element.")
    scans = measurement.findall(namespace + "scan")
    if not scans:
        raise ValueError("XRDML pole-figure import requires at least one scan.")

    phi_rows: list[np.ndarray] = []
    psi_rows: list[np.ndarray] = []
    intensity_rows: list[np.ndarray] = []
    two_theta_rows: list[np.ndarray] = []
    omega_rows: list[np.ndarray] = []
    count_times: list[str] = []
    comments = tuple(
        entry.text.strip()
        for entry in root.findall(f".//{namespace}comment/{namespace}entry")
        if entry.text and entry.text.strip()
    )
    alias_metadata: dict[str, str] = {}

    for scan in scans:
        points = scan.find(namespace + "dataPoints")
        if points is None:
            raise ValueError("XRDML scan is missing a dataPoints block.")
        recorded = _scan_intensities(points, namespace)
        if recorded is None:
            raise ValueError("XRDML scan is missing intensities or counts data.")
        raw, unit, count_time = recorded
        # Counts per second whichever element the file uses, so rings measured
        # with different counting times are comparable.
        intensities = _counts_per_second(raw, unit, count_time)
        if intensities.size == 0:
            raise ValueError("XRDML scan intensities must not be empty.")
        if np.any(~np.isfinite(intensities)) or np.any(intensities < 0.0):
            raise ValueError("XRDML intensities must be finite and non-negative.")
        point_count = int(intensities.size)
        raw_positions = {
            position.attrib["axis"]: _scan_position_array(
                position,
                point_count=point_count,
                namespace=namespace,
            )
            for position in points.findall(namespace + "positions")
            if "axis" in position.attrib
        }
        positions, aliases_used = _canonicalize_positions(raw_positions)
        alias_metadata.update({key: value for key, value in aliases_used.items() if value})
        if "phi" not in positions or "psi" not in positions:
            available_axes = ", ".join(sorted(raw_positions)) or "<none>"
            raise ValueError(
                "XRDML pole-figure import requires Phi/Psi-style positions. "
                f"Available axes: {available_axes}."
            )
        phi_rows.append(positions["phi"])
        psi_rows.append(positions["psi"])
        intensity_rows.append(np.ascontiguousarray(intensities, dtype=np.float64))
        count_times.append(_format_counting_time(count_time))
        two_theta_rows.append(
            positions.get("two_theta", np.full(point_count, np.nan, dtype=np.float64))
        )
        omega_rows.append(positions.get("omega", np.full(point_count, np.nan, dtype=np.float64)))

    used_wavelength = measurement.find(namespace + "usedWavelength")
    wavelength_text = None
    if used_wavelength is not None:
        wavelength_text = _find_text(used_wavelength, namespace + "kAlpha1")
    sample = root.find(namespace + "sample")
    sample_name = _find_text(sample, namespace + "name") if sample is not None else None
    return XRDMLPoleFigureMeasurement(
        phi_deg=np.vstack(phi_rows),
        psi_deg=np.vstack(psi_rows),
        intensity_grid=np.vstack(intensity_rows),
        two_theta_deg=np.vstack(two_theta_rows),
        omega_deg=np.vstack(omega_rows),
        wavelength_angstrom=None if wavelength_text is None else float(wavelength_text),
        source_path=str(source),
        sample_name=sample_name,
        sample_mode=measurement.attrib.get("sampleMode"),
        measurement_axis=measurement.attrib.get("measurementStepAxis"),
        scan_axis=scans[0].attrib.get("scanAxis"),
        metadata={
            "namespace": namespace.strip("{}"),
            "counting_time_s": ";".join(count_times),
            "axis_phi": alias_metadata.get("phi", ""),
            "axis_psi": alias_metadata.get("psi", ""),
            "axis_two_theta": alias_metadata.get("two_theta", ""),
            "axis_omega": alias_metadata.get("omega", ""),
        },
        comment_entries=comments,
    )


def load_xrdml_pole_figure(
    path: str | Path,
    *,
    pole: CrystalPlane,
    specimen_frame: ReferenceFrame,
    antipodal: bool = True,
    sample_symmetry: SymmetrySpec | None = None,
    intensity_normalization: str | None = None,
) -> PoleFigure:
    """Read an XRDML file and return a PyTex pole figure directly.

    Convenience composition of :func:`read_xrdml_pole_figure` with
    :meth:`XRDMLPoleFigureMeasurement.to_pole_figure`.
    """

    measurement = read_xrdml_pole_figure(path)
    return measurement.to_pole_figure(
        pole,
        specimen_frame=specimen_frame,
        antipodal=antipodal,
        sample_symmetry=sample_symmetry,
        intensity_normalization=intensity_normalization,
    )


def invert_xrdml_pole_figures(
    measurements: Sequence[XRDMLPoleFigureMeasurement | str | Path],
    *,
    poles: Sequence[CrystalPlane],
    specimen_frame: ReferenceFrame,
    orientation_dictionary: OrientationSet,
    kernel: KernelSpec | None = None,
    regularization: float = 1e-6,
    include_symmetry_family: bool = True,
    antipodal: bool = True,
    sample_symmetry: SymmetrySpec | None = None,
    intensity_normalization: str | None = None,
    max_iterations: int = 500,
    tolerance: float = 1e-8,
    provenance: ProvenanceRecord | None = None,
) -> ODFInversionReport:
    """Read XRDML pole figures and reconstruct an ODF from them.

    The end-to-end path from measured XRDML files to an orientation
    distribution. The inversion is ill-posed — see
    :meth:`~pytex.texture.ODF.invert_pole_figures` — so check the returned
    residuals before using the result.
    """

    if len(measurements) != len(poles):
        raise ValueError("measurements and poles must have matching lengths.")
    pole_figures = []
    for measurement, pole in zip(measurements, poles, strict=True):
        parsed = (
            measurement
            if isinstance(measurement, XRDMLPoleFigureMeasurement)
            else read_xrdml_pole_figure(measurement)
        )
        pole_figures.append(
            parsed.to_pole_figure(
                pole,
                specimen_frame=specimen_frame,
                antipodal=antipodal,
                sample_symmetry=sample_symmetry,
                intensity_normalization=intensity_normalization,
            )
        )
    return ODF.invert_pole_figures(
        pole_figures,
        orientation_dictionary=orientation_dictionary,
        kernel=kernel,
        regularization=regularization,
        include_symmetry_family=include_symmetry_family,
        max_iterations=max_iterations,
        tolerance=tolerance,
        provenance=provenance,
    )


def _xrdml_radiation(measurement: ElementTree.Element, namespace: str) -> RadiationSpec | None:
    """The radiation ``<usedWavelength>`` declares: a doublet when it gives K-alpha-2; else None."""

    used_wavelength = measurement.find(namespace + "usedWavelength")
    if used_wavelength is None:
        return None
    k_alpha1 = _find_text(used_wavelength, namespace + "kAlpha1")
    k_alpha2 = _find_text(used_wavelength, namespace + "kAlpha2")
    ratio = _find_text(used_wavelength, namespace + "ratioKAlpha2KAlpha1")
    if k_alpha1 is None:
        return None
    wl1 = float(k_alpha1)
    if k_alpha2 is not None:
        wl2 = float(k_alpha2)
        r = float(ratio) if ratio is not None else 0.5
        rad_name = "Cu Ka doublet" if abs(wl1 - 1.540598) < 0.005 else "XRDML doublet"
        return RadiationSpec(
            name=rad_name,
            wavelength_angstrom=wl1,
            kalpha2_wavelength_angstrom=wl2,
            kalpha2_relative_intensity=r,
        )
    rad_name = "Cu Ka" if abs(wl1 - 1.540598) < 0.005 else "XRDML wavelength"
    return RadiationSpec(
        name=rad_name,
        wavelength_angstrom=wl1,
    )


def _two_theta_positions(points: ElementTree.Element, namespace: str) -> ElementTree.Element:
    """The scan's detector-angle ``<positions>``; a powder profile cannot be read without it."""

    available_axes: list[str] = []
    for pos in points.findall(namespace + "positions"):
        axis_name = pos.attrib.get("axis", "")
        available_axes.append(axis_name)
        if axis_name.lower() in {"2theta", "2θ", "twotheta", "gonio"}:
            return pos
    axis_list = ", ".join(filter(None, available_axes)) or "none"
    raise ValueError(
        f"XRDML powder import requires a 2Theta detector-angle axis. "
        f"Available axes: {axis_list}."
    )


def _powder_scan(
    scan: ElementTree.Element, namespace: str
) -> tuple[np.ndarray, np.ndarray, str, float | np.ndarray] | None:
    """A scan's 2θ, intensities, intensity unit and counting time; None for a scan without data."""

    points = scan.find(namespace + "dataPoints")
    if points is None:
        return None
    recorded = _scan_intensities(points, namespace)
    if recorded is None:
        return None
    intensities, unit, count_time = recorded
    if intensities.size == 0:
        return None
    point_count = int(intensities.size)
    two_theta_node = _two_theta_positions(points, namespace)
    two_theta = _scan_position_array(two_theta_node, point_count=point_count, namespace=namespace)
    return two_theta, intensities, unit, count_time


def _common_intensity_unit(
    intensities_list: list[np.ndarray],
    units: list[str],
    count_times: list[float | np.ndarray],
) -> tuple[Literal["counts", "counts_per_second"], list[np.ndarray]]:
    """The unit every scan can share, with the scans converted to it.

    Detector counts keep their Poisson statistics, which peak finding and Rietveld weighting
    rely on, as long as every scan was counted for the same time. Scans with different times, or
    a file already in counts per second, are put on counts per second and labelled so.
    """

    first_time = count_times[0]
    if (
        isinstance(first_time, float)
        and all(unit == "counts" for unit in units)
        and all(isinstance(time, float) and time == first_time for time in count_times)
    ):
        return "counts", intensities_list
    return "counts_per_second", [
        _counts_per_second(values, unit, time)
        for values, unit, time in zip(intensities_list, units, count_times, strict=True)
    ]


def _ordered_profile(angles: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The profile in increasing 2θ with each angle once.

    Of an angle two scans both measured, one reading is kept: the first one when the scans
    already run in increasing 2θ; after sorting, whichever ``np.argsort`` placed first.
    """

    if np.any(np.diff(angles) < 0.0):
        sort_idx = np.argsort(angles)
        angles = angles[sort_idx]
        intensities = intensities[sort_idx]
    unique_angles, unique_indices = np.unique(angles, return_index=True)
    if unique_angles.size < angles.size:
        angles = unique_angles
        intensities = intensities[unique_indices]
    return angles, intensities


def read_powder_xrdml(
    path: str | Path,
    *,
    name: str | None = None,
    radiation: RadiationSpec | None = None,
) -> MeasuredPowderPattern:
    """Read a 1D powder X-ray diffractogram from a PANalytical XRDML file.

    Equal exposures preserve raw counts. If exposure varies between scans or
    points, detector counts are converted to counts per second before combining
    the scans. Values explicitly stored as counts per second are kept as rates.
    A powder profile requires an explicit detector-angle axis in each scan.

    Parameters
    ----------
    path : str or Path
        Path to the ``.xrdml`` (or ``.xrdml.bz2``) file.
    name : str, optional
        Sample or profile name override. If omitted, takes the sample name from
        the XML or the file stem.
    radiation : RadiationSpec, optional
        Radiation specification override. If omitted, read from the
        ``<usedWavelength>`` block.

    Returns
    -------
    MeasuredPowderPattern
        The validated, immutable powder profile with 2θ angles and intensities.
    """
    from pytex.diffraction.xrd_measurement import MeasuredPowderPattern

    source = Path(path)
    root = ElementTree.fromstring(_open_xrdml_text(source))
    namespace = _namespace(root)
    measurement = root.find(namespace + "xrdMeasurement")
    if measurement is None:
        raise ValueError("XRDML file does not contain an xrdMeasurement element.")

    scans = measurement.findall(namespace + "scan")
    if not scans:
        raise ValueError("XRDML powder pattern import requires at least one scan.")

    if radiation is None:
        radiation = _xrdml_radiation(measurement, namespace)

    sample = root.find(namespace + "sample")
    sample_name = _find_text(sample, namespace + "name") if sample is not None else None
    sample_id = _find_text(sample, namespace + "id") if sample is not None else None

    angles_list: list[np.ndarray] = []
    intensities_list: list[np.ndarray] = []
    units: list[str] = []
    count_times: list[float | np.ndarray] = []
    for scan in scans:
        profile = _powder_scan(scan, namespace)
        if profile is None:
            continue
        two_theta, intensities, unit, count_time = profile
        angles_list.append(two_theta)
        intensities_list.append(intensities)
        units.append(unit)
        count_times.append(count_time)
    if not angles_list:
        raise ValueError("Could not decode any valid powder diffractogram points from XRDML file.")

    intensity_unit, intensities_list = _common_intensity_unit(intensities_list, units, count_times)
    all_angles, all_intensities = _ordered_profile(
        np.concatenate(angles_list), np.concatenate(intensities_list)
    )

    provenance = ProvenanceRecord(
        source_system="xrdml_powder",
        source_path=str(source),
        metadata={
            "sample_name": sample_name or "",
            "sample_id": sample_id or "",
            "measurement_type": measurement.attrib.get("measurementType", ""),
            "scan_axis": scans[0].attrib.get("scanAxis", ""),
        },
        notes=("Imported from PANalytical XRDML powder diffractogram.",),
    )

    return MeasuredPowderPattern(
        name=name or sample_name or source.stem,
        two_theta_deg=all_angles,
        intensity=all_intensities,
        intensity_unit=intensity_unit,
        radiation=radiation,
        synthetic=False,
        metadata={
            "source_system": "xrdml",
            "counting_time_s": ";".join(map(_format_counting_time, count_times)),
            "sample_name": sample_name or "",
            "sample_id": sample_id or "",
            "measurement_type": measurement.attrib.get("measurementType", ""),
            "scan_axis": scans[0].attrib.get("scanAxis", ""),
        },
        provenance=provenance,
    )


__all__ = [
    "XRDML_NAMESPACE",
    "XRDMLPoleFigureMeasurement",
    "invert_xrdml_pole_figures",
    "load_xrdml_pole_figure",
    "read_powder_xrdml",
    "read_xrdml_pole_figure",
]

