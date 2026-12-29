"""kikuchipy workflows: pattern normalization, Hough indexing and refinement.

Thin, validated wrappers around the optional kikuchipy (and PyEBSDIndex)
stack whose results come back as PyTex crystal maps; importing this module
does not import kikuchipy.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from pytex.adapters.ebsd import (
    EBSDImportManifest,
    NormalizedEBSDDataset,
    _bound_entry_names,
    _build_phase_lookups,
    _check_laue_agreement,
    _resolve_phase_entries,
    normalize_kikuchipy_dataset,
)
from pytex.adapters.manifests import ExperimentManifest
from pytex.adapters.orix import _convert_orientation_direction
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import Phase
from pytex.core.orientation import OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec
from pytex.ebsd import CrystalMap, CrystalMapPhase


@dataclass(frozen=True, slots=True)
class KikuchiPyWorkflowResult:
    """The output of a KikuchiPy indexing or refinement workflow.

    Purpose
    -------
    Carries the normalized PyTex dataset alongside the original external
    objects, so downstream PyTex code works from the normalized form while
    KikuchiPy-specific follow-up remains possible without re-running the
    workflow.

    Attributes
    ----------
    dataset : NormalizedEBSDDataset
        The PyTex-side result, with frames and provenance attached.
    experiment_manifest : ExperimentManifest
        The acquisition context of the run.
    xmap : Any, optional
        The original KikuchiPy crystal map.
    index_data, band_data : Any, optional
        Raw indexing and band-detection output, when the workflow produced
        them.
    """

    dataset: NormalizedEBSDDataset
    experiment_manifest: ExperimentManifest
    xmap: Any | None = None
    index_data: Any | None = None
    band_data: Any | None = None


def _resolve_frames(
    *,
    frames: tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame]
    | dict[str, ReferenceFrame]
    | None = None,
    crystal_frame: ReferenceFrame | None = None,
    specimen_frame: ReferenceFrame | None = None,
    map_frame: ReferenceFrame | None = None,
) -> tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame]:
    resolved_crystal = crystal_frame
    resolved_specimen = specimen_frame
    resolved_map = map_frame
    if frames is not None:
        if isinstance(frames, dict):
            resolved_crystal = frames.get("crystal_frame", resolved_crystal)
            resolved_specimen = frames.get("specimen_frame", resolved_specimen)
            resolved_map = frames.get("map_frame", resolved_map)
        else:
            if len(frames) != 3:
                raise ValueError("frames must contain crystal, specimen, and map frames.")
            resolved_crystal, resolved_specimen, resolved_map = frames
    if resolved_crystal is None or resolved_specimen is None or resolved_map is None:
        raise ValueError(
            "crystal_frame, specimen_frame, and map_frame are required unless frames supplies them."
        )
    return resolved_crystal, resolved_specimen, resolved_map


def _first_string_attribute(obj: Any, names: tuple[str, ...]) -> str | None:
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, str) and value:
            return value
    return None


def _coordinates_from_xmap(
    xmap: Any,
) -> tuple[np.ndarray, tuple[int, int] | None, tuple[float, float] | None]:
    x = getattr(xmap, "x", None)
    y = getattr(xmap, "y", None)
    if x is None and hasattr(xmap, "col"):
        x = xmap.col
    if y is None and hasattr(xmap, "row"):
        y = xmap.row
    if x is None:
        raise ValueError("Unable to extract x coordinates from the KikuchiPy crystal map.")
    x_array = np.asarray(x, dtype=np.float64).reshape(-1)
    if y is None:
        y_array = np.zeros_like(x_array)
    else:
        y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_array.shape != y_array.shape:
        raise ValueError("KikuchiPy crystal-map x and y coordinates must have matching lengths.")
    grid_shape_raw = tuple(int(value) for value in np.atleast_1d(getattr(xmap, "shape", ())))
    grid_shape = grid_shape_raw if len(grid_shape_raw) == 2 else None
    dx = getattr(xmap, "dx", None)
    dy = getattr(xmap, "dy", None)
    step_sizes = None
    if grid_shape is not None and dx is not None and dy is not None:
        step_sizes = (float(dx), float(dy))
    return np.column_stack([x_array, y_array]), grid_shape, step_sizes


def _phase_table_payload(xmap: Any) -> tuple[tuple[dict[str, str], ...], np.ndarray | None]:
    phase_ids_raw = getattr(xmap, "phase_id", getattr(xmap, "phase_ids", None))
    phase_table_raw = getattr(xmap, "phases", None)
    if phase_ids_raw is None or phase_table_raw is None:
        return (), None
    phase_ids = np.asarray(phase_ids_raw, dtype=np.int64).reshape(-1)
    phase_items: Iterable[tuple[Any, Any]]
    if isinstance(phase_table_raw, dict):
        phase_items = phase_table_raw.items()
    else:
        # orix PhaseList retains source IDs as (id, Phase) pairs.
        phase_items = (
            entry if isinstance(entry, tuple) and len(entry) == 2 else (index, entry)
            for index, entry in enumerate(phase_table_raw)
        )
    phases: list[dict[str, str]] = []
    for fallback_id, entry in phase_items:
        entry_phase_id = getattr(entry, "phase_id", getattr(entry, "id", None))
        phase_id = int(fallback_id if entry_phase_id is None else entry_phase_id)
        if phase_id == -1:
            continue
        if isinstance(entry, dict):
            name = entry.get("name")
            point_group = entry.get("point_group")
        else:
            name = getattr(entry, "name", None)
            point_group = getattr(entry, "point_group", None)
        if not isinstance(point_group, str):
            point_group = getattr(point_group, "name", None)
        if not isinstance(name, str) or not isinstance(point_group, str):
            raise ValueError(
                "KikuchiPy/orix phase-table entries must identify a name and point group."
            )
        phases.append(
            {
                "phase_id": str(phase_id),
                "name": name,
                "point_group": point_group,
            }
        )
    return tuple(phases), phase_ids


def _xmap_quaternions(xmap: Any, *, is_orix_map: bool) -> tuple[np.ndarray, int]:
    """The map's rotations as one quaternion per point, and how many each point carried."""

    rotations = getattr(xmap, "rotations", None)
    if rotations is None:
        raise ValueError("KikuchiPy crystal maps must expose a rotations attribute.")
    source = rotations.data if is_orix_map else rotations
    quaternions = np.asarray(source, dtype=np.float64)
    rotations_per_point = 1
    if is_orix_map and quaternions.ndim == 3 and quaternions.shape[2] == 4:
        # Dictionary indexing keeps the best matches per point, best first;
        # orix's own CrystalMap.orientations takes column 0 the same way.
        rotations_per_point = int(quaternions.shape[1])
        quaternions = np.ascontiguousarray(quaternions[:, 0, :])
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError("KikuchiPy crystal-map rotations must have quaternion shape (n, 4).")
    return quaternions, rotations_per_point


def _orix_points(
    xmap: Any,
    quaternions: np.ndarray,
    coordinates: np.ndarray,
    phase_ids: np.ndarray | None,
    grid_shape: tuple[int, int] | None,
    *,
    rotations_per_point: int,
    metadata: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[int, int] | None]:
    """An orix map's points in PyTex terms: crystal-to-specimen rotations, indexed points only.

    Records in ``metadata`` how many rotations each point carried, the scan unit and how many
    unindexed points were dropped. A grid shape that no longer matches the point count is dropped.
    """

    quaternions = _convert_orientation_direction(quaternions, "lab2crystal")
    if rotations_per_point > 1:
        metadata["rotations_per_point"] = str(rotations_per_point)
        metadata["retained_rotation"] = "first (best-ranked) per point"
    if isinstance(xmap.scan_unit, str) and xmap.scan_unit:
        metadata["scan_unit"] = xmap.scan_unit
    if phase_ids is not None:
        indexed = phase_ids != -1
        if not np.any(indexed):
            raise ValueError("The orix crystal map contains no indexed points.")
        metadata["dropped_unindexed_points"] = str(np.count_nonzero(~indexed))
        if not np.all(indexed):
            coordinates = coordinates[indexed]
            quaternions = quaternions[indexed]
            phase_ids = phase_ids[indexed]
    if grid_shape is not None and np.prod(grid_shape) != len(coordinates):
        grid_shape = None
    return quaternions, coordinates, phase_ids, grid_shape


@dataclass(frozen=True)
class _XmapReading:
    """A crystal map's points and the frames, provenance and record they are read into."""

    coordinates: np.ndarray
    quaternions: np.ndarray
    grid_shape: tuple[int, int] | None
    step_sizes: tuple[float, float] | None
    crystal_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    map_frame: ReferenceFrame
    provenance: ProvenanceRecord
    source_file: str
    metadata: dict[str, str]


def _frame_record(frame: ReferenceFrame) -> dict[str, str]:
    """A frame as the import manifest records it: its name and its three axis labels."""

    return {
        "name": frame.name,
        "axis_1": frame.axes[0],
        "axis_2": frame.axes[1],
        "axis_3": frame.axes[2],
    }


def _xmap_table_dataset(
    reading: _XmapReading,
    phase_table: tuple[dict[str, str], ...],
    phase_ids: np.ndarray | None,
    *,
    phase: Phase | None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None,
) -> NormalizedEBSDDataset:
    """A map with a phase table: each entry bound to a supplied Phase or its own point group."""

    source_entries = tuple(
        (int(raw["phase_id"]), raw["name"], raw["point_group"]) for raw in phase_table
    )
    bound_phases = _resolve_phase_entries(
        source_entries, phase=phase, phases=phases, source_system="kikuchipy"
    )
    orientations = OrientationSet.from_quaternions(
        reading.quaternions,
        crystal_frame=reading.crystal_frame,
        specimen_frame=reading.specimen_frame,
        provenance=reading.provenance,
    )
    phase_entries: list[CrystalMapPhase] = []
    for (phase_id, phase_entry_name, phase_entry_point_group), resolved_phase in zip(
        source_entries, bound_phases, strict=True
    ):
        entry_name, entry_aliases = _bound_entry_names(phase_entry_name, resolved_phase)
        symmetry = (
            resolved_phase.symmetry
            if resolved_phase is not None
            else SymmetrySpec.from_point_group(
                phase_entry_point_group,
                reference_frame=reading.crystal_frame,
            )
        )
        phase_entries.append(
            CrystalMapPhase(
                phase_id=phase_id,
                name=entry_name,
                symmetry=symmetry,
                phase=resolved_phase,
                aliases=entry_aliases,
                provenance=reading.provenance,
            )
        )
    return NormalizedEBSDDataset(
        crystal_map=CrystalMap(
            coordinates=reading.coordinates,
            orientations=orientations,
            map_frame=reading.map_frame,
            phase_entries=tuple(phase_entries),
            phase_ids=phase_ids,
            grid_shape=reading.grid_shape,
            step_sizes=reading.step_sizes,
            provenance=reading.provenance,
        ),
        manifest=EBSDImportManifest(
            source_system="kikuchipy",
            source_file=reading.source_file,
            phases=tuple(
                {**raw, "name": entry.name}
                for raw, entry in zip(phase_table, phase_entries, strict=True)
            ),
            crystal_frame=_frame_record(reading.crystal_frame),
            specimen_frame=_frame_record(reading.specimen_frame),
            metadata=reading.metadata,
        ),
        # A file phase name that differs from the bound Phase stays traceable.
        source_phase_aliases=tuple(alias for entry in phase_entries for alias in entry.aliases),
    )


def _xmap_single_phase_dataset(
    reading: _XmapReading,
    xmap: Any,
    *,
    phase: Phase | None,
    phase_name_lookup: dict[str, Phase],
) -> NormalizedEBSDDataset:
    """A map without a phase table: the supplied Phase, or the map's own name and point group."""

    phase_name: str | None = (
        phase.name if phase is not None else _first_string_attribute(xmap, ("phase_name",))
    )
    point_group: str | None = (
        phase.symmetry.point_group
        if phase is not None
        else _first_string_attribute(xmap, ("point_group",))
    )
    if phase_name is None or point_group is None:
        raise ValueError(
            "normalize_ebsd() requires a PyTex phase or a KikuchiPy/orix crystal map exposing "
            "phase_name and point_group metadata."
        )
    resolved_phase = phase or phase_name_lookup.get(phase_name)
    source_point_group = _first_string_attribute(xmap, ("point_group",))
    if resolved_phase is not None and source_point_group is not None:
        _check_laue_agreement(
            resolved_phase,
            phase_id=None,
            name=_first_string_attribute(xmap, ("phase_name",)) or resolved_phase.name,
            point_group=source_point_group,
            source_system="kikuchipy",
        )
    resolved_symmetry = (
        resolved_phase.symmetry
        if resolved_phase is not None
        else SymmetrySpec.from_point_group(point_group, reference_frame=reading.crystal_frame)
    )
    return NormalizedEBSDDataset(
        crystal_map=CrystalMap(
            coordinates=reading.coordinates,
            orientations=OrientationSet.from_quaternions(
                reading.quaternions,
                crystal_frame=reading.crystal_frame,
                specimen_frame=reading.specimen_frame,
                phase=resolved_phase,
                symmetry=None if resolved_phase is not None else resolved_symmetry,
                provenance=reading.provenance,
            ),
            map_frame=reading.map_frame,
            grid_shape=reading.grid_shape,
            step_sizes=reading.step_sizes,
            provenance=reading.provenance,
        ),
        manifest=EBSDImportManifest(
            source_system="kikuchipy",
            source_file=reading.source_file,
            phase_name=phase_name,
            point_group=point_group,
            crystal_frame=_frame_record(reading.crystal_frame),
            specimen_frame=_frame_record(reading.specimen_frame),
            metadata=reading.metadata,
        ),
    )


def _dataset_from_xmap(
    xmap: Any,
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
    source_file: str | None = None,
    metadata: dict[str, str] | None = None,
    provenance: ProvenanceRecord | None = None,
) -> NormalizedEBSDDataset:
    from orix.crystal_map import CrystalMap as OrixCrystalMap

    is_orix_map = isinstance(xmap, OrixCrystalMap)
    quaternions, rotations_per_point = _xmap_quaternions(xmap, is_orix_map=is_orix_map)
    coordinates, grid_shape, step_sizes = _coordinates_from_xmap(xmap)
    phase_table, phase_ids = _phase_table_payload(xmap)
    source_file_value = (
        source_file
        or _first_string_attribute(xmap, ("source_file", "path", "filename"))
        or "kikuchipy_in_memory"
    )
    metadata_value = dict(metadata or {})
    if is_orix_map:
        quaternions, coordinates, phase_ids, grid_shape = _orix_points(
            xmap,
            quaternions,
            coordinates,
            phase_ids,
            grid_shape,
            rotations_per_point=rotations_per_point,
            metadata=metadata_value,
        )
    resolved_provenance = provenance or ProvenanceRecord.minimal(
        "kikuchipy",
        note="Normalized from a KikuchiPy/orix crystal map.",
    )
    phase_name_lookup, _ = _build_phase_lookups(phase, phases)
    reading = _XmapReading(
        coordinates=coordinates,
        quaternions=quaternions,
        grid_shape=grid_shape,
        step_sizes=step_sizes,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        provenance=resolved_provenance,
        source_file=source_file_value,
        metadata=metadata_value,
    )
    if phase_table:
        return _xmap_table_dataset(reading, phase_table, phase_ids, phase=phase, phases=phases)
    return _xmap_single_phase_dataset(
        reading, xmap, phase=phase, phase_name_lookup=phase_name_lookup
    )


def _experiment_manifest_for_dataset(dataset: NormalizedEBSDDataset) -> ExperimentManifest:
    referenced_files = (
        ()
        if dataset.manifest.source_file.endswith("_in_memory")
        else (dataset.manifest.source_file,)
    )
    return dataset.crystal_map.to_experiment_manifest(
        source_system=dataset.manifest.source_system,
        referenced_files=referenced_files,
        metadata=dict(dataset.manifest.metadata),
    )


def _dataset_with_overrides(
    dataset: NormalizedEBSDDataset,
    *,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
    source_file: str | None = None,
    metadata: dict[str, str] | None = None,
    provenance: ProvenanceRecord | None = None,
) -> NormalizedEBSDDataset:
    resolved_provenance = provenance or dataset.crystal_map.provenance
    if dataset.crystal_map.is_multiphase:
        if phase is not None:
            raise ValueError(
                "Single-phase overrides are not supported for multiphase datasets; supply phases."
            )
        existing_entries = dataset.crystal_map.phase_entries
        bound_phases = _resolve_phase_entries(
            tuple((entry.phase_id, entry.name, entry.point_group) for entry in existing_entries),
            phase=None,
            phases=phases,
            source_system="kikuchipy",
        )
        updated_entries: list[CrystalMapPhase] = []
        for entry, bound_phase in zip(existing_entries, bound_phases, strict=True):
            resolved_phase = bound_phase or entry.phase
            entry_name, extra_aliases = _bound_entry_names(entry.name, bound_phase)
            updated_entries.append(
                CrystalMapPhase(
                    phase_id=entry.phase_id,
                    name=entry_name,
                    symmetry=(
                        resolved_phase.symmetry
                        if resolved_phase is not None
                        else entry.symmetry
                    ),
                    phase=resolved_phase,
                    aliases=tuple(dict.fromkeys((*entry.aliases, *extra_aliases))),
                    provenance=resolved_provenance,
                )
            )
        phase_entries = tuple(updated_entries)
        crystal_map = CrystalMap(
            coordinates=dataset.crystal_map.coordinates,
            orientations=OrientationSet.from_quaternions(
                dataset.crystal_map.orientations.quaternions,
                crystal_frame=dataset.crystal_map.orientations.crystal_frame,
                specimen_frame=dataset.crystal_map.orientations.specimen_frame,
                provenance=resolved_provenance,
            ),
            map_frame=dataset.crystal_map.map_frame,
            phase_entries=phase_entries,
            phase_ids=dataset.crystal_map.phase_ids,
            grid_shape=dataset.crystal_map.grid_shape,
            step_sizes=dataset.crystal_map.step_sizes,
            acquisition_geometry=dataset.crystal_map.acquisition_geometry,
            calibration_record=dataset.crystal_map.calibration_record,
            measurement_quality=dataset.crystal_map.measurement_quality,
            provenance=resolved_provenance,
        )
        manifest = EBSDImportManifest(
            source_system=dataset.manifest.source_system,
            source_file=source_file or dataset.manifest.source_file,
            phases=tuple(
                {
                    "phase_id": str(entry.phase_id),
                    "name": entry.name,
                    "point_group": entry.point_group,
                }
                for entry in phase_entries
            ),
            orientation_convention=dataset.manifest.orientation_convention,
            angle_unit=dataset.manifest.angle_unit,
            crystal_frame=dict(dataset.manifest.crystal_frame),
            specimen_frame=dict(dataset.manifest.specimen_frame),
            metadata={**dataset.manifest.metadata, **(metadata or {})},
        )
        return NormalizedEBSDDataset(
            crystal_map=crystal_map,
            manifest=manifest,
            source_phase_aliases=tuple(
                dict.fromkeys(
                    (
                        *dataset.source_phase_aliases,
                        *(alias for entry in phase_entries for alias in entry.aliases),
                    )
                )
            ),
        )
    resolved_phase = phase or dataset.crystal_map.orientations.phase
    if resolved_phase is not None:
        orientations = OrientationSet.from_quaternions(
            dataset.crystal_map.orientations.quaternions,
            crystal_frame=dataset.crystal_map.orientations.crystal_frame,
            specimen_frame=dataset.crystal_map.orientations.specimen_frame,
            phase=resolved_phase,
            provenance=resolved_provenance,
        )
    else:
        orientations = OrientationSet.from_quaternions(
            dataset.crystal_map.orientations.quaternions,
            crystal_frame=dataset.crystal_map.orientations.crystal_frame,
            specimen_frame=dataset.crystal_map.orientations.specimen_frame,
            symmetry=dataset.crystal_map.orientations.symmetry,
            provenance=resolved_provenance,
        )
    crystal_map = CrystalMap(
        coordinates=dataset.crystal_map.coordinates,
        orientations=orientations,
        map_frame=dataset.crystal_map.map_frame,
        grid_shape=dataset.crystal_map.grid_shape,
        step_sizes=dataset.crystal_map.step_sizes,
        acquisition_geometry=dataset.crystal_map.acquisition_geometry,
        calibration_record=dataset.crystal_map.calibration_record,
        measurement_quality=dataset.crystal_map.measurement_quality,
        provenance=resolved_provenance,
    )
    manifest = EBSDImportManifest(
        source_system=dataset.manifest.source_system,
        source_file=source_file or dataset.manifest.source_file,
        phase_name=(
            resolved_phase.name
            if resolved_phase is not None
            else dataset.manifest.phase_name
        ),
        point_group=(
            resolved_phase.symmetry.point_group
            if resolved_phase is not None
            else dataset.manifest.point_group
        ),
        orientation_convention=dataset.manifest.orientation_convention,
        angle_unit=dataset.manifest.angle_unit,
        crystal_frame=dict(dataset.manifest.crystal_frame),
        specimen_frame=dict(dataset.manifest.specimen_frame),
        metadata={**dataset.manifest.metadata, **(metadata or {})},
    )
    return NormalizedEBSDDataset(crystal_map=crystal_map, manifest=manifest)


def normalize_ebsd(
    ebsd_signal: Any,
    *,
    frames: tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame]
    | dict[str, ReferenceFrame]
    | None = None,
    crystal_frame: ReferenceFrame | None = None,
    specimen_frame: ReferenceFrame | None = None,
    map_frame: ReferenceFrame | None = None,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
    source_file: str | None = None,
    metadata: dict[str, str] | None = None,
    provenance: ProvenanceRecord | None = None,
) -> NormalizedEBSDDataset:
    """Normalize a KikuchiPy EBSD signal into a PyTex dataset.

    Purpose
    -------
    Entry point for the KikuchiPy bridge: attaches PyTex frames, phases, and
    provenance to an externally held EBSD signal, producing a dataset that
    carries its own conventions.

    Real orix maps use specimen-to-crystal orientations. The adapter drops
    unindexed pixels, records their count, and retains raster topology when
    every cell is available.

    Parameters
    ----------
    ebsd_signal : Any
        A KikuchiPy ``EBSD`` signal or crystal map.
    frames : tuple or dict of ReferenceFrame, optional
        The crystal, specimen, and map frames together; alternatively supply
        them individually below.
    crystal_frame, specimen_frame, map_frame : ReferenceFrame, optional
        Individual frame declarations.
    phase : Phase, optional
    phases : dict, tuple, or list of Phase, optional
        Phase declarations for a multiphase map. Integer dict keys bind a
        source phase ID; otherwise phases bind by name or alias. List
        positions are not phase IDs. A phase that binds to no source entry,
        or contradicts its Laue class, raises ``ValueError``.
    source_file : str, optional
        Recorded in the import manifest.
    metadata : dict, optional
    provenance : ProvenanceRecord, optional

    Returns
    -------
    NormalizedEBSDDataset
    """

    resolved_frames = _resolve_frames(
        frames=frames,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
    )
    crystal_frame, specimen_frame, map_frame = resolved_frames
    xmap = getattr(ebsd_signal, "xmap", ebsd_signal)
    if hasattr(xmap, "rotations") and (hasattr(xmap, "x") or hasattr(xmap, "col")):
        return _dataset_from_xmap(
            xmap,
            crystal_frame=crystal_frame,
            specimen_frame=specimen_frame,
            map_frame=map_frame,
            phase=phase,
            phases=phases,
            source_file=source_file,
            metadata=metadata,
            provenance=provenance,
        )
    dataset = normalize_kikuchipy_dataset(
        ebsd_signal,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        phase=phase,
        phases=phases,
    )
    if (
        phase is None
        and phases is None
        and metadata is None
        and source_file is None
        and provenance is None
    ):
        return dataset
    return _dataset_with_overrides(
        dataset,
        phase=phase,
        phases=phases,
        source_file=source_file,
        metadata=metadata,
        provenance=provenance,
    )


def index_hough(
    ebsd_signal: Any,
    *,
    phase_list: Any,
    indexer: Any,
    frames: tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame]
    | dict[str, ReferenceFrame]
    | None = None,
    crystal_frame: ReferenceFrame | None = None,
    specimen_frame: ReferenceFrame | None = None,
    map_frame: ReferenceFrame | None = None,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
    source_file: str | None = None,
    metadata: dict[str, str] | None = None,
    provenance: ProvenanceRecord | None = None,
    **hough_kwargs: Any,
) -> KikuchiPyWorkflowResult:
    """Run KikuchiPy Hough indexing and normalize the result.

    Purpose
    -------
    Indexing itself is delegated to KikuchiPy and PyEBSDIndex; this wraps the
    call so the returned crystal map arrives in the PyTex model with frames,
    phases, and provenance attached rather than as a bare external object.

    Parameters
    ----------
    ebsd_signal : Any
        The KikuchiPy ``EBSD`` signal to index.
    phase_list : Any
        KikuchiPy phase list for the indexing run.
    indexer : Any
        The configured PyEBSDIndex indexer.
    frames, crystal_frame, specimen_frame, map_frame : ReferenceFrame, optional
        Frames to attach; see :func:`normalize_ebsd`.
    phase, phases : optional
        Phase declarations.
    source_file, metadata, provenance : optional
        Recorded with the result.
    **hough_kwargs
        Forwarded verbatim to KikuchiPy's ``hough_indexing``.

    Returns
    -------
    KikuchiPyWorkflowResult
        The normalized dataset alongside the original external crystal map.
    """

    result = ebsd_signal.hough_indexing(phase_list=phase_list, indexer=indexer, **hough_kwargs)
    if isinstance(result, tuple):
        xmap = result[0]
        index_data = result[1] if len(result) > 1 else None
        band_data = result[2] if len(result) > 2 else None
    else:
        xmap = result
        index_data = None
        band_data = None
    dataset = normalize_ebsd(
        xmap,
        frames=frames,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        phase=phase,
        phases=phases,
        source_file=source_file,
        metadata={**(metadata or {}), "workflow": "hough_indexing"},
        provenance=provenance,
    )
    return KikuchiPyWorkflowResult(
        dataset=dataset,
        experiment_manifest=_experiment_manifest_for_dataset(dataset),
        xmap=xmap,
        index_data=index_data,
        band_data=band_data,
    )


def refine_orientations(
    ebsd_signal: Any,
    xmap: Any | KikuchiPyWorkflowResult,
    *,
    frames: tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame]
    | dict[str, ReferenceFrame]
    | None = None,
    crystal_frame: ReferenceFrame | None = None,
    specimen_frame: ReferenceFrame | None = None,
    map_frame: ReferenceFrame | None = None,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
    source_file: str | None = None,
    metadata: dict[str, str] | None = None,
    provenance: ProvenanceRecord | None = None,
    **refine_kwargs: Any,
) -> KikuchiPyWorkflowResult:
    """Refine orientations with KikuchiPy and normalize the result.

    Purpose
    -------
    Dynamical-simulation-based refinement of an existing indexing solution,
    wrapped so the refined map returns in the PyTex model.

    Parameters
    ----------
    ebsd_signal : Any
        The KikuchiPy ``EBSD`` signal.
    xmap : Any or KikuchiPyWorkflowResult
        The starting solution; a previous workflow result is unwrapped
        automatically.
    frames, crystal_frame, specimen_frame, map_frame : ReferenceFrame, optional
    phase, phases, source_file, metadata, provenance : optional
    **refine_kwargs
        Forwarded verbatim to KikuchiPy's ``refine_orientation``.

    Returns
    -------
    KikuchiPyWorkflowResult
    """

    seed_xmap = xmap.xmap if isinstance(xmap, KikuchiPyWorkflowResult) else xmap
    refined_xmap = ebsd_signal.refine_orientation(seed_xmap, **refine_kwargs)
    dataset = normalize_ebsd(
        refined_xmap,
        frames=frames,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        phase=phase,
        phases=phases,
        source_file=source_file,
        metadata={**(metadata or {}), "workflow": "orientation_refinement"},
        provenance=provenance,
    )
    return KikuchiPyWorkflowResult(
        dataset=dataset,
        experiment_manifest=_experiment_manifest_for_dataset(dataset),
        xmap=refined_xmap,
    )
