"""EBSD import manifests and normalization of kikuchipy and PyEBSDIndex results.

Turns orientation data produced by external EBSD tools into a
:class:`NormalizedEBSDDataset`, a PyTex crystal map with explicit frames,
phases and symmetry, and records how it was imported in an
:class:`EBSDImportManifest` validated against its JSON schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pytex._schema import schema_path
from pytex._version import __version__
from pytex.core.conventions import PYTEX_CANONICAL_CONVENTIONS
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import Phase
from pytex.core.orientation import OrientationSet
from pytex.core.point_groups import laue_class_symbol_for
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec
from pytex.ebsd import CrystalMap, CrystalMapPhase

EBSD_IMPORT_MANIFEST_SCHEMA_ID = "pytex.ebsd_import_manifest"
EBSD_IMPORT_MANIFEST_SCHEMA_VERSION = "1.0.0"
_PYTEX_VERSION = __version__
_MISSING = object()


def _iso8601_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_mapping_string(
    mapping: dict[str, Any], required_keys: tuple[str, ...], name: str
) -> None:
    missing = [key for key in required_keys if key not in mapping]
    if missing:
        raise ValueError(f"{name} is missing required keys: {', '.join(missing)}")
    for key in required_keys:
        value = mapping[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name}.{key} must be a non-empty string.")


def _require_manifest_source(manifest: EBSDImportManifest) -> None:
    """The producing tool and the source file are both named."""

    for name in ("source_system", "source_file"):
        value = getattr(manifest, name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"EBSDImportManifest.{name} must be a non-empty string.")


def _require_manifest_phase_declaration(manifest: EBSDImportManifest) -> None:
    """A single phase named with its point group, or a phases table, or both."""

    if (manifest.phase_name is None) != (manifest.point_group is None):
        raise ValueError(
            "EBSDImportManifest.phase_name and point_group must either both be provided "
            "or both be omitted."
        )
    if manifest.phase_name is None and not manifest.phases:
        raise ValueError(
            "EBSDImportManifest requires either phase_name/point_group "
            "or a non-empty phases table."
        )
    if manifest.phase_name is not None:
        if not isinstance(manifest.phase_name, str) or not manifest.phase_name:
            raise ValueError("EBSDImportManifest.phase_name must be a non-empty string.")
        if not isinstance(manifest.point_group, str) or not manifest.point_group:
            raise ValueError("EBSDImportManifest.point_group must be a non-empty string.")


def _require_manifest_stamps(manifest: EBSDImportManifest) -> None:
    """The stable schema identifier and version, and an angle unit PyTex reads."""

    if manifest.schema_id != EBSD_IMPORT_MANIFEST_SCHEMA_ID:
        raise ValueError(
            "EBSDImportManifest.schema_id must match the stable schema identifier."
        )
    if manifest.schema_version != EBSD_IMPORT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "EBSDImportManifest.schema_version must match the stable schema version."
        )
    if manifest.angle_unit not in {"degree", "radian"}:
        raise ValueError("EBSDImportManifest.angle_unit must be either 'degree' or 'radian'.")


def _require_manifest_metadata(metadata: Any) -> None:
    """Metadata is a mapping of strings to strings."""

    if not isinstance(metadata, dict):
        raise ValueError("EBSDImportManifest.metadata must be a string-to-string mapping.")
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("EBSDImportManifest.metadata keys and values must be strings.")


def _normalized_manifest_phases(phases: Any) -> tuple[dict[str, str], ...]:
    """The phases table as string mappings, each complete and with its own phase id."""

    normalized_phases: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for phase in phases:
        if not isinstance(phase, dict):
            raise ValueError("EBSDImportManifest.phases entries must be string mappings.")
        required = {"phase_id", "name", "point_group"}
        if required - set(phase):
            raise ValueError(
                "EBSDImportManifest.phases entries require phase_id, name, and point_group."
            )
        normalized = {str(key): str(value) for key, value in phase.items()}
        if normalized["phase_id"] in seen_ids:
            raise ValueError("EBSDImportManifest.phases phase_id values must be unique.")
        seen_ids.add(normalized["phase_id"])
        normalized_phases.append(normalized)
    return tuple(normalized_phases)


@dataclass(frozen=True, slots=True)
class EBSDImportManifest:
    """The provenance and conventions under which EBSD data were imported.

    Purpose
    -------
    Records where the data came from and — crucially — which orientation
    convention and angle unit the source used, so that an imported dataset
    can never be reinterpreted under the wrong convention downstream.
    Schema-validated on write and read.

    Attributes
    ----------
    source_system : str
        The producing tool.
    source_file : str
    crystal_frame, specimen_frame : dict of str
        Frame declarations.
    phase_name, point_group : str, optional
        Single-phase declaration.
    phases : tuple of dict
        Phase declarations for a multiphase import.
    orientation_convention : str
        ``"bunge"`` by default.
    angle_unit : str
        ``"degree"`` by default.
    Remaining attributes carry the schema and version stamps.
    """

    source_system: str
    source_file: str
    crystal_frame: dict[str, str]
    specimen_frame: dict[str, str]
    phase_name: str | None = None
    point_group: str | None = None
    phases: tuple[dict[str, str], ...] = ()
    orientation_convention: str = "bunge"
    angle_unit: str = "degree"
    schema_id: str = EBSD_IMPORT_MANIFEST_SCHEMA_ID
    schema_version: str = EBSD_IMPORT_MANIFEST_SCHEMA_VERSION
    pytex_version: str = _PYTEX_VERSION
    canonical_convention_set: str = PYTEX_CANONICAL_CONVENTIONS.name
    created_at: str = field(default_factory=_iso8601_now)
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_manifest_source(self)
        _require_manifest_phase_declaration(self)
        _require_manifest_stamps(self)
        _validate_mapping_string(
            self.crystal_frame,
            required_keys=("name", "axis_1", "axis_2", "axis_3"),
            name="crystal_frame",
        )
        _validate_mapping_string(
            self.specimen_frame,
            required_keys=("name", "axis_1", "axis_2", "axis_3"),
            name="specimen_frame",
        )
        _require_manifest_metadata(self.metadata)
        object.__setattr__(self, "phases", _normalized_manifest_phases(self.phases))

    def to_dict(self) -> dict[str, Any]:
        """The import manifest as a schema-conformant JSON-ready dictionary."""

        payload: dict[str, Any] = {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "pytex_version": self.pytex_version,
            "canonical_convention_set": self.canonical_convention_set,
            "created_at": self.created_at,
            "source_system": self.source_system,
            "source_file": self.source_file,
            "orientation_convention": self.orientation_convention,
            "angle_unit": self.angle_unit,
            "crystal_frame": dict(self.crystal_frame),
            "specimen_frame": dict(self.specimen_frame),
            "metadata": dict(self.metadata),
        }
        if self.phase_name is not None:
            payload["phase_name"] = self.phase_name
            payload["point_group"] = self.point_group
        if self.phases:
            payload["phases"] = [dict(phase) for phase in self.phases]
        return payload

    def write_json(self, path: str | Path) -> Path:
        """Write the import manifest to a JSON file and return the path."""

        output_path = Path(path)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return output_path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EBSDImportManifest:
        """Reconstruct an import manifest from a payload, validating it first."""

        validate_ebsd_import_manifest(payload)
        return cls(
            schema_id=payload["schema_id"],
            schema_version=payload["schema_version"],
            pytex_version=payload["pytex_version"],
            canonical_convention_set=payload["canonical_convention_set"],
            created_at=payload["created_at"],
            source_system=payload["source_system"],
            source_file=payload["source_file"],
            phase_name=payload.get("phase_name"),
            point_group=payload.get("point_group"),
            phases=tuple(dict(phase) for phase in payload.get("phases", [])),
            orientation_convention=payload["orientation_convention"],
            angle_unit=payload["angle_unit"],
            crystal_frame=dict(payload["crystal_frame"]),
            specimen_frame=dict(payload["specimen_frame"]),
            metadata=dict(payload["metadata"]),
        )


@dataclass(frozen=True, slots=True)
class NormalizedEBSDDataset:
    """An imported EBSD map paired with the manifest describing its import.

    Purpose
    -------
    The output of every import adapter. Keeping the map and its manifest
    together means a dataset always travels with the record of how it was
    normalized; construction cross-checks that the phases the manifest
    declares match the phases the map actually carries.

    Attributes
    ----------
    crystal_map : CrystalMap
        The normalized map.
    manifest : EBSDImportManifest
        Its import record.
    source_phase_aliases : tuple of str
        Phase names as the source system spelled them, retained for
        traceability back to the original file.
    """

    crystal_map: CrystalMap
    manifest: EBSDImportManifest
    source_phase_aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        map_phase = self.crystal_map.orientations.phase
        if self.crystal_map.is_multiphase:
            manifest_phase_names = {phase["name"] for phase in self.manifest.phases}
            map_phase_names = {entry.name for entry in self.crystal_map.resolved_phase_entries}
            if manifest_phase_names != map_phase_names:
                raise ValueError(
                    "NormalizedEBSDDataset manifest phases must match crystal_map phase entries."
                )
        elif map_phase is not None and map_phase.name != self.manifest.phase_name:
            raise ValueError(
                "NormalizedEBSDDataset manifest phase_name must match "
                "crystal_map.orientations.phase.name."
            )
        object.__setattr__(self, "source_phase_aliases", tuple(self.source_phase_aliases))

    def write_manifest_json(self, path: str | Path) -> Path:
        """Write this dataset's import manifest to a JSON file.

        The manifest records where the data came from and which conventions were
        applied on import, so a normalized dataset never loses its provenance.
        """

        return self.manifest.write_json(path)


def validate_ebsd_import_manifest(payload: dict[str, Any]) -> None:
    """Validate an EBSD import-manifest payload against its schema.

    Raises on the first violation; returns ``None`` on success.
    """

    required = {
        "schema_id",
        "schema_version",
        "pytex_version",
        "canonical_convention_set",
        "created_at",
        "source_system",
        "source_file",
        "orientation_convention",
        "angle_unit",
        "crystal_frame",
        "specimen_frame",
        "metadata",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"EBSD import manifest is missing required fields: {', '.join(missing)}")
    EBSDImportManifest(
        schema_id=payload["schema_id"],
        schema_version=payload["schema_version"],
        pytex_version=payload["pytex_version"],
        canonical_convention_set=payload["canonical_convention_set"],
        created_at=payload["created_at"],
        source_system=payload["source_system"],
        source_file=payload["source_file"],
        phase_name=payload.get("phase_name"),
        point_group=payload.get("point_group"),
        phases=tuple(dict(phase) for phase in payload.get("phases", [])),
        orientation_convention=payload["orientation_convention"],
        angle_unit=payload["angle_unit"],
        crystal_frame=dict(payload["crystal_frame"]),
        specimen_frame=dict(payload["specimen_frame"]),
        metadata=dict(payload["metadata"]),
    )


def manifest_schema_path() -> Path:
    """Path to the JSON schema for EBSD import manifests."""

    return schema_path("ebsd_import_manifest.schema.json")


def read_ebsd_import_manifest(path: str | Path) -> EBSDImportManifest:
    """Read and validate an EBSD import manifest from a JSON file."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("EBSD import manifest JSON must decode to an object.")
    return EBSDImportManifest.from_dict(payload)


def _extract_from_object_paths(obj: Any, paths: tuple[str, ...], *, required: bool = True) -> Any:
    for path in paths:
        current = obj
        found = True
        for part in path.split("."):
            if isinstance(current, dict):
                if part not in current:
                    found = False
                    break
                current = current[part]
            elif hasattr(current, part):
                current = getattr(current, part)
            else:
                found = False
                break
        if found and current is not None:
            return current
    if required:
        raise ValueError(f"Unable to extract any of the required paths: {', '.join(paths)}")
    return _MISSING


def _payload_from_object(
    obj: Any,
    *,
    coordinate_paths: tuple[str, ...],
    angle_paths: tuple[str, ...],
    point_group_paths: tuple[str, ...],
    phase_name_paths: tuple[str, ...],
    grid_shape_paths: tuple[str, ...] = (),
    step_size_paths: tuple[str, ...] = (),
    source_file_paths: tuple[str, ...] = (),
    convention_paths: tuple[str, ...] = (),
    angle_unit_paths: tuple[str, ...] = (),
    metadata_paths: tuple[str, ...] = (),
    phase_alias_paths: tuple[str, ...] = (),
    phase_table_paths: tuple[str, ...] = (),
    phase_id_paths: tuple[str, ...] = (),
) -> dict[str, Any]:
    payload: dict[str, Any] = {"coordinates": _extract_from_object_paths(obj, coordinate_paths)}
    point_group = _extract_from_object_paths(obj, point_group_paths, required=False)
    phase_name = _extract_from_object_paths(obj, phase_name_paths, required=False)
    if point_group is not _MISSING and phase_name is not _MISSING:
        payload["point_group"] = point_group
        payload["phase_name"] = phase_name
    angle_value = _extract_from_object_paths(obj, angle_paths)
    angle_key = (
        "euler_angles_deg" if any("deg" in path.lower() for path in angle_paths) else "euler_angles"
    )
    payload[angle_key] = angle_value
    optional_mappings = (
        ("grid_shape", grid_shape_paths),
        ("step_sizes", step_size_paths),
        ("source_file", source_file_paths),
        ("orientation_convention", convention_paths),
        ("angle_unit", angle_unit_paths),
        ("metadata", metadata_paths),
        ("phase_aliases", phase_alias_paths),
        ("phases", phase_table_paths),
        ("phase_ids", phase_id_paths),
    )
    for key, paths in optional_mappings:
        if not paths:
            continue
        value = _extract_from_object_paths(obj, paths, required=False)
        if value is not _MISSING:
            payload[key] = value
    return payload


def _build_phase_lookups(
    phase: Phase | None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None,
) -> tuple[dict[str, Phase], dict[int, Phase]]:
    by_name: dict[str, Phase] = {}
    by_id: dict[int, Phase] = {}
    if phase is not None:
        by_name[phase.name] = phase
        for alias in phase.aliases:
            by_name[alias] = phase
    if phases is None:
        return by_name, by_id
    if isinstance(phases, dict):
        for key, value in phases.items():
            if isinstance(key, int):
                by_id[key] = value
            else:
                by_name[str(key)] = value
            by_name[value.name] = value
            for alias in value.aliases:
                by_name[alias] = value
    else:
        for index, value in enumerate(phases):
            by_id[index] = value
            by_name[value.name] = value
            for alias in value.aliases:
                by_name[alias] = value
    return by_name, by_id


def _phase_matches_name(candidate: Phase, name: str) -> bool:
    return candidate.name == name or name in candidate.aliases


def _check_laue_agreement(
    bound: Phase, *, phase_id: int | None, name: str, point_group: str, source_system: str
) -> None:
    """Refuse a supplied phase whose Laue class contradicts the source's point group."""

    try:
        source_laue = laue_class_symbol_for(point_group)
    except (KeyError, ValueError):
        # A symbol PyTex cannot parse gives nothing to compare against; the
        # caller's Phase is then the only symmetry statement available.
        return
    if bound.symmetry.laue_group_symbol != source_laue:
        label = repr(name) if phase_id is None else f"{phase_id} {name!r}"
        raise ValueError(
            f"Phase {bound.name!r} (Laue class {bound.symmetry.laue_group_symbol}) was bound "
            f"to {source_system} phase {label}, whose point group {point_group!r} "
            f"has Laue class {source_laue}. Supply the phase that the file indexed."
        )


def _register_supplied_phase(
    candidate: Phase,
    keys: tuple[str, ...],
    *,
    supplied: list[Phase],
    by_name: dict[str, Phase],
) -> None:
    """Add ``candidate`` once to ``supplied``, and under each key, its name and its aliases.

    A key already taken keeps its first Phase.
    """

    if not any(candidate is existing for existing in supplied):
        supplied.append(candidate)
    for key in (*keys, candidate.name, *candidate.aliases):
        by_name.setdefault(key, candidate)


def _supplied_phase_lookups(
    phase: Phase | None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None,
) -> tuple[dict[int, Phase], dict[str, Phase], list[Phase]]:
    """The supplied Phases by source phase ID, by name, and in the order they were supplied.

    Only an integer key of a ``phases`` dict is a phase ID; a string key is one more name.
    """

    by_id: dict[int, Phase] = {}
    by_name: dict[str, Phase] = {}
    supplied: list[Phase] = []
    if phase is not None:
        _register_supplied_phase(phase, (), supplied=supplied, by_name=by_name)
    if isinstance(phases, dict):
        for key, value in phases.items():
            if isinstance(key, int):
                by_id[key] = value
                _register_supplied_phase(value, (), supplied=supplied, by_name=by_name)
            else:
                _register_supplied_phase(value, (str(key),), supplied=supplied, by_name=by_name)
    elif phases is not None:
        for value in phases:
            _register_supplied_phase(value, (), supplied=supplied, by_name=by_name)
    return by_id, by_name, supplied


def _require_bound_laue_agreement(
    source_entries: tuple[tuple[int, str, str], ...],
    resolved: list[Phase | None],
    *,
    source_system: str,
) -> None:
    """Every bound Phase shares the Laue class of the entry it was bound to."""

    for (phase_id, name, point_group), bound in zip(source_entries, resolved, strict=True):
        if bound is not None:
            _check_laue_agreement(
                bound,
                phase_id=phase_id,
                name=name,
                point_group=point_group,
                source_system=source_system,
            )


def _require_every_supplied_phase_bound(
    supplied: list[Phase],
    resolved: list[Phase | None],
    source_entries: tuple[tuple[int, str, str], ...],
    *,
    source_system: str,
) -> None:
    """No supplied Phase is silently dropped: each is bound to at least one entry."""

    unbound = [
        candidate.name
        for candidate in supplied
        if not any(candidate is bound for bound in resolved)
    ]
    if unbound:
        table = ", ".join(
            f"{phase_id}: {name!r} ({point_group})"
            for phase_id, name, point_group in source_entries
        )
        raise ValueError(
            f"Supplied phase(s) {unbound} match no {source_system} phase entry [{table}]. "
            "Match a phase by name or alias, or bind it to a phase ID with phases={id: Phase}."
        )


def _resolve_phase_entries(
    source_entries: tuple[tuple[int, str, str], ...],
    *,
    phase: Phase | None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None,
    source_system: str,
) -> tuple[Phase | None, ...]:
    """Bind each source phase-table entry ``(phase_id, name, point_group)`` to a Phase.

    Resolution, per entry, in order:

    1. an integer key of a ``phases`` dict, which names the source phase ID;
    2. the entry's name against the names, aliases and string keys supplied;
    3. when exactly one Phase was supplied and the table has one entry, that Phase.

    A ``phases`` list or tuple binds by name only: its positions are not phase
    IDs, which orix and vendor files number from 0, 1 or any other value. Every
    supplied Phase must bind to at least one entry, and a bound Phase must share
    the entry's Laue class, so a caller's phase can neither be dropped nor
    attached to the wrong points without an error. Unbound entries return
    ``None`` and keep the file's own point-group symmetry.
    """

    by_id, by_name, supplied = _supplied_phase_lookups(phase, phases)
    resolved: list[Phase | None] = [
        by_id.get(phase_id) or by_name.get(name) for phase_id, name, _ in source_entries
    ]
    if len(source_entries) == 1 and len(supplied) == 1 and resolved[0] is None:
        resolved[0] = supplied[0]
    _require_bound_laue_agreement(source_entries, resolved, source_system=source_system)
    _require_every_supplied_phase_bound(
        supplied, resolved, source_entries, source_system=source_system
    )
    return tuple(resolved)


def _bound_entry_names(source_name: str, bound: Phase | None) -> tuple[str, tuple[str, ...]]:
    """Entry name and aliases: the file's name is kept as an alias when the Phase differs."""

    if bound is None or _phase_matches_name(bound, source_name):
        return source_name, ()
    return bound.name, (source_name,)


@dataclass(frozen=True)
class _EulerReading:
    """How a payload's Euler angles are read: frames, convention, unit and provenance."""

    angles: Any
    crystal_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    convention: str
    degrees: bool
    provenance: ProvenanceRecord

    def orientations(self, *, symmetry: SymmetrySpec | None, phase: Phase | None) -> OrientationSet:
        """The angles as an orientation set with this symmetry and phase."""

        return OrientationSet.from_euler_angles(
            self.angles,
            crystal_frame=self.crystal_frame,
            specimen_frame=self.specimen_frame,
            symmetry=symmetry,
            phase=phase,
            convention=self.convention,
            degrees=self.degrees,
            provenance=self.provenance,
        )


@dataclass(frozen=True)
class _PhaseBinding:
    """A payload's orientations and phases, and how the manifest records them."""

    orientations: OrientationSet
    phase_entries: tuple[CrystalMapPhase, ...]
    phase_ids: Any
    manifest_phase_name: str | None
    manifest_point_group: str | None
    manifest_phases: tuple[dict[str, str], ...]
    renamed_source_phases: tuple[str, ...]


def _phase_table_binding(
    payload: dict[str, Any],
    euler: _EulerReading,
    *,
    phase: Phase | None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None,
    source_system: str,
) -> _PhaseBinding:
    """A multi-phase payload: each table entry bound to a supplied Phase or its own symmetry."""

    if "phase_ids" not in payload:
        raise ValueError(f"{source_system} payload must contain 'phase_ids' with 'phases'.")
    source_entries = tuple(
        (int(raw_entry["phase_id"]), str(raw_entry["name"]), str(raw_entry["point_group"]))
        for raw_entry in payload["phases"]
    )
    bound_phases = _resolve_phase_entries(
        source_entries, phase=phase, phases=phases, source_system=source_system
    )
    built_entries: list[CrystalMapPhase] = []
    for (phase_id, phase_name, point_group), resolved_phase in zip(
        source_entries, bound_phases, strict=True
    ):
        symmetry = (
            resolved_phase.symmetry
            if resolved_phase is not None
            else SymmetrySpec.from_point_group(point_group, reference_frame=euler.crystal_frame)
        )
        entry_name, entry_aliases = _bound_entry_names(phase_name, resolved_phase)
        built_entries.append(
            CrystalMapPhase(
                phase_id=phase_id,
                name=entry_name,
                symmetry=symmetry,
                phase=resolved_phase,
                aliases=entry_aliases,
                provenance=euler.provenance,
            )
        )
    phase_entries = tuple(built_entries)
    phase_ids = payload["phase_ids"]
    orientations = euler.orientations(symmetry=None, phase=None)
    return _PhaseBinding(
        orientations=orientations,
        phase_entries=phase_entries,
        phase_ids=phase_ids,
        manifest_phase_name=None,
        manifest_point_group=None,
        manifest_phases=tuple(
            {
                "phase_id": str(entry.phase_id),
                "name": entry.name,
                "point_group": entry.point_group,
            }
            for entry in phase_entries
        ),
        # A source name that differs from the bound Phase stays traceable.
        renamed_source_phases=tuple(alias for entry in phase_entries for alias in entry.aliases),
    )


def _single_phase_binding(
    payload: dict[str, Any],
    euler: _EulerReading,
    *,
    phase: Phase | None,
    phase_name_lookup: dict[str, Phase],
    source_system: str,
) -> _PhaseBinding:
    """A single-phase payload: the supplied Phase, or the payload's own name and point group."""

    resolved_phase = phase
    if "point_group" not in payload or "phase_name" not in payload:
        if resolved_phase is None:
            raise ValueError(
                f"{source_system} payload must contain 'point_group' and 'phase_name' "
                "unless a PyTex phase is supplied."
            )
        manifest_phase_name = resolved_phase.name
        manifest_point_group = resolved_phase.symmetry.point_group
    else:
        manifest_phase_name = str(payload["phase_name"])
        manifest_point_group = str(payload["point_group"])
        if resolved_phase is None:
            resolved_phase = phase_name_lookup.get(manifest_phase_name)
        if resolved_phase is not None:
            _check_laue_agreement(
                resolved_phase,
                phase_id=None,
                name=manifest_phase_name,
                point_group=manifest_point_group,
                source_system=source_system,
            )
    symmetry = (
        resolved_phase.symmetry
        if resolved_phase is not None
        else SymmetrySpec.from_point_group(
            manifest_point_group, reference_frame=euler.crystal_frame
        )
    )
    orientations = euler.orientations(
        symmetry=None if resolved_phase is not None else symmetry, phase=resolved_phase
    )
    phase_entries: tuple[CrystalMapPhase, ...] = ()
    if "declared_phase_id" in payload:
        phase_entries = (
            CrystalMapPhase(
                phase_id=int(payload["declared_phase_id"]),
                name=resolved_phase.name if resolved_phase is not None else manifest_phase_name,
                symmetry=symmetry,
                phase=resolved_phase,
                provenance=euler.provenance,
            ),
        )
    return _PhaseBinding(
        orientations=orientations,
        phase_entries=phase_entries,
        phase_ids=None,
        manifest_phase_name=manifest_phase_name,
        manifest_point_group=manifest_point_group,
        manifest_phases=(),
        renamed_source_phases=(),
    )


def _normalize_vendor_payload(
    payload: dict[str, Any],
    *,
    source_system: str,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    angle_key_candidates: tuple[str, ...],
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
) -> NormalizedEBSDDataset:
    angle_key = next(
        (candidate for candidate in angle_key_candidates if candidate in payload), None
    )
    if angle_key is None:
        raise ValueError(
            f"{source_system} payload must contain one of: {', '.join(angle_key_candidates)}"
        )
    if "coordinates" not in payload:
        raise ValueError(f"{source_system} payload must contain 'coordinates'.")
    convention = str(payload.get("orientation_convention", "bunge"))
    degrees = str(payload.get("angle_unit", "degree")) == "degree"
    angle_unit = "degree" if degrees else "radian"
    source_path = str(payload["source_file"]) if "source_file" in payload else None
    metadata = {str(key): str(value) for key, value in dict(payload.get("metadata", {})).items()}
    provenance = ProvenanceRecord(
        source_system=source_system,
        source_path=source_path,
        metadata={
            **metadata,
            "source_orientation_convention": convention,
            "source_angle_unit": angle_unit,
        },
    )
    phase_name_lookup, _ = _build_phase_lookups(phase, phases)
    euler = _EulerReading(
        angles=payload[angle_key],
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        convention=convention,
        degrees=degrees,
        provenance=provenance,
    )
    if "phases" in payload:
        binding = _phase_table_binding(
            payload, euler, phase=phase, phases=phases, source_system=source_system
        )
    else:
        binding = _single_phase_binding(
            payload,
            euler,
            phase=phase,
            phase_name_lookup=phase_name_lookup,
            source_system=source_system,
        )
    crystal_map = CrystalMap(
        coordinates=payload["coordinates"],
        orientations=binding.orientations,
        map_frame=map_frame,
        phase_entries=binding.phase_entries,
        phase_ids=binding.phase_ids,
        grid_shape=tuple(payload["grid_shape"]) if "grid_shape" in payload else None,
        grid_kind=payload.get("grid_kind"),
        row_lengths=(tuple(payload["row_lengths"]) if "row_lengths" in payload else None),
        step_sizes=tuple(payload["step_sizes"]) if "step_sizes" in payload else None,
        provenance=provenance,
    )
    manifest = EBSDImportManifest(
        source_system=source_system,
        source_file=source_path if source_path is not None else f"{source_system}_in_memory",
        phase_name=binding.manifest_phase_name,
        point_group=binding.manifest_point_group,
        phases=binding.manifest_phases,
        orientation_convention=convention,
        angle_unit=angle_unit,
        crystal_frame={
            "name": crystal_frame.name,
            "axis_1": crystal_frame.axes[0],
            "axis_2": crystal_frame.axes[1],
            "axis_3": crystal_frame.axes[2],
        },
        specimen_frame={
            "name": specimen_frame.name,
            "axis_1": specimen_frame.axes[0],
            "axis_2": specimen_frame.axes[1],
            "axis_3": specimen_frame.axes[2],
        },
        metadata=metadata,
    )
    aliases = tuple(
        dict.fromkeys(
            (
                *(str(alias) for alias in payload.get("phase_aliases", ())),
                *binding.renamed_source_phases,
            )
        )
    )
    return NormalizedEBSDDataset(
        crystal_map=crystal_map,
        manifest=manifest,
        source_phase_aliases=aliases,
    )


def normalize_kikuchipy_payload(
    payload: dict[str, Any],
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
) -> NormalizedEBSDDataset:
    """Normalize a KikuchiPy-shaped payload into a PyTex EBSD dataset.

    Purpose
    -------
    Bring externally indexed EBSD results into the PyTex data model with
    explicit frames and phases attached, so nothing downstream has to guess
    which convention the numbers were produced under.

    Parameters
    ----------
    payload : dict
        The KikuchiPy-shaped result mapping.
    crystal_frame, specimen_frame, map_frame : ReferenceFrame
        The three frames to attach. Required, because the source payload does
        not carry PyTex frame identities.
    phase : Phase, optional
        Single-phase declaration.
    phases : dict, tuple, or list of Phase, optional
        Phase declarations for a multiphase map, keyed by id or name.

    Returns
    -------
    NormalizedEBSDDataset
        The crystal map together with an import manifest recording the
        source and the conventions applied.
    """

    return _normalize_vendor_payload(
        payload,
        source_system="kikuchipy",
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        angle_key_candidates=("euler_angles_deg", "euler_angles"),
        phase=phase,
        phases=phases,
    )


def normalize_kikuchipy_dataset(
    dataset: Any,
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
) -> NormalizedEBSDDataset:
    """Normalize a KikuchiPy dataset object into a PyTex EBSD dataset.

    The object-taking counterpart of
    :func:`normalize_kikuchipy_payload`; the arguments and return contract
    are the same.
    """

    payload = _payload_from_object(
        dataset,
        coordinate_paths=("coordinates", "xmap.coordinates", "xmap.xy"),
        angle_paths=(
            "euler_angles_deg",
            "euler_angles",
            "xmap.euler_angles_deg",
            "xmap.euler_angles",
            "xmap.rotations.euler_angles_deg",
            "xmap.rotations.euler_angles",
        ),
        point_group_paths=("point_group", "phase.point_group", "xmap.phase.point_group"),
        phase_name_paths=("phase_name", "phase.name", "xmap.phase.name"),
        grid_shape_paths=("grid_shape", "xmap.grid_shape"),
        step_size_paths=("step_sizes", "xmap.step_sizes"),
        source_file_paths=("source_file", "path", "xmap.source_file"),
        convention_paths=("orientation_convention", "xmap.orientation_convention"),
        angle_unit_paths=("angle_unit", "xmap.angle_unit"),
        metadata_paths=("metadata", "xmap.metadata"),
        phase_alias_paths=("phase_aliases",),
        phase_table_paths=("phases", "xmap.phases"),
        phase_id_paths=("phase_ids", "xmap.phase_id"),
    )
    return normalize_kikuchipy_payload(
        payload,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        phase=phase,
        phases=phases,
    )


def normalize_pyebsdindex_payload(
    payload: dict[str, Any],
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
) -> NormalizedEBSDDataset:
    """Normalize a PyEBSDIndex-shaped payload into a PyTex EBSD dataset.

    Same contract as :func:`normalize_kikuchipy_payload`, for results
    produced by PyEBSDIndex's Radon/Hough indexing.
    """

    return _normalize_vendor_payload(
        payload,
        source_system="pyebsdindex",
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        angle_key_candidates=("phi1_Phi_phi2_deg", "euler_angles_deg", "euler_angles"),
        phase=phase,
        phases=phases,
    )


def normalize_pyebsdindex_result(
    result: Any,
    *,
    crystal_frame: ReferenceFrame,
    specimen_frame: ReferenceFrame,
    map_frame: ReferenceFrame,
    phase: Phase | None = None,
    phases: dict[int | str, Phase] | tuple[Phase, ...] | list[Phase] | None = None,
) -> NormalizedEBSDDataset:
    """Normalize a PyEBSDIndex result object into a PyTex EBSD dataset.

    The object-taking counterpart of
    :func:`normalize_pyebsdindex_payload`.
    """

    payload = _payload_from_object(
        result,
        coordinate_paths=("coordinates", "scan.coordinates", "xy"),
        angle_paths=(
            "phi1_Phi_phi2_deg",
            "euler_angles_deg",
            "euler_angles",
            "scan.phi1_Phi_phi2_deg",
            "scan.euler_angles_deg",
            "scan.euler_angles",
        ),
        point_group_paths=("point_group", "phase.point_group", "scan.phase.point_group"),
        phase_name_paths=("phase_name", "phase.name", "scan.phase.name"),
        grid_shape_paths=("grid_shape", "scan.grid_shape"),
        step_size_paths=("step_sizes", "scan.step_sizes"),
        source_file_paths=("source_file", "path", "scan.source_file"),
        convention_paths=("orientation_convention", "scan.orientation_convention"),
        angle_unit_paths=("angle_unit", "scan.angle_unit"),
        metadata_paths=("metadata", "scan.metadata"),
        phase_alias_paths=("phase_aliases",),
        phase_table_paths=("phases", "scan.phases"),
        phase_id_paths=("phase_ids", "scan.phase_id"),
    )
    return normalize_pyebsdindex_payload(
        payload,
        crystal_frame=crystal_frame,
        specimen_frame=specimen_frame,
        map_frame=map_frame,
        phase=phase,
        phases=phases,
    )
