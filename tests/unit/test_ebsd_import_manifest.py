"""``EBSDImportManifest`` refuses an inconsistent record when it is made.

A manifest is the record of which convention and unit imported EBSD data were read under, so a
manifest that could hold an empty source, half a phase declaration or a foreign schema stamp
would let data be reinterpreted downstream. Each check below is one construction-time refusal,
with the message that names the field at fault.
"""

from __future__ import annotations

from typing import Any

import pytest

from pytex.adapters.ebsd import (
    EBSD_IMPORT_MANIFEST_SCHEMA_ID,
    EBSD_IMPORT_MANIFEST_SCHEMA_VERSION,
    EBSDImportManifest,
)

_FRAME = {"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"}
_SPECIMEN = {"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"}


def _manifest(**changes: Any) -> EBSDImportManifest:
    fields: dict[str, Any] = {
        "source_system": "tsl_ang",
        "source_file": "scan.ang",
        "crystal_frame": dict(_FRAME),
        "specimen_frame": dict(_SPECIMEN),
        "phase_name": "Nickel",
        "point_group": "m-3m",
    }
    fields.update(changes)
    return EBSDImportManifest(**fields)


def test_a_valid_manifest_keeps_its_declarations() -> None:
    manifest = _manifest(metadata={"reader": "test"})
    assert manifest.schema_id == EBSD_IMPORT_MANIFEST_SCHEMA_ID
    assert manifest.schema_version == EBSD_IMPORT_MANIFEST_SCHEMA_VERSION
    assert manifest.phases == ()
    assert manifest.to_dict()["phase_name"] == "Nickel"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source_system": ""}, r"source_system must be a non-empty string"),
        ({"source_file": None}, r"source_file must be a non-empty string"),
        ({"point_group": None}, r"must either both be provided or both be omitted"),
        (
            {"phase_name": None, "point_group": None},
            r"requires either phase_name/point_group or a non-empty phases table",
        ),
        ({"phase_name": ""}, r"phase_name must be a non-empty string"),
        ({"point_group": ""}, r"point_group must be a non-empty string"),
        ({"schema_id": "other.schema"}, r"schema_id must match the stable schema identifier"),
        ({"schema_version": "0.1.0"}, r"schema_version must match the stable schema version"),
        ({"angle_unit": "gradian"}, r"angle_unit must be either 'degree' or 'radian'"),
        (
            {"crystal_frame": {"name": "crystal", "axis_1": "a"}},
            r"crystal_frame is missing required keys: axis_2, axis_3",
        ),
        (
            {"specimen_frame": {**_SPECIMEN, "axis_1": ""}},
            r"specimen_frame\.axis_1 must be a non-empty string",
        ),
        ({"metadata": [("reader", "test")]}, r"metadata must be a string-to-string mapping"),
        ({"metadata": {"points": 4}}, r"metadata keys and values must be strings"),
        ({"phases": ("Nickel",)}, r"phases entries must be string mappings"),
        (
            {"phases": ({"phase_id": "1", "name": "Nickel"},)},
            r"phases entries require phase_id, name, and point_group",
        ),
        (
            {
                "phases": (
                    {"phase_id": "1", "name": "Nickel", "point_group": "m-3m"},
                    {"phase_id": "1", "name": "Iron", "point_group": "m-3m"},
                )
            },
            r"phases phase_id values must be unique",
        ),
    ],
)
def test_an_inconsistent_manifest_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _manifest(**changes)


def test_the_phases_table_is_normalized_to_strings() -> None:
    manifest = _manifest(
        phase_name=None,
        point_group=None,
        phases=[
            {"phase_id": 1, "name": "Nickel", "point_group": "m-3m"},
            {"phase_id": 2, "name": "Zirconium", "point_group": "6/mmm"},
        ],
    )
    assert manifest.phases == (
        {"phase_id": "1", "name": "Nickel", "point_group": "m-3m"},
        {"phase_id": "2", "name": "Zirconium", "point_group": "6/mmm"},
    )
    assert isinstance(manifest.phases, tuple)
