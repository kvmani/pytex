from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pytex import CrystalMap, read_json_contract, write_json_contract
from pytex.adapters import read_ang, read_ctf

SINGLE_PHASE_ANG = """\
# TEM_PIXperUM          1.000000
# x-star                0.507048
# WorkinDistance        22.000000
#
# Phase 1
# MaterialName  	Nickel
# Formula     	Ni
# Symmetry              43
# LatticeConstants      3.520 3.520 3.520  90.000  90.000  90.000
#
# GRID: SqrGrid
# XSTEP: 1.000000
# YSTEP: 1.000000
# NCOLS_ODD: 2
# NCOLS_EVEN: 2
# NROWS: 2
# OPERATOR: 	tester
#
   0.00000   0.00000   0.00000      0.00000      0.00000  60.0  0.950  0  1  0.500
   0.78540   0.52360   0.26180      1.00000      0.00000  55.0  0.900  0  1  0.600
   1.57080   0.78540   0.52360      0.00000      1.00000  50.0  0.850  0  1  0.700
   0.26180   1.04720   1.57080      1.00000      1.00000  45.0  0.800  0  1  0.800
"""

MULTI_PHASE_ANG = """\
# Phase 1
# MaterialName  	Nickel
# Formula     	Ni
# Symmetry              43
# Phase 2
# MaterialName  	Zirconium
# Formula     	Zr
# Symmetry              62
# GRID: SqrGrid
# XSTEP: 1.000000
# YSTEP: 1.000000
   0.10000   0.20000   0.30000      0.00000      0.00000  60.0  0.950  1  1  0.500
   0.40000   0.50000   0.60000      1.00000      0.00000  55.0  0.900  2  1  0.600
   0.70000   0.80000   0.90000      0.00000      1.00000  50.0  0.850  1  1  0.700
   0.00000   0.00000   0.00000      1.00000      1.00000   5.0  0.010  0  1  0.900
"""

TWO_PHASE_CTF = (
    "Channel Text File\n"
    "Prj\ttest-project\n"
    "Author\ttester\n"
    "JobMode\tGrid\n"
    "XCells\t2\n"
    "YCells\t2\n"
    "XStep\t0.5000\n"
    "YStep\t0.5000\n"
    "AcqE1\t0\n"
    "Euler angles refer to Sample Coordinate system (CS0)!\tMag\t500\n"
    "Phases\t2\n"
    "3.524;3.524;3.524\t90;90;90\tNickel\t11\t225\t\tcomment\n"
    "3.232;3.232;5.147\t90;90;120\tZirconium\t9\t194\t\n"
    "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
    "1\t0.0\t0.0\t10\t0\t10.5\t20.5\t30.5\t0.40\t180\t200\n"
    "2\t0.5\t0.0\t9\t0\t40.0\t50.0\t60.0\t0.50\t170\t190\n"
    "0\t0.0\t0.5\t0\t3\t0.0\t0.0\t0.0\t0.00\t10\t20\n"
    "1\t0.5\t0.5\t11\t0\t70.0\t80.0\t90.0\t0.30\t190\t210\n"
)


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_read_ang_single_phase(tmp_path: Path) -> None:
    result = read_ang(write(tmp_path, "scan.ang", SINGLE_PHASE_ANG))
    crystal_map = result.crystal_map
    assert len(crystal_map.orientations) == 4
    assert crystal_map.grid_shape == (2, 2)
    assert crystal_map.step_sizes == (1.0, 1.0)
    assert crystal_map.orientations.phase is None
    assert crystal_map.orientations.symmetry is not None
    assert crystal_map.orientations.symmetry.point_group == "m-3m"
    # .ang angles are radians; the second point is (45, 30, 15) degrees.
    euler_deg = crystal_map.orientations.as_bunge_euler(degrees=True)
    assert_allclose(euler_deg[1], [45.0, 30.0, 15.0], atol=1e-3)
    assert_allclose(crystal_map.coordinates[2], [0.0, 1.0], atol=1e-12)

    manifest = result.manifest
    assert manifest.source_system == "tsl_ang"
    assert manifest.phase_name == "Nickel"
    assert manifest.point_group == "m-3m"
    assert manifest.angle_unit == "radian"
    assert manifest.metadata["dropped_unindexed_points"] == "0"
    assert manifest.metadata["operator"] == "tester"

    assert_allclose(result.properties["image_quality"], [60.0, 55.0, 50.0, 45.0])
    assert_allclose(result.properties["confidence_index"], [0.95, 0.9, 0.85, 0.8])
    assert_allclose(result.properties["fit"], [0.5, 0.6, 0.7, 0.8])
    assert result.header_metadata["GRID"] == "SqrGrid"


@pytest.mark.parametrize("skip_declared_phase", [False, True], ids=["phase-only", "phase-and-ci"])
def test_read_ang_multiphase_drops_unindexed_rows(
    tmp_path: Path, skip_declared_phase: bool
) -> None:
    content = MULTI_PHASE_ANG
    if skip_declared_phase:
        content = content.replace("0.950  1", "-2.000  1")
    result = read_ang(write(tmp_path, "scan.ang", content))
    crystal_map = result.crystal_map
    point_count = 2 if skip_declared_phase else 3
    assert len(crystal_map.orientations) == point_count
    assert crystal_map.is_multiphase
    names = {entry.phase_id: entry.name for entry in crystal_map.phase_entries}
    assert names == {1: "Nickel", 2: "Zirconium"}
    groups = {entry.phase_id: entry.point_group for entry in crystal_map.phase_entries}
    assert groups == {1: "m-3m", 2: "6/mmm"}
    assert crystal_map.phase_ids is not None
    assert crystal_map.phase_ids.tolist() == ([2, 1] if skip_declared_phase else [1, 2, 1])
    assert result.manifest.metadata["dropped_unindexed_points"] == str(4 - point_count)
    assert result.manifest.metadata["dropped_skipped_points"] == str(int(skip_declared_phase))
    assert len(result.properties["confidence_index"]) == point_count
    # grid_shape must not be claimed once rows were dropped
    assert crystal_map.grid_shape is None


@pytest.mark.parametrize(
    ("indexed_phase", "unindexed_phase"),
    [(0, 0), (1, -1)],
    ids=["edax-tsl-phase-zero", "orix-0.15-phase-one"],
)
def test_read_ang_single_phase_filters_confidence_sentinels(
    tmp_path: Path, indexed_phase: int, unindexed_phase: int
) -> None:
    # Wright & De Graef, International Tables for Crystallography, §9.2.1
    # specify CI -1 and -2. orix 0.15.0 writes phase 1 with valid CI and
    # phase -1 with CI -1 in a generated single-phase file.
    header, rows = SINGLE_PHASE_ANG.rsplit("#\n", 1)
    source_rows = [row.split() for row in rows.splitlines()]
    source_rows[0][6] = "0.000"
    source_rows[0][7] = source_rows[3][7] = str(indexed_phase)
    for row, confidence in zip(source_rows[1:3], ("-1.000", "-2.000"), strict=True):
        row[:3] = ["12.56637"] * 3
        row[6:8] = [confidence, str(unindexed_phase)]
    source = write(
        tmp_path, "masked.ang", header + "#\n" + "\n".join(" ".join(row) for row in source_rows)
    )

    scan = read_ang(source)
    assert scan.manifest.metadata["dropped_unindexed_points"] == "2"
    assert scan.manifest.metadata["dropped_skipped_points"] == "1"
    assert scan.manifest.phase_name == "Nickel"
    assert_array_equal(scan.properties["image_quality"], [60.0, 45.0])
    restored = read_json_contract(write_json_contract(scan.crystal_map, tmp_path / "map.json"))
    assert isinstance(restored, CrystalMap)
    assert restored.grid_shape is None
    assert restored.step_sizes == (1.0, 1.0)
    assert_array_equal(restored.coordinates, [[0, 0], [1, 1]])
    assert_allclose(restored.orientations.as_bunge_euler(degrees=True)[1], [15, 60, 90], atol=1e-3)
    assert_array_equal(restored.get_property("confidence_index"), [0.0, 0.8])
    assert restored.provenance is not None
    assert restored.provenance.source_path == str(source)
    assert restored.provenance == scan.crystal_map.provenance
    assert restored.provenance.metadata["dropped_unindexed_points"] == "2"
    assert restored.provenance.metadata["dropped_skipped_points"] == "1"
    assert restored.provenance.metadata["operator"] == "tester"
    assert restored.neighbor_pairs().shape == (0, 2)


def test_read_ang_single_phase_retains_rows_without_confirmed_sentinel(tmp_path: Path) -> None:
    # Mixed phase codes alone supply no missing-point mask for a one-phase file.
    ambiguous = SINGLE_PHASE_ANG.replace("0.900  0  1  0.600", "0.900  1  1  0.600")
    ambiguous = ambiguous.replace("0.850  0  1  0.700", "0.850  -1  1  0.700")
    scan = read_ang(write(tmp_path, "ambiguous.ang", ambiguous))
    assert scan.crystal_map.grid_shape == (2, 2)
    assert scan.manifest.metadata["dropped_unindexed_points"] == "0"
    assert_array_equal(scan.properties["confidence_index"], [0.95, 0.9, 0.85, 0.8])


def test_read_ang_single_phase_without_confidence_column_retains_rows(tmp_path: Path) -> None:
    header, rows = SINGLE_PHASE_ANG.rsplit("#\n", 1)
    legacy = header + "#\n" + "\n".join(" ".join(row.split()[:6]) for row in rows.splitlines())
    scan = read_ang(write(tmp_path, "legacy.ang", legacy))
    assert scan.crystal_map.grid_shape == (2, 2)
    assert scan.manifest.metadata["dropped_unindexed_points"] == "0"
    assert "confidence_index" not in scan.properties


def test_read_ang_single_phase_rejects_scan_with_only_unindexed_rows(tmp_path: Path) -> None:
    only_unindexed = SINGLE_PHASE_ANG.replace("0.950", "-1.000").replace("0.900", "-2.000")
    only_unindexed = only_unindexed.replace("0.850", "-1.000").replace("0.800  0", "-1.000  0")
    with pytest.raises(ValueError, match="contains no indexed points"):
        read_ang(write(tmp_path, "no-indexed.ang", only_unindexed))


def test_read_ang_rejects_unknown_grids_and_unknown_symmetry(tmp_path: Path) -> None:
    unknown_grid = SINGLE_PHASE_ANG.replace("SqrGrid", "TriGrid")
    with pytest.raises(ValueError, match="TriGrid"):
        read_ang(write(tmp_path, "unknown.ang", unknown_grid))
    bad_symmetry = SINGLE_PHASE_ANG.replace("# Symmetry              43", "# Symmetry  99")
    with pytest.raises(ValueError, match="symmetry code"):
        read_ang(write(tmp_path, "bad.ang", bad_symmetry))
    with pytest.raises(ValueError, match="no data rows"):
        read_ang(write(tmp_path, "empty.ang", "# GRID: SqrGrid\n"))


def test_read_ctf_two_phases(tmp_path: Path) -> None:
    result = read_ctf(write(tmp_path, "scan.ctf", TWO_PHASE_CTF))
    crystal_map = result.crystal_map
    assert len(crystal_map.orientations) == 3
    assert crystal_map.is_multiphase
    groups = {entry.name: entry.point_group for entry in crystal_map.phase_entries}
    assert groups == {"Nickel": "m-3m", "Zirconium": "6/mmm"}
    assert crystal_map.phase_ids is not None
    assert crystal_map.phase_ids.tolist() == [1, 2, 1]
    assert crystal_map.step_sizes == (0.5, 0.5)
    assert crystal_map.grid_shape is None

    euler_deg = crystal_map.orientations.as_bunge_euler(degrees=True)
    assert_allclose(euler_deg[0], [10.5, 20.5, 30.5], atol=1e-6)

    manifest = result.manifest
    assert manifest.source_system == "hkl_ctf"
    assert manifest.angle_unit == "degree"
    assert manifest.metadata["dropped_unindexed_points"] == "1"
    assert manifest.metadata["jobmode"] == "Grid"

    assert_allclose(result.properties["bands"], [10.0, 9.0, 11.0])
    assert_allclose(result.properties["mean_angular_deviation"], [0.4, 0.5, 0.3])
    assert_allclose(result.properties["band_contrast"], [180.0, 170.0, 190.0])


def test_ctf_map_json_preserves_coordinates_phase_ids_and_provenance(tmp_path: Path) -> None:
    source = write(tmp_path, "scan.ctf", TWO_PHASE_CTF)
    result = read_ctf(source)
    restored = read_json_contract(write_json_contract(result.crystal_map, tmp_path / "scan.json"))

    assert isinstance(restored, CrystalMap)
    assert_allclose(restored.coordinates, [[0, 0], [0.5, 0], [0.5, 0.5]])
    assert restored.step_sizes == (0.5, 0.5)
    assert restored.grid_shape is None
    assert restored.phase_ids.tolist() == [1, 2, 1]
    assert_allclose(restored.orientations.as_bunge_euler(degrees=True)[1], [40, 50, 60])
    assert restored.provenance is not None
    assert restored.provenance.source_path == str(source)
    assert restored.provenance.source_system == "hkl_ctf"
    assert restored.provenance.metadata["source_angle_unit"] == "degree"
    assert restored.provenance.metadata["dropped_unindexed_points"] == "1"


def test_read_ctf_rejects_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Channel Text File"):
        read_ctf(write(tmp_path, "bad.ctf", "not a ctf\n"))
    truncated = TWO_PHASE_CTF.split("Phase\tX")[0]
    with pytest.raises(ValueError, match="data header"):
        read_ctf(write(tmp_path, "trunc.ctf", truncated))
    only_unindexed = TWO_PHASE_CTF.replace("\n1\t", "\n0\t").replace("\n2\t", "\n0\t")
    with pytest.raises(ValueError, match="non-indexed"):
        read_ctf(write(tmp_path, "empty.ctf", only_unindexed))


def test_readers_feed_existing_map_workflows(tmp_path: Path) -> None:
    result = read_ang(write(tmp_path, "scan.ang", SINGLE_PHASE_ANG))
    crystal_map = result.crystal_map
    kam = crystal_map.kernel_average_misorientation_deg()
    assert kam.shape == (2, 2)
    assert np.all(np.isfinite(kam))
    report = crystal_map.summary()
    assert report["point_count"] == 4


def test_reader_attaches_property_channels_to_crystal_map(tmp_path: Path) -> None:
    result = read_ang(write(tmp_path, "scan.ang", SINGLE_PHASE_ANG))
    crystal_map = result.crystal_map
    assert "image_quality" in crystal_map.property_names
    assert "confidence_index" in crystal_map.property_names
    assert_allclose(crystal_map.get_property("image_quality"), [60.0, 55.0, 50.0, 45.0])
    # regular-grid reshape matches the (2, 2) scan grid
    iq_map = crystal_map.property_map("image_quality")
    assert iq_map.shape == (2, 2)
    assert_allclose(iq_map, [[60.0, 55.0], [50.0, 45.0]])


def test_ctf_reader_attaches_property_channels(tmp_path: Path) -> None:
    result = read_ctf(write(tmp_path, "scan.ctf", TWO_PHASE_CTF))
    crystal_map = result.crystal_map
    assert_allclose(crystal_map.get_property("band_contrast"), [180.0, 170.0, 190.0])
    # phase selection carries the channels forward, masked to the phase
    nickel = crystal_map.select_phase("Nickel")
    assert_allclose(nickel.get_property("band_contrast"), [180.0, 190.0])


@pytest.mark.parametrize(
    ("name", "content", "reader"),
    [("scan.ctf", TWO_PHASE_CTF, read_ctf), ("scan.ang", SINGLE_PHASE_ANG, read_ang)],
)
def test_readers_accept_a_utf8_byte_order_mark(
    tmp_path: Path, name: str, content: str, reader: object
) -> None:
    # Oxford AZtec writes CTF files that begin with a UTF-8 byte-order mark
    # (Collins et al., Zenodo 10469461). The mark must not change what is read.
    plain_path = write(tmp_path, name, content)
    marked_path = tmp_path / f"bom_{name}"
    marked_path.write_text(content, encoding="utf-8-sig")
    assert marked_path.read_bytes().startswith(b"\xef\xbb\xbf")
    plain, marked = reader(plain_path), reader(marked_path)  # type: ignore[operator]
    assert_array_equal(marked.crystal_map.coordinates, plain.crystal_map.coordinates)
    assert_array_equal(
        marked.crystal_map.orientations.quaternions, plain.crystal_map.orientations.quaternions
    )
    assert marked.crystal_map.step_sizes == plain.crystal_map.step_sizes
    assert marked.crystal_map.grid_shape == plain.crystal_map.grid_shape
    assert [e.name for e in marked.crystal_map.resolved_phase_entries] == [
        e.name for e in plain.crystal_map.resolved_phase_entries
    ]


AZTEC_RECONSTRUCTION_CTF = (
    "Channel Text File\n"
    "XCells\t3\n"
    "YCells\t1\n"
    "XStep\t0.3\n"
    "YStep\t0.3\n"
    "Phases\t3\n"
    "3.6599;3.6599;3.6599\t90;90;90\tAustenite\t11\t225\t\t\tZ. Angew. Phys. 23, 245\n"
    "2.866;2.866;2.866\t90;90;90\tIron bcc (old)\t11\t229\t\t\tJ. Appl. Phys. 42, 4290\n"
    "3.6599;3.6599;3.6599\t90;90;90\tAustenite\t11\t225\tAZtecCrystal\t\tZ. Angew. Phys. 23\n"
    "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
    "1\t0.0\t0.0\t8\t0\t10.0\t20.0\t30.0\t0.40\t180\t200\n"
    "2\t0.3\t0.0\t9\t0\t40.0\t50.0\t60.0\t0.50\t170\t190\n"
    "3\t0.6\t0.0\t0\t0\t12.0\t21.0\t29.0\t0.00\t160\t180\n"
)


def test_read_ctf_distinguishes_an_aztec_crystal_reconstructed_parent(tmp_path: Path) -> None:
    # AZtecCrystal's reconstruction export declares its reconstructed parent as
    # a second "Austenite" record, marked in the free-text field after the
    # space group. Both phases must survive, and stay distinguishable.
    result = read_ctf(write(tmp_path, "reconstructed.ctf", AZTEC_RECONSTRUCTION_CTF))
    crystal_map = result.crystal_map
    assert [(e.phase_id, e.name) for e in crystal_map.phase_entries] == [
        (1, "Austenite"),
        (2, "Iron bcc (old)"),
        (3, "Austenite (AZtecCrystal)"),
    ]
    assert crystal_map.phase_ids.tolist() == [1, 2, 3]
    assert_allclose(crystal_map.select_phase(3).coordinates, [[0.6, 0.0]])
    assert result.manifest.metadata["renamed_duplicate_phase_names"] == (
        "3: Austenite -> Austenite (AZtecCrystal)"
    )

    without_qualifier = AZTEC_RECONSTRUCTION_CTF.replace("AZtecCrystal", "")
    renamed = read_ctf(write(tmp_path, "plain.ctf", without_qualifier)).crystal_map
    assert renamed.phase_entries[2].name == "Austenite (phase 3)"
