"""Analysing a user's own EBSD scan, not only the practice datasets.

The claim under test is that an imported scan is not a second-class dataset: it
reaches the same segmentation, the same KAM and GROD, the same boundary network
and the same colourings as a constructed map, because it arrives as the same
`CrystalMap`. The scans here are small enough to have answers worked out by hand,
which is what lets the assertions be about numbers rather than about shapes.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from pytex import CrystalMap, from_json_contract
from pytex.adapters import read_ang
from pytex.app import REGISTRY
from pytex.app.errors import InvalidInputError
from pytex.app.export import export_result
from pytex.app.services._ebsd_inputs import _EMPTY_CELL

# Four points, two rows, two columns. The first three share an orientation and
# the fourth is 60 degrees about [001] away from them, so a 5 degree grain
# threshold must find exactly two grains.
SQUARE_ANG = """\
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
#
   0.00000   0.00000   0.00000      0.00000      0.00000  60.0  0.950  0  1  0.500
   0.00000   0.00000   0.00000      1.00000      0.00000  55.0  0.900  0  1  0.600
   0.00000   0.00000   0.00000      0.00000      1.00000  50.0  0.850  0  1  0.700
   1.04720   0.00000   0.00000      1.00000      1.00000  45.0  0.800  0  1  0.800
"""

SQUARE_CTF = (
    "Channel Text File\n"
    "Prj\timport-test\n"
    "JobMode\tGrid\n"
    "XCells\t2\n"
    "YCells\t2\n"
    "XStep\t0.5000\n"
    "YStep\t0.5000\n"
    "AcqE1\t0\n"
    "Euler angles refer to Sample Coordinate system (CS0)!\tMag\t500\n"
    "Phases\t1\n"
    "3.524;3.524;3.524\t90;90;90\tNickel\t11\t225\t\tcomment\n"
    "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
    "1\t0.0\t0.0\t10\t0\t0.0\t0.0\t0.0\t0.40\t180\t200\n"
    "1\t0.5\t0.0\t10\t0\t0.0\t0.0\t0.0\t0.40\t180\t200\n"
    "1\t0.0\t0.5\t10\t0\t0.0\t0.0\t0.0\t0.40\t180\t200\n"
    "1\t0.5\t0.5\t11\t0\t60.0\t0.0\t0.0\t0.30\t190\t210\n"
)

HEX_ANG = "fixtures/ebsd/synthetic_hex_grid.ang"  # a staggered scan, read from the repository
MASKED_KAM_ANG = Path("fixtures/ebsd/synthetic_masked_kam.ang")


def analyse(name: str, text: str, **overrides: object) -> dict:
    request: dict[str, object] = {"scan_file": {"name": name, "text": text}}
    request.update(overrides)
    return REGISTRY.call("ebsd.map", request)


def image_pixels(result: dict) -> np.ndarray:
    image = result["data"]["image"]
    raw = base64.b64decode(image["data"])
    return np.frombuffer(raw, dtype=np.uint8).reshape(image["height"], image["width"], 3)


def test_a_square_ang_scan_is_analysed_like_any_other_map() -> None:
    result = analyse("nickel.ang", SQUARE_ANG)

    assert result["data"]["dataset"]["id"] == "file:nickel.ang"
    assert result["title"].endswith("nickel.ang")
    # The construction: three points together, one 60 degrees away.
    assert result["data"]["grain_count"] == 2
    assert result["data"]["grid_shape"] == [2, 2]
    assert image_pixels(result).shape == (2, 2, 3)
    sizes = sorted(row["size"] for row in result["data"]["grains"])
    assert sizes == [1, 3]


def test_a_ctf_scan_reaches_the_same_place() -> None:
    result = analyse("nickel.ctf", SQUARE_CTF)
    assert result["data"]["grain_count"] == 2
    assert result["data"]["grid_shape"] == [2, 2]
    assert sorted(row["size"] for row in result["data"]["grains"]) == [1, 3]
    # The .ctf step is 0.5 um, and every reported length follows from it.
    assert result["data"]["step_um"] == pytest.approx(0.5)
    assert result["data"]["extent_um"] == pytest.approx([0.0, 0.0, 0.5, 0.5])


def test_the_boundary_between_the_two_grains_carries_its_own_misorientation() -> None:
    """60 degrees about [001] in a cubic phase is 90 degrees reduced.

    The disorientation of a 60 degree rotation about a four-fold axis is 30
    degrees, because the symmetry offers a shorter equivalent. Asserting the
    reduced angle rather than the one written in the file is the point: the
    imported scan goes through the same symmetry-aware machinery as everything
    else.
    """

    result = analyse("nickel.ang", SQUARE_ANG)
    summary = {row["character"]: row for row in result["data"]["boundary_summary"]}
    total = sum(row["count"] for row in summary.values())
    assert total > 0
    angles = [row["mean_misorientation_deg"] for row in summary.values() if row["count"]]
    # 1e-3, not machine epsilon: the file stores the Euler angle as 1.04720
    # radians, which is 60.00008 degrees, so the answer cannot be exact and
    # pretending otherwise would be testing the rounding of the fixture.
    assert angles
    assert all(angle == pytest.approx(30.0, abs=1e-3) for angle in angles)


def test_multiphase_boundary_classification_in_workbench_outputs() -> None:
    fixture = Path("fixtures/ebsd/synthetic_phase_boundary.ctf")
    text = fixture.read_text(encoding="utf-8")
    result = analyse(fixture.name, text, show_boundaries=True, high_angle_threshold_deg=15.0)
    lines = result["data"]["boundaries"]
    assert [line["x1"] for line in lines] == pytest.approx([0.5, 1.5, 4.5, 5.5])
    assert [line["misorientation_deg"] for line in lines] == pytest.approx([6, 15, 96, 15])
    assert [line["high_angle"] for line in lines] == [False, True, True, True]
    low, high = result["data"]["boundary_summary"]
    assert [low["count"], high["count"]] == [1, 3]
    assert [low["length_um"], high["length_um"]] == pytest.approx([2.0, 6.0])
    assert [low["fraction"], high["fraction"]] == pytest.approx([0.25, 0.75])

    summary = REGISTRY.call(
        "ebsd.scan_summary", {"scan_file": {"name": fixture.name, "text": text}}
    )
    microstructure = summary["data"]["microstructure"]
    assert microstructure["boundary_length_um"] == pytest.approx(8.0)
    assert microstructure["high_angle_length_fraction"] == pytest.approx(0.75)


def test_multiphase_grod_map_uses_phase_specific_measured_references() -> None:
    template = Path("fixtures/ebsd/synthetic_phase_boundary.ctf").read_text(encoding="utf-8")
    column_header = "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
    header = template.split(column_header, 1)[0].replace("XCells\t7", "XCells\t10")
    angles = [0, 90, 89, 91, 92, 0, 1, 2, 3, 4]
    rows = [
        f"{1 + x // 5}\t{x}\t0\t10\t0\t{angle}\t0\t0\t0.4\t180\t200\n"
        for x, angle in enumerate(angles)
    ]
    result = analyse("grod-phases.ctf", header + column_header + "".join(rows), colouring="grod")
    assert result["data"]["grain_count"] == 2
    scale = result["data"]["colour_scale"]
    assert scale["minimum"] == pytest.approx(0.0, abs=1e-10)
    assert scale["maximum"] == pytest.approx(2.0, abs=1e-10)
    pixels = image_pixels(result)[0]
    # Cubic pixels at 0 and 90 degrees and the triclinic 2-degree medoid
    # all have zero deviation. Pixels 4, 5 and 9 are two degrees away.
    np.testing.assert_array_equal(pixels[[0, 1, 7]], np.tile(pixels[0], (3, 1)))
    np.testing.assert_array_equal(pixels[[4, 5, 9]], np.tile(pixels[4], (3, 1)))
    assert not np.array_equal(pixels[0], pixels[4])


def test_a_staggered_scan_keeps_its_offset_rows_and_invents_nothing() -> None:
    """A hexagonal scan has no rectangular shape, and is drawn as what it is.

    EDAX writes hexagonal scans by default, so refusing them would refuse most
    ``.ang`` files. They are placed on a half-step raster, which is the pitch the
    stagger lives on: every measurement gets its own cell, the cells between them
    stay empty, and nothing is interpolated into the gaps.
    """

    text = Path(HEX_ANG).read_text(encoding="utf-8")
    result = analyse("hex.ang", text)

    pixels = image_pixels(result)
    # Three rows of a 3/2/3 staggered scan on a half-step raster: 5 columns.
    assert pixels.shape == (3, 5, 3)
    filled = np.any(pixels != _EMPTY_CELL, axis=-1)
    assert int(filled.sum()) == 8, "every measurement must land on exactly one cell"
    # The middle row is the short one, and its two points sit between the others.
    assert filled[0].tolist() == [True, False, True, False, True]
    assert filled[1].tolist() == [False, True, False, True, False]
    assert "staggered scan" in result["summary"]


@pytest.mark.parametrize("masked", [False, True], ids=["complete", "missing-middle-row"])
def test_ang_map_json_export_retains_acquisition_map(masked: bool) -> None:
    lines = Path(HEX_ANG).read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    if masked:
        header += ["# Phase 2", "# MaterialName: Zirconium", "# Symmetry: 62"]
    rows = []
    for index, line in enumerate(line for line in lines if not line.startswith("#")):
        columns = line.split()
        columns[3] = str(float(columns[3]) + 10)
        columns[4] = str(float(columns[4]) - 2)
        if masked:
            columns[7] = "2" if index == 7 else "1"
            if index in (3, 4):
                columns[6] = "-1" if index == 3 else "-2"
        rows.append(" ".join(columns))
    result = analyse("shifted.ang", "\n".join(header + rows))
    assert result["data"]["extent_um"] == pytest.approx([10, -2, 12, -0.267949192432])
    assert result["data"]["raster_steps_um"] == pytest.approx([0.5, 0.866025403784])
    points = 6 if masked else 8
    assert result["data"]["point_count"] == points
    assert sum(row["area_um2"] for row in result["data"]["grains"]) == pytest.approx(
        points * 0.866025403784
    )
    payload, _, _ = export_result(result, fmt="json")
    exported = json.loads(payload)
    restored = from_json_contract(exported["data"]["crystal_map"])
    assert isinstance(restored, CrystalMap)
    assert restored.grid_kind == "hexagonal" and restored.grid_shape is None
    assert restored.row_lengths == (None if masked else (3, 2, 3))
    assert restored.step_sizes == pytest.approx((1.0, 0.866025403784))
    y_bottom = -0.267949192
    expected_coordinates = [[10, -2], [11, -2], [12, -2]]
    if not masked:
        expected_coordinates += [[10.5, -1.133974596], [11.5, -1.133974596]]
    expected_coordinates += [[10, y_bottom], [11, y_bottom], [12, y_bottom]]
    np.testing.assert_allclose(restored.coordinates, expected_coordinates)
    if masked:
        expected_pairs = [[0, 1], [1, 2], [3, 4], [4, 5]]
        assert restored.phase_summary() == {"Nickel": 5, "Zirconium": 1}
        np.testing.assert_array_equal(restored.phase_ids, [1, 1, 1, 1, 1, 2])
    else:
        expected_pairs = [
            [0, 1], [0, 3], [1, 2], [1, 3], [1, 4], [2, 4], [3, 4],
            [3, 5], [3, 6], [4, 6], [4, 7], [5, 6], [6, 7],
        ]
        assert restored.phase_summary() == {"Nickel": 8}
        np.testing.assert_array_equal(restored.phase_ids, np.ones(8, dtype=int))
    np.testing.assert_array_equal(restored.neighbor_pairs(), expected_pairs)
    assert restored.provenance is not None
    assert restored.provenance.source_system == "tsl_ang"
    assert restored.provenance.source_identifier == "shifted.ang"
    assert restored.provenance.source_path is None
    assert restored.provenance == restored.orientations.provenance
    assert all(entry.provenance == restored.provenance for entry in restored.phase_entries)
    assert restored.provenance.metadata["sampleid"] == "synthetic_hex_grid_not_experimental"
    assert restored.provenance.metadata["dropped_unindexed_points"] == ("2" if masked else "0")
    assert restored.provenance.metadata["dropped_skipped_points"] == ("1" if masked else "0")
    assert exported["inputs"]["source_file"] == "shifted.ang"
    assert exported["inputs"]["dropped_unindexed_points"] == (2 if masked else 0)


@pytest.mark.parametrize(("threshold", "passing"), [(0.0, 4), (0.1, 2), (1.0, 0)])
def test_scan_summary_separates_acquisition_and_ci_populations(
    threshold: float, passing: int
) -> None:
    lines = Path(HEX_ANG).read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    confidence = ["0", "0.1", "0.9", "-1", "-2", "nan", "0.04", "inf"]
    rows = []
    for row, value in zip(
        (line.split() for line in lines if not line.startswith("#")), confidence, strict=True
    ):
        row[6] = value
        rows.append(" ".join(row))
    result = REGISTRY.call(
        "ebsd.scan_summary",
        {
            "scan_file": {"name": "masked.ang", "text": "\n".join(header + rows)},
            "confidence_threshold": threshold,
        },
    )
    data = result["data"]
    acquisition = data["acquisition"]
    assert acquisition["source_point_count"] == 8
    assert acquisition["retained_point_count"] == acquisition["point_count"] == 6
    assert acquisition["omitted_point_count"] == 2
    assert acquisition["skipped_point_count"] == 1
    assert acquisition["grid_shape"] is None
    assert data["confidence_filter"] == {
        "eligible_point_count": 4,
        "passing_point_count": passing,
        "fraction": passing / 4,
    }
    assert data["indexed_fraction"] == passing / 4
    assert data["confidence_threshold"] == threshold
    assert data["channels"]["confidence_index"]["count"] == 4
    assert data["microstructure"]["grain_count"] == 4
    assert data["phases"] == [{"name": "Nickel", "points": 6, "fraction": 1.0}]

    payload, _, _ = export_result(result, fmt="json")
    assert json.loads(payload)["data"]["confidence_filter"] == data["confidence_filter"]
    report_rows = {row["metric"]: row for row in result["table"]["rows"]}
    assert report_rows["Source scan records"]["value"] == "8"
    assert report_rows["Retained orientations"]["value"] == "6"
    assert report_rows[f"CI at or above {threshold:g}"]["value"].startswith(f"{passing} of 4")


@pytest.mark.parametrize("confidence_column", [False, True], ids=["absent", "all-unavailable"])
def test_scan_summary_reports_unavailable_ci_without_filling_absent_records(
    confidence_column: bool,
) -> None:
    header, rows = SQUARE_ANG.rsplit("#\n", 1)
    header = "\n".join(
        line for line in header.splitlines() if not line.startswith(("# XSTEP", "# YSTEP"))
    )
    # One file record is absent even though the header still declares 2 x 2.
    source_rows = [line.split() for line in rows.splitlines()][:3]
    if confidence_column:
        for row in source_rows:
            row[6] = "nan"
    else:
        source_rows = [row[:5] for row in source_rows]
    text = header + "\n#\n" + "\n".join(" ".join(row) for row in source_rows)
    result = REGISTRY.call(
        "ebsd.scan_summary", {"scan_file": {"name": "partial.ang", "text": text}}
    )
    data = result["data"]
    assert data["acquisition"]["source_point_count"] == 3
    assert data["acquisition"]["retained_point_count"] == 3
    assert data["acquisition"]["omitted_point_count"] == 0
    assert data["acquisition"]["grid_shape"] is None
    assert "coordinate graph" in result["summary"]
    assert data["confidence_filter"] == {
        "eligible_point_count": 0,
        "passing_point_count": 0,
        "fraction": None,
    }
    assert data["indexed_fraction"] is None
    assert data["microstructure"]["mean_equivalent_diameter_um"] is None
    assert "confidence_index" not in data["channels"]
    assert bool(result.get("figures")) is confidence_column
    ci_row = next(row for row in result["table"]["rows"] if row["metric"] == "CI at or above 0.1")
    assert ci_row["value"] == "Unavailable"


def test_scan_summary_accepts_an_all_zero_confidence_channel() -> None:
    header, rows = SQUARE_ANG.rsplit("#\n", 1)
    text = header + "#\n" + "\n".join(
        " ".join([*row[:6], "0", *row[7:]]) for row in map(str.split, rows.splitlines())
    )
    result = REGISTRY.call(
        "ebsd.scan_summary",
        {"scan_file": {"name": "zero.ang", "text": text}, "confidence_threshold": 0.0},
    )
    assert result["data"]["confidence_filter"] == {
        "eligible_point_count": 4,
        "passing_point_count": 4,
        "fraction": 1.0,
    }
    assert result["data"]["channels"]["confidence_index"]["mean"] == 0.0


@pytest.mark.parametrize("statistic", ["mean", "max"])
def test_kam_api_can_mask_undefined_estimates_without_changing_the_default(statistic: str) -> None:
    crystal_map = read_ang(MASKED_KAM_ANG).crystal_map
    np.testing.assert_array_equal(crystal_map.coordinates[:, 0], [0, 1, 3, 4, 6, 8, 9])
    expected = [0.0, 0.0, 2.0, 2.0, np.nan, np.nan, np.nan]
    values = crystal_map.kernel_average_misorientation_deg(
        threshold_deg=5.0, statistic=statistic, undefined_as_nan=True
    )
    np.testing.assert_allclose(values, expected, atol=1e-6)
    legacy_values = crystal_map.kernel_average_misorientation_deg(
        threshold_deg=5.0, statistic=statistic
    )
    np.testing.assert_allclose(legacy_values, np.nan_to_num(expected), atol=1e-6)


def test_kam_map_and_distribution_export_only_defined_estimates() -> None:
    source = MASKED_KAM_ANG.read_text(encoding="utf-8")
    result = analyse(MASKED_KAM_ANG.name, source, colouring="kam")
    data = json.loads(export_result(result, fmt="json")[0])["data"]
    assert data["kam_coverage"] == {"defined_point_count": 4, "undefined_point_count": 3}
    assert data["kam_values_deg"][:4] == pytest.approx([0, 0, 2, 2], abs=1e-6)
    assert data["kam_values_deg"][4:] == [None, None, None]
    pixels = image_pixels(result)[0]
    assert len({tuple(pixels[i]) for i in (0, 4, 6, 12)}) == 4
    defined_grains = [grain for grain in data["grains"] if grain["kam_defined_count"] > 0]
    assert [grain["mean_kam_deg"] for grain in defined_grains] == pytest.approx([0, 2], abs=1e-6)
    assert len(data["grains"]) == 5
    assert all(grain["mean_kam_deg"] is None for grain in data["grains"][2:])

    distribution = REGISTRY.call(
        "ebsd.distribution",
        {"scan_file": {"name": MASKED_KAM_ANG.name, "text": source}, "quantity": "kam", "bins": 4},
    )
    data = json.loads(export_result(distribution, fmt="json")[0])["data"]
    assert data["kam_coverage"] == {"defined_point_count": 4, "undefined_point_count": 3}
    assert data["counts"] == [2, 0, 0, 2]
    assert data["statistics"]["count"] == 4
    assert data["statistics"]["mean"] == pytest.approx(1, abs=1e-6)
    csv_text = export_result(distribution, fmt="csv")[0].decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(csv_text))
    assert [float(row["Count"]) for row in rows] == [2, 0, 0, 2]


def test_a_scan_with_no_admissible_kam_neighbours_exports_no_bins() -> None:
    source = MASKED_KAM_ANG.read_text(encoding="utf-8")
    source = source.replace("\n0.000000000 0 0 1 0", "\n0.349065850 0 0 1 0")
    map_data = analyse("undefined.ang", source, colouring="kam", kam_threshold_deg=1.0)["data"]
    assert map_data["kam_values_deg"] == [None] * 7
    assert map_data["colour_scale"] is None
    result = REGISTRY.call(
        "ebsd.distribution",
        {
            "scan_file": {"name": "undefined.ang", "text": source},
            "quantity": "kam",
            "kam_threshold_deg": 1.0,
        },
    )
    data = result["data"]
    assert data["kam_coverage"] == {"defined_point_count": 0, "undefined_point_count": 7}
    assert data["statistics"]["count"] == 0
    assert data["statistics"]["mean"] is None
    assert data["edges"] == data["counts"] == []
    assert result["table"]["rows"] == []


def test_an_imported_map_refuses_to_claim_a_known_answer() -> None:
    """The practice datasets are checkable because they were constructed.

    A measurement is not, and presenting one as though it carried the same
    guarantee would be the most misleading thing this panel could do.
    """

    dataset = analyse("nickel.ang", SQUARE_ANG)["data"]["dataset"]
    assert "None" in dataset["known_answer"]
    assert "measurement, not a construction" in dataset["known_answer"]


def test_the_quality_channels_come_from_the_file() -> None:
    result = analyse("nickel.ang", SQUARE_ANG, colouring="confidence_index")
    scale = result["data"]["colour_scale"]
    assert scale["label"] == "Confidence index"
    # The four CI values in the file are 0.95, 0.90, 0.85 and 0.80.
    assert scale["minimum"] == pytest.approx(0.80)
    assert scale["maximum"] == pytest.approx(0.95)


def test_an_open_file_wins_over_the_practice_dataset() -> None:
    """Someone who has opened their data is looking at their data."""

    result = analyse("nickel.ang", SQUARE_ANG, dataset="equiaxed_polycrystal")
    assert result["data"]["dataset"]["id"] == "file:nickel.ang"
    assert result["data"]["grain_count"] == 2


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ({"name": "map.txt", "text": "1 2 3"}, "not a file this reads"),
        ({"name": "map.ang", "text": "   "}, "empty"),
        ({"name": "map.ang", "text": "not an ang file at all\n"}, "could not be read"),
    ],
)
def test_an_unreadable_file_is_refused_beside_its_own_control(payload: dict, fragment: str) -> None:
    with pytest.raises(InvalidInputError) as raised:
        REGISTRY.call("ebsd.map", {"scan_file": payload})
    assert fragment in str(raised.value)
    assert raised.value.details["field"] == "scan_file"


def test_nothing_is_left_on_disk_afterwards() -> None:
    """The temporary file exists only while the reader has it open."""

    import tempfile

    before = set(Path(tempfile.gettempdir()).glob("*.ang"))
    analyse("nickel.ang", SQUARE_ANG)
    after = set(Path(tempfile.gettempdir()).glob("*.ang"))
    assert after <= before


def write_square_oh5(path: Path) -> Path:
    """The same four-point construction as `SQUARE_ANG`, as an OIM HDF5 scan.

    Written rather than tracked: an HDF5 file is binary, and a binary fixture in
    the repository would be a thing nobody can review against the layout it is
    supposed to have. The layout here is the one OIM Analysis 8.6 writes.
    """

    import h5py
    euler = np.zeros((4, 3), dtype=np.float32)
    euler[3, 0] = 1.04720  # 60 degrees about [001], as in SQUARE_ANG
    with h5py.File(path, "w") as handle:
        handle.create_dataset("Manufacturer", data=np.bytes_(["EDAX"]))
        header = handle.create_group("Scan 1/EBSD/Header")
        data = handle.create_group("Scan 1/EBSD/Data")
        header.create_dataset("Grid Type", data=np.bytes_(["SqrGrid"]))
        header.create_dataset("nRows", data=np.array([2], dtype=np.int32))
        header.create_dataset("nColumns", data=np.array([2], dtype=np.int32))
        header.create_dataset("Step X", data=np.array([1.0], dtype=np.float32))
        header.create_dataset("Step Y", data=np.array([1.0], dtype=np.float32))
        phase = header.create_group("Phase/1")
        phase.create_dataset("MaterialName", data=np.bytes_(["Nickel"]))
        phase.create_dataset("LGsymID", data=np.array([43], dtype=np.int32))
        data.create_dataset("Phi1", data=euler[:, 0])
        data.create_dataset("Phi", data=euler[:, 1])
        data.create_dataset("Phi2", data=euler[:, 2])
        data.create_dataset("X Position", data=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32))
        data.create_dataset("Y Position", data=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32))
        data.create_dataset("Phase", data=np.zeros(4, dtype=np.int8))
        data.create_dataset("CI", data=np.array([0.95, 0.90, 0.85, 0.80], dtype=np.float32))
        data.create_dataset("IQ", data=np.array([60.0, 55.0, 50.0, 45.0], dtype=np.float32))
    return path


def analyse_binary(name: str, path: Path, **overrides: object) -> dict:
    request: dict[str, object] = {
        "scan_file": {
            "name": name,
            "data_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
        }
    }
    request.update(overrides)
    return REGISTRY.call("ebsd.map", request)


@pytest.mark.parametrize("extension", [".oh5", ".h5"])
def test_an_hdf5_scan_reaches_the_same_place_as_its_text_export(
    tmp_path: Path, extension: str
) -> None:
    """An HDF5 scan is not a second-class dataset either.

    Both extensions hold the same EDAX container, so both must arrive at the
    answer `SQUARE_ANG` gives: three points together, one 60 degrees away, two
    grains on a 2x2 grid.
    """

    path = write_square_oh5(tmp_path / f"nickel{extension}")
    result = analyse_binary(f"nickel{extension}", path)

    assert result["data"]["dataset"]["id"] == f"file:nickel{extension}"
    assert result["data"]["grain_count"] == 2
    assert result["data"]["grid_shape"] == [2, 2]
    assert sorted(row["size"] for row in result["data"]["grains"]) == [1, 3]
    assert result["data"]["step_um"] == pytest.approx(1.0)


def test_an_hdf5_scan_brings_its_quality_channels_too(tmp_path: Path) -> None:
    path = write_square_oh5(tmp_path / "nickel.oh5")
    scale = analyse_binary("nickel.oh5", path, colouring="confidence_index")["data"]["colour_scale"]

    assert scale["label"] == "Confidence index"
    assert scale["minimum"] == pytest.approx(0.80)
    assert scale["maximum"] == pytest.approx(0.95)


def test_a_binary_upload_that_did_not_arrive_intact_is_refused(tmp_path: Path) -> None:
    write_square_oh5(tmp_path / "nickel.oh5")
    with pytest.raises(InvalidInputError) as raised:
        REGISTRY.call("ebsd.map", {"scan_file": {"name": "map.oh5", "data_base64": "not base64!"}})
    assert "did not arrive intact" in str(raised.value)
    assert raised.value.details["field"] == "scan_file"


def test_a_file_that_is_not_hdf5_at_all_is_refused_by_the_reader() -> None:
    payload = {
        "name": "map.oh5",
        "data_base64": base64.b64encode(b"plain text pretending to be HDF5").decode("ascii"),
    }
    with pytest.raises(InvalidInputError) as raised:
        REGISTRY.call("ebsd.map", {"scan_file": payload})
    assert "could not be read" in str(raised.value)
