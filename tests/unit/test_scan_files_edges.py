"""Malformed and unusual EBSD scan files: what each reader refuses, and what it quietly skips.

The readers' everyday paths are covered by ``test_scan_files.py`` and ``test_scan_files_oh5.py``.
These are the branches no other test reached: every refusal states what the file got wrong, so a
user can fix the file, and the few cases a reader tolerates are pinned to what it then produces.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from pytex.adapters import read_ang, read_ctf, read_oh5
from tests.unit.test_scan_files import MULTI_PHASE_ANG, SINGLE_PHASE_ANG, TWO_PHASE_CTF, write
from tests.unit.test_scan_files_oh5 import SQUARE_EULER, default_channels, write_oh5

# ---------------------------------------------------------------------------------------- .ang


def _with_phase_column(text: str, phase_id: int) -> str:
    """``text`` with every data row's phase column (the eighth) set to ``phase_id``."""

    lines = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            lines.append(line)
            continue
        fields = line.split()
        fields[7] = str(phase_id)
        lines.append("  ".join(fields))
    return "\n".join(lines) + "\n"


def test_read_ang_refuses_a_multiphase_scan_whose_rows_reference_no_declared_phase(
    tmp_path: Path,
) -> None:
    path = write(tmp_path, "stray.ang", _with_phase_column(MULTI_PHASE_ANG, 7))
    with pytest.raises(ValueError, match="does not reference any declared phase block"):
        read_ang(path)


def test_read_ang_refuses_rows_without_the_five_geometry_columns(tmp_path: Path) -> None:
    header = "".join(line + "\n" for line in SINGLE_PHASE_ANG.splitlines() if line.startswith("#"))
    path = write(tmp_path, "short.ang", header + "0.1 0.2 0.3 0.0\n0.4 0.5 0.6 1.0\n")
    with pytest.raises(ValueError, match="at least phi1, PHI, phi2, x, y"):
        read_ang(path)


def test_read_ang_hexagonal_scan_needs_all_three_row_counts(tmp_path: Path) -> None:
    text = SINGLE_PHASE_ANG.replace("GRID: SqrGrid", "GRID: HexGrid").replace(
        "# NCOLS_EVEN: 2\n", ""
    )
    with pytest.raises(ValueError, match="require positive NROWS, NCOLS_ODD, and NCOLS_EVEN"):
        read_ang(write(tmp_path, "hex.ang", text))


def test_read_ang_hexagonal_rows_must_account_for_every_data_row(tmp_path: Path) -> None:
    text = SINGLE_PHASE_ANG.replace("GRID: SqrGrid", "GRID: HexGrid").replace(
        "NCOLS_EVEN: 2", "NCOLS_EVEN: 1"
    )
    with pytest.raises(ValueError, match=r"expected 3, found 4"):
        read_ang(write(tmp_path, "hex.ang", text))


# ---------------------------------------------------------------------------------------- .ctf


def test_read_ctf_phases_line_must_end_with_a_count(tmp_path: Path) -> None:
    text = TWO_PHASE_CTF.replace("Phases\t2\n", "Phases\ttwo\n")
    with pytest.raises(ValueError, match="must end with a phase count"):
        read_ctf(write(tmp_path, "count.ctf", text))


def test_read_ctf_refuses_a_file_that_ends_inside_its_phase_list(tmp_path: Path) -> None:
    head = TWO_PHASE_CTF.split("Phases\t2\n")[0]
    record = TWO_PHASE_CTF.split("Phases\t2\n")[1].splitlines()[0]
    with pytest.raises(ValueError, match="ends before all declared phases are listed"):
        read_ctf(write(tmp_path, "cut.ctf", head + "Phases\t2\n" + record + "\n"))


def test_read_ctf_skips_blank_header_lines(tmp_path: Path) -> None:
    text = TWO_PHASE_CTF.replace("Author\ttester\n", "Author\ttester\n\n   \n")
    result = read_ctf(write(tmp_path, "blank.ctf", text))
    assert result.header_metadata["Author"] == "tester"
    assert len(result.crystal_map.orientations) == 3


def test_read_ctf_refuses_a_data_header_without_rows(tmp_path: Path) -> None:
    text = TWO_PHASE_CTF.split("1\t0.0\t0.0")[0]
    with pytest.raises(ValueError, match="contains no data rows"):
        read_ctf(write(tmp_path, "rowless.ctf", text))


def test_read_ctf_refuses_rows_shorter_than_their_header(tmp_path: Path) -> None:
    rows = "1\t0.0\t0.0\t10\t0\t10.5\t20.5\t30.5\n2\t0.5\t0.0\t9\t0\t40.0\t50.0\t60.0\n"
    text = TWO_PHASE_CTF.split("1\t0.0\t0.0")[0] + rows
    with pytest.raises(ValueError, match="fewer columns than the data header declares"):
        read_ctf(write(tmp_path, "narrow.ctf", text))


def test_read_ctf_names_a_missing_data_column(tmp_path: Path) -> None:
    text = TWO_PHASE_CTF.replace("Phase\tX\tY\t", "Phase\tXpos\tY\t")
    with pytest.raises(ValueError, match="missing the 'x' column"):
        read_ctf(write(tmp_path, "unnamed.ctf", text))


def test_read_ctf_refuses_a_file_without_phase_records(tmp_path: Path) -> None:
    head, rest = TWO_PHASE_CTF.split("Phases\t2\n")
    text = head + rest[rest.index("Phase\tX") :]
    with pytest.raises(ValueError, match="declares no phases"):
        read_ctf(write(tmp_path, "phaseless.ctf", text))


# ---------------------------------------------------------------------------------------- .oh5


def test_read_oh5_refuses_a_scan_without_its_data_group(tmp_path: Path) -> None:
    path = tmp_path / "headless.oh5"
    with h5py.File(path, "w") as handle:
        handle.create_group("Scan 1/EBSD/Header")
    with pytest.raises(ValueError, match="has no EBSD Header and Data pair"):
        read_oh5(path)


def test_read_oh5_refuses_a_scan_without_points(tmp_path: Path) -> None:
    empty = np.zeros(0, dtype=np.float64)
    path = write_oh5(
        tmp_path / "empty.oh5",
        euler=np.zeros((0, 3), dtype=np.float64),
        x_positions=empty,
        y_positions=empty,
    )
    with pytest.raises(ValueError, match="contains no measured points"):
        read_oh5(path)


def test_read_oh5_refuses_positions_that_do_not_match_the_orientations(tmp_path: Path) -> None:
    path = write_oh5(
        tmp_path / "positions.oh5",
        x_positions=np.linspace(0.0, 1.0, 5),
        y_positions=np.linspace(0.0, 1.0, 5),
    )
    with pytest.raises(ValueError, match="has 5 positions for 6 orientations"):
        read_oh5(path)


def test_read_oh5_reads_a_scan_written_without_a_phase_channel(tmp_path: Path) -> None:
    path = write_oh5(tmp_path / "phaseless.oh5")
    with h5py.File(path, "a") as handle:
        del handle["Scan 1/EBSD/Data/Phase"]
    result = read_oh5(path)
    assert len(result.crystal_map.orientations) == len(SQUARE_EULER)
    assert result.manifest.metadata["phase_column_base"] == "0"
    assert result.manifest.metadata["dropped_unindexed_points"] == "0"


def test_read_oh5_refuses_a_phase_channel_of_another_length(tmp_path: Path) -> None:
    path = write_oh5(tmp_path / "phase.oh5", phase_channel=np.zeros(5, dtype=np.int8))
    with pytest.raises(ValueError, match="has a Phase channel of 5 values for 6 points"):
        read_oh5(path)


def test_read_oh5_exposes_only_numeric_per_point_channels(tmp_path: Path) -> None:
    channels = {
        **default_channels(),
        "Label": np.array([b"grain"] * 6),
        "Pattern Centre": np.zeros((6, 3), dtype=np.float32),
        "Short": np.ones(5, dtype=np.float32),
    }
    result = read_oh5(write_oh5(tmp_path / "channels.oh5", channels=channels))
    assert "image_quality" in result.properties
    assert not {"label", "pattern_centre", "short"} & set(result.properties)


def test_read_oh5_refuses_a_multiphase_scan_whose_points_reference_no_declared_phase(
    tmp_path: Path,
) -> None:
    path = write_oh5(
        tmp_path / "stray.oh5",
        phases=(("Nickel", "Ni", 43), ("Zirconium", "Zr", 62)),
        phase_channel=np.full(6, 7, dtype=np.int8),
    )
    with pytest.raises(ValueError, match="references none of its declared phases"):
        read_oh5(path)


def test_read_oh5_hexagonal_scan_that_lost_points_keeps_no_row_pattern(tmp_path: Path) -> None:
    """Row lengths describe the full raster, so a scan missing points cannot claim them."""

    x_positions = np.array([0.0, 1.0, 2.0, 0.5, 1.5, 0.0, 1.0, 2.0], dtype=np.float64)
    y_positions = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    path = write_oh5(
        tmp_path / "hex.oh5",
        grid_type="HexGrid",
        n_rows=3,
        n_columns=3,
        step_y=0.5,
        euler=np.tile(np.array([0.1, 0.2, 0.3]), (8, 1)),
        x_positions=x_positions,
        y_positions=y_positions,
        phases=(("Nickel", "Ni", 43), ("Zirconium", "Zr", 62)),
        phase_channel=np.array([0, 1, 0, 1, -1, 0, 1, 0], dtype=np.int8),
    )
    result = read_oh5(path)
    assert len(result.crystal_map.orientations) == 7
    assert result.manifest.metadata["dropped_unindexed_points"] == "1"
    assert result.crystal_map.grid_kind != "hexagonal"
    assert result.crystal_map.row_lengths is None
