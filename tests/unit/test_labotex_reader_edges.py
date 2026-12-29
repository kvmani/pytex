"""Edge cases of the LaboTex pole-figure reader: each refusal, and the order they come in.

A malformed file must fail on its first malformed line, with that line's message: the reader reads
the header, the lattice line, the count line, the descriptors and then the numeric block, and a
file that is wrong in two places reports the earlier one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pytex import read_labotex_pole_figures
from pytex.adapters.labotex import LaboTexPoleFigureDescriptor

_HEADER = "Structure Code      a         b         c       ALPHA     BETA    GAMMA"
_LATTICE = "            7      3.61      3.61      3.61        90        90        90"
_COUNT = " 1  number of Pole figures. Information depth- ,Mode: continous scan *SP"
_DESCRIPTOR_HEADER = "2TH A-first A-last A-step B-first B-last B-step scan H K L Background/Figure"
# Thirteen tokens (background flag, then figure flag) and twelve (figure flag alone).
_DESCRIPTOR_13 = " 50.000   0.0   10.0   5.0   0.0   15.0   5.0   0   1 1 1   1   1"
_DESCRIPTOR_12 = " 50.000   0.0   10.0   5.0   0.0   15.0   5.0   0   2 0 0   1"


def _grid_size() -> int:
    descriptor = LaboTexPoleFigureDescriptor(
        50.0, 0.0, 10.0, 5.0, 0.0, 15.0, 5.0, 0, (1, 1, 1), 1, 1
    )
    return int(descriptor.shape[0] * descriptor.shape[1])


def _data_lines(count: int) -> list[str]:
    values = np.arange(count, dtype=np.float64)
    return [
        " ".join(f"{value:8.2f}" for value in values[start : start + 6])
        for start in range(0, count, 6)
    ]


def _write(
    tmp_path: Path,
    *,
    lattice: str = _LATTICE,
    count: str = _COUNT,
    descriptor: str = _DESCRIPTOR_13,
    data: list[str] | None = None,
    suffix: str = ".epf",
    title: str = "Cu demonstration",
    encoding: str = "utf-8",
) -> Path:
    lines = [
        title,
        "first comment line",
        _HEADER,
        lattice,
        count,
        _DESCRIPTOR_HEADER,
        descriptor,
        *(_data_lines(_grid_size()) if data is None else data),
    ]
    path = tmp_path / f"case{suffix}"
    path.write_bytes("\n".join(lines).encode(encoding))
    return path


def test_a_well_formed_file_reads_its_header_comments_and_grid(tmp_path: Path) -> None:
    measurement = read_labotex_pole_figures(_write(tmp_path))
    assert measurement.title == "Cu demonstration"
    assert measurement.format_kind == "EPF"
    assert measurement.lattice_parameters == (3.61, 3.61, 3.61, 90.0, 90.0, 90.0)
    assert measurement.metadata["structure_code"] == "7"
    assert measurement.metadata["pole_figure_count"] == "1"
    assert measurement.comments == ("Cu demonstration", "first comment line")
    (grid,) = measurement.intensity_grids
    assert grid.size == _grid_size()
    assert not grid.flags.writeable
    assert float(grid.reshape(-1)[-1]) == float(_grid_size() - 1)


def test_a_thirteen_token_descriptor_carries_the_background_then_the_figure_flag(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        descriptor=" 50.000   0.0   10.0   5.0   0.0   15.0   5.0   0   1 1 1   0   1",
    )
    (descriptor,) = read_labotex_pole_figures(path).descriptors
    assert descriptor.hkl == (1, 1, 1)
    assert (descriptor.background_flag, descriptor.figure_flag) == (0, 1)


def test_a_twelve_token_descriptor_has_the_figure_flag_alone(tmp_path: Path) -> None:
    (descriptor,) = read_labotex_pole_figures(
        _write(tmp_path, descriptor=_DESCRIPTOR_12)
    ).descriptors
    assert descriptor.hkl == (2, 0, 0)
    assert (descriptor.background_flag, descriptor.figure_flag) == (0, 1)


def test_a_latin_1_file_is_read_when_it_is_not_utf_8(tmp_path: Path) -> None:
    path = _write(tmp_path, title="Échantillon laminé", encoding="latin-1")
    assert read_labotex_pole_figures(path).title == "Échantillon laminé"


def test_only_ppf_and_epf_files_are_read(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"supports \.ppf and \.epf files only"):
        read_labotex_pole_figures(_write(tmp_path, suffix=".txt"))


def test_a_file_of_fewer_than_seven_lines_is_too_short(tmp_path: Path) -> None:
    path = tmp_path / "short.ppf"
    path.write_text("title\n\nStructure Code\n7 1 1 1 90 90 90\n", encoding="utf-8")
    with pytest.raises(ValueError, match="too short to be valid"):
        read_labotex_pole_figures(path)


def test_a_file_without_the_structure_header_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "headless.ppf"
    path.write_text("\n".join(["title", *["1 2 3"] * 8]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing the structure header block"):
        read_labotex_pole_figures(path)


def test_a_lattice_line_needs_a_code_and_six_cell_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="structure code and six cell values"):
        read_labotex_pole_figures(_write(tmp_path, lattice="  7  3.61  3.61  3.61  90  90"))


def test_a_non_integer_count_line_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid literal for int"):
        read_labotex_pole_figures(_write(tmp_path, count=" one  number of Pole figures"))


def test_a_bad_cell_value_is_reported_before_a_bad_count(tmp_path: Path) -> None:
    # Two faults: the lattice line comes first in the file, so its error is the one reported.
    path = _write(
        tmp_path,
        lattice="            7      3.61      abc      3.61        90        90        90",
        count=" one  number of Pole figures",
    )
    with pytest.raises(ValueError, match="could not convert string to float: 'abc'"):
        read_labotex_pole_figures(path)


def test_a_descriptor_line_needs_at_least_twelve_tokens(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 12 tokens"):
        read_labotex_pole_figures(_write(tmp_path, descriptor=" 50.0 0 10 5 0 15 5 0 1 1 1"))


def test_a_numeric_block_shorter_than_the_grids_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, data=_data_lines(_grid_size() - 1))
    with pytest.raises(ValueError, match="ended before all grids were populated"):
        read_labotex_pole_figures(path)


def test_numbers_left_over_after_the_grids_are_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, data=_data_lines(_grid_size() + 1))
    with pytest.raises(ValueError, match="trailing numeric data after the grids"):
        read_labotex_pole_figures(path)
