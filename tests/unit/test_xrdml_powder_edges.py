"""The XRDML powder reader on files that are incomplete, partial or out of order.

``test_xrd_measurement.py`` and ``test_xrdml_units.py`` read well-formed diffractograms. These
are the other cases: a file that states no wavelength, scans that carry no data, scans whose
angles run backwards or overlap, and files with nothing to read at all.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pytex.adapters.xrdml import read_powder_xrdml


def _scan(start: float, end: float, counts: list[float] | None, *, axis: str = "2Theta") -> str:
    intensities = "" if counts is None else f"<counts>{' '.join(map(str, counts))}</counts>"
    return f"""
    <scan scanAxis="{axis}" status="Completed">
      <dataPoints>
        <positions axis="{axis}" unit="deg">
          <startPosition>{start}</startPosition>
          <endPosition>{end}</endPosition>
        </positions>
        <commonCountingTime unit="seconds">1</commonCountingTime>
        {intensities}
      </dataPoints>
    </scan>"""


def _file(tmp_path: Path, body: str, *, wavelength: str | None = None) -> Path:
    used = "" if wavelength is None else f"<usedWavelength>{wavelength}</usedWavelength>"
    path = tmp_path / "pattern.xrdml"
    path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.3">
  <sample><name>specimen</name></sample>
  <xrdMeasurement measurementType="Scan">{used}{body}
  </xrdMeasurement>
</xrdMeasurements>
""",
        encoding="utf-8",
    )
    return path


def test_a_file_without_a_wavelength_is_read_without_radiation(tmp_path: Path) -> None:
    pattern = read_powder_xrdml(_file(tmp_path, _scan(20.0, 23.0, [1.0, 2.0, 3.0, 4.0])))
    assert pattern.radiation is None
    assert_allclose(pattern.two_theta_deg, [20.0, 21.0, 22.0, 23.0])


def test_a_wavelength_block_without_k_alpha_1_gives_no_radiation(tmp_path: Path) -> None:
    body = _scan(20.0, 23.0, [1.0, 2.0, 3.0, 4.0])
    path = _file(tmp_path, body, wavelength='<kAlpha2 unit="Angstrom">1.544426</kAlpha2>')
    assert read_powder_xrdml(path).radiation is None


def test_scans_without_data_are_skipped(tmp_path: Path) -> None:
    no_points = '\n    <scan scanAxis="2Theta" status="Aborted"></scan>'
    blank = _scan(18.0, 19.0, []).replace("<counts></counts>", "<counts> </counts>")
    body = (
        no_points
        + _scan(10.0, 13.0, None)
        + _scan(14.0, 17.0, [])
        + blank
        + _scan(20.0, 23.0, [5.0, 6.0, 7.0, 8.0])
    )
    pattern = read_powder_xrdml(_file(tmp_path, body))
    assert_allclose(pattern.two_theta_deg, [20.0, 21.0, 22.0, 23.0])
    assert_allclose(pattern.intensity, [5.0, 6.0, 7.0, 8.0])
    assert pattern.metadata["counting_time_s"] == "1"


def test_a_file_whose_scans_all_lack_data_is_refused(tmp_path: Path) -> None:
    body = _scan(10.0, 13.0, None) + _scan(14.0, 17.0, [])
    with pytest.raises(ValueError, match="Could not decode any valid powder diffractogram"):
        read_powder_xrdml(_file(tmp_path, body))


def test_scans_recorded_out_of_order_are_put_in_increasing_two_theta(tmp_path: Path) -> None:
    body = _scan(30.0, 33.0, [5.0, 6.0, 7.0, 8.0]) + _scan(20.0, 23.0, [1.0, 2.0, 3.0, 4.0])
    pattern = read_powder_xrdml(_file(tmp_path, body))
    assert_allclose(pattern.two_theta_deg, [20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0])
    assert_allclose(pattern.intensity, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])


def test_an_angle_two_scans_both_measured_appears_once(tmp_path: Path) -> None:
    body = _scan(20.0, 23.0, [1.0, 2.0, 3.0, 4.0]) + _scan(23.0, 26.0, [9.0, 5.0, 6.0, 7.0])
    pattern = read_powder_xrdml(_file(tmp_path, body))
    assert_allclose(pattern.two_theta_deg, [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0])
    # The scans already run in increasing 2-theta, so the first reading of 23 degrees is kept.
    assert_array_equal(pattern.intensity, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert np.all(np.diff(pattern.two_theta_deg) > 0.0)


def test_a_file_without_a_measurement_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.xrdml"
    path.write_text(
        '<?xml version="1.0"?>\n<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.3"/>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not contain an xrdMeasurement element"):
        read_powder_xrdml(path)


def test_a_measurement_without_scans_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires at least one scan"):
        read_powder_xrdml(_file(tmp_path, ""))
