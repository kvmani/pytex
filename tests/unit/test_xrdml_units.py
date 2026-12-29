"""XRDML intensities: one unit whichever element a file stores them in.

XRDML 1.x writes detector counts in ``<intensities>``, 2.x in ``<counts>``.
Before these tests the readers divided ``<counts>`` by the counting time and
left ``<intensities>`` as written, so the same measurement saved by two
program versions differed by the counting time, and the powder reader labelled
the divided values ``counts``, which gave counts per second the Poisson
treatment of peak finding and Rietveld weighting. The fixtures in the
repository count for one second, which is why it never showed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pytex.adapters.xrdml import read_powder_xrdml, read_xrdml_pole_figure

_RAW = [120.0, 360.0, 240.0, 60.0]


def _exposure(time: float | str) -> str:
    tag = "countingTimes" if isinstance(time, str) else "commonCountingTime"
    return f'<{tag} unit="seconds">{time}</{tag}>'


def _powder(element: str, times: tuple[float | str, ...], unit: str | None = None) -> str:
    attribute = "" if unit is None else f' unit="{unit}"'
    scans = "".join(
        f"""
    <scan scanAxis="2Theta" status="Completed">
      <dataPoints>
        <positions axis="2Theta" unit="deg">
          <startPosition>{20.0 + 10.0 * index:.4f}</startPosition>
          <endPosition>{23.0 + 10.0 * index:.4f}</endPosition>
        </positions>
        {_exposure(time)}
        <{element}{attribute}>{" ".join(str(value) for value in _RAW)}</{element}>
      </dataPoints>
    </scan>"""
        for index, time in enumerate(times)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<xrdMeasurements xmlns="http://www.panalytical.com/XRDML/1.0" version="1.0">
  <xrdMeasurement measurementType="Scan">
    <usedWavelength><kAlpha1 unit="Angstrom">1.540598</kAlpha1></usedWavelength>{scans}
  </xrdMeasurement>
</xrdMeasurements>
"""


def _pole_figure(element: str, time: float | str) -> str:
    scans = "".join(
        f"""
    <scan scanAxis="Phi" status="Completed">
      <dataPoints>
        {_exposure(time)}
        <{element}>{" ".join(str(value) for value in _RAW)}</{element}>
        <positions axis="2Theta"><commonPosition>44.5</commonPosition></positions>
        <positions axis="Phi">
          <startPosition>0</startPosition><endPosition>270</endPosition>
        </positions>
        <positions axis="Psi"><commonPosition>{psi}</commonPosition></positions>
      </dataPoints>
    </scan>"""
        for psi in (0.0, 30.0)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<xrdMeasurements xmlns="http://www.panalytical.com/XRDML/1.0" version="1.0">
  <xrdMeasurement measurementType="Pole figure">{scans}
  </xrdMeasurement>
</xrdMeasurements>
"""


@pytest.mark.parametrize("element", ["intensities", "counts"])
def test_powder_counts_stay_counts_whichever_element(element: str, tmp_path: Path) -> None:
    path = tmp_path / "scan.xrdml"
    path.write_text(_powder(element, (2.0, 2.0)), encoding="utf-8")
    pattern = read_powder_xrdml(path)
    assert pattern.intensity_unit == "counts"
    assert np.allclose(pattern.intensity, _RAW * 2)
    assert pattern.metadata["counting_time_s"] == "2;2"


@pytest.mark.parametrize("element", ["intensities", "counts"])
def test_powder_scans_with_different_times_are_put_on_counts_per_second(
    element: str, tmp_path: Path
) -> None:
    path = tmp_path / "scan.xrdml"
    path.write_text(_powder(element, (2.0, 4.0)), encoding="utf-8")
    pattern = read_powder_xrdml(path)
    assert pattern.intensity_unit == "counts_per_second"
    expected = np.concatenate([np.asarray(_RAW) / 2.0, np.asarray(_RAW) / 4.0])
    assert np.allclose(pattern.intensity, expected)


@pytest.mark.parametrize("time", [5.0, "2 6 4 1"])
def test_powder_file_in_counts_per_second_is_labelled_so(time: float | str, tmp_path: Path) -> None:
    path = tmp_path / "scan.xrdml"
    path.write_text(_powder("intensities", (time,), unit="cps"), encoding="utf-8")
    pattern = read_powder_xrdml(path)
    assert pattern.intensity_unit == "counts_per_second"
    assert np.allclose(pattern.intensity, _RAW)


def test_pole_figure_intensities_agree_between_xrdml_versions(tmp_path: Path) -> None:
    grids = []
    for element in ("intensities", "counts"):
        path = tmp_path / f"{element}.xrdml"
        path.write_text(_pole_figure(element, 4.0), encoding="utf-8")
        grids.append(read_xrdml_pole_figure(path).intensity_grid)
    assert np.allclose(grids[0], grids[1])
    assert np.allclose(grids[0], np.asarray(_RAW) / 4.0)


@pytest.mark.parametrize("element", ["intensities", "counts"])
def test_per_point_exposure_produces_a_flat_rate_in_both_readers(
    element: str, tmp_path: Path
) -> None:
    # Each point counted at 60 counts/s with a different exposure.
    powder_path = tmp_path / "powder.xrdml"
    powder_path.write_text(_powder(element, ("2 6 4 1", 2.0)), encoding="utf-8")
    pattern = read_powder_xrdml(powder_path)
    assert pattern.intensity_unit == "counts_per_second"
    np.testing.assert_array_equal(pattern.intensity, [60] * 4 + [60, 180, 120, 30])
    assert pattern.metadata["counting_time_s"] == "2.0 6.0 4.0 1.0;2"

    pole_path = tmp_path / "pole.xrdml"
    pole_path.write_text(_pole_figure(element, "2 6 4 1"), encoding="utf-8")
    pole_figure = read_xrdml_pole_figure(pole_path)
    np.testing.assert_array_equal(pole_figure.intensity_grid, [[60] * 4] * 2)
    assert pole_figure.metadata["counting_time_s"] == "2.0 6.0 4.0 1.0;2.0 6.0 4.0 1.0"


def test_uniform_point_exposure_keeps_raw_powder_counts(tmp_path: Path) -> None:
    path = tmp_path / "uniform.xrdml"
    path.write_text(_powder("counts", ("2 2 2 2", 2.0)), encoding="utf-8")
    pattern = read_powder_xrdml(path)
    assert pattern.intensity_unit == "counts"
    np.testing.assert_array_equal(pattern.intensity, _RAW * 2)
    assert pattern.metadata["counting_time_s"] == "2;2"


@pytest.mark.parametrize("times", ["2 6 4", "2 6 4 0", "2 6 4 nan", ""])
def test_invalid_point_exposure_does_not_default_to_one_second(times: str, tmp_path: Path) -> None:
    path = tmp_path / "invalid.xrdml"
    path.write_text(_powder("counts", (times,)), encoding="utf-8")
    with pytest.raises(ValueError, match="countingTimes"):
        read_powder_xrdml(path)


def test_powder_import_refuses_to_treat_sample_rotation_as_detector_angle(tmp_path: Path) -> None:
    # An Omega rocking scan rotates the specimen. An Omega-only file supplies
    # no detector angle from which to compute scattering or lattice spacings.
    path = tmp_path / "rocking.xrdml"
    xml = _powder("counts", (1.0,)).replace('="2Theta"', '="Omega"')
    path.write_text(xml, encoding="utf-8")
    with pytest.raises(ValueError, match=r"2Theta.*Omega"):
        read_powder_xrdml(path)
