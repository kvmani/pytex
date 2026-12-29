"""The refusals of the neighbour graph and of the kernel average that no other test reaches.

The neighbour graph takes a connectivity the map's grid allows (4 or 8 on a square grid), a
positive order and, when one is given, a positive finite search radius. The kernel average
takes a non-negative threshold, a known statistic and a segmentation of the same map.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.unit.test_ebsd_segmentation_properties import _map, _scene


def _square_map() -> Any:
    quaternions, rows, cols, phase = _scene(3, "m-3m")
    return _map(quaternions, rows, cols, phase)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"connectivity": 5}, r"connectivity must be 4, 6, or 8"),
        ({"connectivity": 6}, r"Rectangular CrystalMap topology requires connectivity=4 or 8"),
        ({"order": 0}, r"order must be strictly positive"),
        ({"max_distance": -1.0}, r"max_distance must be positive and finite"),
        ({"max_distance": np.inf}, r"max_distance must be positive and finite"),
    ],
)
def test_the_neighbor_graph_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _square_map().neighbor_graph(**changes)


def test_the_neighbor_graph_reports_the_connectivity_before_the_order() -> None:
    with pytest.raises(ValueError, match="connectivity must be 4, 6, or 8"):
        _square_map().neighbor_graph(connectivity=5, order=0)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"threshold_deg": -1.0}, r"threshold_deg must be non-negative when provided"),
        ({"statistic": "median"}, r"statistic must be either 'mean' or 'max'"),
    ],
)
def test_the_kernel_average_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _square_map().kernel_average_misorientation_deg(**changes)


def test_the_kernel_average_refuses_a_segmentation_of_another_map() -> None:
    crystal_map = _square_map()
    other = _square_map()
    segmentation = other.segment_grains(max_misorientation_deg=5.0)
    with pytest.raises(ValueError, match=r"segmentation\.crystal_map must be this CrystalMap"):
        crystal_map.kernel_average_misorientation_deg(segmentation=segmentation)


def test_the_kernel_average_reports_the_threshold_before_the_statistic() -> None:
    with pytest.raises(ValueError, match="threshold_deg"):
        _square_map().kernel_average_misorientation_deg(threshold_deg=-1.0, statistic="median")
