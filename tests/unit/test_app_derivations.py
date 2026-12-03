"""Typeset derivations of the texture, EBSD and TEM analyses.

As for the XRD derivations (``test_app_xrd_derivation.py``): every number a
derivation shows must be the analysis's own, recomputed by the formula on the
page, and every equation must validate and have a LaTeX form.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex.app import REGISTRY
from pytex.app import mathml as mm


def _derivation(result: dict) -> list[dict]:
    return [stage for stage in result.get("stages", []) if stage.get("section") == "derivation"]


def _typeset(steps: list[dict]) -> None:
    for step in steps:
        assert step["equations"], step["key"]
        assert step["explanation"], step["key"]
        for equation in step["equations"]:
            mm.validate(equation["math"])
            assert mm.to_latex(equation["math"])


class TestKearns:
    def test_orientation_route_reads_f_off_the_orientation_tensor(self) -> None:
        result = REGISTRY.call("kearns.from_orientations", {})
        steps = _derivation(result)
        assert [step["key"] for step in steps] == [
            "derivation-definition",
            "derivation-route",
            "derivation-triad",
        ]
        _typeset(steps)
        tensor = np.asarray(result["data"]["orientation_tensor"])
        for index, entry in enumerate(result["data"]["directions"]):
            assert entry["f"] == pytest.approx(tensor[index, index], rel=1e-12)
        assert float(np.trace(tensor)) == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize("operation", ["kearns.from_tilt_profile", "kearns.from_diffractogram"])
    def test_quadrature_routes_sum_to_the_reported_f(self, operation: str) -> None:
        result = REGISTRY.call(operation, {})
        steps = _derivation(result)
        _typeset(steps)
        route = next(step for step in steps if step["key"] == "derivation-route")
        total = sum(row["contribution"] for row in route["table"]["rows"])
        assert total == pytest.approx(result["data"]["directions"][0]["f"], rel=1e-9)
        weights = sum(row["volume_fraction"] for row in route["table"]["rows"])
        assert weights == pytest.approx(1.0, rel=1e-12)
