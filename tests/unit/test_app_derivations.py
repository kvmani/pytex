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


class TestPoleFigure:
    @pytest.fixture(scope="class")
    def figure(self) -> dict:
        return REGISTRY.call("texture.pole_figure", {})

    def test_four_typeset_steps(self, figure: dict) -> None:
        steps = _derivation(figure)
        assert [step["key"] for step in steps] == [
            "derivation-poles",
            "derivation-kernel",
            "derivation-normalization",
            "derivation-projection",
        ]
        _typeset(steps)

    def test_normalization_matches_the_figure(self, figure: dict) -> None:
        shown = {
            metric["label"]: metric["value"]
            for metric in next(
                step for step in _derivation(figure) if step["key"] == "derivation-normalization"
            )["metrics"]
        }
        assert shown["Area-weighted mean"] == pytest.approx(figure["data"]["mean_mrd"], rel=1e-12)
        assert shown["Maximum"] == pytest.approx(figure["data"]["max_mrd"], rel=1e-12)

    def test_the_kernel_exponent_halves_the_kernel_at_the_halfwidth(self) -> None:
        import math
        import re

        figure = REGISTRY.call("texture.pole_figure", {"halfwidth_deg": 12.0})
        kernel = next(step for step in _derivation(figure) if step["key"] == "derivation-kernel")
        exponent = float(re.search(r"p = ([0-9.]+)", kernel["summary"]).group(1))
        assert math.cos(math.radians(6.0)) ** exponent == pytest.approx(0.5, rel=2e-3)


class TestOdfSections:
    def test_the_kernel_sum_reproduces_the_section_peak(self) -> None:
        result = REGISTRY.call("texture.odf_sections", {})
        steps = _derivation(result)
        assert [step["key"] for step in steps] == [
            "derivation-point",
            "derivation-distance",
            "derivation-sum",
            "derivation-mrd",
        ]
        _typeset(steps)
        shown = {metric["label"]: metric["value"] for metric in steps[-1]["metrics"]}
        assert shown["|G|"] == 24.0
        assert shown["Peak"] == pytest.approx(result["data"]["max_mrd"], rel=1e-9)
        assert shown["f(g)"] / shown["|G|"] == pytest.approx(shown["Peak"], rel=1e-12)

    def test_the_section_columns_use_the_registered_angle_symbols(self) -> None:
        result = REGISTRY.call("texture.odf_sections", {})
        labels = [column["label"] for column in result["table"]["columns"][:3]]
        assert labels == ["φ₂", "φ₁", "Φ"]
