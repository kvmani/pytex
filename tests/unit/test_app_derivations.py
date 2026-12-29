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


_NOISY_PAIRS = (
    "30 40 10    167.9 58.0 1.2\n30 40 10    338.0 62.8 19.4\n30 40 10    91.5 111.9 190.1\n"
)


class TestOrFromGrains:
    def test_variants_are_numbered_against_the_named_relationship(self) -> None:
        # The default pairs are documented as Burgers variants 1, 5 and 9.
        result = REGISTRY.call("ebsd.or_from_grains", {})
        assert result["data"]["variant_count"] == 12
        assert [pair["variant"] for pair in result["data"]["pairs"]] == [1, 5, 9]

    @pytest.mark.parametrize("pairs", [None, _NOISY_PAIRS])
    def test_the_rebuilt_eigen_mean_is_the_fit(self, pairs: str | None) -> None:
        import re

        request = {} if pairs is None else {"pairs": pairs}
        result = REGISTRY.call("ebsd.or_from_grains", request)
        steps = _derivation(result)
        assert [step["key"] for step in steps] == [
            "derivation-measured",
            "derivation-average",
            "derivation-residuals",
            "derivation-naming",
        ]
        _typeset(steps)
        note = next(
            eq["note"] for eq in steps[1]["equations"] if "fixed point" in (eq.get("note") or "")
        )
        match = re.search(r"is ([0-9.]+)(?: \u00d7 10⁻(\d+))?°", note)
        assert match is not None
        reproduction = float(match.group(1)) * (10.0 ** -int(match.group(2) or 0))
        assert reproduction < 1e-3
        shown = [row["residual"] for row in steps[2]["table"]["rows"]]
        reported = [pair["residual_deg"] for pair in result["data"]["pairs"]]
        assert shown == pytest.approx(reported, abs=1e-6)


def test_a_fitted_relationship_keeps_the_literature_variant_count() -> None:
    """Burgers fitted a few 1e-5 degrees off its ideal still has 12 variants, not 24."""

    from pytex.app.phases import phase_from_request
    from pytex.app.services.calculator import resolve_relationship
    from pytex.core.orientation import Rotation
    from pytex.core.transformation import OrientationRelationship

    _, parent = phase_from_request({"builtin": "zr_bcc_beta"})
    _, child = phase_from_request({"builtin": "zr_hcp"})
    ideal = resolve_relationship({}, parent, child, name="burgers")
    tilt = Rotation.from_axis_angle(np.array([1.0, 2.0, 3.0]), np.deg2rad(5e-5)).as_matrix()
    nudged = OrientationRelationship(
        name="burgers_fitted",
        parent_phase=parent,
        child_phase=child,
        parent_to_child_rotation=Rotation.from_matrix(
            tilt @ ideal.parent_to_child_rotation.as_matrix()
        ),
    )
    assert len(ideal.generate_variants()) == 12
    assert len(nudged.generate_variants()) == 12


class TestCbedThickness:
    def test_the_line_reproduces_the_reported_thickness(self) -> None:
        result = REGISTRY.call("cbed.thickness_from_fringes", {"s3": 0.0172})
        steps = _derivation(result)
        assert [step["key"] for step in steps] == [
            "derivation-condition",
            "derivation-points",
            "derivation-line",
            "derivation-orders",
        ]
        _typeset(steps)
        shown = {metric["label"]: metric["value"] for metric in steps[2]["metrics"]}
        assert shown["Foil thickness t"] == pytest.approx(
            result["data"]["thickness_angstrom"], rel=1e-12
        )
        assert shown["Extinction distance ξ_g"] == pytest.approx(
            result["data"]["extinction_distance_angstrom"], rel=1e-12
        )

    def test_two_minima_are_flagged_as_unable_to_fix_the_order(self) -> None:
        result = REGISTRY.call("cbed.thickness_from_fringes", {})
        orders = _derivation(result)[-1]
        assert orders["status"] == "warning"
        assert any("third minimum" in warning for warning in result["warnings"])
        physical = [row for row in orders["table"]["rows"] if row["thickness"] is not None]
        assert len(physical) > 1
        assert all(row["r_squared"] == pytest.approx(1.0) for row in physical)

    def test_a_stated_order_is_not_second_guessed(self) -> None:
        result = REGISTRY.call("cbed.thickness_from_fringes", {"first_order": 2})
        assert not result.get("warnings")


class TestCtf:
    def test_the_derived_resolutions_are_the_reported_ones(self) -> None:
        result = REGISTRY.call("tem.ctf_calculator", {})
        steps = _derivation(result)
        assert [step["key"] for step in steps] == [
            "derivation-wavelength",
            "derivation-chi",
            "derivation-envelopes",
            "derivation-resolution",
        ]
        _typeset(steps)
        shown = {metric["label"]: metric["value"] for metric in steps[-1]["metrics"]}
        assert shown["Point resolution"] == pytest.approx(
            result["data"]["point_resolution_angstrom"], rel=1e-12
        )
        assert shown["Information limit"] == pytest.approx(
            result["data"]["information_limit_angstrom"], rel=1e-12
        )

    def test_the_first_zero_is_a_whole_multiple_of_pi(self) -> None:
        import math

        from pytex.app.services._hrem_specimen import _aberrations_from_request
        from pytex.diffraction.hrem import DoubleCorrectionMode

        result = REGISTRY.call("tem.ctf_calculator", {})
        aberrations = _aberrations_from_request(
            {"focal_spread_angstrom": 10.0},
            200.0,
            -30.0,
            0.0,
            DoubleCorrectionMode.DOUBLE_CORRECTED,
        )
        q1 = 1.0 / result["data"]["point_resolution_angstrom"]
        chi = float(aberrations.wave_aberration(np.array([q1]))[0])
        assert chi / math.pi == pytest.approx(round(chi / math.pi), abs=0.01)

    @pytest.mark.parametrize(
        ("request_", "warned"),
        [
            ({}, False),
            ({"mode": "uncorrected"}, True),
            ({"mode": "uncorrected", "cs_um": 1200.0, "defocus_angstrom": -600.0}, False),
            ({"mode": "ncsi"}, True),
            ({"mode": "cs_corrected", "cs_um": 1200.0}, True),
        ],
    )
    def test_a_mode_and_cs_that_disagree_are_flagged(self, request_: dict, warned: bool) -> None:
        result = REGISTRY.call("tem.ctf_calculator", request_)
        assert bool(result.get("warnings")) is warned
