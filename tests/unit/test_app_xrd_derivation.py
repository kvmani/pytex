# ruff: noqa: RUF001
"""The XRD derivations: every displayed number is the analysis's own.

A derivation is only worth reading if a reader who redoes it by hand gets the
number the result quotes. These tests hold each step's displayed quantities to
the analysis payload, check that the equations are typeset in both printed
forms, and that no programmer notation (``2.9e-05``, ``+ -0.002``) reaches the
page.
"""

from __future__ import annotations

import json
import re

import pytest

from pytex.app import REGISTRY
from pytex.app import derivation as dv
from pytex.app import mathml as mm


def _metrics(stage: dict) -> dict[str, object]:
    return {metric["label"]: metric["value"] for metric in stage.get("metrics", [])}


@pytest.fixture(scope="module")
def size_strain() -> dict:
    return REGISTRY.call("xrd.size_strain", {})


class TestSizeStrainDerivation:
    def test_six_numbered_steps_in_the_derivation_section(self, size_strain: dict) -> None:
        stages = size_strain["stages"]
        assert [stage["title"].split(".")[0] for stage in stages] == [
            f"Step {index}" for index in range(1, 7)
        ]
        assert all(stage["section"] == "derivation" for stage in stages)
        assert all(stage["equations"] for stage in stages)

    def test_equations_are_numbered_once_in_order(self, size_strain: dict) -> None:
        tags = [eq["tag"] for stage in size_strain["stages"] for eq in stage["equations"]]
        assert tags == [str(index) for index in range(1, len(tags) + 1)]

    def test_every_equation_has_a_latex_form(self, size_strain: dict) -> None:
        for stage in size_strain["stages"]:
            for equation in stage["equations"]:
                mm.validate(equation["math"])
                assert mm.to_latex(equation["math"])

    def test_the_caglioti_coefficients_are_the_fitted_ones(self, size_strain: dict) -> None:
        shown = _metrics(size_strain["stages"][0])
        data = size_strain["data"]
        assert shown["U"] == pytest.approx(data["caglioti_u"], rel=1e-12)
        assert shown["V"] == pytest.approx(data["caglioti_v"], rel=1e-12)
        assert shown["W"] == pytest.approx(data["caglioti_w"], rel=1e-12)

    def test_the_recomputed_line_reproduces_the_fit(self, size_strain: dict) -> None:
        shown = _metrics(size_strain["stages"][3])
        data = size_strain["data"]
        slope = next(value for label, value in shown.items() if label.startswith("Slope"))
        intercept = next(value for label, value in shown.items() if label.startswith("Intercept"))
        assert slope == pytest.approx(data["slope"], rel=1e-9)
        assert intercept == pytest.approx(data["intercept"], rel=1e-9)

    def test_the_size_is_k_lambda_over_the_intercept(self, size_strain: dict) -> None:
        shown = _metrics(size_strain["stages"][4])
        data = size_strain["data"]
        assert shown["Crystallite size D"] == pytest.approx(data["crystallite_size_nm"], rel=1e-12)
        expected = data["shape_factor"] * data["wavelength_angstrom"] / data["intercept"] / 10.0
        assert shown["Crystallite size D"] == pytest.approx(expected, rel=1e-12)
        assert shown["Microstrain ε"] == pytest.approx(data["microstrain"], rel=1e-12)

    def test_the_deconvolution_table_follows_the_gaussian_rule(self, size_strain: dict) -> None:
        for row in size_strain["stages"][1]["table"]["rows"]:
            assert row["sample_deg"] ** 2 == pytest.approx(
                row["measured"] ** 2 - row["instrument"] ** 2, rel=1e-9
            )

    def test_no_programmer_notation_reaches_the_page(self, size_strain: dict) -> None:
        text = json.dumps(
            [
                [stage["summary"], *(eq.get("lead") or "" for eq in stage["equations"])]
                for stage in size_strain["stages"]
            ],
            ensure_ascii=False,
        )
        assert not re.search(r"\d[eE][-+]?\d", text)
        assert "+ -" not in text
        assert "+ -" not in size_strain["summary"]

    @pytest.mark.parametrize("mode", ["lorentzian", "pseudo_voigt"])
    def test_every_deconvolution_mode_has_a_derivation(self, mode: str) -> None:
        result = REGISTRY.call("xrd.size_strain", {"mode": mode})
        assert len(result["stages"]) == 6
        size = _metrics(result["stages"][4])["Crystallite size D"]
        assert size == pytest.approx(result["data"]["crystallite_size_nm"], rel=1e-12)


class TestNumbers:
    def test_a_small_number_is_written_as_a_power_of_ten(self) -> None:
        assert mm.to_latex(dv.sig(6.8368e-5)) == r"6.8368 \times {10}^{- 5}"

    def test_a_mantissa_rounded_to_ten_carries_into_the_exponent(self) -> None:
        assert mm.to_latex(dv.sig(9.99999e-6, 3)) == r"1.00 \times {10}^{- 5}"

    def test_an_ordinary_number_keeps_its_significant_figures(self) -> None:
        assert mm.to_latex(dv.sig(0.00351193, 4)) == "0.003512"
        assert mm.to_latex(dv.sig(-1.5406, 5)) == "-1.5406"

    def test_a_negative_term_takes_the_minus_as_its_operator(self) -> None:
        sign, value = dv.term(-0.5, 2)
        assert sign == "−"
        assert value == mm.mn("0.50")

    def test_a_degree_follows_its_number_without_a_space(self) -> None:
        node = dv.degrees(30.0, 3)
        assert [child["tag"] for child in node["children"]] == ["mn", "mo"]

    def test_a_unit_is_upright_after_a_thin_space(self) -> None:
        node = dv.quantity(25.0, "nm", 3)
        assert node["children"][1]["tag"] == "mspace"
        assert node["children"][2] == mm.mi("nm", font="upright")

    def test_a_tall_matrix_is_elided_and_still_numeric(self) -> None:
        node = dv.column_matrix([[float(i), 1.0] for i in range(10)], head=3, tail=2)
        table = node["children"][1]
        assert len(table["children"]) == 6
        assert mm.is_numeric_table(table)
        assert "math-symbolic" not in mm.to_markup(mm.equation(node))

    def test_equations_are_numbered_across_stages(self) -> None:
        equations = dv.Equations()
        assert equations.add(mm.mi("x")) == "1"
        first = dv.stage("a", "A", "a", equations)
        assert equations.add(mm.mi("y")) == "2"
        second = dv.stage("b", "B", "b", equations)
        assert [eq.tag for eq in first.equations] == ["1"]
        assert [eq.tag for eq in second.equations] == ["2"]
        assert first.section == "derivation"
