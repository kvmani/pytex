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


def _derivation(result: dict) -> list[dict]:
    return [stage for stage in result["stages"] if stage.get("section") == "derivation"]


@pytest.fixture(scope="module")
def cohen() -> dict:
    return REGISTRY.call("xrd.lattice_parameters", {})


class TestLatticeDerivation:
    def test_five_steps_each_typeset(self, cohen: dict) -> None:
        steps = _derivation(cohen)
        assert [step["title"].split(".")[0] for step in steps] == [
            f"Step {index}" for index in range(1, 6)
        ]
        for step in steps:
            assert step["equations"]
            for equation in step["equations"]:
                mm.validate(equation["math"])
                assert mm.to_latex(equation["math"])

    def test_the_rebuilt_system_reproduces_the_determined_cell(self, cohen: dict) -> None:
        cell = next(step for step in _derivation(cohen) if step["key"] == "derivation-cell")
        assert _metrics(cell)["a"] == pytest.approx(cohen["data"]["a"], rel=1e-12)
        system = next(step for step in _derivation(cohen) if step["key"] == "derivation-system")
        shown = _metrics(system)
        assert 1.0 / shown["a*²"] ** 0.5 == pytest.approx(cohen["data"]["a"], rel=1e-12)
        assert shown["D"] == pytest.approx(cohen["data"]["drift_coefficient"], rel=1e-9)

    def test_bragg_spacings_follow_from_the_fitted_positions(self, cohen: dict) -> None:
        import math

        bragg = next(step for step in _derivation(cohen) if step["key"] == "derivation-bragg")
        wavelength = cohen["inputs"]["wavelength_angstrom"]
        for row in bragg["table"]["rows"]:
            expected = wavelength / (2.0 * math.sin(math.radians(0.5 * row["two_theta"])))
            assert row["d"] == pytest.approx(expected, rel=1e-12)

    def test_the_worked_reflection_is_named_as_the_table_names_it(self, cohen: dict) -> None:
        bragg = next(step for step in _derivation(cohen) if step["key"] == "derivation-bragg")
        latex = " ".join(mm.to_latex(eq["math"]) for eq in bragg["equations"])
        assert "(400)" in latex.replace(" ", "")

    @pytest.mark.parametrize(
        "request_",
        [
            {"method": "average", "extrapolation": "none"},
            {"extrapolation": "cot_theta"},
            {"phase": {"builtin": "ti_hcp"}},
        ],
    )
    def test_other_methods_and_systems_reproduce_their_cell(self, request_: dict) -> None:
        result = REGISTRY.call("xrd.lattice_parameters", request_)
        cell = next(step for step in _derivation(result) if step["key"] == "derivation-cell")
        assert _metrics(cell)["a"] == pytest.approx(result["data"]["a"], rel=1e-9)
        if "c" in _metrics(cell):
            assert _metrics(cell)["c"] == pytest.approx(result["data"]["c"], rel=1e-9)


class TestReaderText:
    def test_exponent_notation_is_written_as_a_power_of_ten(self) -> None:
        from pytex.app.results import reader_text

        assert reader_text("precision 4.3e-06") == "precision 4.3 × 10⁻⁶"
        assert reader_text("shift +2.841e-03 relative") == "shift +2.841 × 10⁻³ relative"
        assert reader_text("1e-05") == "10⁻⁵"
        assert reader_text("6.0e+23") == "6.0 × 10²³"

    def test_colours_identifiers_and_plain_numbers_are_left_alone(self) -> None:
        from pytex.app.results import reader_text

        for text in ("#2e8b57", "scan_1e5x", "a = 3.5339 Å", "doi:10.1016/0001-6160(53)90006-6"):
            assert reader_text(text) == text

    def test_a_result_summary_is_serialized_for_a_reader(self) -> None:
        from pytex.app.results import AppResult

        payload = AppResult(title="T", summary="relative precision 4.3e-06").to_json()
        assert payload["summary"] == "relative precision 4.3 × 10⁻⁶"

    def test_the_lattice_summary_has_no_exponent_literals(self, cohen: dict) -> None:
        assert not re.search(r"\d[eE][-+]?\d", cohen["summary"])


@pytest.fixture(scope="module")
def stress() -> dict:
    return REGISTRY.call("xrd.residual_stress", {})


class TestStressDerivation:
    def test_four_steps_right_after_the_result(self, stress: dict) -> None:
        sections = [stage.get("section") for stage in stress["stages"]]
        first = sections.index("derivation")
        assert all(section == "result" for section in sections[:first])
        steps = _derivation(stress)
        assert [step["title"].split(".")[0] for step in steps] == [
            f"Step {index}" for index in range(1, 5)
        ]
        assert all(step["explanation"] for step in steps)

    def test_sigma_phi_is_the_slope_over_d0_half_s2(self, stress: dict) -> None:
        lines = next(step for step in _derivation(stress) if step["key"] == "derivation-lines")
        half_s2 = _metrics(
            next(step for step in _derivation(stress) if step["key"] == "derivation-model")
        )["½S₂"]
        d0 = stress["data"]["d0_angstrom"]
        for row in lines["table"]["rows"]:
            assert row["sigma_phi"] == pytest.approx(row["slope"] / (d0 * half_s2 * 1e-6), rel=1e-9)

    def test_principal_stresses_agree_with_the_tensor_fit(self, stress: dict) -> None:
        tensor = next(step for step in _derivation(stress) if step["key"] == "derivation-tensor")
        shown = _metrics(tensor)
        principal = {h["label"]: h["value"] for h in stress["highlights"]}
        high, low = (
            float(part.split("±")[0].replace("−", "-"))
            for part in principal["In-plane principal stresses σI, σII"].split(",")
        )
        assert shown["σI"] == pytest.approx(high, abs=0.06)
        assert shown["σII"] == pytest.approx(low, abs=0.06)


def test_a_built_up_fraction_in_a_registered_symbol_parses() -> None:
    node = mm.symbol("dec_half_s2")
    assert node["tag"] == "mrow"
    assert node["children"][0]["tag"] == "mfrac"
    assert mm.to_latex(node).startswith(r"\frac{1}{2}")


class TestTemIndexingDerivation:
    @pytest.fixture(scope="class")
    def solved(self) -> dict:
        gallery = REGISTRY.call("tem.gallery_pattern", {})
        calibration = gallery["data"]["calibration"]
        return REGISTRY.call(
            "tem.solve_pattern",
            {
                "phase": calibration["phase"],
                "picks": gallery["data"]["suggested_picks"],
                "units": "px",
                "camera_constant_mm_angstrom": calibration["camera_constant_mm_angstrom"],
                "pixel_size_mm": calibration["pixel_size_mm"],
            },
        )

    def test_four_typeset_steps(self, solved: dict) -> None:
        steps = _derivation(solved)
        assert [step["key"] for step in steps] == [
            "derivation-calibration",
            "derivation-seed-pair",
            "derivation-zone",
            "derivation-all-spots",
        ]
        for step in steps:
            for equation in step["equations"]:
                mm.validate(equation["math"])
                assert mm.to_latex(equation["math"])

    def test_spacings_agree_with_the_solution_table(self, solved: dict) -> None:
        shown = {row["spot"]: row["d"] for row in _derivation(solved)[0]["table"]["rows"]}
        for row in solved["table"]["rows"]:
            assert shown[row["spot"]] == pytest.approx(row["d_observed"], rel=1e-9)

    def test_predicted_ratio_and_angle_of_the_seed_pair(self, solved: dict) -> None:
        # Aluminium [001]: the default seeds are (200) and (420).
        shown = _metrics(_derivation(solved)[1])
        assert shown["Predicted ratio"] == pytest.approx(5**0.5, rel=1e-9)
        assert shown["Predicted angle"] == pytest.approx(26.565051177, abs=1e-6)
        assert shown["Measured ratio"] == pytest.approx(shown["Predicted ratio"], rel=0.02)

    def test_every_spot_is_an_integer_sum_of_the_seed_pair(self, solved: dict) -> None:
        rows = _derivation(solved)[3]["table"]["rows"]
        assert len(rows) == len(solved["table"]["rows"])
        assert all(isinstance(row["m"], int) and isinstance(row["n"], int) for row in rows)
