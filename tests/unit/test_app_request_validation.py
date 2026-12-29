"""Workbench refusals and output paths that no other test reaches.

A phase payload's sites must be a list, and a built-in phase accepts only the fields it can
change, sites included. The mathtext subset writes literal braces and a bare asterisk as
non-stretching operators, and a hyphen as a true minus. An HTML report whose stages carry no
section groups them under one heading, and one with a few unsectioned stages adds them after the
sections. The three-section Kearns operation refuses measured random intensities without a
random standard.
"""

from __future__ import annotations

from typing import Any

import pytest

from pytex.app.errors import InvalidInputError
from pytex.app.export import result_to_html
from pytex.app.mathml import from_mathtext, to_markup
from pytex.app.phases import PhaseSpec
from tests.unit.test_app_kearns import run as run_kearns

# -- phase payloads ------------------------------------------------------------------------


def test_the_sites_of_a_phase_payload_must_be_a_list() -> None:
    with pytest.raises(InvalidInputError, match="Atomic sites must be a list") as caught:
        PhaseSpec.from_json({"builtin": "ni_fcc", "sites": "Ni 0 0 0"})
    assert caught.value.details["field"] == "phase.sites"


def test_a_builtin_phase_refuses_a_field_it_cannot_change() -> None:
    with pytest.raises(InvalidInputError, match=r"Unknown phase field\(s\): colour") as caught:
        PhaseSpec.from_json({"builtin": "ni_fcc", "colour": "red"})
    assert caught.value.details["field"] == "phase"
    assert caught.value.hint is not None
    assert "sites" in caught.value.hint


def test_the_sites_of_a_payload_replace_those_of_the_builtin_phase() -> None:
    spec = PhaseSpec.from_json(
        {"builtin": "ni_fcc", "sites": [{"species": "Cu", "x": 0, "y": 0, "z": 0}]}
    )
    assert [site.species for site in spec.sites or ()] == ["Cu"]


# -- mathtext ------------------------------------------------------------------------------


def test_literal_braces_do_not_stretch() -> None:
    markup = to_markup(from_mathtext(r"$\{h k l\}$"))
    assert markup.startswith('<mrow><mo stretchy="false">{</mo>')
    assert markup.endswith('<mo stretchy="false">}</mo></mrow>')


def test_a_bare_asterisk_is_an_operator() -> None:
    assert to_markup(from_mathtext("$a*b$")) == "<mrow><mi>a</mi><mo>*</mo><mi>b</mi></mrow>"


def test_a_hyphen_is_a_true_minus() -> None:
    assert to_markup(from_mathtext("$a-b$")) == "<mrow><mi>a</mi><mo>\u2212</mo><mi>b</mi></mrow>"


# -- HTML report stages --------------------------------------------------------------------


def _report(stages: list[dict[str, Any]]) -> str:
    return result_to_html({"title": "T", "summary": "S", "stages": stages}).decode("utf-8")


def test_unsectioned_stages_are_grouped_under_one_heading() -> None:
    text = _report([{"key": "one", "title": "Stage one", "summary": "first"}])
    assert "<h2>How the result was reached</h2>" in text
    assert text.index("How the result was reached") < text.index("Stage one")


def test_unsectioned_stages_follow_the_sections() -> None:
    text = _report(
        [
            {"key": "one", "title": "Stage one", "summary": "first", "section": "evidence"},
            {"key": "two", "title": "Stage two", "summary": "second"},
        ]
    )
    assert "<h2>Further stages</h2>" in text
    assert text.index("Stage one") < text.index("Further stages") < text.index("Stage two")


# -- Kearns from three sections ------------------------------------------------------------


def test_measured_random_intensities_need_a_random_standard() -> None:
    with pytest.raises(InvalidInputError, match="no random standard scan is open") as caught:
        run_kearns("kearns.from_three_sections", random_source="measured")
    assert caught.value.details["field"] == "random_file"
