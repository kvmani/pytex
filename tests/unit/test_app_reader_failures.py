"""Which failures are the input's fault, and which are PyTex's (quality program Q6.3).

The upload services turn a file that cannot be read into an `InvalidInputError`
beside the control that took it, with the reader's reason. They used to catch
every exception to do that, so a defect inside a reader (an `AttributeError`, a
`NameError`) was also reported to the user as a problem with their file. Now
only the exceptions a reader raises for a malformed file, collected in
`pytex.app.uploads.READER_FAILURES`, become input errors; anything else reaches
the server's defect handler, which logs it and says it is a defect in PyTex.

The same distinction is drawn for the feedback relay, which runs after a note
is stored and so must never fail the request, and for element lookups.
"""

from __future__ import annotations

import base64
import bz2
from typing import Any

import pytest

from pytex.app import REGISTRY
from pytex.app.errors import InvalidInputError
from pytex.app.uploads import READER_FAILURES


def _pole_figure_request(item: dict[str, Any]) -> dict[str, Any]:
    return {"files": {"items": [item]}, "phase": {"builtin": "ni_fcc"}}


@pytest.mark.parametrize(
    "item",
    [
        # Malformed XML: the parser's ParseError.
        {"name": "cut.xrdml", "text": "<xrdMeasurements><xrdMeasurement"},
        # Well-formed XML without the measurement: the reader's ValueError.
        {"name": "empty.xrdml", "text": "<xrdMeasurements/>"},
        # Not text at all.
        {"name": "binary.xrdml", "data_base64": base64.b64encode(b"\xff\xfe\x00\x81").decode()},
    ],
    ids=["truncated-xml", "no-measurement", "not-text"],
)
def test_a_malformed_pole_figure_file_is_refused_beside_its_control(item: dict[str, Any]) -> None:
    with pytest.raises(InvalidInputError) as raised:
        REGISTRY.call("texture.measured_pole_figures", _pole_figure_request(item))
    assert raised.value.details["field"] == "files"
    assert "could not be read" in str(raised.value)


def test_a_malformed_powder_scan_is_refused_beside_its_control() -> None:
    from pytex.app.services.kearns_sections import _read_pattern

    with pytest.raises(InvalidInputError) as raised:
        _read_pattern(
            {"name": "scan.xy", "text": "two theta, intensity\nnot, numbers\n"},
            field="scan",
            radiation=None,
        )
    assert raised.value.details["field"] == "scan"


def test_a_corrupt_compressed_file_is_a_reader_failure(tmp_path: Any) -> None:
    from pytex.adapters.xrdml import read_xrdml_pole_figure

    corrupt = tmp_path / "scan.xrdml.bz2"
    corrupt.write_bytes(b"BZh9 this is not a bzip2 stream")
    truncated = tmp_path / "cut.xrdml.bz2"
    truncated.write_bytes(bz2.compress(b"<xrdMeasurements>" * 64)[:40])
    for path in (corrupt, truncated):
        with pytest.raises(READER_FAILURES):
            read_xrdml_pole_figure(path)


def test_a_defect_inside_a_reader_is_not_blamed_on_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pytex.adapters.xrdml as xrdml

    def broken_reader(path: Any) -> Any:
        raise AttributeError("'NoneType' object has no attribute 'text'")

    # The service imports the reader when it runs, so the module attribute is
    # the one to replace.
    monkeypatch.setattr(xrdml, "read_xrdml_pole_figure", broken_reader)
    with pytest.raises(AttributeError):
        REGISTRY.call(
            "texture.measured_pole_figures",
            _pole_figure_request({"name": "scan.xrdml", "text": "<xrdMeasurements/>"}),
        )


def test_the_reader_failures_are_the_file_faults_and_nothing_wider() -> None:
    from xml.etree.ElementTree import ParseError

    for expected in (OSError, EOFError, ValueError, KeyError, IndexError, TypeError, ParseError):
        assert issubclass(expected, READER_FAILURES)
    for defect in (AttributeError, NameError, AssertionError, ZeroDivisionError, RuntimeError):
        assert not issubclass(defect, READER_FAILURES)


def test_a_relay_defect_after_the_note_is_stored_is_logged_as_a_defect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Delivery runs after the note is stored, so even a defect in it must not
    # fail the request; it is logged with its traceback rather than as a relay
    # warning, and the submitter is told the note is safe.
    import logging
    import smtplib

    from pytex.app.config import FeedbackConfig, RelayConfig
    from pytex.app.feedback import normalise_submission, relay_feedback

    def broken(*_: object, **__: object) -> None:
        raise AttributeError("a defect, not an unreachable relay")

    monkeypatch.setattr(smtplib, "SMTP", broken)
    relay = RelayConfig(enabled=True, host="relay.invalid", recipients=("a@b.invalid",))
    submission = normalise_submission({"message": "hi"}, config=FeedbackConfig())
    with caplog.at_level(logging.WARNING, logger="pytex"):
        delivered, detail = relay_feedback(submission, relay=relay)
    assert delivered is False
    assert "filed locally" in detail and "defect" in detail
    assert "relay.invalid" not in detail
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert errors and errors[0].exc_info is not None


def test_an_authentication_refusal_is_an_ordinary_relay_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import smtplib

    from pytex.app.config import FeedbackConfig, RelayConfig
    from pytex.app.feedback import normalise_submission, relay_feedback

    def refuse(*_: object, **__: object) -> None:
        raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    monkeypatch.setattr(smtplib, "SMTP", refuse)
    relay = RelayConfig(enabled=True, host="relay.invalid", recipients=("a@b.invalid",))
    submission = normalise_submission({"message": "hi"}, config=FeedbackConfig())
    with caplog.at_level(logging.WARNING, logger="pytex"):
        delivered, detail = relay_feedback(submission, relay=relay)
    assert delivered is False
    assert detail == "The e-mail relay could not be reached, so the note was filed locally."
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_an_unknown_element_has_no_atomic_number() -> None:
    from pytex.core._chemistry import atomic_number

    with pytest.raises(ValueError, match="No atomic number"):
        atomic_number("Xx")
