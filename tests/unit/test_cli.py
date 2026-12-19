from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytex.cli import build_parser


def test_cli_parser_includes_new_docs_validate_and_benchmark_commands() -> None:
    parser = build_parser()

    docs_args = parser.parse_args(["docs", "build"])
    assert callable(docs_args.func)
    assert docs_args.clean is False

    validate_repo_args = parser.parse_args(["validate", "repo"])
    assert callable(validate_repo_args.func)

    validate_manifest_args = parser.parse_args(["validate", "manifests"])
    assert callable(validate_manifest_args.func)

    benchmark_args = parser.parse_args(["benchmarks", "inventory"])
    assert callable(benchmark_args.func)


def test_cli_docs_build_supports_clean_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(["docs", "build", "--clean"])
    assert args.clean is True


def test_cli_hrem_ctf_accepts_residual_aberrations(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI reaches every non-round term and reports the azimuthal spread they cause."""
    parser = build_parser()
    args = parser.parse_args([
        "hrem",
        "ctf",
        "--voltage",
        "300",
        "--defocus",
        "-50",
        "--cs",
        "1.0",
        "--astigmatism",
        "20",
        "--astigmatism-angle",
        "30",
        "--coma",
        "5",
        "--trefoil",
        "8",
        "--c5",
        "0.5",
        "--azimuth",
        "30",
    ])
    assert args.astigmatism == 20.0
    assert args.astigmatism_angle == 30.0
    assert args.coma == 5.0
    assert args.trefoil == 8.0
    assert args.c5 == 0.5
    assert args.azimuth == 30.0

    assert args.func(args) == 0
    printed = capsys.readouterr().out
    assert "Cut azimuth: 30.0 deg" in printed
    assert "Point resolution over azimuth" in printed


def test_cli_hrem_ctf_stays_silent_about_azimuth_for_a_round_lens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    args = parser.parse_args(["hrem", "ctf", "--voltage", "200", "--defocus", "-50", "--cs", "1.0"])

    assert args.func(args) == 0
    printed = capsys.readouterr().out
    assert "Cut azimuth" not in printed


def test_cli_hrem_commands() -> None:
    parser = build_parser()

    ctf_args = parser.parse_args(["hrem", "ctf", "--voltage", "200", "--defocus", "-50"])
    assert callable(ctf_args.func)
    assert ctf_args.voltage == 200.0
    assert ctf_args.defocus == -50.0

    sim_args = parser.parse_args([
        "hrem",
        "simulate",
        "--phase",
        "ni_fcc",
        "--sample-type",
        "crystalline",
        "--voltage",
        "200",
        "--mode",
        "double_corrected",
    ])
    assert callable(sim_args.func)
    assert sim_args.phase == "ni_fcc"
    assert sim_args.sample_type == "crystalline"
    assert sim_args.voltage == 200.0
    assert sim_args.mode == "double_corrected"



def test_cli_hrem_simulate_runs_the_pytex_multislice(
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    parser = build_parser()
    output = tmp_path / "micrograph.json"
    args = parser.parse_args([
        "hrem", "simulate", "--phase", "ni_fcc", "--zone-axis", "1", "1", "0",
        "--thickness", "15", "--sampling", "0.25", "--slice-thickness", "1.25",
        "--output", str(output),
    ])
    assert args.engine == "multislice"
    assert args.zone_axis == [1, 1, 0]
    assert args.func(args) == 0
    printed = capsys.readouterr().out
    assert "Engine: multislice" in printed
    assert "[110] slab" in printed
    source = json.loads(output.read_text(encoding="utf-8"))["source"]
    assert source == {
        "kind": "phase_fixture",
        "phase_id": "ni_fcc",
        "sample_type": "crystalline",
        "zone_axis_uvw": [1, 1, 0],
        "requested_thickness_angstrom": 15.0,
    }


def test_manifest_cli_requires_real_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pytex import cli

    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path)
    parser = build_parser()

    def validate(*paths: Path) -> int:
        args = parser.parse_args(["validate", "manifests", *map(str, paths)])
        return args.func(args)

    assert validate() != 0
    assert "Supply manifest files" in capsys.readouterr().err
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    assert validate() != 0
    assert "No manifests found" in capsys.readouterr().err
    repo = Path(__file__).resolve().parents[2]
    valid = repo / "benchmarks/ebsd/foundation_benchmark_manifest.json"
    assert validate(valid) == 0
    assert validate(valid.parent) == 0
    assert validate(valid, folder) != 0
    invalid = folder / "invalid.json"
    for data in ("{", "{}", '{"schema_id":"pytex.benchmark_manifest"}'):
        invalid.write_text(data, encoding="utf-8")
        assert validate(valid, invalid) != 0
    assert "invalid.json" in capsys.readouterr().err
