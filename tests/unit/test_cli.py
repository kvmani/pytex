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


# --- Q1.1: every subcommand run in-process through main(argv) ---

import runpy  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from pytex import __version__, cli  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway repository root, so inventory commands read planted files only."""

    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path)
    return tmp_path


def _plant(root: Path, *relative: str) -> None:
    for name in relative:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if name.endswith(".json") else "x", encoding="utf-8")


def test_info_reports_version_and_canonical_convention(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"PyTex {__version__}" in out
    assert "Canonical convention:" in out
    assert str(_REPO) in out


def test_docs_inventory_lists_notes_and_figures_but_not_the_index(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _plant(fake_repo, "docs/site/theory/index.md", "docs/site/theory/b_note.md",
           "docs/site/theory/a_note.md", "docs/figures/frame.svg")
    assert cli.main(["docs", "inventory"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Theory and algorithm notes:",
        f"  - {Path('docs/site/theory/a_note.md')}",
        f"  - {Path('docs/site/theory/b_note.md')}",
        "SVG figures:",
        f"  - {Path('docs/figures/frame.svg')}",
    ]


@pytest.mark.parametrize("returncode", [0, 2])
def test_docs_build_runs_sphinx_and_clean_empties_the_output(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    returncode: int,
) -> None:
    output = fake_repo / "docs" / "_build" / "html"
    _plant(fake_repo, "docs/_build/html/old/page.html", "docs/_build/html/index.html")
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs["cwd"] == fake_repo
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["docs", "build", "--clean"]) == returncode
    assert calls == [[sys.executable, "-m", "sphinx", "-b", "html",
                      str(fake_repo / "docs" / "site"), str(output)]]
    assert output.exists() and not any(output.iterdir())
    assert (str(output) in capsys.readouterr().out) is (returncode == 0)


def test_docs_build_without_clean_keeps_existing_output(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plant(fake_repo, "docs/_build/html/index.html")
    monkeypatch.setattr(
        cli.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0)
    )
    assert cli.main(["docs", "build"]) == 0
    assert (fake_repo / "docs/_build/html/index.html").exists()


def test_core_demo_prints_the_orientation_and_frame_transform(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["core", "demo"]) == 0
    out = capsys.readouterr().out
    for heading in ("Orientation matrix:", "Specimen frame:", "Sample frame:",
                    "Specimen-to-sample transform:"):
        assert heading in out


def test_validate_repo_returns_the_integrity_check_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["validate", "repo"]) == 3
    assert seen == [[sys.executable, "scripts/check_repo_integrity.py"]]


def test_validate_manifests_skips_the_fixture_audit_and_rejects_unknown_schemas(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    valid = _REPO / "benchmarks/ebsd/foundation_benchmark_manifest.json"
    folder = tmp_path / "manifests"
    folder.mkdir()
    (folder / "manifest.json").write_text(valid.read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "audit.json").write_text(
        json.dumps({"schema_id": "pytex.structure_import_fixture_audit"}), encoding="utf-8"
    )
    assert cli.main(["validate", "manifests", str(folder)]) == 0
    assert capsys.readouterr().out.splitlines() == [str(folder / "manifest.json")]

    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"schema_id": "pytex.not_a_manifest"}), encoding="utf-8")
    assert cli.main(["validate", "manifests", str(unknown)]) == 1
    assert "unsupported manifest schema_id 'pytex.not_a_manifest'" in capsys.readouterr().err


def test_validate_manifests_defaults_to_the_repository_benchmarks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["validate", "manifests"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert listed and all(line.startswith("benchmarks") for line in listed)


def test_benchmark_inventory_names_each_manifest_schema(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (fake_repo / "benchmarks" / "x").mkdir(parents=True)
    (fake_repo / "benchmarks" / "x" / "a.json").write_text(
        json.dumps({"schema_id": "pytex.benchmark_manifest"}), encoding="utf-8"
    )
    (fake_repo / "benchmarks" / "b.json").write_text("{}", encoding="utf-8")
    assert cli.main(["benchmarks", "inventory"]) == 0
    out = capsys.readouterr().out
    assert "[pytex.benchmark_manifest]" in out
    assert "b.json [unknown]" in out


def test_phase_and_contract_inventories(capsys: pytest.CaptureFixture[str]) -> None:
    from pytex.contracts import JSON_CONTRACT_SCHEMA_VERSION
    from pytex.core import list_phase_fixtures

    assert cli.main(["phases", "inventory"]) == 0
    out = capsys.readouterr().out
    fixtures = list_phase_fixtures()
    assert len(out.splitlines()) == len(fixtures)
    assert any(line.startswith("ni_fcc: ") for line in out.splitlines())

    assert cli.main(["contracts", "inventory"]) == 0
    out = capsys.readouterr().out
    assert f"JSON contract schema version: {JSON_CONTRACT_SCHEMA_VERSION}" in out
    assert "  - pytex.core.pattern_center" in out


def test_examples_inventory_lists_files_and_notebooks(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _plant(fake_repo, "examples/demo/run.py", "docs/site/tutorials/notebooks/intro.ipynb")
    (fake_repo / "examples" / "empty_dir").mkdir()
    assert cli.main(["examples", "inventory"]) == 0
    out = capsys.readouterr().out
    assert "run.py" in out and "intro.ipynb" in out
    assert "empty_dir" not in out


def test_hrem_ctf_report_appends_the_explanation(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["hrem", "ctf", "--mode", "conventional", "--cs", "1000",
                     "--defocus", "-600", "--report"]) == 0
    out = capsys.readouterr().out
    assert "Mode: uncorrected" in out
    assert "Cs: 1000.00 um (1.0000 mm)" in out
    assert "Explainable Diagnostics:" in out


def test_hrem_ctf_report_includes_the_azimuthal_band_for_a_non_round_lens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["hrem", "ctf", "--astigmatism", "20", "--report"]) == 0
    out = capsys.readouterr().out
    assert "transfer is not isotropic" in out
    assert out.count("Explainable Diagnostics:") == 1


@pytest.mark.parametrize("mode", ["conventional", "cs_corrected", "double_corrected", "ncsi"])
def test_every_correction_mode_choice_maps_to_its_own_mode(mode: str) -> None:
    from pytex.diffraction.hrem import DoubleCorrectionMode

    expected = {
        "conventional": DoubleCorrectionMode.UNCORRECTED,
        "cs_corrected": DoubleCorrectionMode.CS_CORRECTED,
        "double_corrected": DoubleCorrectionMode.DOUBLE_CORRECTED,
        "ncsi": DoubleCorrectionMode.NCSI,
    }[mode]
    assert cli._correction_mode(mode) is expected


def test_hrem_simulate_amorphous_sample_writes_a_png_with_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from PIL import Image

    output = tmp_path / "amorphous.png"
    assert cli.main(["hrem", "simulate", "--sample-type", "amorphous",
                     "--sampling", "0.5", "--slice-thickness", "2.5", "--mode", "conventional",
                     "--output", str(output), "--report"]) == 0
    out = capsys.readouterr().out
    assert "Wrote micrograph image" in out
    assert "Delta_f = -500.0 A" in out  # conventional default defocus
    with Image.open(output) as image:
        metadata = json.loads(image.info["PyTex"])
    assert metadata["source"] == {"kind": "generated", "sample_type": "amorphous",
                                  "species": "C", "seed": 42}
    assert metadata["mode"] == "uncorrected"


def test_hrem_simulate_reads_an_xyz_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    xyz = tmp_path / "pair.xyz"
    xyz.write_text(
        '2\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3\n'
        "Au 2.0 4.0 4.0\nAu 6.0 4.0 4.0\n",
        encoding="utf-8",
    )
    output = tmp_path / "pair.json"
    assert cli.main(["hrem", "simulate", "--phase", str(xyz), "--sampling", "0.5",
                     "--slice-thickness", "2.0", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["source"] == {"kind": "xyz", "path": str(xyz.resolve())}
    assert payload["natoms"] == 2
    assert "Sample:" in capsys.readouterr().out


@pytest.mark.parametrize("sample_type", ["vacancy", "dislocation"])
def test_hrem_simulate_defected_crystals(
    sample_type: str, tmp_path: Path
) -> None:
    output = tmp_path / f"{sample_type}.json"
    assert cli.main(["hrem", "simulate", "--phase", "ni_fcc", "--sample-type", sample_type,
                     "--sampling", "0.5", "--slice-thickness", "2.0",
                     "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["source"]["sample_type"] == sample_type
    assert payload["natoms"] > 0


def test_main_without_arguments_reads_the_process_arguments(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["pytex", "contracts", "inventory"])
    for script in (cli.__file__, str(Path(cli.__file__).with_name("__main__.py"))):
        with pytest.raises(SystemExit) as raised:
            runpy.run_path(script, run_name="__main__")
        assert raised.value.code == 0
        assert "JSON contract schema version" in capsys.readouterr().out


def test_main_tolerates_a_stdout_that_cannot_be_reconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stubborn:
        def reconfigure(self, **_: object) -> None:
            raise ValueError("cannot reconfigure a detached stream")

        def write(self, text: str) -> int:
            return len(text)

        def flush(self) -> None:
            return None

    monkeypatch.setattr(sys, "stdout", Stubborn())
    assert cli.main(["contracts", "inventory"]) == 0


def test_an_unknown_command_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(["no-such-command"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
