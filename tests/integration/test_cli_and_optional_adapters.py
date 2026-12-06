from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from pytex import (
    FrameDomain,
    Handedness,
    MillerDirection,
    MillerPlane,
    Phase,
    RadiationSpec,
    ReferenceFrame,
    Rotation,
    from_orix_miller,
    from_orix_rotation,
    generate_powder_reflections,
    get_phase_fixture,
    to_orix_miller_direction,
    to_orix_miller_plane,
    to_orix_rotation,
)
from pytex._version import __version__
from pytex.app import REGISTRY
from pytex.app.phases import phase_from_request

NACL_CIF = """
data_NaCl
_symmetry_space_group_name_H-M 'F m -3 m'
_cell_length_a 5.6402
_cell_length_b 5.6402
_cell_length_c 5.6402
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_Int_Tables_number 225
loop_
  _atom_site_label
  _atom_site_type_symbol
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  Na Na 0.0 0.0 0.0
  Cl Cl 0.5 0.5 0.5
"""

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
DIFFRACTION_FIXTURE_ROOT = REPO_ROOT / "fixtures" / "diffraction"


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    paths = [str(SRC_ROOT), str(REPO_ROOT)]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


@pytest.mark.parametrize("suffix", [".json", ".png"])
def test_hrem_cli_export_retains_rectangular_grid_and_source(tmp_path: Path, suffix: str) -> None:
    from PIL import Image

    sample = tmp_path / "orthorhombic.xyz"
    sample.write_text(
        '2\nLattice="8 0 0 0 10 0 0 0 6" Properties=species:S:1:pos:R:3\n'
        "Si 1 2 1\nSi 4 6 3\n",
        encoding="utf-8",
    )
    output = tmp_path / f"micrograph{suffix}"
    completed = subprocess.run(
        [
            sys.executable, "-m", "pytex", "hrem", "simulate",
            "--phase", str(sample), "--sampling", "0.5", "--output", str(output),
        ],
        cwd=tmp_path, env=_subprocess_env(), capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    if suffix == ".png":
        with Image.open(output) as image:
            assert image.size == (16, 20)
            payload = json.loads(image.info["PyTex"])
    else:
        payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["image_shape_yx"] == [20, 16]
    assert payload["extent_angstrom_xy"] == [8.0, 10.0]
    assert payload["sampling_angstrom_xy"] == [0.5, 0.5]
    assert payload["cell_angstrom"] == [[8, 0, 0], [0, 10, 0], [0, 0, 6]]
    assert payload["source"] == {"kind": "xyz", "path": str(sample)}
    assert payload["engine"] == "multislice"
    assert payload["pytex_version"] == __version__


def test_cif_focal_series_records_selected_thickness_focus(tmp_path: Path) -> None:
    sample = tmp_path / "orthorhombic.cif"
    sample.write_text(
        NACL_CIF.replace("'F m -3 m'", "'P 1'")
        .replace("225", "1")
        .replace("_cell_length_a 5.6402", "_cell_length_a 6")
        .replace("_cell_length_b 5.6402", "_cell_length_b 8")
        .replace("_cell_length_c 5.6402", "_cell_length_c 10"),
        encoding="utf-8",
    )
    output = tmp_path / "series"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "hrtem_cif_series.py"), str(sample),
            "--output", str(output), "--beam-axis", "a", "--sampling", "0.5",
            "--slice-thickness", "1.5", "--defocus-start", "-2", "--defocus-stop", "2",
            "--defocus-step", "4", "--thickness-count", "2", "--thickness-defocus", "1.8",
        ],
        cwd=tmp_path, env=_subprocess_env(), capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    with np.load(output / "hrtem_series.npz") as arrays:
        assert arrays["images"].shape == (2, 2, 20, 16)
        np.testing.assert_allclose(arrays["extent_angstrom"], [8, 10])
        np.testing.assert_allclose(arrays["thicknesses_angstrom"], [3, 6])
    parameters = json.loads((output / "run_parameters.json").read_text(encoding="utf-8"))
    assert parameters["cif"] == str(sample)
    assert parameters["requested_thickness_defocus_angstrom"] == 1.8
    assert parameters["selected_thickness_defocus_angstrom"] == 2.0
    assert parameters["pytex_version"] == __version__


def _canonical_family(indices: tuple[int, int, int] | list[int]) -> tuple[int, int, int]:
    return tuple(sorted((abs(int(value)) for value in indices), reverse=True))


def test_python_m_pytex_info_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytex", "info"],
        check=True,
        capture_output=True,
        env=_subprocess_env(),
        text=True,
    )
    # Derived, not transcribed: a literal here turns every release bump into a
    # failing test that says nothing about the CLI it is supposed to cover.
    assert f"PyTex {__version__}" in result.stdout
    assert "Canonical convention: pytex_canonical" in result.stdout


def test_phase_from_cif_string_optional_adapter_integration() -> None:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    phase = Phase.from_cif_string(NACL_CIF, crystal_frame=crystal, phase_name="nacl")
    assert phase.name == "nacl"
    assert phase.space_group_number == 225
    assert phase.unit_cell is not None


def test_uploaded_cif_drives_a_workbench_xrd_operation() -> None:
    uploaded = {"cif": {"name": "halite.cif", "text": NACL_CIF}}

    spec, phase = phase_from_request(uploaded)
    assert spec.name == "NaCl"
    assert spec.space_group_number == 225
    assert len(spec.sites) == 8
    assert phase.provenance is not None
    assert phase.provenance.source_identifier == "halite.cif"

    operation = REGISTRY.get("xrd.powder_pattern")
    request = {
        parameter.name: parameter.default
        for parameter in operation.parameters
        if parameter.default is not None
    }
    request["phase"] = uploaded
    result = REGISTRY.call(operation.id, request)

    assert result["inputs"]["phase"]["name"] == "NaCl"
    assert "halite.cif" in result["inputs"]["phase"]["source"]
    assert result["data"]["phase_name"] == "NaCl"


def test_orix_optional_adapter_boundary_preserves_core_semantics() -> None:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    phase = Phase.from_cif_string(NACL_CIF, crystal_frame=crystal, phase_name="nacl")
    rotation = Rotation.from_bunge_euler(35.0, 25.0, 10.0)
    recovered_rotation = from_orix_rotation(to_orix_rotation(rotation))
    assert recovered_rotation.quaternion.tolist() == pytest.approx(rotation.quaternion.tolist())

    plane = MillerPlane((1, 1, 1), phase=phase)
    recovered_plane = from_orix_miller(to_orix_miller_plane(plane), phase=phase)
    assert recovered_plane.phase.name == phase.name
    assert recovered_plane.indices.tolist() == [1, 1, 1]

    direction = MillerDirection((1, 0, 0), phase=phase)
    recovered_direction = from_orix_miller(to_orix_miller_direction(direction), phase=phase)
    assert recovered_direction.phase.name == phase.name
    assert recovered_direction.indices.tolist() == [1, 0, 0]


def test_fixture_backed_powder_xrd_optional_integration_matches_pinned_baseline() -> None:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    payload = json.loads(
        (DIFFRACTION_FIXTURE_ROOT / "ni_fcc_pymatgen_xrd_cuka.json").read_text(encoding="utf-8")
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No _symmetry_equiv_pos_as_xyz.*")
        warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF:.*")
        warnings.filterwarnings("ignore", message="dict interface is deprecated.*")
        phase = get_phase_fixture("ni_fcc").load_phase(crystal_frame=crystal)

    reflections = generate_powder_reflections(
        phase,
        radiation=RadiationSpec.cu_ka(),
        two_theta_range_deg=(20.0, 120.0),
        max_index=6,
    )
    first = reflections[0]
    expected = payload["reference_peaks"][0]
    assert _canonical_family(first.miller_indices.tolist()) == tuple(expected["representative_hkl"])
    assert first.multiplicity == expected["multiplicity"]
    assert abs(first.two_theta_deg - expected["two_theta_deg"]) <= 0.15
