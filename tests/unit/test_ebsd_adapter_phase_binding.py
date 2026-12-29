"""How the EBSD adapters bind phases, in the cases no other test reaches.

A vendor payload with a phase table must also carry each point's phase ID; a single-phase
payload without its own name and point group needs a supplied PyTex phase and then takes both
from it. A string key of a ``phases`` dict is one more name for its phase, and a phase supplied
twice is bound once. An orix map with no indexed point is refused, and a ``.ang`` phase block
must open with an integer ID.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pytex import Lattice, Phase, SymmetrySpec
from pytex.adapters import normalize_ebsd, read_ang
from pytex.adapters.ebsd import normalize_kikuchipy_payload
from tests.unit.test_plotting_and_adapters import make_foundation, make_phase
from tests.unit.test_scan_files import SINGLE_PHASE_ANG


def _phase(name: str, a: float, crystal: Any) -> Phase:
    return Phase(
        name,
        lattice=Lattice(a, a, a, 90.0, 90.0, 90.0, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
        crystal_frame=crystal,
    )


def _payload(**extra: Any) -> dict[str, Any]:
    return {
        "coordinates": np.array([[0.0, 0.0], [1.0, 0.0]]),
        "euler_angles_deg": np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]]),
        "grid_shape": (1, 2),
        "step_sizes": (1.0, 1.0),
        **extra,
    }


def _table(first_name: str) -> tuple[dict[str, str], ...]:
    return (
        {"phase_id": "0", "name": first_name, "point_group": "m-3m"},
        {"phase_id": "1", "name": "bcc_demo", "point_group": "m-3m"},
    )


def _normalize(payload: dict[str, Any], **phases: Any) -> Any:
    crystal, specimen, _ = make_foundation()
    return normalize_kikuchipy_payload(
        payload, crystal_frame=crystal, specimen_frame=specimen, map_frame=specimen, **phases
    )


def test_a_phase_table_needs_the_phase_id_of_each_point() -> None:
    with pytest.raises(ValueError, match="payload must contain 'phase_ids' with 'phases'"):
        _normalize(_payload(phases=_table("fcc_demo")))


def test_a_payload_without_its_own_phase_needs_a_supplied_one() -> None:
    with pytest.raises(ValueError, match="unless a PyTex phase is supplied"):
        _normalize(_payload())


def test_a_payload_without_its_own_phase_takes_the_supplied_one() -> None:
    crystal, _, _ = make_foundation()
    supplied = _phase("fcc_demo", 3.0, crystal)
    dataset = _normalize(_payload(), phase=supplied)
    assert dataset.manifest.phase_name == "fcc_demo"
    assert dataset.manifest.point_group == "m-3m"
    assert dataset.crystal_map.orientations.phase == supplied


def test_a_string_key_of_a_phases_dict_is_one_more_name() -> None:
    crystal, _, _ = make_foundation()
    fcc, bcc = _phase("fcc_demo", 3.0, crystal), _phase("bcc_demo", 2.9, crystal)
    dataset = _normalize(
        _payload(phases=_table("austenite"), phase_ids=np.array([0, 1])),
        phases={"austenite": fcc, 1: bcc},
    )
    assert dataset.crystal_map.phase_summary() == {"fcc_demo": 1, "bcc_demo": 1}
    entry = dataset.crystal_map.phase_entry_for_index(0)
    assert entry.phase == fcc
    assert entry.aliases == ("austenite",)


def test_a_phase_supplied_twice_is_bound_once() -> None:
    crystal, _, _ = make_foundation()
    fcc, bcc = _phase("fcc_demo", 3.0, crystal), _phase("bcc_demo", 2.9, crystal)
    dataset = _normalize(
        _payload(phases=_table("fcc_demo"), phase_ids=np.array([0, 1])),
        phase=fcc,
        phases=[fcc, bcc],
    )
    assert [entry.phase for entry in dataset.crystal_map.phase_entries] == [fcc, bcc]


def _orix_map(phase_ids: list[int], *, scan_unit: str) -> Any:
    from orix.crystal_map import CrystalMap as OrixCrystalMap
    from orix.crystal_map import Phase as OrixPhase
    from orix.crystal_map import PhaseList
    from orix.quaternion import Rotation as OrixRotation

    return OrixCrystalMap(
        rotations=OrixRotation.identity(len(phase_ids)),
        phase_id=np.array(phase_ids),
        x=np.arange(len(phase_ids), dtype=np.float64),
        phase_list=PhaseList(phases=[OrixPhase(name="nickel", point_group="432")], ids=[3]),
        scan_unit=scan_unit,
    )


def test_an_orix_map_without_an_indexed_point_is_refused() -> None:
    crystal, specimen, _ = make_phase()
    with pytest.raises(ValueError, match="contains no indexed points"):
        normalize_ebsd(
            _orix_map([-1, -1], scan_unit="um"), frames=(crystal, specimen, specimen)
        )


def test_an_orix_map_without_a_scan_unit_records_none() -> None:
    crystal, specimen, phase = make_phase()
    dataset = normalize_ebsd(
        _orix_map([3, 3], scan_unit=""), frames=(crystal, specimen, specimen), phases={3: phase}
    )
    assert "scan_unit" not in dataset.manifest.metadata
    assert dataset.manifest.metadata["dropped_unindexed_points"] == "0"


def test_an_ang_phase_block_must_open_with_an_integer_id(tmp_path: Path) -> None:
    source = tmp_path / "scan.ang"
    source.write_text(SINGLE_PHASE_ANG.replace("# Phase 1", "# Phase one"), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Invalid \.ang phase block id 'one'"):
        read_ang(source)
