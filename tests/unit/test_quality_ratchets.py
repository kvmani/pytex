"""Ratchets of the best-in-class quality program.

``docs/development/quality_program_2027.md`` sets targets for complexity,
module size, docstrings, suppressions and property-based tests, and
``docs/development/quality_baseline.json`` records where the tree stood. These
tests let each number fall and refuse any rise, so work by one agent cannot
quietly undo work by another:

* a function above the complexity limit, a module above the line limit, or a
  module with undocumented public definitions must already be listed, and may
  not get worse;
* an entry that no longer offends must be removed from the baseline in the
  commit that fixed it, so the baseline records the progress and only shrinks;
* every name in ``docs/development/public_api_snapshot.json`` must still be
  importable from its module, so a refactor that moves code keeps its public
  import paths.

Fix a failure by improving the code. Regenerate the baseline with
``python scripts/quality_metrics.py --write-baseline`` only after lowering debt;
the script never loosens a recorded ceiling.
"""

from __future__ import annotations

import importlib
import json
from typing import Any

import pytest

from scripts import quality_metrics as qm


@pytest.fixture(scope="module")
def baseline() -> dict[str, Any]:
    return json.loads(qm.BASELINE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def offenders() -> dict[str, int]:
    return qm.complexity_offenders()


def test_the_baseline_uses_the_script_thresholds(baseline: dict[str, Any]) -> None:
    assert baseline["complexity_limit"] == qm.COMPLEXITY_LIMIT
    assert baseline["module_line_limit"] == qm.MODULE_LINE_LIMIT
    assert baseline["module_growth_allowance"] == qm.MODULE_GROWTH_ALLOWANCE


def test_no_function_becomes_more_complex(
    baseline: dict[str, Any], offenders: dict[str, int]
) -> None:
    ceilings: dict[str, int] = baseline["complexity"]
    new = sorted(f"{key} ({value})" for key, value in offenders.items() if key not in ceilings)
    worse = sorted(
        f"{key}: {value} > {ceilings[key]}"
        for key, value in offenders.items()
        if key in ceilings and value > ceilings[key]
    )
    assert not new, (
        f"Functions above McCabe complexity {qm.COMPLEXITY_LIMIT} that are not in the "
        f"baseline; split them into named steps: {new}"
    )
    assert not worse, f"Functions more complex than their recorded ceiling: {worse}"


def test_the_highest_complexity_is_that_of_the_most_complex_function() -> None:
    """Measured over every function, not only those above a limit nothing may now exceed."""

    every_function = qm.complexity_offenders(0)
    assert qm.highest_complexity() == max(every_function.values())
    assert qm.highest_complexity({}) == max(every_function.values())
    assert qm.highest_complexity({"a.py::f": 12, "a.py::g": 11}) == 12


def test_the_complexity_baseline_has_no_resolved_entries(
    baseline: dict[str, Any], offenders: dict[str, int]
) -> None:
    resolved = sorted(key for key in baseline["complexity"] if key not in offenders)
    lowered = sorted(
        f"{key}: {offenders[key]} < {value}"
        for key, value in baseline["complexity"].items()
        if key in offenders and offenders[key] < value
    )
    assert not resolved, (
        "These functions are now within the complexity limit (or were renamed); remove "
        f"them from docs/development/quality_baseline.json: {resolved}"
    )
    assert not lowered, (
        "These functions became simpler; lower their ceilings with "
        f"`python scripts/quality_metrics.py --write-baseline`: {lowered}"
    )


def test_no_module_grows_past_its_ceiling(baseline: dict[str, Any]) -> None:
    lines = qm.module_lines()
    ceilings: dict[str, int] = baseline["module_lines"]
    new = sorted(
        f"{path} ({count})"
        for path, count in lines.items()
        if count > qm.MODULE_LINE_LIMIT and path not in ceilings
    )
    over = sorted(
        f"{path}: {lines[path]} > {ceiling}"
        for path, ceiling in ceilings.items()
        if lines.get(path, 0) > ceiling
    )
    assert not new, (
        f"Modules above {qm.MODULE_LINE_LIMIT} lines that are not in the baseline; put new "
        f"work in a new module: {new}"
    )
    assert not over, (
        "Listed modules above their ceiling (recorded size plus "
        f"{qm.MODULE_GROWTH_ALLOWANCE} lines); split before adding features: {over}"
    )


def test_the_module_baseline_has_no_resolved_entries(baseline: dict[str, Any]) -> None:
    lines = qm.module_lines()
    resolved = sorted(
        path for path in baseline["module_lines"] if lines.get(path, 0) <= qm.MODULE_LINE_LIMIT
    )
    assert not resolved, (
        f"These modules are now within {qm.MODULE_LINE_LIMIT} lines (or were removed); "
        f"remove them from docs/development/quality_baseline.json: {resolved}"
    )


def test_no_module_loses_docstrings(baseline: dict[str, Any]) -> None:
    gaps = qm.docstring_gaps()
    ceilings: dict[str, int] = baseline["docstring_gaps"]
    worse = sorted(
        f"{path}: {names}"
        for path, names in gaps.items()
        if len(names) > ceilings.get(path, 0)
    )
    assert not worse, f"Public definitions without a docstring: {worse}"


def test_the_docstring_baseline_has_no_resolved_entries(baseline: dict[str, Any]) -> None:
    gaps = qm.docstring_gaps()
    lowered = sorted(
        f"{path}: {len(gaps.get(path, []))} < {count}"
        for path, count in baseline["docstring_gaps"].items()
        if len(gaps.get(path, [])) < count
    )
    assert not lowered, (
        "Docstrings were added; lower the ceilings with "
        f"`python scripts/quality_metrics.py --write-baseline`: {lowered}"
    )


def test_suppressions_do_not_increase(baseline: dict[str, Any]) -> None:
    counts = qm.suppression_counts()
    assert counts["type_ignores"] <= baseline["type_ignores"], (
        "New `# type: ignore` in src/pytex; type the code instead"
    )
    assert counts["broad_excepts"] <= baseline["broad_excepts"], (
        "New broad `except Exception` in src/pytex; catch the specific exceptions"
    )


def test_property_based_testing_does_not_shrink(baseline: dict[str, Any]) -> None:
    assert len(qm.property_test_files()) >= baseline["property_test_files_minimum"]


def test_public_import_paths_survive_refactoring() -> None:
    snapshot: dict[str, list[str]] = json.loads(
        qm.API_SNAPSHOT_PATH.read_text(encoding="utf-8")
    )
    missing: list[str] = []
    for module_name, names in snapshot.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(f"{module_name} (module)")
            continue
        exported = set(getattr(module, "__all__", ()))
        missing.extend(
            f"{module_name}.{name}"
            for name in names
            if name not in exported or not hasattr(module, name)
        )
    assert not missing, (
        "Public names no longer importable from their recorded module. Re-export them "
        "after a move; a deliberate removal needs a CHANGELOG entry and a regenerated "
        f"snapshot (`--write-api-snapshot`): {missing[:20]}"
    )
