"""Measure the code-quality metrics of the best-in-class quality program.

The program, its targets and its work packages are described in
``docs/development/quality_program_2027.md``. This script is the single way
those numbers are measured, so that two agents, or one agent on two days, quote
the same figure for the same tree:

* **complexity**: functions whose McCabe complexity exceeds a threshold, as
  ruff's ``C901`` rule computes it (ruff is already the project's linter, so
  there is no second definition of complexity to argue about);
* **module size**: physical line count of every module in ``src/pytex``;
* **docstring gaps**: public classes, functions and methods with no docstring;
* **suppressions**: ``# type: ignore`` comments and broad ``except Exception``
  handlers in the library;
* **property-based tests**: test files that use Hypothesis;
* **coverage**: line and branch totals, when a ``coverage json`` file is given.

``--write-baseline`` records the current state in
``docs/development/quality_baseline.json`` and ``--write-api-snapshot`` the
public names in ``docs/development/public_api_snapshot.json``.
``tests/unit/test_quality_ratchets.py`` compares the tree against both files:
a number may fall, never rise, and an entry that no longer offends must be
removed in the commit that fixes it, so the baseline only ever shrinks.

Usage::

    python scripts/quality_metrics.py                      # Markdown summary
    python scripts/quality_metrics.py --format json
    python scripts/quality_metrics.py --coverage-json cov.json
    python scripts/quality_metrics.py --write-baseline     # after lowering debt
    python scripts/quality_metrics.py --write-api-snapshot # after adding API
"""

from __future__ import annotations

import argparse
import ast
import importlib
import io
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "src" / "pytex"
TESTS_ROOT = REPO_ROOT / "tests"
BASELINE_PATH = REPO_ROOT / "docs" / "development" / "quality_baseline.json"
API_SNAPSHOT_PATH = REPO_ROOT / "docs" / "development" / "public_api_snapshot.json"

# Thresholds of the ratchet. A function above COMPLEXITY_LIMIT, or a module
# above MODULE_LINE_LIMIT, must be listed in the baseline; nothing new may join
# the list. MODULE_GROWTH_ALLOWANCE lets a listed module take a bug fix without
# a split, while a feature has to go into a new module. The complexity limit was
# 15 until Q3.6 brought every function under `src` to 10 or less (2026-12-29);
# ruff's C901 now enforces the same 10 on `src` at every commit.
COMPLEXITY_LIMIT = 10
MODULE_LINE_LIMIT = 2000
MODULE_GROWTH_ALLOWANCE = 50

_COMPLEXITY_MESSAGE = re.compile(r"`(?P<name>.+?)` is too complex \((?P<value>\d+) > \d+\)")
_BROAD_EXCEPT = re.compile(r"^\s*except\s*(Exception|BaseException)?\s*(as\s+\w+\s*)?:")


def library_modules() -> list[Path]:
    """Every Python module of the library, in a stable order."""

    return sorted(
        path for path in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in path.parts
    )


def relative(path: Path) -> str:
    """A repository-relative POSIX path, the key used in the baseline."""

    return path.resolve().relative_to(REPO_ROOT).as_posix()


def complexity_offenders(limit: int = COMPLEXITY_LIMIT) -> dict[str, int]:
    """Map ``"path::qualified_name"`` to McCabe complexity for every function above ``limit``.

    Nested and overloaded definitions share a name within a module; their key is
    suffixed with the definition's line-ordered occurrence, ``name#2``, so the
    key does not depend on line numbers that shift with every edit.
    """

    command = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        str(PACKAGE_ROOT),
        "--select",
        "C901",
        "--config",
        f"lint.mccabe.max-complexity={limit}",
        "--output-format",
        "json",
        "--no-cache",
        "--quiet",
        "--exit-zero",
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=True, cwd=REPO_ROOT
    )
    diagnostics = sorted(
        json.loads(completed.stdout or "[]"),
        key=lambda item: (item["filename"], item["location"]["row"]),
    )
    offenders: dict[str, int] = {}
    seen: Counter[str] = Counter()
    for item in diagnostics:
        match = _COMPLEXITY_MESSAGE.search(item["message"])
        if match is None:  # pragma: no cover - ruff changed its message format
            raise RuntimeError(f"unrecognized C901 message: {item['message']!r}")
        path = relative(Path(item["filename"]))
        qualified = _qualified_name(Path(item["filename"]), item["location"]["row"])
        key = f"{path}::{qualified or match.group('name')}"
        seen[key] += 1
        if seen[key] > 1:
            key = f"{key}#{seen[key]}"
        offenders[key] = int(match.group("value"))
    return offenders


def _qualified_name(path: Path, line: int) -> str | None:
    """The dotted class-and-function path of the definition starting on ``line``."""

    tree = ast.parse(path.read_text(encoding="utf-8"))

    def visit(node: ast.AST, prefix: str) -> str | None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                if first <= line <= child.lineno and not isinstance(child, ast.ClassDef):
                    return name
                found = visit(child, f"{name}.")
                if found is not None:
                    return found
        return None

    return visit(tree, "")


def module_lines() -> dict[str, int]:
    """Physical line count of every library module."""

    return {
        relative(path): len(path.read_text(encoding="utf-8").splitlines())
        for path in library_modules()
    }


_Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _public_definitions(tree: ast.Module) -> Iterator[tuple[str, _Definition]]:
    """Public module-level classes and functions, and public methods of public classes."""

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if not node.name.startswith("_"):
                yield node.name, node
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            yield node.name, node
            for member in node.body:
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                    if member.name.startswith("_"):
                        continue
                    if any(
                        isinstance(d, ast.Attribute) and d.attr in {"setter", "deleter"}
                        for d in member.decorator_list
                    ):
                        continue  # documented on the property's getter
                    if any(
                        isinstance(d, ast.Name) and d.id == "overload"
                        for d in member.decorator_list
                    ):
                        continue  # documented on the implementation
                    yield f"{node.name}.{member.name}", member


def docstring_gaps() -> dict[str, list[str]]:
    """Map each module to its public definitions that have no docstring."""

    gaps: dict[str, list[str]] = {}
    for path in library_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        missing = [
            name
            for name, node in _public_definitions(tree)
            if ast.get_docstring(node) is None
        ]
        if missing:
            gaps[relative(path)] = missing
    return gaps


def public_definition_count() -> int:
    """Number of public definitions the docstring metric looks at."""

    return sum(
        1
        for path in library_modules()
        for _ in _public_definitions(ast.parse(path.read_text(encoding="utf-8")))
    )


def suppression_counts() -> dict[str, int]:
    """``# type: ignore`` comments and broad exception handlers in the library."""

    type_ignores = 0
    broad_excepts = 0
    for path in library_modules():
        source = path.read_text(encoding="utf-8")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and "type: ignore" in token.string:
                type_ignores += 1
        broad_excepts += sum(1 for line in source.splitlines() if _BROAD_EXCEPT.match(line))
    return {"type_ignores": type_ignores, "broad_excepts": broad_excepts}


def property_test_files() -> list[str]:
    """Test files that use Hypothesis."""

    return sorted(
        relative(path)
        for path in TESTS_ROOT.rglob("test_*.py")
        if re.search(r"^\s*(from|import) hypothesis", path.read_text(encoding="utf-8"), re.M)
    )


def public_api() -> dict[str, list[str]]:
    """``__all__`` of every library module that declares one.

    The modules are imported, so this reflects names actually importable from
    each path, which is what a refactor must preserve.
    """

    snapshot: dict[str, list[str]] = {}
    sys.path.insert(0, str(PACKAGE_ROOT.parent))
    for path in library_modules():
        if not re.search(r"^__all__", path.read_text(encoding="utf-8"), re.M):
            continue
        parts = path.relative_to(PACKAGE_ROOT.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(parts)
        module = importlib.import_module(name)
        snapshot[name] = sorted(str(item) for item in getattr(module, "__all__", ()))
    return snapshot


def coverage_summary(coverage_json: Path) -> dict[str, Any]:
    """Line and branch coverage totals, overall and per subpackage."""

    data = json.loads(coverage_json.read_text(encoding="utf-8"))
    totals = data["totals"]
    per_package: dict[str, list[int]] = {}
    for filename, entry in data["files"].items():
        parts = Path(filename).as_posix().split("pytex/", 1)[-1].split("/")
        package = parts[0] if len(parts) > 1 else "(top level)"
        summary = entry["summary"]
        bucket = per_package.setdefault(package, [0, 0, 0, 0])
        bucket[0] += summary["covered_lines"]
        bucket[1] += summary["num_statements"]
        bucket[2] += summary.get("covered_branches", 0)
        bucket[3] += summary.get("num_branches", 0)

    def ratio(covered: int, total: int) -> float:
        return round(100.0 * covered / total, 2) if total else 100.0

    return {
        "line_percent": ratio(totals["covered_lines"], totals["num_statements"]),
        "branch_percent": ratio(totals.get("covered_branches", 0), totals.get("num_branches", 0)),
        "combined_percent": round(float(totals["percent_covered"]), 2),
        "per_package": {
            package: {
                "statements": bucket[1],
                "line_percent": ratio(bucket[0], bucket[1]),
                "branch_percent": ratio(bucket[2], bucket[3]),
            }
            for package, bucket in sorted(per_package.items())
        },
    }


def highest_complexity(over_ten: dict[str, int] | None = None) -> int:
    """The highest McCabe complexity of any function, whatever the limit.

    ``over_ten`` is :func:`complexity_offenders` at 10, when the caller already has it: the
    highest of those is the answer, and only a tree with nothing above 10 needs every function
    scanned.
    """

    above_ten = complexity_offenders(10) if over_ten is None else over_ten
    if above_ten:
        return max(above_ten.values())
    return max(complexity_offenders(0).values(), default=0)


def collect(coverage_json: Path | None = None) -> dict[str, Any]:
    """Every metric of the program for the current tree."""

    lines = module_lines()
    gaps = docstring_gaps()
    public = public_definition_count()
    missing = sum(len(names) for names in gaps.values())
    offenders = complexity_offenders()
    over_ten = complexity_offenders(10)
    report: dict[str, Any] = {
        "complexity": {
            "limit": COMPLEXITY_LIMIT,
            "over_limit": len(offenders),
            "over_10": len(over_ten),
            "over_15": sum(1 for value in over_ten.values() if value > 15),
            "max": highest_complexity(over_ten),
            "offenders": dict(sorted(offenders.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "modules": {
            "count": len(lines),
            "limit": MODULE_LINE_LIMIT,
            "over_limit": {k: v for k, v in sorted(lines.items(), key=lambda kv: -kv[1])
                           if v > MODULE_LINE_LIMIT},
            "over_3000": sum(1 for v in lines.values() if v > 3000),
            "largest": max(lines.values(), default=0),
        },
        "docstrings": {
            "public_definitions": public,
            "missing": missing,
            "percent": round(100.0 * (public - missing) / public, 2) if public else 100.0,
            "missing_by_module": {k: len(v) for k, v in sorted(gaps.items())},
        },
        "suppressions": suppression_counts(),
        "property_test_files": property_test_files(),
    }
    if coverage_json is not None:
        report["coverage"] = coverage_summary(coverage_json)
    return report


def baseline_from(report: dict[str, Any]) -> dict[str, Any]:
    """The ratchet ceilings recorded in ``quality_baseline.json``."""

    return {
        "_comment": (
            "Ratchet ceilings of the quality program (docs/development/quality_program_2027.md). "
            "Regenerate with `python scripts/quality_metrics.py --write-baseline` only after "
            "lowering debt; tests/unit/test_quality_ratchets.py refuses any increase."
        ),
        "complexity_limit": COMPLEXITY_LIMIT,
        "complexity": report["complexity"]["offenders"],
        "module_line_limit": MODULE_LINE_LIMIT,
        "module_growth_allowance": MODULE_GROWTH_ALLOWANCE,
        "module_lines": {
            path: lines + MODULE_GROWTH_ALLOWANCE
            for path, lines in report["modules"]["over_limit"].items()
        },
        "docstring_gaps": report["docstrings"]["missing_by_module"],
        "type_ignores": report["suppressions"]["type_ignores"],
        "broad_excepts": report["suppressions"]["broad_excepts"],
        "property_test_files_minimum": len(report["property_test_files"]),
    }


def tighten(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Merge a fresh baseline into the previous one without loosening any ceiling."""

    merged = dict(current)
    for key in ("complexity", "module_lines", "docstring_gaps"):
        merged[key] = {
            name: min(value, previous.get(key, {}).get(name, value))
            for name, value in current[key].items()
            if name in previous.get(key, {}) or not previous
        }
    for key in ("type_ignores", "broad_excepts"):
        merged[key] = min(current[key], previous.get(key, current[key]))
    merged["property_test_files_minimum"] = max(
        current["property_test_files_minimum"], previous.get("property_test_files_minimum", 0)
    )
    return merged


def markdown(report: dict[str, Any]) -> str:
    """A short human-readable summary."""

    complexity = report["complexity"]
    modules = report["modules"]
    docs = report["docstrings"]
    lines = [
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Functions above McCabe 15 | {complexity['over_15']} |",
        f"| Functions above McCabe 10 | {complexity['over_10']} |",
        f"| Highest McCabe complexity | {complexity['max']} |",
        f"| Modules above {modules['limit']} lines | {len(modules['over_limit'])} |",
        f"| Modules above 3000 lines | {modules['over_3000']} |",
        f"| Largest module (lines) | {modules['largest']} |",
        f"| Public definitions with a docstring | {docs['percent']}% "
        f"({docs['public_definitions'] - docs['missing']} of {docs['public_definitions']}) |",
        f"| `type: ignore` comments | {report['suppressions']['type_ignores']} |",
        f"| Broad `except` handlers | {report['suppressions']['broad_excepts']} |",
        f"| Property-based test files | {len(report['property_test_files'])} |",
    ]
    if "coverage" in report:
        coverage = report["coverage"]
        lines += [
            f"| Line coverage | {coverage['line_percent']}% |",
            f"| Branch coverage | {coverage['branch_percent']}% |",
            f"| Combined coverage | {coverage['combined_percent']}% |",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--coverage-json", type=Path, default=None)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--write-api-snapshot", action="store_true")
    args = parser.parse_args(argv)

    report = collect(args.coverage_json)
    if args.write_baseline:
        fresh = baseline_from(report)
        previous = (
            json.loads(BASELINE_PATH.read_text(encoding="utf-8")) if BASELINE_PATH.exists() else {}
        )
        merged = tighten(previous, fresh) if previous else fresh
        BASELINE_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {relative(BASELINE_PATH)}")
    if args.write_api_snapshot:
        API_SNAPSHOT_PATH.write_text(json.dumps(public_api(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {relative(API_SNAPSHOT_PATH)}")
    if not (args.write_baseline or args.write_api_snapshot):
        print(json.dumps(report, indent=2) if args.format == "json" else markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
