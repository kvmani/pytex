"""Check that an installed PyTex serves its own documentation with no network.

Why this script exists
----------------------
The workbench's ``/docs/`` route works in a checkout because Sphinx output is
lying in ``docs/_build`` there. An office host installs a wheel, often with no
network, and only the documentation bundled *inside* the wheel exists. The
offline-asset unit test skips when the bundle has not been built, so nothing
in the test suite proves that a released wheel carries working documentation.
This script is that proof, run against the installed distribution itself.

Run it with the interpreter of an environment that installed the wheel, from a
directory outside the checkout::

    python scripts/build_docs_bundle.py
    python -m build --wheel
    python -m venv /tmp/pytex-wheel && /tmp/pytex-wheel/bin/pip install dist/pytex-*.whl
    cd /tmp && /tmp/pytex-wheel/bin/python /path/to/checkout/scripts/check_installed_docs.py

The release workflow runs exactly this before it tags a version.

What it checks
--------------
1. ``pytex`` is imported from an installed distribution, not from a source tree.
2. With ``PYTEX_DOCS_ROOT`` unset, the docs resolve to the bundle inside the
   package, not to any checkout build.
3. A server started from the installed package answers ``/api/health`` with the
   installed version, and serves the workbench shell, its scripts, icon and stylesheet,
   the manifest, documentation index, theory pages and vendored MathJax with HTTP 200.
4. No served page loads a script, stylesheet or image from the network.
5. Every public schema path resolves to a readable schema inside the wheel.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen

#: Pages fetched through the running server, relative to its root.
REQUIRED_PATHS = (
    "/",
    "/browser_support.js",
    "/favicon.svg",
    "/app.css",
    "/js/main.js",
    "/api/manifest",
    "/docs/",
    "/docs/theory/index.html",
    "/docs/theory/orientation_relationship_determination.html",
    "/docs/_static/mathjax/tex-chtml-full.js",
)

#: src= or href= on resource elements only; prose hyperlinks may cite a DOI.
_EXTERNAL_RESOURCE = re.compile(
    r"<(?:script|link|img|source)\b[^>]*?(?:src|href)\s*=\s*[\"'](https?://[^\"']+)",
    re.IGNORECASE,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--allow-checkout",
        action="store_true",
        help="Run against a source checkout (for testing this script only).",
    )
    return parser


def _source_tree_of(package_file: Path) -> Path | None:
    """The checkout root when ``pytex`` is imported from ``<root>/src/pytex``."""

    package_dir = package_file.resolve().parent
    root = package_dir.parent.parent
    if package_dir.parent.name == "src" and (root / "pyproject.toml").is_file():
        return root
    return None


def check_schemas(directory: Path) -> list[str]:
    """Verify the public paths against the expected distribution directory."""
    from pytex import adapters, core

    errors = []
    for resolve in (
        adapters.manifest_schema_path,
        adapters.benchmark_manifest_schema_path,
        adapters.composite_saed_manifest_schema_path,
        adapters.experiment_manifest_schema_path,
        adapters.measured_saed_pattern_schema_path,
        adapters.transformation_manifest_schema_path,
        adapters.validation_manifest_schema_path,
        adapters.workflow_result_manifest_schema_path,
        core.or_dossier_schema_path,
    ):
        try:
            path = resolve()
            if path.parent != directory or "$schema" not in json.loads(path.read_text("utf-8")):
                errors.append(f"Unexpected schema resource at {path}")
        except (OSError, ValueError) as error:
            errors.append(f"{resolve.__name__}: {error}")
    return errors


def check(*, allow_checkout: bool = False) -> list[str]:
    """Run every check and return the problems found (empty when all pass)."""

    os.environ.pop("PYTEX_DOCS_ROOT", None)

    import pytex
    from pytex.app.server import STATIC_ROOT, create_server, docs_root

    problems: list[str] = []
    checkout = _source_tree_of(Path(pytex.__file__))
    if checkout is not None and not allow_checkout:
        return [
            f"pytex is imported from the checkout at {checkout}, not from an installed "
            "wheel; run this script with the wheel environment's interpreter from "
            "outside the checkout."
        ]

    if checkout is None:
        problems.extend(check_schemas(Path(pytex.__file__).resolve().parent / "_schemas"))

    bundled = (STATIC_ROOT / "docs").resolve()
    resolved = docs_root()
    if resolved is None:
        return [f"no documentation found; the wheel has no bundle at {bundled}."]
    if resolved != bundled:
        problems.append(f"docs resolve to {resolved}, not to the bundle shipped at {bundled}.")

    server = create_server("127.0.0.1", 0)
    server.serve_in_background()
    try:
        with urlopen(f"{server.url}/api/health", timeout=30) as response:
            health = json.loads(response.read().decode("utf-8"))
        if health.get("version") != pytex.__version__:
            problems.append(
                f"/api/health reports {health.get('version')!r}, "
                f"the installed version is {pytex.__version__!r}."
            )
        for path in REQUIRED_PATHS:
            try:
                with urlopen(f"{server.url}{path}", timeout=30) as response:
                    status = response.status
                    body = response.read()
            except OSError as error:
                problems.append(f"{path}: {error}")
                continue
            if status != 200 or not body:
                problems.append(f"{path}: HTTP {status}, {len(body)} bytes.")
    finally:
        server.shutdown()
        server.server_close()

    pages = sorted(bundled.rglob("*.html"))
    if not pages:
        problems.append(f"the bundle at {bundled} contains no HTML pages.")
    for page in pages:
        match = _EXTERNAL_RESOURCE.search(page.read_text(encoding="utf-8", errors="ignore"))
        if match is not None:
            relative = page.relative_to(bundled)
            problems.append(f"{relative} loads {match.group(1)[:80]} from the network.")
            break
    if not problems:
        print(
            f"PyTex {pytex.__version__} from {Path(pytex.__file__).parent} serves "
            f"{len(pages)} bundled pages offline ({len(REQUIRED_PATHS) + 1} routes checked)."
        )
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    problems = check(allow_checkout=args.allow_checkout)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
