from __future__ import annotations

import ast
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from sphinx.errors import PycodeError
from sphinx.pycode import ModuleAnalyzer

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(REPO_ROOT))

project = "PyTex"
author = "PyTex contributors"
# Read, not restated. A hard-coded release here is a second version literal
# that nothing checks, so it drifts silently the first time the package is
# bumped and every built page then carries the wrong number.
from pytex._version import __version__  # noqa: E402

release = __version__

# sphinxcontrib.mermaid is deliberately absent. The visualization style guide
# and scripts/check_repo_integrity.py already forbid Mermaid on canonical visual
# pages in favour of hand-authored SVGs, and the site contains no Mermaid
# diagram at all. Registering it anyway injected Mermaid and D3 <script> tags
# from jsdelivr onto 61 generated pages, which simply fail on the office
# intranet. Re-adding it means vendoring both bundles the way MathJax is below.
extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_design",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "special-members": "__len__, __getitem__",
    "show-inheritance": True,
    "member-order": "bysource",
    # The exhaustive reference is the only autodoc consumer. It renders the
    # complete surface, while the curated API guide owns searchable index
    # entries; registering both produced hundreds of duplicate-object warnings.
    "no-index": True,
}
autodoc_class_signature = "separated"
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
napoleon_numpy_docstring = True
napoleon_google_docstring = True
templates_path = ["_templates"]
exclude_patterns = ["_build", "README.md"]

html_theme = "furo"
html_title = "PyTex"
html_static_path = ["_static"]
html_css_files = ["architecture.css"]

# PyTex is read on a closed office intranet, where the default MathJax CDN URL
# is unreachable and every equation on all 200+ pages degrades to raw TeX. The
# bundle is therefore vendored under _static/mathjax. "tex-chtml-full" embeds
# every TeX extension, so nothing is fetched lazily at render time either, and
# MathJax resolves its own web fonts relative to this path.
#
# mathjax_path is relative to the _static directory of the build.
mathjax_path = "mathjax/tex-chtml-full.js"


myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
]

# Headings down to the third level get anchors, so a page can link to a *section*
# of another page. Without this every `other_page.md#some-section` link resolves
# to the page and warns about the fragment, which is how the TEM indexing page
# came to point at a section of the workbench guide that the build could not
# find even though the heading was right there.
myst_heading_anchors = 3

# Notebooks are committed *without* outputs, so the site must produce them at
# build time rather than render stored ones. "cache" executes each notebook once
# and reuses the result until its source changes, which keeps incremental builds
# cheap. Raising on error means a tutorial that no longer runs fails the docs
# build instead of publishing a traceback as if it were a result.
nb_execution_mode = "cache"
nb_execution_raise_on_error = True
nb_execution_timeout = 300

root_doc = "index"


# A split module is a facade that imports its public names from private parts
# (docs/development/agent_handoff_protocol.md, section 9). Autodoc documents an
# imported function or class from its own docstring, but a module constant only
# when the documented module's source carries a ``#:`` comment for it, and that
# comment moved with the constant. Without this the full reference silently
# dropped five constants and type aliases of the split modules, with no warning.
# Autodoc, the legacy class-based implementation and the current one alike,
# reads those comments from the analyzer ``ModuleAnalyzer.for_module`` caches,
# so each facade's cached analyzer borrows the comment of the part defining a
# name the facade declares in ``__all__``: the text is still written once, next
# to the code, and no autodoc internals are replaced.
def _declared_names(tree: ast.Module) -> frozenset[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            try:
                return frozenset(ast.literal_eval(node.value))
            except ValueError:
                return frozenset()
    return frozenset()


def _lend_definition_comments(
    modname: str, public: Collection[str], tree: ast.Module | None = None
) -> None:
    """Give the facade *modname* the ``#:`` comments of the parts it re-exports."""
    try:
        facade = ModuleAnalyzer.for_module(modname)
        facade.analyze()
    except PycodeError:
        return
    for node in (tree or ast.parse(facade.code)).body:
        if not isinstance(node, ast.ImportFrom) or node.level or node.module is None:
            continue
        if not node.module.rpartition(".")[2].startswith("_"):
            continue  # a re-export from a public module is that module's to document
        for alias in node.names:
            name = alias.asname or alias.name
            if name not in public or ("", name) in facade.attr_docs:
                continue
            try:
                part = ModuleAnalyzer.for_module(node.module)
                part.analyze()
            except PycodeError:
                continue
            comment = part.attr_docs.get(("", alias.name))
            if comment:
                facade.attr_docs[("", name)] = comment


def _lend_facade_comments(app: Any) -> None:
    """Prepare every public ``pytex`` module that re-exports from a private part."""
    for path in sorted((SRC_ROOT / "pytex").rglob("*.py")):
        if path.name.startswith("_") and path.name != "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        public = _declared_names(tree)
        if not public:
            continue
        parts = path.relative_to(SRC_ROOT).with_suffix("").parts
        modname = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        _lend_definition_comments(modname, public, tree)


def setup(app: Any) -> None:
    app.connect("builder-inited", _lend_facade_comments)
