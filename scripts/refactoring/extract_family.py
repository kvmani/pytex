"""Move a family of top-level definitions verbatim from a module into a new sibling module.

Usage, from the repository root::

    python -m scripts.refactoring.extract_family SOURCE.py NEW_MODULE_NAME "docstring" a,b,...

Each moved statement takes the comments and blank lines above it. The new module
gets the source's import header (unused imports are dropped by ruff afterwards).
The source imports back every moved name it still uses. A moved definition that
uses a name staying behind is allowed only in an annotation (imported from the
source under TYPE_CHECKING); a run-time use aborts and lists the names, which then
have to move as well, so the import between the two modules runs one way only.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from scripts.refactoring.split_module import (
    annotation_node_ids,
    defined_names,
    end_line,
    header_end,
    import_block,
)


def module_name(path: Path) -> str:
    """The dotted name of a module file, from the chain of packages that contain it."""

    path = path.resolve()
    parts = [path.stem]
    folder = path.parent
    while (folder / "__init__.py").exists():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


def main() -> None:
    source = Path(sys.argv[1])
    new_name, doc, names = sys.argv[2], sys.argv[3], set(sys.argv[4].split(","))
    module = module_name(source)
    package = module.rpartition(".")[0]
    src = source.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    h_end = header_end(tree)
    statements = [n for n in tree.body if n.lineno > h_end]

    moved_nodes: list[ast.stmt] = []
    kept_nodes: list[ast.stmt] = []
    owner: dict[str, str] = {}
    for node in statements:
        defined = defined_names(node)
        is_moved = bool(defined) and all(name in names for name in defined)
        if any(name in names for name in defined) and not is_moved:
            raise SystemExit(f"statement at {node.lineno} defines {defined}: move all or none")
        (moved_nodes if is_moved else kept_nodes).append(node)
        for name in defined:
            owner[name] = "moved" if is_moved else "kept"
    missing = names - {n for n, o in owner.items() if o == "moved"}
    if missing:
        raise SystemExit(f"not defined at top level: {sorted(missing)}")

    back_runtime: set[str] = set()
    back_typing: set[str] = set()
    for node in moved_nodes:
        annotations = annotation_node_ids(node)
        for item in ast.walk(node):
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load):
                if owner.get(item.id) == "kept":
                    (back_typing if id(item) in annotations else back_runtime).add(item.id)
    if back_runtime:
        raise SystemExit(f"moved code uses at run time names that stay: {sorted(back_runtime)}")
    back_typing -= back_runtime

    needed_by_source: set[str] = set()
    for node in kept_nodes:
        for item in ast.walk(node):
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load):
                if owner.get(item.id) == "moved":
                    needed_by_source.add(item.id)

    kept_text, moved_text = [], []
    previous_end = h_end
    for node in statements:
        span = "".join(lines[previous_end : end_line(node)])
        if node in moved_nodes:
            moved_text.append(span.strip("\n"))
        else:
            kept_text.append(span)
        previous_end = end_line(node)
    trailing = "".join(lines[previous_end:])

    first_import = next(
        n.lineno for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.If))
    )
    header = "".join(lines[first_import - 1 : h_end]).rstrip()
    typing_block = ""
    if back_typing:
        typing_block = (
            ("\nfrom typing import TYPE_CHECKING\n" if "TYPE_CHECKING" not in header else "")
            + "\nif TYPE_CHECKING:\n"
            + f"    from {module} import (\n"
            + "".join(f"        {name},\n" for name in sorted(back_typing))
            + "    )\n"
        )
    new_path = source.with_name(f"{new_name}.py")
    new_path.write_text(
        f'"""{doc.strip()}\n"""\n\n{header}\n{typing_block}\n\n' + "\n\n\n".join(moved_text) + "\n",
        encoding="utf-8",
    )

    last_plain_import = max(
        end_line(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
    )
    import_line = import_block(package, {new_name: sorted(needed_by_source)})
    head = (
        "".join(lines[:last_plain_import])
        + import_line
        + "".join(lines[last_plain_import:h_end])
    )
    body = "".join(kept_text).rstrip("\n") + "\n" + trailing.lstrip("\n")
    source.write_text(head + body if body.strip() else head, encoding="utf-8")
    subprocess.run(
        ["ruff", "check", "--fix", "--select", "F401,I001", "-q", str(source), str(new_path)],
        check=False,
    )
    print(f"moved {len(moved_nodes)} statements; source imports back {sorted(needed_by_source)}")
    print(f"typing-only back references: {sorted(back_typing)}")
    for path in (source, new_path):
        print(path, len(path.read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    main()
