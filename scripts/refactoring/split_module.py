"""Split one module into private part modules plus a facade, moving code verbatim.

Usage, from the repository root::

    python -m scripts.refactoring.split_module spec.json

spec = {
  "source": "src/pytex/core/transformation.py",
  "package": "pytex.core",                      # where the parts live
  "parts": {                                     # in dependency order
     "_or_indices": {"doc": "...", "ranges": [[60, 330]]},
     ...
  },
  "facade_doc_note": "...",                       # appended to the facade docstring
  "facade_private": ["_name", ...],               # private names the facade re-exports
  "import_parts": true,                          # the facade imports every part
}

Every top-level statement after the import header must fall in exactly one part
(ranges are matched against the ``def``/``class`` line, not decorators). A
statement owns the comment and blank lines between the previous statement and
itself, so section comments travel with the code they introduce.

Each part gets the original import header plus imports of what it uses from
earlier parts. A use of a *later* part is allowed only where it cannot create an
import cycle: in an annotation (imported under ``TYPE_CHECKING``) or at run time
inside a function body (imported locally, first thing after the docstring). A
module- or class-level use of a later part aborts the split. Unused imports are
removed with ruff. The facade keeps the module docstring and imports every public
name. It keeps the source's ``__all__`` statement as written, so the declared
surface does not change even where it leaves out a public name; a source without
one gets a sorted ``__all__`` of its public names (``__all__: tuple[str, ...] = ()``
when there is none). No part declares ``__all__``.

Two options exist for modules whose import has an effect, such as the workbench
services, which register their operations when they run:

- ``facade_private`` re-exports private names as ``name as name``, the explicit
  re-export form ruff and mypy's ``no_implicit_reexport`` accept. Other modules
  can then keep importing them from the facade, which keeps the moment the whole
  module is imported, and so the order of anything it registers, unchanged.
- ``import_parts`` makes the facade import every part, so a part none of whose
  names the facade re-exports still runs. Ruff sorts these imports by name: a part
  whose import-time effect needs another part to have run must import it itself.

A file-level ``# ruff: noqa: CODES`` directive above the source's docstring goes to
every written file that ruff still flags for one of those codes, and to no other.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path


def end_line(node: ast.AST) -> int:
    """The last line of a statement (``end_lineno`` is optional in the AST types)."""

    end = getattr(node, "end_lineno", None)
    return int(end if end is not None else getattr(node, "lineno", 0))


def header_end(tree: ast.Module) -> int:
    end = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = end_line(node)
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            end = end_line(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and end == 0:
            continue  # module docstring
        else:
            break
    return end


def defined_names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def annotation_node_ids(node: ast.AST) -> set[int]:
    ids: set[int] = set()
    for item in ast.walk(node):
        roots: list[ast.AST | None] = []
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            roots.append(item.returns)
            args = item.args
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                if arg is not None:
                    roots.append(arg.annotation)
        elif isinstance(item, ast.AnnAssign):
            roots.append(item.annotation)
        for root in roots:
            if root is not None:
                ids.update(id(n) for n in ast.walk(root))
    return ids


def _eager_children(item: ast.AST) -> list[ast.AST]:
    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [*item.decorator_list, *item.args.defaults, *[d for d in item.args.kw_defaults if d]]
    if isinstance(item, ast.ClassDef):
        return [*item.decorator_list, *item.bases, *[k.value for k in item.keywords]]
    return []


def classified_loads(node: ast.AST) -> list[tuple[str, bool, ast.AST | None]]:
    """(name, in_annotation, innermost enclosing function or None) for every load."""

    annotations = annotation_node_ids(node)
    found: list[tuple[str, bool, ast.AST | None]] = []

    def visit(item: ast.AST, function: ast.AST | None) -> None:
        if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load):
            found.append((item.id, id(item) in annotations, function))
        eager = {id(child) for child in _eager_children(item)}
        is_function = isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(item):
            visit(child, item if is_function and id(child) not in eager else function)

    visit(node, None)
    return found


def import_block(
    package: str, groups: dict[str, list[str]], indent: str = "", *, reexport: bool = False
) -> str:
    """``from package.home import ...`` lines; with ``reexport``, each name as ``name as name``."""

    text = ""
    statements = list(groups.items())
    if reexport:  # one statement per name, the form ruff's import sorting keeps
        statements = [(home, [n]) for home, names in statements for n in sorted(set(names))]
    for home, names in statements:
        unique = [f"{n} as {n}" if reexport else n for n in sorted(set(names))]
        line = f"{indent}from {package}.{home} import {', '.join(unique)}\n"
        if len(line) > 100:
            line = (
                f"{indent}from {package}.{home} import (\n"
                + "".join(f"{indent}    {n},\n" for n in unique)
                + f"{indent})\n"
            )
        text += line
    return text


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    source_path = Path(spec["source"])
    src = source_path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    docstring = ast.get_docstring(tree, clean=False) or ""
    h_end = header_end(tree)
    first_import = next(
        n.lineno for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.If))
    )
    header = "".join(lines[first_import - 1 : h_end])
    docstring_line = tree.body[0].lineno if docstring else 1
    directives = [
        line for line in lines[: docstring_line - 1] if line.startswith("# ruff: noqa")
    ]
    package = spec["package"]
    parts: dict[str, dict] = spec["parts"]
    order = list(parts)

    def part_of(line: int) -> str:
        owners = [p for p, d in parts.items() if any(lo <= line <= hi for lo, hi in d["ranges"])]
        if len(owners) != 1:
            raise SystemExit(f"line {line} belongs to {owners}")
        return owners[0]

    every_statement = [n for n in tree.body if n.lineno > h_end]
    # The facade writes ``__all__``; the source's own statement goes nowhere.
    dropped = [n for n in every_statement if "__all__" in defined_names(n)]
    statements = [n for n in every_statement if n not in dropped]
    owner: dict[str, str] = {}
    public_in_order: list[str] = []
    for node in statements:
        for name in defined_names(node):
            if name in owner and owner[name] != part_of(node.lineno):
                raise SystemExit(f"{name} defined in two parts")
            owner[name] = part_of(node.lineno)
            if not name.startswith("_") and name != "__all__" and name not in public_in_order:
                public_in_order.append(name)

    top_imports: dict[str, dict[str, list[str]]] = {p: {} for p in order}
    typing_imports: dict[str, dict[str, list[str]]] = {p: {} for p in order}
    local_imports: dict[int, tuple[ast.AST, dict[str, list[str]]]] = {}
    for node in statements:
        part = part_of(node.lineno)
        here = order.index(part)
        for name, in_annotation, function in classified_loads(node):
            home = owner.get(name)
            if home is None or home == part:
                continue
            if order.index(home) < here:
                top_imports[part].setdefault(home, []).append(name)
            elif in_annotation:
                typing_imports[part].setdefault(home, []).append(name)
            elif function is not None:
                entry = local_imports.setdefault(id(function), (function, {}))
                entry[1].setdefault(home, []).append(name)
            else:
                raise SystemExit(
                    f"{part} line {node.lineno}: eager use of {name} from later part {home}"
                )

    # Local imports go in front of the first statement after the docstring.
    insert_before: dict[int, str] = {}
    for function, groups in local_imports.values():
        body = function.body  # type: ignore[attr-defined]
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
            and len(body) > 1
        ):
            first = body[1]
        indent = " " * first.col_offset
        insert_before[first.lineno] = insert_before.get(first.lineno, "") + import_block(
            package, groups, indent
        )
        print(f"local import in {function.name}: {groups}")  # type: ignore[attr-defined]
    patched = list(lines)
    for line_number, text in insert_before.items():
        patched[line_number - 1] = text + patched[line_number - 1]

    spans: dict[str, list[str]] = {p: [] for p in order}
    previous_end = h_end
    for node in every_statement:
        if node in dropped:
            previous_end = end_line(node)
            continue
        text = "".join(patched[previous_end : end_line(node)]).strip("\n")
        spans[part_of(node.lineno)].append(text)
        previous_end = end_line(node)
    trailing = "".join(lines[previous_end:]).strip()
    if trailing:
        raise SystemExit(f"unexpected trailing text: {trailing[:80]!r}")

    package_dir = source_path.parent
    written = []
    for part in order:
        intra = import_block(package, top_imports[part])
        if typing_imports[part]:
            intra += "\nif TYPE_CHECKING:\n" + import_block(package, typing_imports[part], "    ")
        doc = parts[part]["doc"].strip()
        body = "\n\n\n".join(spans[part])
        needs_typing = typing_imports[part] and "TYPE_CHECKING" not in header
        typing_line = "from typing import TYPE_CHECKING\n" if needs_typing else ""
        text = f'"""{doc}\n"""\n\n{header.rstrip()}\n{typing_line}{intra}\n\n{body}\n'
        path = package_dir / f"{part}.py"
        path.write_text(text, encoding="utf-8")
        written.append(str(path))

    def by_part(names: list[str]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for name in names:
            grouped.setdefault(owner[name], []).append(name)
        return dict(sorted(grouped.items(), key=lambda kv: order.index(kv[0])))

    facade_imports = ""
    if spec.get("import_parts"):
        facade_imports += "".join(f"from {package} import {part} as {part}\n" for part in order)
    # A public name the source's own __all__ leaves out is still an attribute of the module, so
    # it is re-exported explicitly; otherwise ruff's fix would delete its import as unused.
    declared_names: set[str] | None = None
    if dropped:
        value = getattr(dropped[-1], "value", None)
        try:
            declared_names = set(ast.literal_eval(value)) if value is not None else None
        except ValueError:
            declared_names = None
    listed = [n for n in public_in_order if declared_names is None or n in declared_names]
    unlisted = [n for n in public_in_order if n not in listed]
    facade_imports += import_block(package, by_part(listed))
    facade_imports += import_block(
        package, by_part(unlisted + spec.get("facade_private", [])), reexport=True
    )
    if dropped:
        declared = "".join((ast.get_source_segment(src, node) or "") + "\n" for node in dropped)
    elif public_in_order:
        declared = (
            "__all__ = [\n" + "".join(f'    "{n}",\n' for n in sorted(public_in_order)) + "]\n"
        )
    else:
        declared = "__all__: tuple[str, ...] = ()\n"
    note = spec.get("facade_doc_note", "").strip()
    facade = (
        f'"""{docstring.strip()}\n\n{note}\n"""\n\nfrom __future__ import annotations\n\n'
        f"{facade_imports}\n{declared}"
    )
    source_path.write_text(facade, encoding="utf-8")
    written.append(str(source_path))
    subprocess.run(
        ["ruff", "check", "--fix", "--select", "F401,I001,RUF022", "-q", *written], check=False
    )
    for directive in directives:
        codes = directive.partition("noqa")[2].lstrip(":").strip()
        for written_path in written:
            flagged = not codes or subprocess.run(
                ["ruff", "check", "--select", codes.replace(" ", ""), "-q", written_path],
                capture_output=True,
                check=False,
            ).returncode
            if flagged:
                target = Path(written_path)
                target.write_text(
                    directive + target.read_text(encoding="utf-8"), encoding="utf-8"
                )
    for written_path in written:
        print(written_path, len(Path(written_path).read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    main()
