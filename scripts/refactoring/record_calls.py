"""Record what refactored functions return and draw, to show that a refactor changed nothing.

A refactor commit must not change any output (agent handoff protocol, section 9). This is the
instrument for that claim. Loaded as a pytest plugin, it wraps the functions named in
``RECORD_TARGETS`` and, on every call the tests make, appends one line to ``RECORD_OUT``::

    <test id> <TAB> <module.function> <TAB> <digest>

The digest covers the return value and every matplotlib figure or axes passed in, rendered to
SVG with a fixed hash salt and no date. Run the same tests once on the old tree and once on the
new one, then compare the two recordings::

    git archive <old-commit> src | tar -x -C OLD
    ln -s "$PWD/fixtures" OLD/fixtures; ln -s "$PWD/schemas" OLD/schemas
    RECORD_TARGETS=pkg.mod:func,... RECORD_OUT=old.txt PYTHONPATH=.:OLD/src \\
        python -m pytest -p scripts.refactoring.record_calls -o pythonpath="OLD/src ." TESTS
    RECORD_TARGETS=pkg.mod:func,... RECORD_OUT=new.txt PYTHONPATH=. \\
        python -m pytest -p scripts.refactoring.record_calls TESTS
    python -m scripts.refactoring.record_calls compare old.txt new.txt

``-o pythonpath`` matters: the repository's pytest configuration puts ``src`` first on the path,
which would otherwise make the "old" run import the new code. The first line of each recording
names the ``pytex`` that was imported, so check it.

Two kinds of difference are not behaviour changes, and ``compare`` cannot tell them apart from
one. A value that embeds a path or a time differs between checkouts; re-run the call with both
versions in one process to settle it. Matplotlib artists are reduced to their type name, because
their state holds per-process callback ids; what they drew is in the SVG of the axes.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import importlib
import io
import os
import re
import sys
import types
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

_OUT = os.environ.get("RECORD_OUT", "calls.txt")
_TARGETS = [item for item in os.environ.get("RECORD_TARGETS", "").split(",") if item]
_ADDRESS = re.compile(r" at 0x[0-9a-f]+")
_MAX_DEPTH = 40


def _svg_digest(figure: Any) -> str:
    import matplotlib

    matplotlib.rcParams["svg.hashsalt"] = "pytex-record"
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    return hashlib.sha256(buffer.getvalue()).hexdigest()[:16]


def _matplotlib_kind(value: Any) -> str | None:
    """``fig:``/``ax:`` plus the SVG digest, ``artist:<type>``, or None for anything else."""

    try:
        from matplotlib.artist import Artist
        from matplotlib.axes import Axes
        from matplotlib.cm import ScalarMappable
        from matplotlib.figure import Figure
    except ImportError:  # pragma: no cover - matplotlib is a runtime dependency
        return None
    if isinstance(value, Figure):
        return "fig:" + _svg_digest(value)
    if isinstance(value, Axes):
        return "ax:" + _svg_digest(value.figure)
    if isinstance(value, Artist | ScalarMappable):
        return f"artist:{type(value).__name__}"
    return None


def canonical(value: Any, seen: frozenset[int] = frozenset(), depth: int = 0) -> str:
    """A text form of ``value`` that is equal for equal values, across processes."""

    if depth > _MAX_DEPTH:
        return "<deep>"
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return repr(value)
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return "ndo[" + ",".join(canonical(v, seen, depth + 1) for v in value.ravel()) + "]"
        data = np.ascontiguousarray(value).tobytes()
        return f"nd{value.shape}{value.dtype}:" + hashlib.sha256(data).hexdigest()[:16]
    drawn = _matplotlib_kind(value)
    if drawn is not None:
        return drawn
    if id(value) in seen:
        return "<cycle>"
    seen = seen | {id(value)}
    return _canonical_container(value, seen, depth)


def _canonical_container(value: Any, seen: frozenset[int], depth: int) -> str:
    if isinstance(value, dict):
        items = sorted((repr(k), canonical(v, seen, depth + 1)) for k, v in value.items())
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, list | tuple):
        inner = ",".join(canonical(v, seen, depth + 1) for v in value)
        return f"{type(value).__name__}[{inner}]"
    if isinstance(value, set | frozenset):
        return "set[" + ",".join(sorted(canonical(v, seen, depth + 1) for v in value)) + "]"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = ",".join(
            f"{f.name}={canonical(getattr(value, f.name, None), seen, depth + 1)}"
            for f in dataclasses.fields(value)
        )
        return f"{type(value).__name__}({fields})"
    if isinstance(value, types.FunctionType | types.MethodType | type):
        return str(getattr(value, "__qualname__", repr(value)))
    state = getattr(value, "__dict__", None)
    if state is not None:
        return type(value).__name__ + canonical(dict(state), seen, depth + 1)
    return _ADDRESS.sub("", repr(value))


def _wrap(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def recorder(*args: Any, **kwargs: Any) -> Any:
        result = function(*args, **kwargs)
        kinds = (_matplotlib_kind(item) for item in (*args, *kwargs.values()))
        drawn = [kind for kind in kinds if kind and kind.startswith(("fig:", "ax:"))]
        digest = hashlib.sha256("|".join([canonical(result), *drawn]).encode()).hexdigest()[:20]
        test = os.environ.get("PYTEST_CURRENT_TEST", "?").rsplit(" ", 1)[0]
        with open(_OUT, "a", encoding="utf-8") as handle:
            handle.write(f"{test}\t{name}\t{digest}\n")
        return result

    return recorder


def pytest_configure(config: Any) -> None:
    """Wrap every target, wherever a module holds a reference to it."""

    if os.path.exists(_OUT):
        os.remove(_OUT)
    import pytex

    with open(_OUT, "a", encoding="utf-8") as handle:
        handle.write(f"#pytex\t{pytex.__file__}\n")
    for target in _TARGETS:
        module_name, _, attribute = target.partition(":")
        original = getattr(importlib.import_module(module_name), attribute)
        wrapped = _wrap(f"{module_name}.{attribute}", original)
        for loaded in list(sys.modules.values()):
            namespace = getattr(loaded, "__dict__", None) or {}
            for key, bound in list(namespace.items()):
                if bound is original:
                    setattr(loaded, key, wrapped)


def load(path: str) -> dict[str, list[tuple[str, str]]]:
    """A recording, as ``{test id: [(function, digest), ...]}`` in call order."""

    calls: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            test, name, digest = line.rstrip("\n").split("\t")
            calls[test].append((name, digest))
    return calls


def compare(old_path: str, new_path: str) -> int:
    """Print the tests whose recorded calls differ; return how many differ."""

    old, new = load(old_path), load(new_path)
    differing = sorted(test for test in old.keys() & new.keys() if old[test] != new[test])
    for test in differing:
        print(f"DIFFERS {test}")
    only = {"ONLY OLD": old.keys() - new.keys(), "ONLY NEW": new.keys() - old.keys()}
    for label, missing in only.items():
        for test in sorted(missing):
            print(f"{label} {test}")
    both = old.keys() & new.keys()
    calls = sum(len(old[test]) for test in both)
    print(f"{len(both)} tests and {calls} calls in both recordings; {len(differing)} differ")
    return len(differing)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "compare":
        raise SystemExit("usage: python -m scripts.refactoring.record_calls compare OLD NEW")
    raise SystemExit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
