"""Record what refactored functions return and draw, to show that a refactor changed nothing.

A refactor commit must not change any output (agent handoff protocol, section 9). This is the
instrument for that claim. Loaded as a pytest plugin, it wraps the functions named in
``RECORD_TARGETS`` and, on every call the tests make, appends one line to ``RECORD_OUT``::

    <test id> <TAB> <module.function> <TAB> <digest>

A target is ``module:function`` or ``module:Class.method``. The digest covers the return value,
or the exception raised (its type and message: for a validator the error is the behaviour), and
every matplotlib figure or axes passed in, rendered to SVG with a fixed hash salt and no date.
For a method it also covers the instance as the call left it, so a ``__post_init__`` that
normalises its fields, or a method that updates its object, is recorded by what it did. Run the
same tests once on the old tree and once on the new one, then compare the two recordings::

    git archive <old-commit> src | tar -x -C OLD
    ln -s "$PWD/fixtures" OLD/fixtures; ln -s "$PWD/schemas" OLD/schemas
    RECORD_TARGETS=pkg.mod:func,... RECORD_OUT=old.txt PYTHONPATH=.:OLD/src \\
        python -m pytest -p scripts.refactoring.record_calls -o pythonpath="OLD/src ." TESTS
    RECORD_TARGETS=pkg.mod:func,... RECORD_OUT=new.txt PYTHONPATH=. \\
        python -m pytest -p scripts.refactoring.record_calls TESTS
    python -m scripts.refactoring.record_calls compare old.txt new.txt

With ``RECORD_KEY_ORDER=1`` a dict is recorded in insertion order rather than sorted, for a
refactor of code whose dict order reaches the user (JSON, a report, a table). Run both trees with
the same ``PYTHONHASHSEED`` then, so a dict filled from a set of strings is filled in the same
order in both processes. ``RECORD_MASK_TIMES=1`` replaces every ISO 8601 timestamp inside a
recorded string with ``<time>``, for results that carry the moment they were made (provenance
``created_at``); the two runs are minutes apart, so those would always differ.
``RECORD_MASK=<regex>`` masks whatever else a run makes up, such as the random name ``tempfile``
gives an uploaded file (``/tmp/tmp[a-z0-9_]{8}``).
``RECORD_TEXT=1`` also stores each call's canonical text, and ``compare`` then shows where the
first differing call of a test departs, which is how to tell a path or a time from a real change.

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
_KEY_ORDER = os.environ.get("RECORD_KEY_ORDER", "") == "1"
_MASK_TIMES = os.environ.get("RECORD_MASK_TIMES", "") == "1"
_TEXT = os.environ.get("RECORD_TEXT", "") == "1"
_MASK = re.compile(os.environ["RECORD_MASK"]) if os.environ.get("RECORD_MASK") else None
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")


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


def _masked(text: str) -> str:
    """``text`` with what a run makes up (times, ``RECORD_MASK``) masked, when asked for."""

    if _MASK_TIMES:
        text = _TIMESTAMP.sub("<time>", text)
    return _MASK.sub("<masked>", text) if _MASK is not None else text


def canonical(
    value: Any, seen: frozenset[int] = frozenset(), depth: int = 0, *, key_order: bool | None = None
) -> str:
    """A text form of ``value`` that is equal for equal values, across processes.

    Dicts compare as mappings unless ``key_order`` (default: ``RECORD_KEY_ORDER=1``) asks for
    their insertion order to count as well.
    """

    ordered = _KEY_ORDER if key_order is None else key_order
    if depth > _MAX_DEPTH:
        return "<deep>"
    if isinstance(value, str):
        return repr(_masked(value))
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return repr(value)
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            inner = (canonical(v, seen, depth + 1, key_order=ordered) for v in value.ravel())
            return "ndo[" + ",".join(inner) + "]"
        data = np.ascontiguousarray(value).tobytes()
        return f"nd{value.shape}{value.dtype}:" + hashlib.sha256(data).hexdigest()[:16]
    drawn = _matplotlib_kind(value)
    if drawn is not None:
        return drawn
    if id(value) in seen:
        return "<cycle>"
    seen = seen | {id(value)}
    return _canonical_container(value, seen, depth, ordered)


def _canonical_container(value: Any, seen: frozenset[int], depth: int, ordered: bool) -> str:
    def inner(item: Any) -> str:
        return canonical(item, seen, depth + 1, key_order=ordered)

    if isinstance(value, dict):
        items = [(repr(k), inner(v)) for k, v in value.items()]
        if not ordered:
            items.sort()
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, list | tuple):
        return f"{type(value).__name__}[{','.join(inner(v) for v in value)}]"
    if isinstance(value, set | frozenset):
        return "set[" + ",".join(sorted(inner(v) for v in value)) + "]"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = [field.name for field in dataclasses.fields(value)]
        # Attributes a ``__post_init__`` sets beyond the declared fields are state too.
        names += sorted(set(getattr(value, "__dict__", {})) - set(names))
        fields = ",".join(f"{name}={inner(getattr(value, name, None))}" for name in names)
        return f"{type(value).__name__}({fields})"
    if isinstance(value, types.FunctionType | types.MethodType | type):
        return str(getattr(value, "__qualname__", repr(value)))
    state = getattr(value, "__dict__", None)
    if state is not None:
        return type(value).__name__ + inner(dict(state))
    return _ADDRESS.sub("", repr(value))


def _wrap(
    name: str, function: Callable[..., Any], *, method: bool = False, out: str | None = None
) -> Callable[..., Any]:
    """``function``, recording one digest per call; ``method`` adds the instance it leaves."""

    def record(outcome: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        kinds = (_matplotlib_kind(item) for item in (*args, *kwargs.values()))
        drawn = [kind for kind in kinds if kind and kind.startswith(("fig:", "ax:"))]
        state = [canonical(args[0])] if method and args else []
        text = "|".join([outcome, *state, *drawn])
        digest = hashlib.sha256(text.encode()).hexdigest()[:20]
        test = os.environ.get("PYTEST_CURRENT_TEST", "?").rsplit(" ", 1)[0]
        stored = "\t" + text.replace("\t", "\\t").replace("\n", "\\n") if _TEXT else ""
        with open(out or _OUT, "a", encoding="utf-8") as handle:
            handle.write(f"{test}\t{name}\t{digest}{stored}\n")

    @functools.wraps(function)
    def recorder(*args: Any, **kwargs: Any) -> Any:
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            record(f"raised:{type(error).__qualname__}:{_masked(str(error))}", args, kwargs)
            raise
        record(canonical(result), args, kwargs)
        return result

    return recorder


def _rebind_registered(original: Callable[..., Any], wrapped: Callable[..., Any]) -> None:
    """Point every registered operation whose handler is ``original`` at ``wrapped``.

    A decorator that files its handler in a registry (the workbench's ``@REGISTRY.operation``)
    keeps a reference of its own, which rebinding module attributes does not reach: calls
    dispatched through the registry would go unrecorded.
    """

    for loaded in list(sys.modules.values()):
        for value in list((getattr(loaded, "__dict__", None) or {}).values()):
            table = getattr(value, "_operations", None)
            if not isinstance(table, dict):
                continue
            for key, spec in list(table.items()):
                if getattr(spec, "handler", None) is original:
                    table[key] = dataclasses.replace(spec, handler=wrapped)


def install(targets: list[str], out: str | None = None) -> None:
    """Wrap every target: a function wherever a module holds it, a method on its class."""

    for target in targets:
        module_name, _, path = target.partition(":")
        owner: Any = importlib.import_module(module_name)
        *enclosing, attribute = path.split(".")
        for part in enclosing:
            owner = getattr(owner, part)
        label = f"{module_name}.{path}"
        if not enclosing:
            original = getattr(owner, attribute)
            wrapped = _wrap(label, original, out=out)
            for loaded in list(sys.modules.values()):
                namespace = getattr(loaded, "__dict__", None) or {}
                for key, bound in list(namespace.items()):
                    if bound is original:
                        setattr(loaded, key, wrapped)
            _rebind_registered(original, wrapped)
            continue
        if attribute not in vars(owner):
            raise ValueError(f"{label}: {owner.__qualname__} does not define {attribute} itself")
        raw = vars(owner)[attribute]
        if isinstance(raw, staticmethod | classmethod):
            setattr(owner, attribute, type(raw)(_wrap(label, raw.__func__, out=out)))
        else:
            setattr(owner, attribute, _wrap(label, raw, method=True, out=out))


def pytest_configure(config: Any) -> None:
    """Wrap every target named in ``RECORD_TARGETS``."""

    if os.path.exists(_OUT):
        os.remove(_OUT)
    import pytex

    with open(_OUT, "a", encoding="utf-8") as handle:
        handle.write(f"#pytex\t{pytex.__file__}\n")
    install(_TARGETS)


def load(path: str, *, texts: bool = False) -> dict[str, list[tuple[str, str]]]:
    """A recording, as ``{test id: [(function, digest), ...]}`` in call order.

    With ``texts`` the canonical text stands in for the digest (empty when not recorded).
    """

    calls: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            test, name, digest, *text = line.rstrip("\n").split("\t", 3)
            calls[test].append((name, (text[0] if text else "") if texts else digest))
    return calls


def _departure(old_text: str, new_text: str, width: int = 60) -> str:
    """Where two canonical texts part, with a little context on each side."""

    common = 0
    while common < min(len(old_text), len(new_text)) and old_text[common] == new_text[common]:
        common += 1
    start = max(0, common - width)
    return (
        f"    old: ...{old_text[start : common + width]}\n"
        f"    new: ...{new_text[start : common + width]}"
    )


def compare(old_path: str, new_path: str, *, explain: int = 3) -> int:
    """Print the tests whose recorded calls differ; return how many differ.

    For the first ``explain`` of them, a recording made with ``RECORD_TEXT=1`` also shows where
    the first differing call departs.
    """

    old, new = load(old_path), load(new_path)
    old_texts, new_texts = load(old_path, texts=True), load(new_path, texts=True)
    differing = sorted(test for test in old.keys() & new.keys() if old[test] != new[test])
    for position, test in enumerate(differing):
        print(f"DIFFERS {test}")
        if position >= explain:
            continue
        pairs = zip(old[test], new[test], old_texts[test], new_texts[test], strict=False)
        for (name, old_digest), (_, new_digest), (_, old_text), (_, new_text) in pairs:
            if old_digest != new_digest and old_text and new_text:
                print(f"  first differing call: {name}\n{_departure(old_text, new_text)}")
                break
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
