"""The refactoring tools in ``scripts/refactoring`` do what the handoff protocol relies on.

The module splitter and the family extractor rewrite source files, and the call recorder is the
evidence that a refactor changed no output, so each is checked on a small synthetic package.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scripts.refactoring.record_calls import canonical, compare, install, load

REPO_ROOT = Path(__file__).resolve().parents[2]

TOY_MODULE = '''"""A toy module: values, a model needing a later part at run time, a batch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Scale applied by every value.
_SCALE = 2.0


def _scaled(value: float) -> float:
    return _SCALE * value


@dataclass(frozen=True)
class Item:
    """One value."""

    value: float

    def doubled(self) -> float:
        """The scaled value."""

        return _scaled(self.value)

    def as_batch(self) -> Batch:
        """A batch holding only this item."""

        return Batch(values=np.array([self.value]))


@dataclass(frozen=True)
class Batch:
    """Several values."""

    values: np.ndarray

    def first(self) -> Item:
        """The first value as an item."""

        return Item(float(self.values[0]))
'''


@pytest.fixture
def toy_package(tmp_path: Path) -> Iterator[Path]:
    package = tmp_path / "toypkg"
    package.mkdir()
    (package / "__init__.py").write_text('"""Toy package."""\n', encoding="utf-8")
    (package / "big.py").write_text(TOY_MODULE, encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    yield tmp_path
    sys.path.remove(str(tmp_path))
    for name in [name for name in sys.modules if name.startswith("toypkg")]:
        del sys.modules[name]


def _run(module: str, *arguments: str, cwd: Path) -> str:
    # The child writes and the parent reads UTF-8 whatever the locale: on
    # Windows both would otherwise default to the ANSI code page.
    environment = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, "-m", module, *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return completed.stdout


def _line_of(source: str, text: str) -> int:
    return next(number for number, line in enumerate(source.splitlines(), 1) if text in line)


def test_a_split_keeps_the_import_path_and_breaks_the_run_time_cycle(toy_package: Path) -> None:
    batch_line = _line_of(TOY_MODULE, "class Batch:") - 1
    spec = {
        "source": "toypkg/big.py",
        "package": "toypkg",
        "parts": {
            "_items": {"doc": "Single values.", "ranges": [[10, batch_line - 2]]},
            "_batches": {"doc": "Batches.", "ranges": [[batch_line - 1, 999]]},
        },
        "facade_doc_note": "The implementation lives in private parts.",
    }
    (toy_package / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    output = _run("scripts.refactoring.split_module", "spec.json", cwd=toy_package)

    assert "local import in as_batch" in output
    facade = (toy_package / "toypkg" / "big.py").read_text(encoding="utf-8")
    assert '__all__ = [\n    "Batch",\n    "Item",\n]' in facade
    items = (toy_package / "toypkg" / "_items.py").read_text(encoding="utf-8")
    assert "#: Scale applied by every value." in items
    assert "if TYPE_CHECKING:" in items

    big = importlib.import_module("toypkg.big")
    item = big.Item(1.5)
    assert item.doubled() == 3.0
    assert isinstance(item.as_batch(), big.Batch)
    assert big.Batch(values=np.array([4.0])).first() == big.Item(4.0)


TOY_SERVICE = '''# ruff: noqa: RUF001
"""A toy service: it declares no public name and registers two handlers."""

from __future__ import annotations

from toypkg.registry import REGISTERED

__all__: tuple[str, ...] = ()

#: Shared with another module, which imports it from here.
_LABEL = "toy"

#: Public by its name, but deliberately not declared public.
LIMIT = 3


def _register(name: str) -> None:
    REGISTERED.append(f"{_LABEL}.{name}")


_register("first")


def _second_handler() -> str:
    return _LABEL


_register("second")

#: A Greek letter, which RUF001 flags, so this part alone needs the directive.
_PHASE = "\u03b1-Fe"
'''


def test_a_split_service_still_registers_in_order_and_keeps_shared_names(
    toy_package: Path,
) -> None:
    package = toy_package / "toypkg"
    (package / "registry.py").write_text(
        '"""Registry."""\n\nREGISTERED: list[str] = []\n', encoding="utf-8"
    )
    (package / "service.py").write_text(TOY_SERVICE, encoding="utf-8")
    second = _line_of(TOY_SERVICE, "def _second_handler")
    spec = {
        "source": "toypkg/service.py",
        "package": "toypkg",
        "parts": {
            "_service_first": {"doc": "First.", "ranges": [[1, second - 1]]},
            "_service_second": {"doc": "Second.", "ranges": [[second, 999]]},
        },
        "facade_doc_note": "Registered by private parts.",
        "facade_private": ["_LABEL", "_register"],
        "import_parts": True,
    }
    (toy_package / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    _run("scripts.refactoring.split_module", "spec.json", cwd=toy_package)

    facade = (package / "service.py").read_text(encoding="utf-8")
    assert "__all__: tuple[str, ...] = ()" in facade  # kept as declared, LIMIT left out
    assert "from toypkg._service_first import _LABEL as _LABEL\n" in facade
    assert "from toypkg._service_first import _register as _register\n" in facade
    assert "_service_second as _service_second" in facade
    for part in ("_service_first", "_service_second"):
        assert "__all__" not in (package / f"{part}.py").read_text(encoding="utf-8")
    assert "# ruff: noqa: RUF001" not in facade
    assert "# ruff: noqa" not in (package / "_service_first.py").read_text(encoding="utf-8")
    second_part = (package / "_service_second.py").read_text(encoding="utf-8")
    assert second_part.startswith("# ruff: noqa: RUF001\n")
    assert "from toypkg._service_first import _LABEL, _register" in (
        package / "_service_second.py"
    ).read_text(encoding="utf-8")

    service = importlib.import_module("toypkg.service")
    assert importlib.import_module("toypkg.registry").REGISTERED == ["toy.first", "toy.second"]
    assert service._LABEL == "toy"
    assert service.LIMIT == 3
    assert service._register is importlib.import_module("toypkg._service_first")._register


def test_extracting_a_family_imports_it_back_one_way(toy_package: Path) -> None:
    source = toy_package / "toypkg" / "big.py"
    _run(
        "scripts.refactoring.extract_family",
        str(source),
        "_scaling",
        "Scaling helpers.",
        "_SCALE,_scaled",
        cwd=toy_package,
    )

    host = source.read_text(encoding="utf-8")
    assert "from toypkg._scaling import _scaled" in host
    assert "_SCALE = 2.0" not in host
    moved = (toy_package / "toypkg" / "_scaling.py").read_text(encoding="utf-8")
    assert "#: Scale applied by every value." in moved
    assert importlib.import_module("toypkg.big").Item(2.0).doubled() == 4.0


def test_extracting_refuses_a_family_that_needs_what_stays(toy_package: Path) -> None:
    source = toy_package / "toypkg" / "big.py"
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _run(
            "scripts.refactoring.extract_family",
            str(source),
            "_part",
            "Part.",
            "_scaled",
            cwd=toy_package,
        )
    assert "names that stay: ['_SCALE']" in raised.value.stderr
    assert source.read_text(encoding="utf-8") == TOY_MODULE


@dataclass(frozen=True)
class _Sample:
    label: str
    values: np.ndarray


def test_the_canonical_form_separates_values_and_ignores_identity() -> None:
    first = _Sample("a", np.arange(3.0))
    assert canonical(first) == canonical(_Sample("a", np.arange(3.0)))
    assert canonical(first) != canonical(_Sample("a", np.arange(3.0) + 1e-12))
    assert canonical({"b": 1, "a": 2}) == canonical({"a": 2, "b": 1})
    # Where a dict's order reaches the user, the recording can be asked to keep it.
    reordered = canonical({"b": 1, "a": 2}, key_order=True)
    assert reordered != canonical({"a": 2, "b": 1}, key_order=True)
    assert canonical({"a": 2}, key_order=True) == canonical({"a": 2})

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    try:
        (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
        assert canonical(line) == "artist:Line2D"
        drawn_axes, drawn_figure = canonical(axes), canonical(figure)
        assert drawn_axes.startswith("ax:") and drawn_figure.startswith("fig:")
        assert drawn_axes.removeprefix("ax:") == drawn_figure.removeprefix("fig:")
    finally:
        plt.close(figure)


def test_the_canonical_form_can_mask_the_moment_a_result_was_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.refactoring.record_calls as record_calls

    made = {"created_at": "2026-12-29T16:03:24Z", "note": "fit at 2026-12-29 16:03:25.5+00:00"}
    later = {"created_at": "2026-12-29T16:05:01Z", "note": "fit at 2026-12-29 16:05:02.1+00:00"}
    assert canonical(made) != canonical(later)
    monkeypatch.setattr(record_calls, "_MASK_TIMES", True)
    assert canonical(made) == canonical(later)
    assert canonical({"created_at": "2026-12-29T16:03:24Z", "note": "fit"}) != canonical(made)

    import re

    upload, again = "/tmp/tmptoh0cvuk.ctf", "/tmp/tmp0n1ns4bg.ctf"
    assert canonical(upload) != canonical(again)
    monkeypatch.setattr(record_calls, "_MASK", re.compile(r"/tmp/tmp[a-z0-9_]{8}"))
    assert canonical(upload) == canonical(again) == repr("<masked>.ctf")
    assert canonical("/tmp/tmptoh0cvuk.ang") != canonical(upload)


def test_compare_reports_the_tests_whose_calls_differ(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    old, new = tmp_path / "old.txt", tmp_path / "new.txt"
    old.write_text("#pytex\told\nt1\tm.f\taaa\nt2\tm.f\tbbb\nt3\tm.f\tccc\n", encoding="utf-8")
    new.write_text("#pytex\tnew\nt1\tm.f\taaa\nt2\tm.f\tBBB\nt4\tm.f\tddd\n", encoding="utf-8")

    assert compare(str(old), str(new)) == 1
    printed = capsys.readouterr().out
    assert "DIFFERS t2" in printed
    assert "ONLY OLD t3" in printed
    assert "ONLY NEW t4" in printed

    # Recorded with their texts, the first differing call shows where it departs.
    old.write_text("t1\tm.f\taaa\tdict{'path':'/tmp/a/scan.ang','n':3}\n", encoding="utf-8")
    new.write_text("t1\tm.f\tbbb\tdict{'path':'/tmp/b/scan.ang','n':3}\n", encoding="utf-8")
    assert compare(str(old), str(new)) == 1
    printed = capsys.readouterr().out
    assert "first differing call: m.f" in printed
    assert "old: ...dict{'path':'/tmp/a/scan.ang'" in printed
    assert "new: ...dict{'path':'/tmp/b/scan.ang'" in printed


TOY_VALIDATOR = '''"""A toy validated window, as a ``__post_init__`` validator writes it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """A closed interval."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if self.high <= self.low:
            raise ValueError(f"high must exceed low, got {self.low} and {self.high}")
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "_width", self.high - self.low)

    @staticmethod
    def unit() -> Window:
        """The unit interval."""

        return Window(0, 1)

    @classmethod
    def around(cls, centre: float) -> Window:
        """A unit-wide window centred on ``centre``."""

        return cls(centre - 0.5, centre + 0.5)


def width(window: Window) -> float:
    """The width of ``window``."""

    return window.high - window.low
'''


def test_the_recorder_wraps_methods_and_records_errors_and_state(
    toy_package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (toy_package / "toypkg" / "window.py").write_text(TOY_VALIDATOR, encoding="utf-8")
    module = importlib.import_module("toypkg.window")
    out = tmp_path / "calls.txt"
    targets = ["Window.__post_init__", "Window.unit", "Window.around", "width"]
    install([f"toypkg.window:{target}" for target in targets], str(out))

    def digests(test: str, call: object) -> list[tuple[str, str]]:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", f"{test} (call)")
        try:
            call()  # type: ignore[operator]
        except ValueError:
            pass
        return load(str(out))[test]

    # A call is written when it returns, so a nested call comes first.
    unit = digests("unit", module.Window.unit)
    assert [name for name, _ in unit] == [
        "toypkg.window.Window.__post_init__",
        "toypkg.window.Window.unit",
    ]
    assert module.Window.unit() == module.Window(0.0, 1.0)  # still a staticmethod
    assert module.Window.around(2.0) == module.Window(1.5, 2.5)  # still a classmethod

    # The instance a ``__post_init__`` leaves is recorded, attributes beyond the fields included.
    same = digests("same", lambda: module.Window(0, 1))
    assert same[0][1] == unit[0][1]
    as_float = digests("as_float", lambda: module.Window(0, 1.0))
    assert as_float[0][1] != same[0][1]  # equal under ==, but ``high`` is a float now
    other = digests("other", lambda: module.Window(0.0, 2.0))
    assert other[0][1] != same[0][1]

    # A raised error is recorded, by type and message, and still raised.
    with pytest.raises(ValueError, match="high must exceed low"):
        module.Window(2.0, 1.0)
    first = digests("first", lambda: module.Window(2.0, 1.0))
    again = digests("again", lambda: module.Window(2.0, 1.0))
    reworded = digests("reworded", lambda: module.Window(3.0, 1.0))
    assert first == again and first != reworded

    measured = digests("width", lambda: module.width(module.Window(0.0, 2.0)))
    assert measured[-1][0] == "toypkg.window.width"

    with pytest.raises(ValueError, match="does not define"):
        install(["toypkg.window:Window.__str__"], str(out))  # inherited from object


TOY_REGISTRY = '''"""A toy registry that files handlers as ``@REGISTRY.operation`` does."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Spec:
    name: str
    handler: Callable[..., Any]
    summary: str


class Registry:
    def __init__(self) -> None:
        self._operations: dict[str, Spec] = {}

    def operation(self, name: str, summary: str) -> Callable[[Callable[..., Any]], Any]:
        def register(handler: Callable[..., Any]) -> Callable[..., Any]:
            self._operations[name] = Spec(name, handler, summary)
            return handler

        return register

    def run(self, name: str, **payload: Any) -> Any:
        return self._operations[name].handler(**payload)


REGISTRY = Registry()


@REGISTRY.operation("double", "Twice the value.")
def double(value: float) -> float:
    return 2.0 * value
'''


def test_the_recorder_reaches_a_handler_held_by_an_operation_registry(
    toy_package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (toy_package / "toypkg" / "registry.py").write_text(TOY_REGISTRY, encoding="utf-8")
    module = importlib.import_module("toypkg.registry")
    out = tmp_path / "calls.txt"
    install(["toypkg.registry:double"], str(out))

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "dispatched (call)")
    assert module.REGISTRY.run("double", value=3.0) == 6.0
    # Dispatched through the registry's own reference, the call is still recorded ...
    assert [name for name, _ in load(str(out))["dispatched"]] == ["toypkg.registry.double"]
    # ... and the rest of the registered operation is kept as it was.
    spec = module.REGISTRY._operations["double"]
    assert (spec.name, spec.summary) == ("double", "Twice the value.")
    assert spec.handler is module.double
