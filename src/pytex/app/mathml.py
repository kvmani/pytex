# ruff: noqa: RUF001
"""Typeset equations for results: a small MathML tree, and its two printed forms.

Purpose
-------
Some results are only believable when the reader can follow the calculation:
the equation, the numbers substituted into it, the number that came out. Prose
cannot carry a 3x3 matrix, and a picture of an equation cannot be copied or
read by a screen reader. This module builds equations as a **MathML element
tree** in plain JSON, which

- the browser renders natively and offline (MathML Core; no script, no CDN),
- :func:`to_markup` writes into the printable HTML report, and
- :func:`to_latex` writes into the Markdown report as ``$$ ... $$``.

One tree, three surfaces, so the equation a reader judged on screen is the one
in the file.

Why a tree and not a TeX string
-------------------------------
A result crosses the service boundary as JSON and is read by a browser that
does not typeset TeX (``tests/unit/test_app_manifest.py`` rejects mathtext in a
result for that reason). A tree also makes the browser side safe by
construction: it builds elements from a whitelist of tags and attributes and
never parses markup, so no string in a result can become active content.

Where symbols come from
-----------------------
Registered quantities are written by name, :func:`symbol` ``("phi_1")``, and
converted from the mathtext form :mod:`pytex.core.symbols` holds; Miller indices
are converted from what :mod:`pytex.core.notation` writes. Neither is typed
here, which is the rule ``AGENTS.md`` sets for every surface.

Wire form
---------
A node is ``{"tag": ..., "text": ..., "font": ..., "attrs": {...}, "children": [...]}``
with only the keys it needs. ``font`` is one of :data:`FONTS` and is a property
of the glyphs, not of the tag: MathML Core renders only ``mathvariant="normal"``
reliably, so bold and sans-serif are applied by the renderer as CSS, and by
:func:`to_latex` as ``\\mathbf`` and ``\\mathsf``.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "ALLOWED_ATTRIBUTES",
    "ALLOWED_TAGS",
    "FONTS",
    "Node",
    "equation",
    "fenced",
    "frac",
    "from_mathtext",
    "function",
    "matrix",
    "matrix_of",
    "mi",
    "miller",
    "mn",
    "mo",
    "mtext",
    "number",
    "row",
    "space",
    "sub",
    "subsup",
    "sup",
    "symbol",
    "to_latex",
    "to_markup",
    "under",
    "validate",
    "vector",
]

Node = dict[str, Any]

#: The MathML Core elements a result may use. Anything else is refused when the
#: tree is built, and again by the browser renderer.
ALLOWED_TAGS = frozenset(
    {
        "math",
        "mrow",
        "mi",
        "mn",
        "mo",
        "mtext",
        "mspace",
        "msub",
        "msup",
        "msubsup",
        "mfrac",
        "msqrt",
        "mphantom",
        "mover",
        "munder",
        "mtable",
        "mtr",
        "mtd",
    }
)

#: Attributes a node may carry, all presentational.
ALLOWED_ATTRIBUTES = frozenset(
    {"display", "stretchy", "accent", "width", "lspace", "rspace", "form", "largeop"}
)

#: Glyph styles. ``None`` is MathML's default: a single-letter identifier in
#: italic, anything else upright.
FONTS = frozenset({"bold", "upright", "sans", "bold-italic"})

_LEAVES = frozenset({"mi", "mn", "mo", "mtext"})

#: The minus sign. A hyphen is not a minus: it is shorter, sits lower, and a
#: column of numbers using it does not align.
MINUS = "−"


# -- leaves ---------------------------------------------------------------------


def _leaf(tag: str, text: str, *, font: str | None = None, **attrs: str) -> Node:
    node: Node = {"tag": tag, "text": str(text)}
    if font is not None:
        if font not in FONTS:
            raise ValueError(f"Unknown font {font!r}; expected one of {sorted(FONTS)}.")
        node["font"] = font
    if attrs:
        node["attrs"] = dict(attrs)
    return node


def mi(text: str, *, font: str | None = None) -> Node:
    """An identifier: a variable, a function name, a label."""

    return _leaf("mi", text, font=font)


def mn(text: str) -> Node:
    """A number, as already formatted text."""

    return _leaf("mn", text)


def mo(text: str, **attrs: str) -> Node:
    """An operator, fence or separator."""

    return _leaf("mo", text, **attrs)


def mtext(text: str) -> Node:
    """Words inside an equation: upright, spaced as text."""

    return _leaf("mtext", text)


def space(width_em: float = 0.5) -> Node:
    """Horizontal space, in em."""

    return {"tag": "mspace", "attrs": {"width": f"{float(width_em):g}em"}}


def number(value: float, digits: int = 4) -> Node:
    """A real number to ``digits`` decimals, with a true minus sign.

    Negative zero is printed as zero: ``-0.0000`` in a matrix reads as a
    measurement of something negative.
    """

    if not math.isfinite(value):
        raise ValueError("Only finite numbers can be typeset.")
    text = f"{value:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return mn(text.replace("-", MINUS))


# -- structure ------------------------------------------------------------------


def _children(items: Iterable[Node | str]) -> list[Node]:
    nodes: list[Node] = []
    for item in items:
        nodes.append(mo(item) if isinstance(item, str) else item)
    return nodes


def row(*items: Node | str) -> Node:
    """A horizontal group. Bare strings are operators: ``row(a, "=", b)``."""

    return {"tag": "mrow", "children": _children(items)}


def sub(base: Node | str, script: Node | str) -> Node:
    """``base`` with a subscript."""

    return {"tag": "msub", "children": _children((base, script))}


def sup(base: Node | str, script: Node | str) -> Node:
    """``base`` with a superscript."""

    return {"tag": "msup", "children": _children((base, script))}


def subsup(base: Node | str, lower: Node | str, upper: Node | str) -> Node:
    """``base`` with both scripts."""

    return {"tag": "msubsup", "children": _children((base, lower, upper))}


def frac(numerator: Node | str, denominator: Node | str) -> Node:
    """A built-up fraction."""

    return {"tag": "mfrac", "children": _children((numerator, denominator))}


def under(base: Node | str, script: Node | str) -> Node:
    """A limit written under its operator: ``min`` over a set."""

    return {"tag": "munder", "children": _children((base, script))}


def fenced(content: Node, open_: str = "(", close: str = ")") -> Node:
    """``content`` between stretchy fences."""

    return row(
        mo(open_, stretchy="true", form="prefix"),
        content,
        mo(close, stretchy="true", form="postfix"),
    )


def matrix(values: Sequence[Sequence[float]] | Any, *, digits: int = 4) -> Node:
    """A numeric matrix in square brackets, every entry to ``digits`` decimals."""

    rows = [[float(value) for value in entry] for entry in values]
    if not rows or any(len(entry) != len(rows[0]) for entry in rows):
        raise ValueError("A matrix needs rows of one length.")
    # A column holding a negative entry gets an invisible minus in front of
    # its other entries -- LaTeX's \phantom{-} -- so the decimal points line up
    # whatever the renderer does with cell alignment.
    signed = [
        any(number(row_[column], digits)["text"].startswith(MINUS) for row_ in rows)
        for column in range(len(rows[0]))
    ]

    def cell(value: float, column: int) -> Node:
        entry = number(value, digits)
        if signed[column] and not entry["text"].startswith(MINUS):
            entry = row({"tag": "mphantom", "children": [mo(MINUS)]}, entry)
        return {"tag": "mtd", "children": [entry]}

    table = {
        "tag": "mtable",
        "children": [
            {"tag": "mtr", "children": [cell(value, column) for column, value in enumerate(entry)]}
            for entry in rows
        ],
    }
    return fenced(table, "[", "]")


def matrix_of(rows: Sequence[Sequence[Node | str]]) -> Node:
    """A matrix of expressions in square brackets, for symbolic entries."""

    entries = [list(entry) for entry in rows]
    if not entries or any(len(entry) != len(entries[0]) for entry in entries):
        raise ValueError("A matrix needs rows of one length.")
    table = {
        "tag": "mtable",
        "children": [
            {
                "tag": "mtr",
                "children": [{"tag": "mtd", "children": _children((cell,))} for cell in entry],
            }
            for entry in entries
        ],
    }
    return fenced(table, "[", "]")


def function(name: str, *argument: Node | str) -> Node:
    """A named function applied to its argument: ``cos ω``, ``tr(X)``.

    One argument that is a bare identifier, a number or a built-up fraction
    is written without parentheses, as the literature writes ``cos ω``;
    anything else is parenthesized.
    """

    head = mi(name, font="upright")
    if len(argument) == 1 and isinstance(argument[0], dict):
        only = argument[0]
        # A lone built-up fraction needs no parentheses: arccos (tr R - 1)/2.
        if only.get("tag") in {"mi", "mn", "mfrac"}:
            return row(head, mo("\u2061"), space(0.17), only)
    return row(head, mo("\u2061"), fenced(row(*argument)))


def vector(values: Sequence[float] | Any, *, digits: int = 4) -> Node:
    """A column vector."""

    return matrix([[float(value)] for value in values], digits=digits)


def equation(*items: Node | str) -> Node:
    """The root of one displayed equation."""

    node: Node = {"tag": "math", "attrs": {"display": "block"}, "children": [row(*items)]}
    validate(node)
    return node


# -- registered symbols and crystallographic notation ---------------------------

_GREEK: Mapping[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ϵ",
    "varepsilon": "ε",
    "eta": "η",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "ϕ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
}
_GREEK_TO_LATEX: Mapping[str, str] = {glyph: name for name, glyph in _GREEK.items()}

_FONT_COMMANDS: Mapping[str, str] = {
    "mathbf": "bold",
    "mathrm": "upright",
    "mathsf": "sans",
    "boldsymbol": "bold-italic",
}

#: Accents: the overbar of a negative index and the hat of a unit vector.
_ACCENTS: Mapping[str, str] = {"bar": "¯", "hat": "ˆ"}
_ACCENT_STRETCH: Mapping[str, str] = {"bar": "true", "hat": "false"}
_ACCENT_LATEX: Mapping[str, str] = {glyph: name for name, glyph in _ACCENTS.items()}

_TOKEN = re.compile(r"\\[A-Za-z]+|\\[;,! {}]|[A-Za-z]|[0-9]+(?:\.[0-9]+)?|\S")


class _Parser:
    """Recursive descent over the small mathtext subset the registries emit."""

    def __init__(self, source: str) -> None:
        self.tokens = _TOKEN.findall(source)
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise ValueError("Unexpected end of mathtext.")
        self.position += 1
        return token

    def group(self, font: str | None) -> list[Node]:
        if self.peek() == "{":
            self.take()
            nodes = self.sequence(font, closing="}")
            self.take()
            return nodes
        return [self.atom(font)]

    def sequence(self, font: str | None, closing: str | None = None) -> list[Node]:
        nodes: list[Node] = []
        while (token := self.peek()) is not None and token != closing:
            if token in {"_", "^"}:
                if not nodes:
                    raise ValueError("A script needs a base.")
                self.take()
                script = _single(self.group(None))
                base = nodes.pop()
                if token == "^" and base.get("tag") == "msub":
                    nodes.append(subsup(base["children"][0], base["children"][1], script))
                elif token == "_" and base.get("tag") == "msup":
                    nodes.append(subsup(base["children"][0], script, base["children"][1]))
                else:
                    nodes.append((sub if token == "_" else sup)(base, script))
                continue
            nodes.append(self.atom(font))
        return nodes

    def atom(self, font: str | None) -> Node:
        token = self.take()
        if token == "{":
            nodes = self.sequence(font, closing="}")
            self.take()
            return _single(nodes)
        if token.startswith("\\"):
            return self.command(token, font)
        return _plain_atom(token, font)

    def command(self, token: str, font: str | None) -> Node:
        """A backslash command: a font or accent over a group, a fraction, or a fixed symbol."""

        name = token[1:]
        if name in _FONT_COMMANDS:
            return _single(self.group(_FONT_COMMANDS[name]))
        if name in {"frac", "tfrac"}:
            numerator = _single(self.group(font))
            return frac(numerator, _single(self.group(font)))
        if name in _ACCENTS:
            return {
                "tag": "mover",
                "attrs": {"accent": "true"},
                "children": [
                    _single(self.group(font)),
                    mo(_ACCENTS[name], stretchy=_ACCENT_STRETCH[name]),
                ],
            }
        node = _command_symbol(name, font)
        if node is None:
            raise ValueError(f"Unsupported mathtext command {token!r}.")
        return node


def _command_symbol(name: str, font: str | None) -> Node | None:
    """The node of a command that stands alone (a space, brace, angle bracket or Greek letter).

    Returns ``None`` for a command this subset does not know.
    """

    if name in {";", ","}:
        return space(0.28 if name == ";" else 0.17)
    if name in {"{", "}"}:
        return mo(name, stretchy="false")
    if name == "langle":
        return mo("⟨", stretchy="false")
    if name == "rangle":
        return mo("⟩", stretchy="false")
    if name in _GREEK:
        glyph = _GREEK[name]
        upright = glyph.isupper() and font is None
        return mi(glyph, font="upright" if upright else font)
    return None


def _plain_atom(token: str, font: str | None) -> Node:
    """A number, a letter, or an operator (a hyphen is a true minus; brackets do not stretch)."""

    if token[0].isdigit():
        return mn(token)
    if token.isalpha():
        return mi(token, font=font)
    if token == "-":
        return mo(MINUS)
    if token == "*":
        return mo("*")
    return mo(token, stretchy="false") if token in "()[]<>" else mo(token)


def _single(nodes: list[Node]) -> Node:
    return nodes[0] if len(nodes) == 1 else row(*nodes)


def from_mathtext(source: str) -> Node:
    """Convert a registry mathtext body (no ``$``) into a MathML node.

    Supports what :mod:`pytex.core.symbols` and :mod:`pytex.core.notation` emit:
    letters, numbers, Greek commands, ``\\mathbf``/``\\mathrm``/``\\mathsf``/
    ``\\boldsymbol``, ``\\bar``, thin spaces, braces and scripts. Anything else
    is refused rather than shown wrongly.
    """

    parser = _Parser(source.strip().strip("$"))
    nodes = parser.sequence(None)
    if parser.peek() is not None:
        raise ValueError(f"Unbalanced mathtext: {source!r}.")
    return _single(nodes)


def symbol(name: str) -> Node:
    """A registered symbol, by its registry name."""

    from pytex.core.symbols import symbol_latex

    return from_mathtext(symbol_latex(name))


def miller(indices: Sequence[int], *, family: str = "plane", scope: str = "specific") -> Node:
    """Miller or Miller-Bravais indices, overbarred, as :mod:`pytex.core.notation` writes them."""

    from pytex.core.notation import format_miller_indices

    text = format_miller_indices(
        tuple(int(value) for value in indices), family=family, style="mathtext", scope=scope
    )
    return from_mathtext(text)


# -- validation and the two printed forms ----------------------------------------


def _validate_node_fields(node: Mapping[str, Any], tag: Any) -> None:
    """The tag, every key, every attribute and the font are ones a result may carry."""

    if tag not in ALLOWED_TAGS:
        raise ValueError(f"MathML tag {tag!r} is not allowed in a result.")
    for key in node:
        if key not in {"tag", "text", "font", "attrs", "children"}:
            raise ValueError(f"Unknown MathML node key {key!r}.")
    for attribute in node.get("attrs", {}):
        if attribute not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"MathML attribute {attribute!r} is not allowed in a result.")
    font = node.get("font")
    if font is not None and font not in FONTS:
        raise ValueError(f"Unknown font {font!r}.")


def validate(node: Mapping[str, Any]) -> None:
    """Refuse a tree with an unknown tag, attribute or font, or a malformed node."""

    tag = node.get("tag")
    _validate_node_fields(node, tag)
    if tag in _LEAVES:
        if not isinstance(node.get("text"), str) or "children" in node:
            raise ValueError(f"<{tag}> holds text and no children.")
        return
    if "text" in node:
        raise ValueError(f"<{tag}> holds children, not text.")
    for child in node.get("children", ()):
        validate(child)


_FONT_STYLE: Mapping[str, str] = {
    "bold": "font-weight:bold",
    "upright": "",
    "sans": "font-family:sans-serif",
    "bold-italic": "font-weight:bold;font-style:italic",
}


def to_markup(node: Mapping[str, Any]) -> str:
    """MathML markup for an HTML document, every text escaped."""

    tag = str(node["tag"])
    attrs = dict(node.get("attrs", {}))
    if tag == "math":
        attrs.setdefault("xmlns", "http://www.w3.org/1998/Math/MathML")
    font = node.get("font")
    if font is not None:
        attrs["mathvariant"] = "normal"
        style = _FONT_STYLE[str(font)]
        if style:
            attrs["style"] = style
    opening = tag + "".join(
        f' {key}="{html.escape(str(value), quote=True)}"' for key, value in attrs.items()
    )
    if tag in _LEAVES:
        return f"<{opening}>{html.escape(str(node['text']))}</{tag}>"
    if is_bracket_matrix(node):
        table = node["children"][1]
        inner = "".join(to_markup(child) for child in table.get("children", ()))
        classes = BRACKET_MATRIX_CLASS
        if not is_numeric_table(table):
            classes += f" {SYMBOLIC_MATRIX_CLASS}"
        return f'<mtable class="{classes}">{inner}</mtable>'
    inner = "".join(to_markup(child) for child in node.get("children", ()))
    return f"<{opening}>{inner}</{tag}>"


#: Class of a matrix whose square brackets are drawn by the stylesheet.
#:
#: A stretchy bracket needs an OpenType MATH font, which a Linux desktop often
#: lacks; there the bracket stays one line high beside a three-line matrix.
#: Borders drawn by CSS stretch with any font, so both the workbench and the
#: HTML report draw a bracketed matrix that way. The tree keeps the brackets as
#: operators, which is what the LaTeX form and a screen reader need.
BRACKET_MATRIX_CLASS = "math-bmatrix"


#: Class added to a bracketed matrix whose entries are expressions rather than
#: numbers (``cos ω``, ``-sin ω``, ``0``): those are centred, as a printed
#: matrix sets them, while a numeric matrix aligns its columns on the right.
SYMBOLIC_MATRIX_CLASS = "math-symbolic"


#: Operators that may sit inside a numeric matrix without making it symbolic:
#: the elision of a long data matrix and the times sign of a power of ten.
_NUMERIC_MARKS = frozenset({"⋮", "⋯", "…", "×"})


def is_numeric_table(node: Mapping[str, Any]) -> bool:
    """Whether every visible leaf of a table is a number (``mn``).

    A phantom minus, which only pads a column, is ignored. Mirrors
    ``isNumericTable`` in ``js/core/mathml.js``.
    """

    leaves: list[Mapping[str, Any]] = []

    def walk(current: Mapping[str, Any]) -> None:
        if current.get("tag") in {"mphantom", "msup"}:
            # A phantom pads a column; a power of ten (x 10⁻⁵) is part of its number.
            return
        if current.get("tag") in _LEAVES:
            # An elision mark or the x of a power of ten is not an entry.
            if not (current.get("tag") == "mo" and current.get("text") in _NUMERIC_MARKS):
                leaves.append(current)
        for child in current.get("children", ()):
            walk(child)

    walk(node)
    return bool(leaves) and all(leaf.get("tag") == "mn" for leaf in leaves)


def is_bracket_matrix(node: Mapping[str, Any]) -> bool:
    """Whether ``node`` is a table between stretchy square brackets."""

    children = list(node.get("children", ()))
    if node.get("tag") != "mrow" or len(children) != 3:
        return False
    first, middle, last = children
    return bool(
        middle.get("tag") == "mtable"
        and first.get("tag") == "mo"
        and first.get("text") == "["
        and last.get("tag") == "mo"
        and last.get("text") == "]"
    )


_OPERATOR_LATEX: Mapping[str, str] = {
    MINUS: "-",
    "×": r"\times",
    "⋅": r"\cdot",
    "∈": r"\in",
    "≤": r"\le",
    "≥": r"\ge",
    "≈": r"\approx",
    "∥": r"\parallel",
    "→": r"\to",
    "⟨": r"\langle",
    "⟩": r"\rangle",
    "{": r"\{",
    "}": r"\}",
    "‖": r"\|",
    "⁡": "",
    "°": r"^{\circ}",
    "⇒": r"\Rightarrow",
    "⋮": r"\vdots",
    "⋯": r"\cdots",
    "∑": r"\sum",
    "∫": r"\int",
    "±": r"\pm",
    "≡": r"\equiv",
    "∝": r"\propto",
    "⁢": "",
}

#: Function names in their LaTeX spelling.
_FUNCTION_LATEX: Mapping[str, str] = {
    "cos": r"\cos",
    "sin": r"\sin",
    "arccos": r"\arccos",
    "det": r"\det",
    "min": r"\min",
    "tr": r"\operatorname{tr}",
    "tan": r"\tan",
    "cot": r"\cot",
    "exp": r"\exp",
    "ln": r"\ln",
    "arcsin": r"\arcsin",
    "atan2": r"\operatorname{atan2}",
}

_FONT_LATEX: Mapping[str, str] = {
    "bold": r"\mathbf",
    "upright": r"\mathrm",
    "sans": r"\mathsf",
    "bold-italic": r"\boldsymbol",
}


def _latex_text(text: str) -> str:
    return "".join(
        "\\" + _GREEK_TO_LATEX[char] + " " if char in _GREEK_TO_LATEX else char for char in text
    ).strip()


def to_latex(node: Mapping[str, Any]) -> str:
    """LaTeX for the Markdown report (KaTeX/MathJax compatible)."""

    tag = node["tag"]
    if tag in {"mi", "mn", "mo", "mtext", "mspace"}:
        return _token_latex(node)
    children = list(node.get("children", ()))
    if tag in {"math", "mrow"}:
        return _latex_row(children)
    if tag in {"msub", "msup", "msubsup", "mfrac"}:
        return _script_latex(tag, children)
    if tag == "mphantom":
        return rf"\phantom{{{_latex_row(children)}}}"
    if tag == "msqrt":
        return rf"\sqrt{{{_latex_row(children)}}}"
    if tag == "mover":
        accent = _ACCENT_LATEX.get(str(children[1].get("text")), "bar")
        return rf"\{accent}{{{to_latex(children[0])}}}"
    if tag == "munder":
        return _under_latex(children)
    if tag == "mtable":
        return _table_latex(children)
    raise ValueError(f"No LaTeX form for <{tag}>.")


def _token_latex(node: Mapping[str, Any]) -> str:
    """A leaf element: identifier, number, operator, text or space."""

    tag = node["tag"]
    if tag == "mi":
        return _identifier_latex(node)
    if tag == "mn":
        return str(node["text"]).replace(MINUS, "-")
    if tag == "mo":
        text = str(node["text"])
        if text in _OPERATOR_LATEX:
            return _OPERATOR_LATEX[text]
        if text.isalpha():
            return rf"\operatorname{{{text}}}"
        return text
    if tag == "mtext":
        return rf"\text{{{node['text']}}}"
    return r"\;"


def _identifier_latex(node: Mapping[str, Any]) -> str:
    """A function name, a styled symbol, a single italic letter or an upright word."""

    text = str(node["text"])
    if text in _FUNCTION_LATEX:
        return _FUNCTION_LATEX[text]
    latex = _latex_text(text)
    font = node.get("font")
    if font is not None:
        return f"{_FONT_LATEX[str(font)]}{{{latex}}}"
    return latex if len(text) == 1 else rf"\mathrm{{{latex}}}"


def _script_latex(tag: str, children: list[Mapping[str, Any]]) -> str:
    """Subscripts, superscripts and fractions: a base and one or two attached parts."""

    if tag == "msub":
        return f"{{{to_latex(children[0])}}}_{{{to_latex(children[1])}}}"
    if tag == "msup":
        return f"{{{to_latex(children[0])}}}^{{{to_latex(children[1])}}}"
    if tag == "msubsup":
        return (
            f"{{{to_latex(children[0])}}}_{{{to_latex(children[1])}}}^{{{to_latex(children[2])}}}"
        )
    return rf"\frac{{{to_latex(children[0])}}}{{{to_latex(children[1])}}}"


def _under_latex(children: list[Mapping[str, Any]]) -> str:
    """A limit under a named operator (min, argmax, ...), or any other under-script."""

    base = children[0]
    if base.get("tag") == "mo" and str(base.get("text")).isalpha():
        name = str(base["text"])
        head = rf"\{name}" if name in {"min", "max", "lim", "sup", "inf"} else (
            rf"\operatorname*{{{name}}}"
        )
        return rf"{head}_{{{to_latex(children[1])}}}"
    return rf"\underset{{{to_latex(children[1])}}}{{{to_latex(base)}}}"


def _table_latex(children: list[Mapping[str, Any]]) -> str:
    """A matrix: cells separated by ampersands, rows by LaTeX line breaks."""

    rows = [
        " & ".join(_latex_row(cell.get("children", ())) for cell in entry.get("children", ()))
        for entry in children
    ]
    return r"\begin{matrix}" + r" \\ ".join(rows) + r"\end{matrix}"


def _latex_row(children: Iterable[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for child in children:
        if child.get("tag") == "mo" and (child.get("attrs") or {}).get("stretchy") == "true":
            fence = str(child["text"])
            form = (child.get("attrs") or {}).get("form")
            latex_fence = {"{": r"\{", "}": r"\}"}.get(fence, fence)
            parts.append((r"\left" if form == "prefix" else r"\right") + latex_fence)
            continue
        parts.append(to_latex(child))
    return " ".join(part for part in parts if part)
