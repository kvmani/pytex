"""Transformation variants: where they point, and how they differ from each other.

What it does
    Takes an orientation relationship and shows the *set* of child orientations
    one parent grain produces. Two views, because the two questions a variant
    set is asked are different questions.

    The **pole figure** answers "where do the child poles land?". Every variant
    contributes its whole symmetry family of a chosen child plane, projected
    into the parent frame, so the figure is directly comparable with a measured
    pole figure from the same parent grain. Variants can be coloured by packet,
    which is what makes the structure visible: under Kurdjumov-Sachs the 24
    variants fall into 4 packets of 6, one per member of the parent {111}
    family, and the packet is what a lath martensite micrograph shows as a
    block.

    The **intervariant misorientation spectrum** answers "what boundaries do
    these variants make with each other?". Two child grains descended from one
    parent can only meet at certain misorientations, and that discrete spectrum
    is what an EBSD misorientation histogram is compared against when deciding
    whether a region shares a parent.

When to use it
    Before interpreting a variant-selection argument, to know what no selection
    looks like. After indexing an EBSD map, to compare the measured boundary
    spectrum against the admissible one. When teaching why one parent grain
    gives 24 child orientations and only 4 apparent plate directions.

What every pole carries
    Its variant, its packet, its indices in the child crystal, its position on
    the projection and its polar and azimuthal angles — the same row the CSV
    export writes, so a hover and a file cannot disagree.

Layout
    The operations live in private part modules (``_variants_poles``,
    ``_variants_render``, ``_variants_composite``, ``_variants_measured``) and
    the examples in ``_variants_examples``. Importing this module imports them all,
    which registers the operations and examples. It also re-exports the private
    names other services use, so importing any of those services still registers
    this panel's examples first, as before the split.
"""

from __future__ import annotations

from pytex.app.services import _variants_composite as _variants_composite
from pytex.app.services import _variants_examples as _variants_examples
from pytex.app.services import _variants_measured as _variants_measured
from pytex.app.services import _variants_poles as _variants_poles
from pytex.app.services import _variants_render as _variants_render
from pytex.app.services._variants_composite import _axis_in_basis as _axis_in_basis
from pytex.app.services._variants_measured import _ANGLE_MEANINGS as _ANGLE_MEANINGS
from pytex.app.services._variants_measured import (
    _MEASURED_PAIR_PARAMETERS as _MEASURED_PAIR_PARAMETERS,
)
from pytex.app.services._variants_measured import _euler_angles as _euler_angles
from pytex.app.services._variants_measured import (
    _orientation_from_euler as _orientation_from_euler,
)
from pytex.app.services._variants_poles import _CANONICAL_CHILD as _CANONICAL_CHILD
from pytex.app.services._variants_poles import _CANONICAL_PARENT as _CANONICAL_PARENT
from pytex.app.services._variants_poles import _CANONICAL_RELATIONSHIP as _CANONICAL_RELATIONSHIP
from pytex.app.services._variants_poles import _CITATION_BUNGE as _CITATION_BUNGE
from pytex.app.services._variants_poles import _CITATION_MORITO as _CITATION_MORITO
from pytex.app.services._variants_poles import _PACKET_COLORS as _PACKET_COLORS

__all__: tuple[str, ...] = ()
