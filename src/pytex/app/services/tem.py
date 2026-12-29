"""The TEM pattern solver: from a picked pattern to the next zone axis.

The workflow this implements is the one a microscopist actually performs, in
order:

1. **Calibrate.** Say what the picked coordinates mean — pixels, millimetres, or
   already-reciprocal — and supply the camera constant that scales them.
2. **Pick.** Mark the transmitted beam and the spots. This happens in the
   browser; what arrives here is a list of coordinates.
3. **Index.** Decide which phase, which zone axis, and which reflection each
   spot is, with residuals and the alternatives that were rejected.
4. **Navigate.** From the orientation that indexing established, work out the
   alpha and beta tilts that reach the next zone axis, which axes lie on the
   way, and whether the stage can get there at all.

Steps 3 and 4 are the ones worth automating. Indexing by hand means measuring
ratios and angles against tables; tilt planning by hand means composing two
non-orthogonal holder rotations in your head and then discovering, ten minutes
in, that the target was outside the beta range all along. Both are exactly the
kind of thing a computer should do while the microscope time is running.

Everything here is a thin surface over :mod:`pytex.diffraction.solving` and
:mod:`pytex.tem`; no crystallography is implemented in this module.

Layout: the operations live in private part modules (``_tem_saed``,
``_tem_indexing``, ``_tem_navigation``, ``_tem_stereogram``, ``_tem_kikuchi``),
over the shared ``_tem_inputs`` and ``_tem_geometry``, and the examples in
``_tem_examples``. Importing this module imports them all, which registers the
operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _tem_examples as _tem_examples
from pytex.app.services import _tem_geometry as _tem_geometry
from pytex.app.services import _tem_indexing as _tem_indexing
from pytex.app.services import _tem_inputs as _tem_inputs
from pytex.app.services import _tem_kikuchi as _tem_kikuchi
from pytex.app.services import _tem_navigation as _tem_navigation
from pytex.app.services import _tem_saed as _tem_saed
from pytex.app.services import _tem_stereogram as _tem_stereogram
from pytex.app.services._tem_inputs import measured_pattern_from_picks

__all__ = [
    "measured_pattern_from_picks",
]
