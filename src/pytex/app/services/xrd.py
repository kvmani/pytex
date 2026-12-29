"""Powder X-ray diffraction for the shared web and desktop workbench.

The application layer does not implement diffraction physics.  It validates a
human-scale request, calls :func:`pytex.diffraction.xrd.generate_xrd_pattern`,
and turns the resulting reflection objects and sampled profile into the common
``AppResult`` contract used by tables, hover cards, and exports.

The operations live in private part modules (``_xrd_powder``,
``_xrd_refinement``, ``_xrd_size_strain``, ``_xrd_lattice``,
``_xrd_identification``) over the shared ``_xrd_scan``, with their result stages in
``_xrd_stages`` and ``_xrd_identification_stages``, and the examples in
``_xrd_examples``. Importing this module imports them all, which registers the
operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _xrd_examples as _xrd_examples
from pytex.app.services import _xrd_identification as _xrd_identification
from pytex.app.services import _xrd_identification_stages as _xrd_identification_stages
from pytex.app.services import _xrd_lattice as _xrd_lattice
from pytex.app.services import _xrd_powder as _xrd_powder
from pytex.app.services import _xrd_refinement as _xrd_refinement
from pytex.app.services import _xrd_scan as _xrd_scan
from pytex.app.services import _xrd_size_strain as _xrd_size_strain
from pytex.app.services._xrd_scan import PATTERN_FILE_SUFFIXES as PATTERN_FILE_SUFFIXES

__all__: tuple[str, ...] = ()
