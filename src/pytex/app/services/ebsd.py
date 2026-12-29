"""EBSD orientation maps for the shared web and desktop workbench.

One operation, four orthogonal choices
--------------------------------------
An EBSD plotter could be a dozen operations — an IPF map, a KAM map, a boundary
map, a CI map — and it would be the wrong shape. What a user actually varies is
four independent things:

1. **What the colour means.** IPF along a chosen specimen direction, grain
   identity, or a scalar field rendered through a colour map: GROD, KAM, or a
   measured channel such as confidence index or fit.
2. **Whether a scalar modulates it.** Any coloured map can be darkened by any
   scalar channel, which is how an IPF map is made to show where the indexing
   was poor without giving up the orientation information.
3. **Whether the boundaries are drawn on top.** Any map at all, with the
   boundary network superimposed and classified into low- and high-angle.
4. **What counts as a grain**, which is one misorientation threshold and
   changes every derived quantity beneath it.

Declaring them as four parameters of :func:`ebsd.map` rather than as a dozen
operations is what makes "grain boundaries superimposed on a GROD map, greyed by
confidence index" reachable — a combination nobody would have thought to
enumerate, and the one a real analysis asks for.

How the map is delivered
------------------------
As a raster, because it *is* one: a crystal map on a regular grid has one
measurement per pixel, so the image is the data at its native resolution with no
interpolation anywhere. The boundary network travels separately as line segments
in map coordinates, since boundaries are geometry rather than pixels and must
stay sharp when the figure is zoomed.

The operations live in private part modules (``_ebsd_map``, ``_ebsd_summary``,
``_ebsd_distribution``, ``_ebsd_discrete``) over ``_ebsd_inputs`` and
``_ebsd_map_rows``, and the examples in ``_ebsd_examples``. Importing this module
imports them all, which registers the operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _ebsd_discrete as _ebsd_discrete
from pytex.app.services import _ebsd_distribution as _ebsd_distribution
from pytex.app.services import _ebsd_examples as _ebsd_examples
from pytex.app.services import _ebsd_inputs as _ebsd_inputs
from pytex.app.services import _ebsd_map as _ebsd_map
from pytex.app.services import _ebsd_map_rows as _ebsd_map_rows
from pytex.app.services import _ebsd_summary as _ebsd_summary
from pytex.app.services._ebsd_inputs import _imported_map as _imported_map
from pytex.app.services._ebsd_inputs import _source_parameters as _source_parameters

__all__: tuple[str, ...] = ()
