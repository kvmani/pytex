"""HRTEM simulation service: multislice and CTF evaluation for double-corrected TEM.

The operations live in private part modules (``_hrem_image``, ``_hrem_ctf``,
``_hrem_series``) over the shared ``_hrem_specimen`` and ``_hrem_multislice``, and
the examples in ``_hrem_examples``. Importing this module imports them all, which
registers the operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _hrem_ctf as _hrem_ctf
from pytex.app.services import _hrem_examples as _hrem_examples
from pytex.app.services import _hrem_image as _hrem_image
from pytex.app.services import _hrem_multislice as _hrem_multislice
from pytex.app.services import _hrem_series as _hrem_series
from pytex.app.services import _hrem_specimen as _hrem_specimen
from pytex.app.services._hrem_multislice import MAX_WORKBENCH_GRID_POINTS, MAX_WORKBENCH_WORK
from pytex.app.services._hrem_series import MAX_SERIES_DEFOCI, MAX_SERIES_IMAGES
from pytex.app.services._hrem_specimen import MAX_SPECIMEN_ATOMS, STRUCTURE_FILE_SUFFIXES

__all__ = [
    "MAX_SERIES_DEFOCI",
    "MAX_SERIES_IMAGES",
    "MAX_SPECIMEN_ATOMS",
    "MAX_WORKBENCH_GRID_POINTS",
    "MAX_WORKBENCH_WORK",
    "STRUCTURE_FILE_SUFFIXES",
]
