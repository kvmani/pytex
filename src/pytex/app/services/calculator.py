"""The crystallographic calculator: the questions a researcher asks daily.

What it does
    Interplanar and interdirection angles, plane-direction geometry, symmetry
    families, zone axes, d-spacing tables, and the same geometry *between* two
    phases of arbitrary space group once their relative orientation is stated.

When to use it
    This is the "look it up quickly" surface. Every operation takes a phase
    described by cell parameters and a point group — not a file — so it works
    for any material a user can write down, and every result comes back with
    the numbers in a table so it can leave the application as CSV or XLSX.

Conventions, stated once
    Plane angles are angles between plane *normals*, computed through the
    reciprocal metric, with antipodal equivalence, so they lie in [0°, 90°].
    Direction angles are computed through the direct metric and are reported
    with antipodal equivalence by default for the same reason: ``[110]`` and
    ``[-1-10]`` are the same line. Indices are rendered by
    :mod:`pytex.core.notation`, so overbars appear in labels and plain minus
    signs in machine-readable columns.

The operations live in private part modules (``_calculator_catalog``,
``_calculator_angles``, ``_calculator_indices``, ``_calculator_spacings``,
``_calculator_interphase``, ``_calculator_relationships``) over
``_calculator_labels``, and the examples in ``_calculator_examples``. Importing
this module imports them all, which registers the operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _calculator_angles as _calculator_angles
from pytex.app.services import _calculator_catalog as _calculator_catalog
from pytex.app.services import _calculator_examples as _calculator_examples
from pytex.app.services import _calculator_indices as _calculator_indices
from pytex.app.services import _calculator_interphase as _calculator_interphase
from pytex.app.services import _calculator_labels as _calculator_labels
from pytex.app.services import _calculator_relationships as _calculator_relationships
from pytex.app.services import _calculator_spacings as _calculator_spacings
from pytex.app.services._calculator_labels import KS_VARIANT_ANGLE_DEG as KS_VARIANT_ANGLE_DEG
from pytex.app.services._calculator_labels import KS_VARIANT_AXIS as KS_VARIANT_AXIS
from pytex.app.services._calculator_labels import _four_index as _four_index
from pytex.app.services._calculator_labels import (
    direction_label,
    family_label,
    phase_parameter,
    plane_label,
)
from pytex.app.services._calculator_relationships import _RELATIONSHIPS as _RELATIONSHIPS
from pytex.app.services._calculator_relationships import CUSTOM_RELATIONSHIP as CUSTOM_RELATIONSHIP
from pytex.app.services._calculator_relationships import RELATIONSHIP_NAMES as RELATIONSHIP_NAMES
from pytex.app.services._calculator_relationships import (
    custom_relationship_parameters as custom_relationship_parameters,
)
from pytex.app.services._calculator_relationships import (
    custom_relationship_request as custom_relationship_request,
)
from pytex.app.services._calculator_relationships import relationship_name as relationship_name
from pytex.app.services._calculator_relationships import (
    resolve_relationship as resolve_relationship,
)

__all__ = ["direction_label", "family_label", "phase_parameter", "plane_label"]
