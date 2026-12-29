"""Residual stress by the sin²ψ method, for the shared web and desktop workbench.

The application layer does not implement the science. It validates a
human-scale request, resolves the stress-free spacing and the diffraction
elastic constants, calls
:func:`pytex.diffraction.xrd_residual_stress.residual_stress_pipeline`, and
turns the result into the common ``AppResult`` contract: headline numbers,
warnings, a staged report with figures, and a per-measurement table. The
"Printable report" and "Report + figures" exports of that result are the downloadable
report.

The operation lives in ``_xrd_stress_operation``, over ``_xrd_stress_inputs``,
``_xrd_stress_stages`` and ``_xrd_stress_result``, and the examples in
``_xrd_stress_examples``. Importing this module imports them all, which registers
the operation and examples.
"""

from __future__ import annotations

from pytex.app.services import _xrd_stress_examples as _xrd_stress_examples
from pytex.app.services import _xrd_stress_inputs as _xrd_stress_inputs
from pytex.app.services import _xrd_stress_operation as _xrd_stress_operation
from pytex.app.services import _xrd_stress_result as _xrd_stress_result
from pytex.app.services import _xrd_stress_stages as _xrd_stress_stages

__all__: tuple[str, ...] = ()
