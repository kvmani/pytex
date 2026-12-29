"""Repository-wide test fixtures enforcing the hygiene rules of the development guide."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from hypothesis import HealthCheck, settings

# Property-based tests are deterministic by default: the same examples run on
# every machine and every run, so a failure in CI reproduces locally and a green
# run cannot turn red without a code change. Set HYPOTHESIS_PROFILE=explore to
# search new examples while developing; promote any failure it finds to an
# explicit `@example` so the default run keeps it. A test that sets its own
# `max_examples` overrides the profile, so it should write
# `max_examples=examples(n)` (tests/hypothesis_budget.py) to be explored too.
settings.register_profile(
    "pytex",
    derandomize=True,
    deadline=None,
    print_blob=True,
    suppress_health_check=(HealthCheck.too_slow,),
)
settings.register_profile("explore", deadline=None, max_examples=500, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "pytex"))


@pytest.fixture(autouse=True)
def _close_matplotlib_figures() -> Iterator[None]:
    """Close every matplotlib figure a test leaves open.

    Plotting tests create real figures; without this, figures accumulate
    across the session and matplotlib emits "More than 20 figures" resource
    warnings (development-guide finding 18). Closing after each test keeps
    memory flat and lets the warnings-as-errors policy stay strict.
    """

    yield
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.close("all")
