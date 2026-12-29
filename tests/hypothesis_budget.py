"""Example budgets for property-based tests that honour the explore profile.

An explicit ``@settings(max_examples=...)`` on a test overrides the active
Hypothesis profile, so ``HYPOTHESIS_PROFILE=explore`` (see ``conftest.py``)
would leave every such test at its default budget. Writing
``@settings(max_examples=examples(40))`` keeps the cheap deterministic default
for the ordinary run and searches ``EXPLORE_EXAMPLES`` examples when exploring.
"""

from __future__ import annotations

import os

EXPLORE_EXAMPLES = 500


def examples(default: int) -> int:
    """``default`` in the ordinary run, ``EXPLORE_EXAMPLES`` under the explore profile."""

    return EXPLORE_EXAMPLES if os.environ.get("HYPOTHESIS_PROFILE") == "explore" else default
