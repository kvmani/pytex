"""Versioned JSON contracts for the canonical data model.

:func:`to_json_contract` and :func:`from_json_contract` serialize frames,
symmetry, lattices, phases, orientations, patterns and other stable objects
to JSON payloads that carry a schema id and version; reading one back
re-runs every construction-time check, so a tampered payload is refused.

The implementation lives in private part modules: one per family of contracts
(``_contract_frames``, ``_contract_crystal``, ``_contract_orientations``,
``_contract_texture``, ``_contract_diffraction``) and ``_contract_registry``,
which maps each type to its serializer and each ``schema_id`` to its
deserializer. Every public name is importable from here.
"""

from __future__ import annotations

from pytex._contract_frames import JSON_CONTRACT_SCHEMA_VERSION
from pytex._contract_registry import (
    from_json_contract,
    read_json_contract,
    to_json_contract,
    write_json_contract,
)

__all__ = [
    "JSON_CONTRACT_SCHEMA_VERSION",
    "from_json_contract",
    "read_json_contract",
    "to_json_contract",
    "write_json_contract",
]
