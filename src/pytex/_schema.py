"""Locate JSON contracts in installed distributions and source checkouts."""

from pathlib import Path


def schema_path(filename: str) -> Path:
    """Resolve one canonical schema, preferring resources shipped with the package."""
    package = Path(__file__).resolve().parent
    installed = package / "_schemas" / filename
    if installed.is_file():
        return installed
    source = package.parents[1] / "schemas" / filename
    if package.parent.name == "src" and source.is_file():
        return source
    raise FileNotFoundError(f"PyTex schema unavailable: {filename}")
