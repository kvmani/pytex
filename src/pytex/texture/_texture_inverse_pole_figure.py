"""Inverse pole figures.

Private part of :mod:`pytex.texture.models`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    normalize_vector,
    normalize_vectors,
)
from pytex.core.batches import VectorSet
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.orientation import OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec
from pytex.texture.projections import project_directions


@dataclass(frozen=True, slots=True)
class InversePoleFigure:
    """The distribution of a specimen direction over crystal directions.

    Purpose
    -------
    The complement of a pole figure: which crystal directions align with a
    chosen specimen axis. This is the representation behind IPF colouring and
    behind fibre-texture statements such as "a strong ``<111>`` fibre along
    ND".

    Attributes
    ----------
    sample_direction : np.ndarray
        The specimen axis; normalized on construction.
    crystal_directions : np.ndarray
        ``(n, 3)`` crystal-frame directions, folded into the fundamental
        sector when symmetry reduction was requested.
    intensities : np.ndarray
        ``(n,)`` densities.
    crystal_frame, specimen_frame : ReferenceFrame
    antipodal : bool
    crystal_symmetry : SymmetrySpec, optional
        Needed to draw the standard triangle; without it the figure is an
        unbounded scatter.
    provenance : ProvenanceRecord, optional
    """

    sample_direction: np.ndarray
    crystal_directions: np.ndarray
    intensities: np.ndarray
    crystal_frame: ReferenceFrame
    specimen_frame: ReferenceFrame
    antipodal: bool = True
    crystal_symmetry: SymmetrySpec | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        sample_direction = normalize_vector(self.sample_direction)
        crystal_directions = normalize_vectors(self.crystal_directions)
        intensities = as_float_array(self.intensities, shape=(crystal_directions.shape[0],))
        if self.crystal_frame.domain is not FrameDomain.CRYSTAL:
            raise ValueError("InversePoleFigure.crystal_frame must belong to the crystal domain.")
        if self.specimen_frame.domain is not FrameDomain.SPECIMEN:
            raise ValueError("InversePoleFigure.specimen_frame must belong to the specimen domain.")
        if np.any(~np.isfinite(intensities)) or np.any(intensities < 0.0):
            raise ValueError("InversePoleFigure intensities must be finite and non-negative.")
        if (
            self.crystal_symmetry is not None
            and self.crystal_symmetry.reference_frame != self.crystal_frame
        ):
            raise ValueError(
                "InversePoleFigure.crystal_symmetry.reference_frame must match crystal_frame."
            )
        object.__setattr__(self, "sample_direction", sample_direction)
        object.__setattr__(self, "crystal_directions", crystal_directions)
        object.__setattr__(self, "intensities", intensities)

    @classmethod
    def from_orientations(
        cls,
        orientations: OrientationSet,
        sample_direction: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        reduce_by_symmetry: bool = True,
        antipodal: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> InversePoleFigure:
        """Build an inverse pole figure from measured or modelled orientations.

        Purpose
        -------
        Map a fixed specimen direction through every orientation into the crystal
        frame — the representation behind IPF colouring and behind fibre-texture
        statements such as "a <111> fibre along ND".

        Parameters
        ----------
        orientations : OrientationSet
        sample_direction : ArrayLike
            The specimen axis; normalized internally.
        weights : ArrayLike, optional
            One weight per orientation; uniform when omitted.
        reduce_by_symmetry : bool
            Fold the resulting crystal directions into the symmetry fundamental
            sector (default) — what makes the standard triangle standard.
        antipodal : bool
            Treat a direction and its reverse as equivalent (default).
        provenance : ProvenanceRecord, optional

        Returns
        -------
        InversePoleFigure
        """

        normalized_sample_direction = normalize_vector(sample_direction)
        intensities = (
            as_float_array(np.ones(len(orientations)), shape=(len(orientations),))
            if weights is None
            else as_float_array(weights, shape=(len(orientations),))
        )
        crystal_directions = orientations.map_sample_directions_to_crystal(
            normalized_sample_direction
        )
        if reduce_by_symmetry and orientations.symmetry is not None:
            crystal_directions = orientations.symmetry.reduce_vectors_to_fundamental_sector(
                crystal_directions,
                antipodal=antipodal,
            )
        crystal_direction_array = (
            crystal_directions.values
            if isinstance(crystal_directions, VectorSet)
            else crystal_directions
        )
        return cls(
            sample_direction=normalized_sample_direction,
            crystal_directions=crystal_direction_array,
            intensities=intensities,
            crystal_frame=orientations.crystal_frame,
            specimen_frame=orientations.specimen_frame,
            antipodal=antipodal,
            crystal_symmetry=orientations.symmetry,
            provenance=orientations.provenance if provenance is None else provenance,
        )

    def project(self, *, method: str = "equal_area") -> np.ndarray:
        """Project the crystal directions onto the plotting plane.

        See :meth:`PoleFigure.project` for the projection methods and their
        respective uses.
        """

        return project_directions(
            self.crystal_directions,
            method=method,
            antipodal=self.antipodal,
        )

    @property
    def sector_vertices(self) -> np.ndarray | None:
        """Corner directions of the symmetry fundamental sector, or ``None``.

        ``None`` when no crystal symmetry is attached, in which case there is no
        standard triangle to draw.
        """

        if self.crystal_symmetry is None:
            return None
        return self.crystal_symmetry.fundamental_sector(antipodal=self.antipodal).vertices

    def project_sector_vertices(self, *, method: str = "equal_area") -> np.ndarray | None:
        """The fundamental-sector corners projected onto the plotting plane.

        Used to draw the standard-triangle outline in the same projection as the
        data. ``None`` when no crystal symmetry is attached.
        """

        if self.sector_vertices is None:
            return None
        return project_directions(
            self.sector_vertices,
            method=method,
            antipodal=self.antipodal,
        )
