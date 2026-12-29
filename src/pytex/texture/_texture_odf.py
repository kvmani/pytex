"""ODF sections, the kernel ODF and its inversion report.

Private part of :mod:`pytex.texture.models`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    normalized_orientation_weights,
)
from pytex.core.lattice import CrystalPlane, phases_semantically_match
from pytex.core.orientation import Orientation, OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec
from pytex.texture._texture_densities import (
    KernelSpec,
    _orientation_dictionary_response,
    _pole_density_response_matrix,
    _projected_gradient_nonnegative_weights,
    random_pole_density,
)
from pytex.texture._texture_pole_figure import PoleFigure


@dataclass(frozen=True, slots=True)
class ODFSectionData:
    """ODF density sampled on constant-coordinate Bunge-Euler sections.

    ``section_kind`` names the sectioning coordinate: ``"phi2"`` (the
    default, constant-phi2 sections) or ``"sigma"`` (constant
    sigma = phi1 + phi2 sections). Each section is a density grid over
    (phi1, Phi); ``phi2_deg`` holds the per-section value of the sectioning
    coordinate (aliased as `section_values_deg`).
    """

    phi2_deg: np.ndarray
    phi1_deg: np.ndarray
    big_phi_deg: np.ndarray
    densities: np.ndarray
    normalized: bool = False
    section_kind: str = "phi2"

    def __post_init__(self) -> None:
        for name in ("phi2_deg", "phi1_deg", "big_phi_deg", "densities"):
            array = np.ascontiguousarray(np.asarray(getattr(self, name), dtype=np.float64))
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        expected = (self.phi2_deg.shape[0], self.big_phi_deg.shape[0], self.phi1_deg.shape[0])
        if self.densities.shape != expected:
            raise ValueError(
                "ODFSectionData.densities must have shape (n_sections, n_big_phi, n_phi1)."
            )
        if self.section_kind not in {"phi2", "phi1", "sigma"}:
            raise ValueError("ODFSectionData.section_kind must be 'phi2', 'phi1' or 'sigma'.")

    @property
    def horizontal_coordinate(self) -> str:
        """The Euler angle that runs across each section.

        ``"phi1"`` for constant-phi2 and constant-sigma sections, ``"phi2"`` for
        constant-phi1 sections. Its sampled values are stored in ``phi1_deg``
        whatever it is, so a section always reads as ``densities[i, Phi, across]``.
        """

        return "phi2" if self.section_kind == "phi1" else "phi1"

    @property
    def section_values_deg(self) -> np.ndarray:
        """Per-section value of the sectioning coordinate (phi2 or sigma)."""

        return self.phi2_deg

    @property
    def section_count(self) -> int:
        """Number of constant-coordinate sections in this data set."""

        return int(self.phi2_deg.shape[0])

    @property
    def max_density(self) -> float:
        """Largest ODF density over all sections, in multiples of random.

        The number quoted as texture strength, and the natural upper limit for a
        shared contour scale across sections.
        """

        return float(np.max(self.densities))


#: Largest query group pruned against one centre in the symmetrized ODF sum.
_QUERY_GROUP = 64


#: Half-angle radius (rad) below which a query group is not split further.
_QUERY_GROUP_RADIUS = 0.05


def _symmetric_support_copies(
    support_matrices: np.ndarray,
    *,
    crystal_operators: np.ndarray,
    specimen_operators: np.ndarray,
) -> np.ndarray:
    """``(copies, n, 4)`` quaternions of ``t g_i s`` for every ``t`` and ``s``."""

    from pytex.core.quaternions import matrices_to_quaternions

    return np.stack(
        [
            matrices_to_quaternions(
                np.einsum("ij,njk,kl->nil", left, support_matrices, right, optimize=True)
            )
            for left in specimen_operators
            for right in crystal_operators
        ],
        axis=0,
    )


def _symmetrized_kernel_density(
    query_quaternions: np.ndarray,
    copies: np.ndarray,
    weights: np.ndarray,
    kernel: KernelSpec,
    *,
    normalized: bool,
    max_block_elements: int = 4_000_000,
) -> np.ndarray:
    """``(1/|G_s||G_c|) sum_i w_i sum_{t,s} K(omega(g, t g_i s))`` at each query.

    ``copies`` holds the support's symmetry copies from
    :func:`_symmetric_support_copies`. Queries are processed in blocks, so
    memory stays at about ``max_block_elements`` floats however large the
    support. The rotation angle of ``g^T t g_i s`` comes from
    ``|q_g . q_{t g_i s}| = cos(omega / 2)``.
    """

    queries = np.asarray(query_quaternions, dtype=np.float64)
    query_count = queries.shape[0]
    copy_count = copies.shape[0]
    stacked = np.ascontiguousarray(copies.reshape(-1, 4))
    stacked_weights = np.tile(np.asarray(weights, dtype=np.float64), copy_count)
    kernel_of = kernel._half_cosine_function(normalized=normalized)
    density = np.zeros(query_count, dtype=np.float64)
    # Terms below the kernel's negligible level (1e-16 of the peak, 1e-10 for
    # the truncated series kernels) are skipped: they change a density by less
    # than the kernel's own accuracy, and for a narrow kernel they are almost
    # all pairs.
    threshold = kernel._negligible_half_cosine()
    cutoff = float(np.arccos(np.clip(threshold, 0.0, 1.0)))

    # A cheap closed-form kernel is evaluated on every surviving candidate,
    # which avoids a per-pair gather; a series kernel costs far more per value,
    # so only the pairs above its negligible level are evaluated.
    dense = kernel.name in {"de_la_vallee_poussin", "von_mises_fisher"}

    def accumulate(indices: np.ndarray, candidates: np.ndarray, weights_: np.ndarray) -> None:
        if candidates.shape[0] == 0:
            return
        rows_per_block = max(1, max_block_elements // candidates.shape[0])
        for start in range(0, indices.size, rows_per_block):
            part = indices[start : start + rows_per_block]
            half_cosines = np.abs(queries[part] @ candidates.T)
            np.minimum(half_cosines, 1.0, out=half_cosines)
            if dense:
                density[part] = kernel_of(half_cosines) @ weights_
                continue
            rows, columns = np.nonzero(half_cosines > threshold)
            values = kernel_of(half_cosines[rows, columns])
            density[part] = np.bincount(
                rows, weights=values * weights_[columns], minlength=part.size
            )

    if cutoff >= 0.5 * np.pi - 1e-9:
        # Heavy-tailed kernel: nothing can be pruned.
        accumulate(np.arange(query_count), stacked, stacked_weights)
        return np.asarray(density / copy_count, dtype=np.float64)

    # Hierarchical pruning. theta(p, q) = arccos|p . q| is a metric (half the
    # rotation angle), so a copy farther than cutoff + radius from a group's
    # centre is farther than cutoff from every query in the group: dropping it
    # is exact. Groups are split at the median along their principal axis, and
    # each child filters only the candidates its parent kept, so the pruning
    # cost shrinks with the candidate set instead of rescanning every copy.
    pending = [(np.arange(query_count), stacked, stacked_weights)]
    while pending:
        indices, candidates, candidate_weights = pending.pop()
        if indices.size == 0 or candidates.shape[0] == 0:
            continue
        group = queries[indices]
        aligned = np.where((group @ group[0])[:, None] < 0.0, -group, group)
        centre = aligned.sum(axis=0)
        centre /= max(float(np.linalg.norm(centre)), 1e-300)
        radius = float(np.max(np.arccos(np.clip(np.abs(group @ centre), 0.0, 1.0))))
        if cutoff + radius < 0.5 * np.pi:
            near = np.abs(candidates @ centre) >= np.cos(cutoff + radius) - 1e-12
            candidates, candidate_weights = candidates[near], candidate_weights[near]
        compact = radius <= _QUERY_GROUP_RADIUS or indices.size <= _QUERY_GROUP // 4
        if indices.size <= _QUERY_GROUP and compact:
            accumulate(indices, candidates, candidate_weights)
            continue
        offsets = aligned - aligned.mean(axis=0)
        axis = np.linalg.svd(offsets, full_matrices=False)[2][0]
        order = np.argsort(offsets @ axis, kind="stable")
        half = indices.size // 2
        pending.append((indices[order[:half]], candidates, candidate_weights))
        pending.append((indices[order[half:]], candidates, candidate_weights))
    return np.asarray(density / copy_count, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ODF:
    """A discrete kernel-density orientation distribution function.

    Purpose
    -------
    The orientation distribution represented as weighted support
    orientations convolved with a smoothing kernel — the natural
    representation for EBSD data, where every indexed point is one support
    orientation. Densities are in multiples of a random distribution, so a
    value of 1 means untextured.

    Attributes
    ----------
    orientations : OrientationSet
        The support. Its resolution bounds the angular detail representable.
    weights : np.ndarray
        One non-negative weight per support orientation, summing to a
        positive value.
    kernel : KernelSpec
        The smoothing kernel and halfwidth.
    specimen_symmetry : SymmetrySpec, optional
        Statistical specimen symmetry imposed, if any.
    provenance : ProvenanceRecord, optional

    See Also
    --------
    pytex.texture.HarmonicODF : The series-expansion representation, compact
        for symmetric materials and the natural form for convolution.
    """

    orientations: OrientationSet
    weights: np.ndarray
    kernel: KernelSpec = field(default_factory=KernelSpec)
    specimen_symmetry: SymmetrySpec | None = None
    provenance: ProvenanceRecord | None = None
    _support_copies: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        weights = as_float_array(self.weights, shape=(len(self.orientations),))
        if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("ODF weights must be finite and non-negative.")
        if not np.any(weights > 0):
            raise ValueError("ODF weights must sum to a positive value.")
        if (
            self.specimen_symmetry is not None
            and self.specimen_symmetry.reference_frame != self.orientations.specimen_frame
        ):
            raise ValueError(
                "ODF.specimen_symmetry.reference_frame must match the "
                "OrientationSet specimen frame."
            )
        object.__setattr__(self, "weights", weights)

    @classmethod
    def from_orientations(
        cls,
        orientations: OrientationSet,
        *,
        weights: ArrayLike | None = None,
        kernel: KernelSpec | None = None,
        specimen_symmetry: SymmetrySpec | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> ODF:
        """Build a discrete kernel-density ODF from an orientation set.

        Purpose
        -------
        The standard route from measured orientations to a continuous
        orientation distribution: each orientation contributes a smoothing
        kernel, and the sum is the estimated density.

        Parameters
        ----------
        orientations : OrientationSet
            The support. For EBSD data this is one orientation per indexed point.
        weights : ArrayLike, optional
            One weight per orientation — a confidence index or a grain area, for
            example. Uniform when omitted.
        kernel : KernelSpec, optional
            Smoothing kernel and halfwidth. The halfwidth is the central choice:
            too narrow and the ODF reproduces measurement noise, too wide and
            real texture components are smeared together. It should reflect the
            angular resolution of the measurement, not be tuned for appearance.
        specimen_symmetry : SymmetrySpec, optional
            Statistical specimen symmetry to impose; an assumption about the
            process, so off by default.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        ODF
        """

        default_weights = np.ones(len(orientations), dtype=np.float64)
        weights_value = (
            default_weights if weights is None else np.asarray(weights, dtype=np.float64)
        )
        return cls(
            orientations=orientations,
            weights=weights_value,
            kernel=KernelSpec() if kernel is None else kernel,
            specimen_symmetry=specimen_symmetry,
            provenance=orientations.provenance if provenance is None else provenance,
        )

    def _symmetry_copies(self) -> np.ndarray:
        """The support's crystal- and specimen-symmetry copies, computed once."""

        if self._support_copies is None:
            identity = np.eye(3, dtype=np.float64)[None]
            crystal = (
                identity
                if self.orientations.symmetry is None
                else np.asarray(self.orientations.symmetry.operators, dtype=np.float64)
            )
            specimen = (
                identity
                if self.specimen_symmetry is None
                else np.asarray(self.specimen_symmetry.operators, dtype=np.float64)
            )
            copies = _symmetric_support_copies(
                self.orientations.as_matrices(),
                crystal_operators=crystal,
                specimen_operators=specimen,
            )
            copies.setflags(write=False)
            object.__setattr__(self, "_support_copies", copies)
        assert self._support_copies is not None
        return self._support_copies

    @property
    def normalized_weights(self) -> np.ndarray:
        """Support weights normalized to sum to one, read-only.

        Makes the ODF a probability density over orientation space, so that
        volume fractions read directly as fractions.
        """

        normalized = normalized_orientation_weights(len(self.weights), self.weights)
        normalized = np.ascontiguousarray(normalized)
        normalized.setflags(write=False)
        return normalized

    def evaluate(
        self,
        orientations: Orientation | OrientationSet,
        *,
        symmetry_aware: bool = True,
        normalized: bool = False,
    ) -> np.ndarray | float:
        r"""Evaluate the ODF density at given orientations.

        Purpose
        -------
        The density ``f(g)`` in multiples of a random distribution — the number a
        texture-strength statement quotes.

        Parameters
        ----------
        orientations : Orientation or OrientationSet
            Query orientations. Must share the ODF support's crystal and specimen
            frames. A single orientation returns a scalar.
        symmetry_aware : bool
            Average the kernel over every symmetry-equivalent copy of each
            support orientation (default): crystal symmetry, and specimen
            symmetry when the ODF imposes one. Turning it off evaluates the
            kernel against the support as written, which makes the density
            depend on which symmetry branch the query happens to be in.
        normalized : bool
            Use the SO(3)-normalized kernel, so densities are in multiples of
            a random distribution (m.r.d.): a uniform texture reads 1 whatever
            the symmetry.

        Notes
        -----
        The density is the symmetrized kernel sum
        :math:`f(g) = \frac{1}{|G_s||G_c|} \sum_i w_i \sum_{t \in G_s}
        \sum_{s \in G_c} K(\omega(g, t\, g_i\, s))`, which integrates to one
        over SO(3) (Bunge 1982, ch. 4; the MTEX convention). Evaluating the
        kernel only at the smallest symmetry-reduced angle, as PyTex did
        before 2026-12-28, read a random texture as about :math:`|G_c|`
        m.r.d. and dropped the overlapping tails of broad or heavy-tailed
        kernels.

        Returns
        -------
        float or np.ndarray
        """

        query_set: OrientationSet
        scalar_output = False
        if isinstance(orientations, Orientation):
            query_set = OrientationSet.from_orientations([orientations])
            scalar_output = True
        else:
            query_set = orientations
        if query_set.crystal_frame != self.orientations.crystal_frame:
            raise ValueError("ODF queries must use the same crystal frame as the ODF support.")
        if query_set.specimen_frame != self.orientations.specimen_frame:
            raise ValueError("ODF queries must use the same specimen frame as the ODF support.")
        if query_set.phase is not None and self.orientations.phase is not None:
            if not phases_semantically_match(query_set.phase, self.orientations.phase):
                raise ValueError("ODF queries must use the same phase as the ODF support.")
        if (
            symmetry_aware
            and query_set.symmetry is not None
            and self.orientations.symmetry is not None
            and query_set.symmetry != self.orientations.symmetry
        ):
            raise ValueError(
                "Symmetry-aware ODF queries must use the same symmetry as the support."
            )
        density = _symmetrized_kernel_density(
            query_set.quaternions,
            self._symmetry_copies() if symmetry_aware else self.orientations.quaternions[None],
            self.normalized_weights,
            self.kernel,
            normalized=normalized,
        )
        density = np.ascontiguousarray(density)
        density.setflags(write=False)
        if scalar_output:
            return float(density[0])
        return density

    def phi2_sections(
        self,
        *,
        phi2_deg: ArrayLike = (0.0, 45.0, 65.0),
        phi1_max_deg: float = 90.0,
        big_phi_max_deg: float = 90.0,
        resolution_deg: float = 5.0,
        normalized: bool = False,
    ) -> ODFSectionData:
        """Sample the ODF density on constant-phi2 Bunge-Euler sections.

        Returns an `ODFSectionData` with the density on a
        ``(n_sections, n_big_phi, n_phi1)`` grid — the standard texture
        visualisation. Ranges default to the cubic ``[0, 90] deg`` domain; widen
        them for lower-symmetry crystals.
        """

        if resolution_deg <= 0.0:
            raise ValueError("resolution_deg must be strictly positive.")
        phi2_values = np.atleast_1d(np.asarray(phi2_deg, dtype=np.float64))
        phi1 = np.arange(0.0, phi1_max_deg + 1e-9, resolution_deg)
        big_phi = np.arange(0.0, big_phi_max_deg + 1e-9, resolution_deg)
        grid_phi1, grid_big_phi = np.meshgrid(phi1, big_phi, indexing="xy")
        sections = []
        for phi2 in phi2_values:
            euler = np.column_stack(
                [
                    grid_phi1.ravel(),
                    grid_big_phi.ravel(),
                    np.full(grid_phi1.size, float(phi2)),
                ]
            )
            query = OrientationSet.from_euler_angles(
                euler,
                crystal_frame=self.orientations.crystal_frame,
                specimen_frame=self.orientations.specimen_frame,
                symmetry=self.orientations.symmetry,
                phase=self.orientations.phase,
                convention="bunge",
                degrees=True,
            )
            density = np.asarray(
                self.evaluate(query, normalized=normalized), dtype=np.float64
            ).reshape(grid_big_phi.shape)
            sections.append(density)
        return ODFSectionData(
            phi2_deg=phi2_values,
            phi1_deg=phi1,
            big_phi_deg=big_phi,
            densities=np.stack(sections, axis=0),
            normalized=normalized,
        )

    def sigma_sections(
        self,
        *,
        sigma_deg: ArrayLike = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0),
        phi1_max_deg: float = 90.0,
        big_phi_max_deg: float = 90.0,
        resolution_deg: float = 5.0,
        normalized: bool = False,
    ) -> ODFSectionData:
        """Sample the ODF density on constant-sigma Bunge-Euler sections.

        Sigma sections fix ``sigma = phi1 + phi2`` and show the density over
        the (phi1, Phi) plane with ``phi2 = sigma - phi1`` (mod 360 deg) —
        the classic view for gamma-fibre-dominated (e.g. bcc rolling)
        textures. Returns an `ODFSectionData` with
        ``section_kind = "sigma"``.
        """

        if resolution_deg <= 0.0:
            raise ValueError("resolution_deg must be strictly positive.")
        sigma_values = np.atleast_1d(np.asarray(sigma_deg, dtype=np.float64))
        phi1 = np.arange(0.0, phi1_max_deg + 1e-9, resolution_deg)
        big_phi = np.arange(0.0, big_phi_max_deg + 1e-9, resolution_deg)
        grid_phi1, grid_big_phi = np.meshgrid(phi1, big_phi, indexing="xy")
        sections = []
        for sigma in sigma_values:
            phi2_flat = np.mod(float(sigma) - grid_phi1.ravel(), 360.0)
            euler = np.column_stack(
                [
                    grid_phi1.ravel(),
                    grid_big_phi.ravel(),
                    phi2_flat,
                ]
            )
            query = OrientationSet.from_euler_angles(
                euler,
                crystal_frame=self.orientations.crystal_frame,
                specimen_frame=self.orientations.specimen_frame,
                symmetry=self.orientations.symmetry,
                phase=self.orientations.phase,
                convention="bunge",
                degrees=True,
            )
            density = np.asarray(
                self.evaluate(query, normalized=normalized), dtype=np.float64
            ).reshape(grid_big_phi.shape)
            sections.append(density)
        return ODFSectionData(
            phi2_deg=sigma_values,
            phi1_deg=phi1,
            big_phi_deg=big_phi,
            densities=np.stack(sections, axis=0),
            normalized=normalized,
            section_kind="sigma",
        )

    def reconstruct_pole_figure(
        self,
        pole: CrystalPlane,
        *,
        include_symmetry_family: bool = True,
        antipodal: bool = True,
    ) -> PoleFigure:
        """The pole figure this ODF predicts for a given crystal plane.

        Purpose
        -------
        The forward projection from orientation space to pole space. Comparing a
        reconstructed pole figure against the measured one is the standard
        check on an ODF inversion — a good ODF must reproduce the data it came
        from.

        Parameters
        ----------
        pole : CrystalPlane
        include_symmetry_family : bool
            Include the whole ``{hkl}`` family (default), as a measurement does.
        antipodal : bool
            Treat opposite normals as the same pole (default).
        """

        return PoleFigure.from_orientations(
            self.orientations,
            pole,
            weights=self.normalized_weights,
            include_symmetry_family=include_symmetry_family,
            antipodal=antipodal,
            sample_symmetry=self.specimen_symmetry,
            provenance=self.provenance,
        )

    def reconstruct_pole_figures(
        self,
        poles: Sequence[CrystalPlane],
        *,
        include_symmetry_family: bool = True,
        antipodal: bool = True,
    ) -> tuple[PoleFigure, ...]:
        """Reconstructed pole figures for several planes.

        The batch form of :meth:`reconstruct_pole_figure`, applying the same
        conventions to every pole so the set is internally consistent.
        """

        return tuple(
            self.reconstruct_pole_figure(
                pole,
                include_symmetry_family=include_symmetry_family,
                antipodal=antipodal,
            )
            for pole in poles
        )

    def evaluate_pole_density(
        self,
        pole: CrystalPlane,
        sample_directions: ArrayLike,
        *,
        include_symmetry_family: bool = True,
        antipodal: bool = False,
    ) -> np.ndarray:
        """Pole density at chosen specimen directions, without binning.

        Purpose
        -------
        Evaluate the pole figure exactly where it is wanted — along a fibre, at a
        measured pole position, or on a supplied grid — instead of reconstructing
        a whole figure and interpolating.

        Parameters
        ----------
        pole : CrystalPlane
            Must share the ODF support's crystal frame and phase.
        sample_directions : ArrayLike
            ``(n, 3)`` specimen directions.
        include_symmetry_family : bool
            Include the whole ``{hkl}`` family (default).
        antipodal : bool
            Identify opposite normals, as Friedel's law does: the response is
            the mean of the ``h`` and ``-h`` responses. Off by default, because
            this method returns the raw kernel response and the caller owns
            the normalization through :func:`random_pole_density`, whose value
            the averaging does not change.
            :meth:`~pytex.texture.HarmonicODF.evaluate_pole_density`, which
            normalizes internally and therefore owns the convention itself,
            folds by default.

        Returns
        -------
        np.ndarray
            ``(n,)`` pole densities.
        """

        if self.orientations.crystal_frame != pole.phase.crystal_frame:
            raise ValueError("Pole density evaluation requires the same crystal frame as the pole.")
        if self.orientations.phase is not None and not phases_semantically_match(
            self.orientations.phase, pole.phase
        ):
            raise ValueError("Pole density evaluation requires the same phase as the ODF support.")
        response = _pole_density_response_matrix(
            self.orientations,
            pole=pole,
            sample_directions=sample_directions,
            kernel=self.kernel,
            include_symmetry_family=include_symmetry_family,
            antipodal=antipodal,
        )
        density = response @ self.normalized_weights
        density = np.ascontiguousarray(density, dtype=np.float64)
        density.setflags(write=False)
        return density

    def volume_fraction(
        self,
        center: Orientation,
        *,
        max_angle_deg: float,
        symmetry_aware: bool = True,
    ) -> float:
        """Fraction of the texture lying within a given angle of an orientation.

        Purpose
        -------
        The quantitative statement behind "the cube component makes up 18 percent
        of the texture": the summed normalized weight of all support orientations
        within ``max_angle_deg`` of the component centre.

        Parameters
        ----------
        center : Orientation
            The component's ideal orientation.
        max_angle_deg : float
            Angular radius defining the component. The result depends strongly on
            this radius, so it must be reported alongside the fraction for the
            number to mean anything.
        symmetry_aware : bool
            Use symmetry-reduced disorientation angles (default).

        Returns
        -------
        float
            A fraction in ``[0, 1]``.

        Notes
        -----
        Computed by hard cut-off on the discrete support, not by integrating the
        smoothed density, so it is a support-weight fraction rather than a
        kernel-integrated volume. The two agree closely when the support is dense
        relative to the kernel halfwidth.
        """

        query_set = OrientationSet.from_orientations([center])
        angles = query_set.misorientation_angles_to(
            self.orientations,
            symmetry_aware=symmetry_aware,
        )[0]
        mask = angles <= np.deg2rad(max_angle_deg)
        return float(np.sum(self.normalized_weights[mask]))

    @classmethod
    def invert_pole_figures(
        cls,
        pole_figures: Sequence[PoleFigure],
        *,
        orientation_dictionary: OrientationSet,
        kernel: KernelSpec | None = None,
        regularization: float = 1e-6,
        include_symmetry_family: bool = True,
        max_iterations: int = 500,
        tolerance: float = 1e-8,
        provenance: ProvenanceRecord | None = None,
    ) -> ODFInversionReport:
        """Estimate an ODF from measured pole figures (PF-to-ODF inversion).

        Purpose
        -------
        The classical inverse problem of quantitative texture analysis: X-ray and
        neutron diffraction measure pole figures, but the orientation
        distribution is what physical models need.

        Method and limits
        -----------------
        Builds the pole-density response of every dictionary orientation to every
        measured pole-figure point and solves the resulting non-negative,
        regularized least-squares system iteratively. The problem is
        ill-posed — pole figures are projections and lose the odd-order harmonic
        information — so the solution depends on the dictionary, the kernel, and
        the regularization, and several pole figures from different planes are
        needed to constrain it. Ghost correction and zero-range methods are not
        applied here; treat the result as a regularized estimate, not a unique
        inversion.

        Parameters
        ----------
        pole_figures : sequence of PoleFigure
            At least one; all must share a specimen frame with the dictionary.
            More independent poles give a better-conditioned problem. The
            intensities are taken to be pole densities in **multiples of a random
            distribution**, which is what a measured figure carries and what
            :meth:`PoleFigure.on_grid` produces. A scattered pole cloud whose
            intensities are per-pole *weights* is not on that scale; resample it
            onto a grid first.
        orientation_dictionary : OrientationSet
            The support the ODF is expressed on; its resolution bounds the
            achievable angular detail.
        kernel : KernelSpec, optional
            Smoothing kernel for the response model.
        regularization : float
            Tikhonov weight. Larger values give smoother, more stable, less
            detailed solutions.
        include_symmetry_family : bool
            Model the whole ``{hkl}`` family per pole figure (default), matching
            what the measurement contains.
        max_iterations : int
            Iteration cap for the solver.
        tolerance : float
            Convergence tolerance.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        ODFInversionReport
            The estimated ODF together with the residuals and convergence
            information needed to judge whether the fit is usable.
        """

        if not pole_figures:
            raise ValueError("ODF inversion requires at least one PoleFigure.")
        specimen_frame = orientation_dictionary.specimen_frame
        for pole_figure in pole_figures:
            if pole_figure.specimen_frame != specimen_frame:
                raise ValueError(
                    "All pole figures and the inversion dictionary must share a specimen frame."
                )
        inversion_kernel = KernelSpec() if kernel is None else kernel
        # The observations are pole densities in multiples of a random
        # distribution -- that is what a measured figure carries and what
        # PoleFigure.on_grid produces -- while the dictionary response is the raw
        # kernel sum, whose value for a random texture is the kernel's spherical
        # mean rather than one. The operator is put on the observations' scale
        # here. Without this the system is unfittable rather than merely
        # mis-scaled: the weights are constrained to sum to one, so the model
        # cannot absorb a factor of 64 (at a 12 degree halfwidth) into its
        # amplitude, and the solver stalls at a relative residual near 1 while
        # reporting convergence.
        kernel_mean = random_pole_density(inversion_kernel)
        blocks = [
            _orientation_dictionary_response(
                orientation_dictionary,
                pole_figure,
                inversion_kernel,
                include_symmetry_family=include_symmetry_family,
            )
            / kernel_mean
            for pole_figure in pole_figures
        ]
        system_matrix = np.vstack(blocks)
        observations = np.concatenate([pole_figure.intensities for pole_figure in pole_figures])
        if system_matrix.shape[0] != observations.shape[0]:
            raise ValueError("ODF inversion system matrix and observation vector are inconsistent.")
        weights, objective_history, converged = _projected_gradient_nonnegative_weights(
            system_matrix,
            observations,
            regularization=regularization,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        predicted = np.ascontiguousarray(system_matrix @ weights, dtype=np.float64)
        residual = predicted - observations
        residual_norm = float(np.linalg.norm(residual))
        common_sample_symmetry = pole_figures[0].sample_symmetry
        if any(
            pole_figure.sample_symmetry != common_sample_symmetry for pole_figure in pole_figures
        ):
            common_sample_symmetry = None
        odf = cls(
            orientations=orientation_dictionary,
            weights=weights,
            kernel=inversion_kernel,
            specimen_symmetry=common_sample_symmetry,
            provenance=orientation_dictionary.provenance if provenance is None else provenance,
        )
        return ODFInversionReport(
            odf=odf,
            residual_norm=residual_norm,
            objective_history=objective_history,
            iterations=int(objective_history.shape[0]),
            converged=converged,
            regularization=regularization,
            observation_count=int(observations.size),
            dictionary_size=len(orientation_dictionary),
            relative_residual_norm=float(
                residual_norm / max(float(np.linalg.norm(observations)), 1e-12)
            ),
            mean_absolute_error=float(np.mean(np.abs(residual))),
            max_absolute_error=float(np.max(np.abs(residual))),
            predicted_intensities=predicted,
            dictionary_coverage_ratio=float(
                observations.size / max(1, len(orientation_dictionary))
            ),
            provenance=provenance,
        )


def _require_inversion_fit_statistics(report: ODFInversionReport) -> None:
    """The residual norms and errors are non-negative."""

    if report.residual_norm < 0.0:
        raise ValueError("ODFInversionReport.residual_norm must be non-negative.")
    if report.relative_residual_norm < 0.0:
        raise ValueError("ODFInversionReport.relative_residual_norm must be non-negative.")
    if report.mean_absolute_error < 0.0:
        raise ValueError("ODFInversionReport.mean_absolute_error must be non-negative.")
    if report.max_absolute_error < 0.0:
        raise ValueError("ODFInversionReport.max_absolute_error must be non-negative.")


def _require_inversion_problem(report: ODFInversionReport) -> None:
    """Iterations, observations and dictionary entries are positive counts; weights not negative."""

    if report.iterations <= 0:
        raise ValueError("ODFInversionReport.iterations must be strictly positive.")
    if report.regularization < 0.0:
        raise ValueError("ODFInversionReport.regularization must be non-negative.")
    if report.observation_count <= 0:
        raise ValueError("ODFInversionReport.observation_count must be strictly positive.")
    if report.dictionary_size <= 0:
        raise ValueError("ODFInversionReport.dictionary_size must be strictly positive.")
    if report.dictionary_coverage_ratio <= 0.0:
        raise ValueError("ODFInversionReport.dictionary_coverage_ratio must be positive.")


@dataclass(frozen=True, slots=True)
class ODFInversionReport:
    """A PF-to-ODF inversion result together with the evidence to judge it.

    Purpose
    -------
    Pole-figure inversion is ill-posed, so an ODF alone is not a result. This
    carries the residuals, the convergence history, and the problem
    dimensions, so a reader can see whether the solution actually reproduces
    the measured data and how strongly it was regularized.

    Attributes
    ----------
    odf : ODF
        The estimated distribution.
    residual_norm, relative_residual_norm : float
        Absolute and normalized misfit against the measured pole densities.
    objective_history : np.ndarray
        Objective value per iteration; a history still descending at the end
        means the solver stopped early rather than converged.
    iterations : int
    converged : bool
    regularization : float
        The Tikhonov weight used; larger means smoother and less detailed.
    observation_count, dictionary_size : int
        The problem dimensions. A dictionary much larger than the
        observation count is underdetermined and leans on regularization.
    mean_absolute_error, max_absolute_error : float
    predicted_intensities : np.ndarray
        Pole densities the solution implies, for direct comparison against
        the measurement.
    provenance : ProvenanceRecord, optional
    """

    odf: ODF
    residual_norm: float
    objective_history: np.ndarray
    iterations: int
    converged: bool
    regularization: float
    observation_count: int
    dictionary_size: int
    relative_residual_norm: float
    mean_absolute_error: float
    max_absolute_error: float
    predicted_intensities: np.ndarray
    dictionary_coverage_ratio: float
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        history = as_float_array(self.objective_history, shape=(None,))
        predicted = as_float_array(self.predicted_intensities, shape=(self.observation_count,))
        if history.size == 0:
            raise ValueError("ODFInversionReport.objective_history must not be empty.")
        _require_inversion_fit_statistics(self)
        _require_inversion_problem(self)
        object.__setattr__(self, "objective_history", history)
        object.__setattr__(self, "predicted_intensities", predicted)
