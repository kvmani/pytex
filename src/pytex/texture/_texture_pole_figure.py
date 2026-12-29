"""Pole figures and their differences.

Private part of :mod:`pytex.texture.models`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    normalize_vectors,
    unit_vectors,
)
from pytex.core.batches import VectorSet
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalPlane, phases_semantically_match
from pytex.core.notation import format_plane_family_indices, format_plane_indices
from pytex.core.orientation import OrientationSet, Rotation
from pytex.core.provenance import ProvenanceRecord
from pytex.core.sphere import S2Grid
from pytex.core.symmetry import SymmetrySpec
from pytex.texture._texture_densities import (
    _POLE_FIGURE_SAMPLINGS,
    _RESAMPLING_ESTIMATORS,
    DEFAULT_RESAMPLING_HALFWIDTH_DEG,
    PoleFigureSampling,
    ResamplingEstimator,
    _resample_directions,
    _spherical_kappa_from_halfwidth,
)
from pytex.texture.projections import project_directions


@dataclass(frozen=True, slots=True)
class PoleFigure:
    """The distribution of a crystal plane normal over specimen directions.

    Purpose
    -------
    The classical texture representation: where a given ``{hkl}`` points in
    the specimen, as measured by diffraction or computed from orientations.

    Attributes
    ----------
    pole : CrystalPlane
        The plane whose normal is represented.
    sample_directions : np.ndarray
        ``(n, 3)`` specimen-frame directions.
    intensities : np.ndarray
        ``(n,)`` pole densities at those directions.
    specimen_frame : ReferenceFrame
    antipodal : bool
        Whether opposite normals are treated as the same pole — the
        convention that permits a one-hemisphere plot.
    sample_symmetry : SymmetrySpec, optional
        Statistical specimen symmetry imposed, if any. Imposing it is an
        assumption about the process, so it is recorded rather than implied.
    include_symmetry_family : bool
        Whether the whole ``{hkl}`` orbit is represented or only the single
        plane. It decides the correct notation — a family is ``{hkl}``, a
        single plane ``(hkl)`` — which titles and prose read rather than
        assume.
    sampling : str
        How ``intensities`` is to be read: ``"scattered_poles"`` (per-pole
        weights of a pole cloud, the default and what
        :meth:`from_orientations` produces) or ``"sampled_density"`` (pole
        densities already evaluated at ``sample_directions``, what a
        diffractometer raster or an ODF evaluation produces). The two demand
        different resampling estimators, so the reading is recorded rather
        than guessed. See :data:`PoleFigureSampling`.
    provenance : ProvenanceRecord, optional

    Notes
    -----
    Two pole figures can be combined arithmetically only once they share a
    support. Use :meth:`on_grid` to resample both onto one
    :class:`~pytex.core.sphere.S2Grid`, and :meth:`normalize_to_mrd` to put
    their magnitudes on the physical multiples-of-random scale, before using
    the arithmetic operators.
    """

    pole: CrystalPlane
    sample_directions: np.ndarray
    intensities: np.ndarray
    specimen_frame: ReferenceFrame
    antipodal: bool = True
    sample_symmetry: SymmetrySpec | None = None
    provenance: ProvenanceRecord | None = None
    #: Whether the plotted poles are the whole symmetry-related orbit of
    #: ``pole`` (the usual case, and what a measured pole figure contains) or
    #: only that single plane. It changes the correct notation for the
    #: quantity: a family is written ``{hkl}``, a single plane ``(hkl)``. Titles
    #: and prose read this rather than assuming.
    includes_symmetry_family: bool = True
    #: How ``intensities`` is to be read; see :data:`PoleFigureSampling`. The
    #: default is the pole-cloud reading, which is what the dominant
    #: constructor :meth:`from_orientations` produces.
    sampling: PoleFigureSampling = "scattered_poles"

    def __post_init__(self) -> None:
        sample_directions = unit_vectors(self.sample_directions)
        intensities = as_float_array(self.intensities, shape=(sample_directions.shape[0],))
        if self.specimen_frame.domain is not FrameDomain.SPECIMEN:
            raise ValueError("PoleFigure.specimen_frame must belong to the specimen domain.")
        if np.any(~np.isfinite(intensities)) or np.any(intensities < 0.0):
            raise ValueError("PoleFigure intensities must be finite and non-negative.")
        if self.sampling not in _POLE_FIGURE_SAMPLINGS:
            raise ValueError("PoleFigure.sampling must be 'scattered_poles' or 'sampled_density'.")
        if (
            self.sample_symmetry is not None
            and self.sample_symmetry.reference_frame != self.specimen_frame
        ):
            raise ValueError(
                "PoleFigure.sample_symmetry.reference_frame must match specimen_frame."
            )
        object.__setattr__(self, "sample_directions", sample_directions)
        object.__setattr__(self, "intensities", intensities)

    @classmethod
    def from_orientations(
        cls,
        orientations: OrientationSet,
        pole: CrystalPlane,
        *,
        weights: ArrayLike | None = None,
        include_symmetry_family: bool = True,
        antipodal: bool = True,
        sample_symmetry: SymmetrySpec | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> PoleFigure:
        """Build a pole figure from measured or modelled orientations.

        Purpose
        -------
        Map a crystal plane normal through every orientation into the specimen
        frame — the computation a diffraction pole-figure measurement performs
        physically.

        Parameters
        ----------
        orientations : OrientationSet
            Must share the pole's crystal frame, and its phase when both declare
            one; a mismatch raises.
        pole : CrystalPlane
            The plane whose normal is plotted.
        weights : ArrayLike, optional
            One weight per orientation; uniform when omitted.
        include_symmetry_family : bool
            Plot the whole ``{hkl}`` family (default). A measured pole figure
            always contains the full family, so this is the faithful choice.
        antipodal : bool
            Treat opposite normals as the same pole (default), which is what
            permits a one-hemisphere plot.
        sample_symmetry : SymmetrySpec, optional
            Statistical specimen symmetry to impose. This is an assumption about
            the process, so it is off by default.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        PoleFigure
        """

        if orientations.crystal_frame != pole.phase.crystal_frame:
            raise ValueError("PoleFigure orientations must use the pole phase crystal frame.")
        if orientations.phase is not None and not phases_semantically_match(
            orientations.phase, pole.phase
        ):
            raise ValueError("PoleFigure orientations and pole must reference the same phase.")
        if orientations.symmetry is not None and orientations.symmetry != pole.phase.symmetry:
            raise ValueError("PoleFigure orientations symmetry must match the pole phase symmetry.")
        intensities = (
            as_float_array(np.ones(len(orientations)), shape=(len(orientations),))
            if weights is None
            else as_float_array(weights, shape=(len(orientations),))
        )
        plane_normals = (
            pole.phase.symmetry.family_vectors(pole.normal)
            if include_symmetry_family
            else pole.normal[None, :]
        )
        specimen_directions = [
            orientations.map_crystal_directions(plane_normal) for plane_normal in plane_normals
        ]
        sample_directions = np.vstack(
            [
                direction.values if isinstance(direction, VectorSet) else direction
                for direction in specimen_directions
            ]
        )
        repeated_intensities = np.tile(intensities, len(plane_normals))
        return cls(
            pole=pole,
            sample_directions=sample_directions,
            intensities=repeated_intensities,
            specimen_frame=orientations.specimen_frame,
            antipodal=antipodal,
            sample_symmetry=sample_symmetry,
            provenance=orientations.provenance if provenance is None else provenance,
            includes_symmetry_family=include_symmetry_family,
            # Each row is one pole carrying its orientation's weight, not a
            # density evaluated at that direction.
            sampling="scattered_poles",
        )

    def on_grid(
        self,
        grid: S2Grid,
        *,
        halfwidth_deg: float = DEFAULT_RESAMPLING_HALFWIDTH_DEG,
        estimator: ResamplingEstimator | None = None,
        normalize: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> PoleFigure:
        """Resample this pole figure onto a common spherical grid.

        Purpose
        -------
        The prerequisite for comparing or combining two pole figures. Measured
        and computed figures carry whatever support their instrument or their
        orientation set gave them, and two such supports generally share no
        direction at all; arithmetic between them is undefined until both are
        evaluated on one grid. This performs that evaluation.

        When to use
        -----------
        Before :meth:`difference`, the arithmetic operators, or any pointwise
        comparison of two figures — resample both onto the *same*
        :class:`~pytex.core.sphere.S2Grid`. Also useful on its own to convert a
        scattered pole cloud into the smooth density field a contoured plot
        wants, without going through the coarse 2-D binning of
        :meth:`histogram`.

        Method
        ------
        Kernel smoothing on the sphere with
        ``K(v, u) = exp(kappa * (v.u - 1))``, the von Mises-Fisher shape, whose
        concentration follows from ``halfwidth_deg``. Which estimator is correct
        depends on what the intensities mean, so it is taken from
        :attr:`sampling` unless overridden:

        - ``"density"`` (for ``sampling="scattered_poles"``) — kernel density
          estimation, a weighted **sum** over poles, divided by the total weight
          and the kernel's spherical mean so the result is already in multiples
          of random.
        - ``"interpolate"`` (for ``sampling="sampled_density"``) — a
          Nadaraya-Watson weighted **mean** of nearby samples, which reproduces
          a constant field exactly and does not inherit the source raster's own
          sampling density.

        Using the sum where the mean is meant biases the result towards the
        poles of a latitude-longitude raster, which oversamples there; that is
        why the reading is recorded on the object rather than assumed here.

        Parameters
        ----------
        grid : S2Grid
            The target support. Its reference frame must be this figure's
            specimen frame. Prefer :meth:`S2Grid.equispaced` — its equal-area
            weights are what make the m.r.d. normalization and any later
            integration valid.
        halfwidth_deg : float
            Kernel halfwidth, the angle at which the kernel falls to half its
            peak. This is the consequential choice: too small and the result
            reproduces sampling noise, too large and distinct texture
            components merge. Set it from the angular resolution of the
            measurement, not until the figure looks right.
        estimator : str, optional
            Override the estimator implied by :attr:`sampling`. Pass this only
            when the recorded reading is known to be wrong.
        normalize : bool
            Rescale the result so its grid-weighted mean is exactly 1, i.e.
            multiples of a random distribution (default). This is what makes
            two figures numerically comparable. Disable to keep the raw
            estimator output.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        PoleFigure
            A figure on ``grid``'s directions, with ``sampling="sampled_density"``
            because the intensities are now densities evaluated at those
            directions.

        Raises
        ------
        ValueError
            If the grid frame does not match the specimen frame, if the
            estimator name is unknown, or if normalization is requested and the
            resampled field is everywhere zero (nothing to scale).

        Examples
        --------
        A random texture resampled onto an equal-area grid is 1 m.r.d.
        everywhere, to within the kernel's smoothing of the finite pole set;
        that identity is the calibration of this method.
        """

        chosen = "density" if self.sampling == "scattered_poles" else "interpolate"
        if estimator is not None:
            if estimator not in _RESAMPLING_ESTIMATORS:
                raise ValueError("estimator must be 'density' or 'interpolate'.")
            chosen = estimator
        if grid.vectors.reference_frame != self.specimen_frame:
            raise ValueError("PoleFigure.on_grid requires a grid in the figure's specimen frame.")
        if self.intensities.size == 0:
            raise ValueError("PoleFigure.on_grid requires at least one sampled direction.")
        if chosen == "density" and float(np.sum(self.intensities)) <= 0.0:
            raise ValueError("Kernel density estimation requires a positive total pole weight.")

        target = np.asarray(grid.vectors.values, dtype=np.float64)
        estimated = _resample_directions(
            target=target,
            source=self.sample_directions,
            values=self.intensities,
            kappa=_spherical_kappa_from_halfwidth(halfwidth_deg),
            antipodal=self.antipodal,
            estimator=chosen,
        )
        if normalize:
            mean_density = float(np.sum(grid.weights * estimated))
            if not mean_density > 0.0:
                raise ValueError(
                    "Cannot normalize to m.r.d.: the resampled figure is zero everywhere. "
                    "Widen halfwidth_deg, or check that the source directions overlap the grid."
                )
            estimated = estimated / mean_density
        return PoleFigure(
            pole=self.pole,
            sample_directions=target,
            intensities=np.maximum(estimated, 0.0),
            specimen_frame=self.specimen_frame,
            antipodal=self.antipodal,
            sample_symmetry=self.sample_symmetry,
            includes_symmetry_family=self.includes_symmetry_family,
            sampling="sampled_density",
            provenance=self.provenance if provenance is None else provenance,
        )

    def density_on_directions(
        self,
        directions: ArrayLike,
        *,
        halfwidth_deg: float = DEFAULT_RESAMPLING_HALFWIDTH_DEG,
        estimator: ResamplingEstimator | None = None,
        normalize: bool = True,
        normalization_resolution_deg: float = 5.0,
    ) -> np.ndarray:
        """Pole density at arbitrary specimen directions, in m.r.d.

        Purpose
        -------
        The scattered-support analogue of :meth:`on_grid` for targets that are
        not a grid. Contouring a pole figure for publication means evaluating
        the density on a raster of the *drawing*, whose points are the inverse
        projections of pixel centres and therefore form no spherical grid at
        all; binning poles into drawing pixels instead makes the result depend
        on the pixel size and smooths in the distorted plane rather than on the
        sphere.

        When to use
        -----------
        For contouring, for reading a density off a picked point, and for
        sampling a fibre or a great circle. Use :meth:`on_grid` instead when
        the target *is* a grid: it returns a full :class:`PoleFigure` and its
        weights make integration valid.

        Parameters
        ----------
        directions : ArrayLike
            ``(n, 3)`` specimen directions; normalized internally.
        halfwidth_deg : float
            Kernel halfwidth. The consequential choice, as in :meth:`on_grid`:
            set it from the angular resolution of the measurement.
        estimator : str, optional
            Override the estimator implied by :attr:`sampling`.
        normalize : bool
            Rescale so the field integrates to 1 over the sphere, i.e. to
            multiples of a random distribution (default). The scale factor is
            computed on an equal-area integration grid, because the supplied
            directions carry no weights of their own and their mean is
            therefore not an integral.
        normalization_resolution_deg : float
            Resolution of that integration grid. Finer costs more and changes
            the scale factor only in the fourth decimal for a smooth field.

        Returns
        -------
        np.ndarray
            ``(n,)`` densities, read-only, clipped at zero: a kernel estimate
            of a non-negative field cannot be negative, and a small negative
            value would be a numerical artefact plotted as a physical one.

        See Also
        --------
        on_grid : the grid-target form, which returns a PoleFigure.
        pytex.core.sphere.unproject_plane_points : drawing coordinates to
            directions, the map that makes a contour raster possible.
        """

        chosen = "density" if self.sampling == "scattered_poles" else "interpolate"
        if estimator is not None:
            if estimator not in _RESAMPLING_ESTIMATORS:
                raise ValueError("estimator must be 'density' or 'interpolate'.")
            chosen = estimator
        if self.intensities.size == 0:
            raise ValueError("Density evaluation requires at least one sampled direction.")
        target = normalize_vectors(directions)
        kappa = _spherical_kappa_from_halfwidth(halfwidth_deg)
        estimated = _resample_directions(
            target=target,
            source=self.sample_directions,
            values=self.intensities,
            kappa=kappa,
            antipodal=self.antipodal,
            estimator=chosen,
        )
        if normalize:
            grid = self.integration_grid(resolution_deg=normalization_resolution_deg)
            reference = _resample_directions(
                target=np.asarray(grid.vectors.values, dtype=np.float64),
                source=self.sample_directions,
                values=self.intensities,
                kappa=kappa,
                antipodal=self.antipodal,
                estimator=chosen,
            )
            mean_density = float(np.sum(grid.weights * reference))
            if not mean_density > 0.0:
                raise ValueError(
                    "Cannot normalize to m.r.d.: the resampled figure is zero everywhere. "
                    "Widen halfwidth_deg, or check that the directions overlap the figure."
                )
            estimated = estimated / mean_density
        density = np.ascontiguousarray(np.maximum(estimated, 0.0), dtype=np.float64)
        density.setflags(write=False)
        return density


    def integration_grid(self, *, resolution_deg: float = 5.0) -> S2Grid:
        """An equal-area grid suitable for integrating this figure.

        Purpose: the natural common support for this figure — the hemisphere
        when opposite poles are identified, the whole sphere otherwise — with
        the equal-area weights that make integration over it valid. Use it as
        the ``grid`` argument of :meth:`on_grid` when no particular grid is
        required, so that two figures compared against each other are compared
        on the same one.
        """

        return S2Grid.equispaced(
            resolution_deg,
            reference_frame=self.specimen_frame,
            hemisphere="upper" if self.antipodal else "sphere",
            antipodal=self.antipodal,
        )

    def spherical_mean(
        self,
        *,
        integration_weights: ArrayLike | None = None,
        resolution_deg: float = 5.0,
        halfwidth_deg: float = DEFAULT_RESAMPLING_HALFWIDTH_DEG,
    ) -> float:
        """The mean pole density over the sphere.

        Purpose
        -------
        The quantity that defines the multiples-of-random scale: a pole figure
        is in m.r.d. exactly when this equals 1. It is reported separately from
        :meth:`normalize_to_mrd` so that the scale factor being applied is
        visible rather than implicit.

        Method
        ------
        A mean over the sphere is an integral, and an integral needs solid-angle
        weights, which scattered directions do not carry. Two routes, in order
        of preference:

        - ``integration_weights`` supplied — used directly. This is exact, and
          is the route to take whenever the weights are known: an
          :class:`~pytex.core.sphere.S2Grid` carries them, and a diffractometer
          raster's are proportional to ``sin(tilt)``.
        - Otherwise the figure is resampled onto an equal-area grid and
          integrated there. This is an **estimate**: it inherits the smoothing
          of the resampling kernel, so a very sharp texture sampled coarsely
          will be biased. Supply the weights when accuracy matters.

        Parameters
        ----------
        integration_weights : ArrayLike, optional
            One positive weight per sampled direction. Need not be normalized.
        resolution_deg : float
            Spacing of the fallback integration grid.
        halfwidth_deg : float
            Kernel halfwidth used by the fallback route.

        Returns
        -------
        float
            The mean pole density, in whatever units the intensities carry.
        """

        if integration_weights is not None:
            weights = as_float_array(integration_weights, shape=(self.intensities.shape[0],))
            if np.any(weights <= 0.0):
                raise ValueError("integration_weights must be strictly positive.")
            return float(np.sum(weights * self.intensities) / np.sum(weights))
        grid = self.integration_grid(resolution_deg=resolution_deg)
        resampled = self.on_grid(grid, halfwidth_deg=halfwidth_deg, normalize=False)
        return float(np.sum(grid.weights * resampled.intensities))

    def normalize_to_mrd(
        self,
        *,
        integration_weights: ArrayLike | None = None,
        resolution_deg: float = 5.0,
        halfwidth_deg: float = DEFAULT_RESAMPLING_HALFWIDTH_DEG,
    ) -> PoleFigure:
        """Rescale to multiples of a random distribution.

        Purpose
        -------
        Makes a figure's magnitudes physically meaningful and comparable with
        any other figure. A measured pole figure arrives in detector counts, or
        divided by its own maximum or sum — none of which can be compared
        between two measurements, or against a computed figure, or interpreted
        as "how much stronger than random is this direction". After this, 1
        means random, 2 means twice random, and arithmetic between two figures
        has a defined meaning.

        When to use
        -----------
        On every measured figure before comparing or combining it with another.
        :meth:`on_grid` already normalizes by default, so a resampled figure
        does not need this again.

        Method
        ------
        Divides by :meth:`spherical_mean`; see there for how that mean is
        obtained and when it is exact rather than estimated.

        Parameters
        ----------
        integration_weights : ArrayLike, optional
            Passed to :meth:`spherical_mean`. Supply it when known — the
            normalization is then exact.
        resolution_deg, halfwidth_deg : float
            Fallback integration settings; see :meth:`spherical_mean`.

        Returns
        -------
        PoleFigure
            The same figure with intensities scaled so the mean density is 1.

        Raises
        ------
        ValueError
            If the mean density is not positive, which means there is no scale
            to divide by — an empty or everywhere-zero figure.
        """

        mean_density = self.spherical_mean(
            integration_weights=integration_weights,
            resolution_deg=resolution_deg,
            halfwidth_deg=halfwidth_deg,
        )
        if not mean_density > 0.0:
            raise ValueError("Cannot normalize to m.r.d.: the mean pole density is not positive.")
        return replace(self, intensities=self.intensities / mean_density)

    # ------------------------------------------------------------------
    # Combining figures
    # ------------------------------------------------------------------

    def _require_combinable(self, other: PoleFigure, *, operation: str) -> None:
        """Refuse to combine two figures that do not describe the same quantity.

        Every check here has a way of silently producing a plausible but wrong
        answer if skipped, which is why they raise rather than warn or coerce.
        """

        if self.pole != other.pole:
            raise ValueError(
                f"Cannot {operation} pole figures of different poles: densities of two "
                "different {hkl} are different physical quantities. Compare each pole "
                "against its own counterpart."
            )
        if self.specimen_frame != other.specimen_frame:
            raise ValueError(
                f"Cannot {operation} pole figures in different specimen frames; the same "
                "direction vector means different things in each."
            )
        if self.antipodal != other.antipodal:
            raise ValueError(
                f"Cannot {operation} pole figures with different antipodal conventions: one "
                "identifies opposite normals and the other does not, so their supports are "
                "not the same set of directions."
            )
        if self.includes_symmetry_family != other.includes_symmetry_family:
            raise ValueError(
                f"Cannot {operation} a whole-family {{hkl}} figure with a single-plane (hkl) "
                "figure; they differ by the multiplicity of the family."
            )
        if self.sample_directions.shape != other.sample_directions.shape or not np.allclose(
            self.sample_directions, other.sample_directions, atol=1e-9
        ):
            raise ValueError(
                f"Cannot {operation} pole figures on different supports. Resample both onto "
                "one grid first, e.g. `grid = a.integration_grid(); a.on_grid(grid); "
                "b.on_grid(grid)`."
            )

    def difference(
        self,
        other: PoleFigure,
        *,
        left_label: str = "left",
        right_label: str = "right",
    ) -> PoleFigureDifference:
        """The signed residual figure ``self - other``.

        Purpose
        -------
        The standard comparison of two pole figures: a measurement against the
        figure an ODF recalculates, two measurements of the same specimen, or a
        specimen before and after a treatment. The sign says which way the
        disagreement runs, which is the part a single error number cannot tell
        you.

        Both figures must share a support and should share a scale; put each in
        multiples of random with :meth:`normalize_to_mrd` (or resample with
        :meth:`on_grid`, which normalizes by default) so the residual reads in
        m.r.d. rather than in arbitrary units.

        Parameters
        ----------
        other : PoleFigure
            The figure being subtracted. Must match this one in pole, specimen
            frame, antipodal convention, family flag and support; each mismatch
            raises with the reason.
        left_label, right_label : str
            Names carried into the result so that a plotted or saved residual
            says what was compared.

        Returns
        -------
        PoleFigureDifference
            Read its ``describe()``.
        """

        self._require_combinable(other, operation="subtract")
        return PoleFigureDifference(
            pole=self.pole,
            sample_directions=self.sample_directions,
            values=self.intensities - other.intensities,
            specimen_frame=self.specimen_frame,
            antipodal=self.antipodal,
            left_label=left_label,
            right_label=right_label,
            includes_symmetry_family=self.includes_symmetry_family,
            provenance=self.provenance,
        )

    def __add__(self, other: PoleFigure | float) -> PoleFigure:
        """Sum two pole figures on a shared support, or add a constant.

        Adding figures is how a multi-phase or multi-component pole figure is
        assembled from its parts. The result is a pole density and is therefore
        still a :class:`PoleFigure`.
        """

        if isinstance(other, PoleFigure):
            self._require_combinable(other, operation="add")
            return replace(self, intensities=self.intensities + other.intensities)
        shifted = self.intensities + float(other)
        if np.any(shifted < 0.0):
            raise ValueError(
                "Adding this constant would make pole densities negative, which is not a "
                "pole figure. Use subtraction, which returns a PoleFigureDifference."
            )
        return replace(self, intensities=shifted)

    __radd__ = __add__

    def __sub__(self, other: PoleFigure | float) -> PoleFigureDifference:
        """Signed difference; see :meth:`difference`.

        Subtracting the scalar 1 is the idiomatic way to get the deviation from
        a random distribution, once the figure is in m.r.d.

        Note that this returns a :class:`PoleFigureDifference`, not a
        ``PoleFigure``: the result is signed, and a pole density is not.
        """

        if isinstance(other, PoleFigure):
            return self.difference(other)
        return PoleFigureDifference(
            pole=self.pole,
            sample_directions=self.sample_directions,
            values=self.intensities - float(other),
            specimen_frame=self.specimen_frame,
            antipodal=self.antipodal,
            left_label="figure",
            right_label=f"{float(other):g}",
            includes_symmetry_family=self.includes_symmetry_family,
            provenance=self.provenance,
        )

    def __mul__(self, factor: float) -> PoleFigure:
        """Scale by a non-negative constant.

        Only scalars: the pointwise product of two pole densities is not a pole
        density and has no accepted meaning, so it is not defined. For "how many
        times stronger is this figure than that one" use division.
        """

        value = float(factor)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("PoleFigure can only be scaled by a finite, non-negative factor.")
        return replace(self, intensities=self.intensities * value)

    __rmul__ = __mul__

    def __truediv__(self, other: PoleFigure | float) -> PoleFigure:
        """Ratio to another figure on the same support, or scaling by 1/x.

        The ratio of two pole figures answers "how many times stronger is this
        direction here than there" — the natural comparison when both are in
        m.r.d. It is non-negative, so the result is a :class:`PoleFigure`.

        Raises
        ------
        ValueError
            If any denominator density is zero. A ratio there is undefined, and
            substituting any finite value would invent a comparison the data
            does not support; mask those directions instead.
        """

        if isinstance(other, PoleFigure):
            self._require_combinable(other, operation="divide")
            if np.any(other.intensities <= 0.0):
                raise ValueError(
                    "Cannot divide by a pole figure with zero density: the ratio is undefined "
                    "wherever the denominator vanishes. Restrict both figures to the measured "
                    "region first."
                )
            return replace(self, intensities=self.intensities / other.intensities)
        value = float(other)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("PoleFigure can only be divided by a finite, positive scalar.")
        return replace(self, intensities=self.intensities / value)

    # ------------------------------------------------------------------
    # Transforming a figure
    # ------------------------------------------------------------------

    def rotate(self, rotation: Rotation) -> PoleFigure:
        """Rotate the figure within the specimen frame.

        Purpose: bring two figures measured in different specimen settings into
        a common one — a rolling direction defined differently by two
        laboratories, or a specimen remounted between measurements. Only the
        directions move; the densities travel with them unchanged.

        The rotation is applied to the sampled directions, so the result is no
        longer on the original grid. Resample with :meth:`on_grid` before
        combining it with anything.
        """

        rotated = self.sample_directions @ np.asarray(rotation.as_matrix(), dtype=np.float64).T
        return replace(self, sample_directions=rotated)

    def symmetrize(self, sample_symmetry: SymmetrySpec) -> PoleFigure:
        """Impose a statistical specimen symmetry.

        Purpose
        -------
        Rolled sheet is conventionally assumed orthorhombic about RD/TD/ND, so
        its pole figures are averaged over that symmetry to suppress noise. The
        assumption is about the process, not the data, which is why it is never
        applied implicitly and is recorded on the result.

        Method
        ------
        The support is replicated under every operator of the group and the
        intensities are tiled with it. Under :meth:`on_grid` this yields the
        orbit average for a sampled field and the symmetrized density for a
        pole cloud, so one implementation is correct for both readings.

        Parameters
        ----------
        sample_symmetry : SymmetrySpec
            Must be declared in this figure's specimen frame; a symmetry whose
            operators act in another frame would rotate the poles somewhere
            meaningless.

        Returns
        -------
        PoleFigure
            The replicated figure, carrying the imposed symmetry. Resample it
            with :meth:`on_grid` to obtain the averaged field.
        """

        if sample_symmetry.reference_frame != self.specimen_frame:
            raise ValueError(
                "symmetrize requires a sample_symmetry declared in the figure's specimen frame."
            )
        orbit = sample_symmetry.apply_to_vectors(self.sample_directions)
        directions = np.ascontiguousarray(orbit.reshape(-1, 3), dtype=np.float64)
        return replace(
            self,
            sample_directions=directions,
            intensities=np.tile(self.intensities, sample_symmetry.operators.shape[0]),
            sample_symmetry=sample_symmetry,
        )

    def restrict_polar_range(
        self,
        *,
        max_polar_deg: float,
        min_polar_deg: float = 0.0,
    ) -> PoleFigure:
        """Keep only the directions within a polar-angle band.

        Purpose: an X-ray pole figure is only trustworthy out to the tilt where
        defocusing takes over, typically 70-80 degrees. Everything beyond it is
        instrument, not texture. Discarding it explicitly keeps that
        unmeasured-versus-zero distinction visible instead of letting the
        unreliable rim drive a normalization or a residual.

        The polar angle is measured from the specimen-frame ``+Z`` axis, and
        from the nearer of ``+Z``/``-Z`` when opposite poles are identified.

        Returns
        -------
        PoleFigure
            The retained subset, in the original order.

        Raises
        ------
        ValueError
            If the band is empty or leaves no sampled direction — an empty pole
            figure is not a useful object to hand onwards.
        """

        low, high = float(min_polar_deg), float(max_polar_deg)
        if not 0.0 <= low < high <= 180.0:
            raise ValueError("Require 0 <= min_polar_deg < max_polar_deg <= 180.")
        components = self.sample_directions[:, 2]
        if self.antipodal:
            components = np.abs(components)
        polar_deg = np.degrees(np.arccos(np.clip(components, -1.0, 1.0)))
        keep = (polar_deg >= low) & (polar_deg <= high)
        if not np.any(keep):
            raise ValueError(
                f"No sampled direction lies between {low} and {high} degrees of polar angle."
            )
        return replace(
            self,
            sample_directions=self.sample_directions[keep],
            intensities=self.intensities[keep],
        )

    def project(self, *, method: str = "equal_area") -> np.ndarray:
        """Project the specimen directions onto the plotting plane.

        Parameters
        ----------
        method : str
            ``"equal_area"`` (Schmidt/Lambert, default) preserves area, so
            densities read directly off the plot and pole-density comparisons are
            fair. ``"stereographic"`` (Wulff) preserves angles instead and is the
            right choice for angle-measuring constructions.

        Returns
        -------
        np.ndarray
            ``(n, 2)`` plane coordinates. The projection disc has radius
            ``sqrt(2)`` for equal-area and ``1`` for stereographic.
        """

        return project_directions(
            self.sample_directions,
            method=method,
            antipodal=self.antipodal,
        )

    def histogram(
        self,
        *,
        bins: int = 72,
        method: str = "equal_area",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Binned pole density on the projection plane.

        Purpose
        -------
        Convert scattered poles into the density field that a contoured pole
        figure displays.

        Parameters
        ----------
        bins : int
            Bins per axis of the square binning grid.
        method : str
            Projection method; see :meth:`project`. Equal-area projection is
            strongly preferred here, since only then do equal bins represent
            equal solid angles and the densities become comparable.

        Returns
        -------
        tuple of np.ndarray
            Intensity-weighted 2-D histogram and the two bin-edge arrays, as
            from ``numpy.histogram2d``.
        """

        projected = self.project(method=method)
        radius = np.sqrt(2.0) if method == "equal_area" else 1.0
        histogram, xedges, yedges = np.histogram2d(
            projected[:, 0],
            projected[:, 1],
            bins=bins,
            range=[[-radius, radius], [-radius, radius]],
            weights=self.intensities,
        )
        histogram.setflags(write=False)
        xedges.setflags(write=False)
        yedges.setflags(write=False)
        return histogram, xedges, yedges


@dataclass(frozen=True, slots=True)
class PoleFigureDifference:
    """The signed difference between two pole figures on a shared support.

    Purpose
    -------
    The product that answers "where, and by how much, do these two figures
    disagree?" — the residual figure that turns an ODF inversion from a number
    into a diagnosis, and the standard way to compare a measurement against a
    model or against another measurement.

    Why this is not a :class:`PoleFigure`
    -------------------------------------
    A pole density is non-negative, and ``PoleFigure`` enforces that. A
    difference is signed, and its sign is the whole content: which regions the
    model over-predicts and which it under-predicts. Coercing it into a
    non-negative type would destroy exactly the information it exists to carry,
    so subtraction returns this instead. Addition, scaling and ratios stay
    non-negative and do return ``PoleFigure``.

    Attributes
    ----------
    pole : CrystalPlane
        The plane both figures represent.
    sample_directions : np.ndarray
        ``(n, 3)`` shared specimen-frame support.
    values : np.ndarray
        ``(n,)`` signed differences, ``left - right``. Positive means the left
        figure is the larger.
    specimen_frame : ReferenceFrame
    antipodal : bool
    left_label, right_label : str
        What was subtracted from what, so a saved or plotted residual is
        self-describing.
    includes_symmetry_family : bool
    provenance : ProvenanceRecord, optional
    """

    pole: CrystalPlane
    sample_directions: np.ndarray
    values: np.ndarray
    specimen_frame: ReferenceFrame
    antipodal: bool = True
    left_label: str = "left"
    right_label: str = "right"
    includes_symmetry_family: bool = True
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        sample_directions = normalize_vectors(self.sample_directions)
        values = as_float_array(self.values, shape=(sample_directions.shape[0],))
        if self.specimen_frame.domain is not FrameDomain.SPECIMEN:
            raise ValueError(
                "PoleFigureDifference.specimen_frame must belong to the specimen domain."
            )
        if np.any(~np.isfinite(values)):
            raise ValueError("PoleFigureDifference values must be finite.")
        object.__setattr__(self, "sample_directions", sample_directions)
        object.__setattr__(self, "values", values)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    @property
    def max_absolute_deviation(self) -> float:
        """Largest disagreement anywhere on the figure, in m.r.d."""

        return float(np.max(np.abs(self.values)))

    @property
    def mean_deviation(self) -> float:
        """Unweighted mean signed difference.

        Compare it against :attr:`rms_deviation`, not against zero. A shape
        disagreement averages out, so its mean is a small fraction of its RMS; a
        normalization error is a constant offset, so its mean accounts for most
        of the RMS. Half is the dividing line :meth:`describe` uses.
        """

        return float(np.mean(self.values))

    @property
    def rms_deviation(self) -> float:
        """Root-mean-square disagreement, the usual single-number summary."""

        return float(np.sqrt(np.mean(self.values**2)))

    def weighted_rms_deviation(self, weights: ArrayLike) -> float:
        """Solid-angle-weighted RMS disagreement.

        Prefer this over :attr:`rms_deviation` whenever the support is a raster
        or any other non-equal-area sampling: an unweighted RMS over such a
        support is dominated by wherever the sampling happens to be densest.
        """

        weight_array = as_float_array(weights, shape=(self.values.shape[0],))
        if np.any(weight_array <= 0.0):
            raise ValueError("weights must be strictly positive.")
        total = float(np.sum(weight_array))
        return float(np.sqrt(np.sum(weight_array * self.values**2) / total))

    def project(self, *, method: str = "equal_area") -> np.ndarray:
        """Project the support onto the plotting plane; see :meth:`PoleFigure.project`."""

        return project_directions(
            self.sample_directions,
            method=method,
            antipodal=self.antipodal,
        )

    def describe(self) -> str:
        """Prose summary: what was compared, how badly it disagrees, and where."""

        indices = [int(value) for value in self.pole.miller.indices]
        notation = (
            format_plane_family_indices(indices, style="plain")
            if self.includes_symmetry_family
            else format_plane_indices(indices, style="plain")
        )
        worst = int(np.argmax(np.abs(self.values)))
        direction = self.sample_directions[worst]
        signed = float(self.values[worst])
        bias = (
            "The mean signed difference accounts for most of the deviation, which indicates the "
            "two figures are not on the same normalization; put both in multiples of random with "
            "normalize_to_mrd before reading the shape of the residual."
            # A constant offset puts all of the deviation into the mean, so the
            # ratio approaches one; a shape disagreement averages out and leaves
            # the mean a small fraction of the RMS. The bar was 5 percent of the
            # RMS, which a well-fitted figure clears routinely -- a residual of
            # 0.002 m.r.d. on a field of order 1 was being reported as a scale
            # error. Half puts the test where the distinction actually is.
            if abs(self.mean_deviation) > 0.5 * max(self.rms_deviation, 1e-12)
            else "The mean signed difference is small next to the RMS deviation, so the two "
            "figures share a scale and the residual describes shape disagreement rather than a "
            "normalization error."
        )
        return (
            f"Difference of {notation} pole figures, {self.left_label} minus {self.right_label}, "
            f"over {len(self)} shared specimen directions. RMS deviation "
            f"{self.rms_deviation:.4f} m.r.d., maximum |deviation| "
            f"{self.max_absolute_deviation:.4f} m.r.d. at specimen direction "
            f"[{direction[0]:.3f} {direction[1]:.3f} {direction[2]:.3f}], where "
            f"{self.left_label} is "
            f"{'higher' if signed > 0.0 else 'lower'} by {abs(signed):.4f} m.r.d. "
            f"Mean signed difference {self.mean_deviation:+.4f} m.r.d. {bias}"
        )
