"""Kernels, random pole densities and the non-negative inversion they rest on.

Private part of :mod:`pytex.texture.models`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    normalize_vectors,
)
from pytex.core.batches import VectorSet
from pytex.core.lattice import CrystalPlane, phases_semantically_match
from pytex.core.orientation import OrientationSet
from pytex.texture.kernels import (
    AbelPoissonKernel,
    DeLaValleePoussinKernel,
    GaussianSO3Kernel,
)

if TYPE_CHECKING:
    from pytex.texture._texture_pole_figure import PoleFigure


#: How a pole figure's ``intensities`` are to be read. ``"scattered_poles"`` means
#: they are per-pole weights of a cloud of individual poles, as produced by
#: mapping orientations through a plane normal; the density field they represent
#: is recovered by kernel *density estimation* (a weighted sum). ``"sampled_density"``
#: means they are already pole densities evaluated at the given directions, as a
#: diffractometer raster or an ODF evaluation produces; that field is resampled by
#: kernel *interpolation* (a weighted mean). Applying the wrong estimator to a
#: latitude-longitude raster biases the result towards the poles, where such a
#: raster oversamples, so the reading is recorded rather than assumed.
PoleFigureSampling = Literal["scattered_poles", "sampled_density"]


_POLE_FIGURE_SAMPLINGS = ("scattered_poles", "sampled_density")


#: Resampling estimators for :meth:`PoleFigure.on_grid`.
ResamplingEstimator = Literal["density", "interpolate"]


_RESAMPLING_ESTIMATORS = ("density", "interpolate")


#: Default kernel halfwidth for spherical resampling, in degrees. Five degrees is
#: the conventional texture-measurement step, so a figure resampled at the default
#: is smoothed on the scale it was measured at rather than beyond it.
DEFAULT_RESAMPLING_HALFWIDTH_DEG = 5.0


#: Gauss-Legendre nodes for kernels evaluated through their character series.
_KERNEL_MEAN_NODES = 512


def _vmf_concentration(halfwidth_deg: float) -> float:
    """Use the half-angle identity to avoid rounding cos(h) to one."""
    sine = np.sin(np.deg2rad(halfwidth_deg) / 2)
    return float(np.log(2.0) / (2 * sine**2))


def _vmf_mass(kappa: float) -> float:
    """Haar integral of the peak-one kernel, without subtracting nearly equal Bessels."""
    from scipy.special import hyp1f1

    # x = sin²(omega/2) has the Beta(3/2, 1/2) law under normalized Haar measure.
    # Its mean of exp(-2 kappa x) is Kummer's integral.
    return float(hyp1f1(1.5, 2.0, -2 * kappa))


def random_pole_density(kernel: KernelSpec, *, antipodal: bool = False) -> float:
    r"""The pole density a *random* texture produces under this kernel.

    Purpose
    -------
    :meth:`ODF.evaluate_pole_density` returns a kernel-weighted **response**,
    not a value in multiples of a random distribution: the kernel there peaks at
    1 rather than integrating to 1, so a random texture yields the kernel's
    spherical mean instead of unity. That mean is this function, and dividing by
    it is what converts a response into m.r.d.

    When to use
    -----------
    Whenever a discrete ODF's pole densities must be compared with anything on
    the physical scale — a measured pole figure, another ODF, a powder-intensity
    correction. Comparing the raw response directly is a scale error of one to
    two orders of magnitude, not a small one: at a 12 degree halfwidth the
    response of a random texture is about 0.016.

    :class:`~pytex.texture.HarmonicODF` needs no such correction; its pole
    densities are already in m.r.d.

    Method
    ------
    For a random orientation distribution the mapped poles are uniform on the
    sphere, so the expected response is

    .. math:: c = \tfrac{1}{2}\int_{-1}^{1} k(\arccos u)\, \mathrm{d}u ,

    For de la Vallee Poussin the integral is exactly :math:`1/(1+\kappa)`.
    For von Mises-Fisher it is the SO(3) integral divided by the fibre
    average at the pole, :math:`{}_1F_1(3/2;2;-2\kappa)/\tilde I_0(\kappa)`.
    This resolves peaks narrower than the spacing of the quadrature nodes.
    Other kernels use Gauss-Legendre quadrature in :math:`u = \cos\omega`.

    Parameters
    ----------
    kernel : KernelSpec
        The kernel the ODF was estimated with.
    antipodal : bool
        Match a response that identifies opposite poles. Friedel's law makes a
        diffraction pole figure the mean of the ``h`` and ``-h`` figures, and
        the response averages the kernel at ``theta`` and ``pi - theta``
        accordingly. Averaging leaves the spherical mean unchanged, so both
        settings return the same value; the flag is kept so a caller states
        the convention of the response it normalizes. (Before 2026-12-28 the
        antipodal response folded the angle instead, which roughly doubled its
        random level and was exact only for narrow kernels.)

    Returns
    -------
    float
        The response of a random texture; strictly positive.
    """

    if kernel.name == "de_la_vallee_poussin":
        return 1.0 / (1.0 + DeLaValleePoussinKernel(kernel.halfwidth_deg).kappa)
    if kernel.name == "von_mises_fisher":
        from scipy.special import i0e

        kappa = _vmf_concentration(kernel.halfwidth_deg)
        return _vmf_mass(kappa) / float(i0e(kappa))
    nodes, weights = np.polynomial.legendre.leggauss(_KERNEL_MEAN_NODES)
    angles = np.arccos(np.clip(nodes, -1.0, 1.0))
    values = np.asarray(kernel.pole_response(angles), dtype=np.float64)
    if antipodal:
        values = 0.5 * (values + np.asarray(kernel.pole_response(np.pi - angles)))
    mean = 0.5 * float(np.sum(values * weights))
    if not np.isfinite(mean) or mean <= 0.0:
        raise ValueError(
            "The ODF smoothing kernel has a non-positive spherical mean, so pole "
            "densities cannot be normalized to multiples of random."
        )
    return mean


#: Largest number of cosine entries held in memory at once while resampling.
#: Resampling forms a (grid x source) cosine matrix; on a fine grid against a
#: large pole cloud that product is far larger than either input, so it is
#: evaluated in blocks. Four million entries is ~32 MB in float64.
_RESAMPLING_BLOCK_ENTRIES = 4_000_000


def _as_direction_array(vectors: np.ndarray | VectorSet) -> np.ndarray:
    if isinstance(vectors, VectorSet):
        return vectors.values
    return vectors


def _spherical_kappa_from_halfwidth(halfwidth_deg: float) -> float:
    """Concentration of the S2 smoothing kernel with the given halfwidth.

    The kernel is ``K(v, u) = exp(kappa * (v.u - 1))``, the von Mises-Fisher
    shape written so that ``K = 1`` at coincidence. Requiring ``K = 1/2`` at an
    angular separation of ``halfwidth_deg`` gives
    ``kappa = ln 2 / (1 - cos(halfwidth))``.
    """

    halfwidth = float(halfwidth_deg)
    if not np.isfinite(halfwidth) or not 0.0 < halfwidth < 180.0:
        raise ValueError("halfwidth_deg must be finite and lie in (0, 180).")
    denominator = 1.0 - float(np.cos(np.deg2rad(halfwidth)))
    if denominator <= 0.0:  # pragma: no cover - guarded by the range check above
        raise ValueError("halfwidth_deg is too small to define a kernel.")
    return float(np.log(2.0) / denominator)


def _spherical_kernel_mean(kappa: float, *, antipodal: bool) -> float:
    """Mean of the S2 smoothing kernel over the sphere.

    Dividing a kernel sum by this value converts it from an unnormalized
    density into multiples of a random distribution, because a uniform
    distribution of poles produces exactly this mean everywhere.

    For ``K(t) = exp(kappa * (t - 1))`` with ``t = cos(angle)``, the spherical
    mean is ``(1/2) * integral of K over t in [-1, 1]``. When opposite poles are
    identified the kernel is evaluated at ``|t|``, which halves the domain and
    doubles the density, giving the second expression.
    """

    if antipodal:
        return float((1.0 - np.exp(-kappa)) / kappa)
    return float((1.0 - np.exp(-2.0 * kappa)) / (2.0 * kappa))


def _resample_directions(
    *,
    target: np.ndarray,
    source: np.ndarray,
    values: np.ndarray,
    kappa: float,
    antipodal: bool,
    estimator: str,
) -> np.ndarray:
    """Evaluate the kernel estimator of ``values`` at ``target`` directions.

    Blocked over target rows so the cosine matrix never has to exist in full.
    """

    kernel_mean = _spherical_kernel_mean(kappa, antipodal=antipodal)
    total_weight = float(np.sum(values))
    block_rows = max(1, _RESAMPLING_BLOCK_ENTRIES // max(1, source.shape[0]))
    estimated = np.empty(target.shape[0], dtype=np.float64)
    for start in range(0, target.shape[0], block_rows):
        stop = min(start + block_rows, target.shape[0])
        cosines = target[start:stop] @ source.T
        if antipodal:
            cosines = np.abs(cosines)
        np.clip(cosines, -1.0, 1.0, out=cosines)
        kernel = np.exp(kappa * (cosines - 1.0))
        if estimator == "density":
            # Kernel density estimate: every pole contributes its own weight,
            # and dividing by the total weight times the kernel's spherical
            # mean puts the result in multiples of random.
            estimated[start:stop] = (kernel @ values) / (total_weight * kernel_mean)
        else:
            # Nadaraya-Watson: a weighted *mean* of nearby samples, which
            # reproduces a constant field exactly and does not inherit the
            # source raster's sampling density.
            denominator = kernel.sum(axis=1)
            supported = denominator > 0.0
            safe = np.where(supported, denominator, 1.0)
            estimated[start:stop] = np.where(supported, (kernel @ values) / safe, 0.0)
    return estimated


def _pole_density_response_matrix(
    dictionary: OrientationSet,
    *,
    pole: CrystalPlane,
    sample_directions: ArrayLike,
    kernel: KernelSpec,
    include_symmetry_family: bool,
    antipodal: bool = False,
) -> np.ndarray:
    """Kernel response of every support orientation at every specimen direction.

    ``antipodal`` identifies opposite normals, which is Friedel's law: a
    diffraction pole figure cannot tell ``h`` from ``-h``, so the response is
    the mean of the two, ``(K(theta) + K(pi - theta)) / 2``. That is what makes
    odd-degree harmonics invisible to the forward model, and leaving it out
    lets an inversion appear to determine an odd part that no diffraction
    measurement can carry. The mean is exact for any kernel width and leaves the
    spherical mean, hence :func:`random_pole_density`, unchanged. (Folding the
    angle to ``arccos|cos|`` instead, as before 2026-12-28, also hides odd
    harmonics but is exact only for kernels too narrow to reach the far
    hemisphere.)
    """

    direction_array = normalize_vectors(sample_directions)
    if dictionary.crystal_frame != pole.phase.crystal_frame:
        raise ValueError("PoleFigure inversion dictionary must use the pole phase crystal frame.")
    if dictionary.phase is not None and not phases_semantically_match(dictionary.phase, pole.phase):
        raise ValueError("PoleFigure inversion dictionary phase must match PoleFigure.pole.phase.")
    if dictionary.symmetry is not None and dictionary.symmetry != pole.phase.symmetry:
        raise ValueError(
            "PoleFigure inversion dictionary symmetry must match PoleFigure.pole.phase.symmetry."
        )
    pole_family = (
        pole.phase.symmetry.family_vectors(pole.normal)
        if include_symmetry_family
        else pole.normal[None, :]
    )
    mapped_families = np.stack(
        [
            _as_direction_array(dictionary.map_crystal_directions(direction))
            for direction in pole_family
        ],
        axis=1,
    )
    cos_angles = np.einsum(
        "mk,nfk->mnf",
        direction_array,
        mapped_families,
        optimize=True,
    )
    angles = np.arccos(np.clip(cos_angles, -1.0, 1.0))
    response = kernel.pole_response(angles)
    if antipodal:
        # Friedel's law: the measured figure is the mean of the h and -h
        # figures, so the exact response is the average of the kernel at theta
        # and pi - theta. Folding the angle instead (kernel at arccos|cos|) is
        # the same only for kernels too narrow to reach the far hemisphere; at
        # a 50-degree halfwidth it was 5-15 % off the fibre integral of the ODF.
        response = 0.5 * (response + kernel.pole_response(np.pi - angles))
    block = np.mean(response, axis=2)
    block = np.ascontiguousarray(block)
    block.setflags(write=False)
    return block


def _orientation_dictionary_response(
    dictionary: OrientationSet,
    pole_figure: PoleFigure,
    kernel: KernelSpec,
    *,
    include_symmetry_family: bool,
) -> np.ndarray:
    if dictionary.specimen_frame != pole_figure.specimen_frame:
        raise ValueError(
            "PoleFigure inversion dictionary specimen_frame must match PoleFigure.specimen_frame."
        )
    return _pole_density_response_matrix(
        dictionary,
        pole=pole_figure.pole,
        sample_directions=pole_figure.sample_directions,
        kernel=kernel,
        include_symmetry_family=include_symmetry_family,
    )


def _project_onto_simplex(vector: np.ndarray) -> np.ndarray:
    r"""Euclidean projection of a vector onto :math:`\{w \ge 0,\ \sum_j w_j = 1\}`.

    Purpose
    -------
    The feasible set of an ODF's dictionary weights. Projected gradient descent
    converges only if the projection is the *nearest* feasible point, and
    clipping negatives then dividing by the sum is not that map: it is a
    radial rescaling, and it makes a Tikhonov term of the form
    :math:`\lambda\|w\|^2` exactly inert, because the term's gradient
    :math:`\lambda w` is parallel to :math:`w` and the rescaling removes any
    change in magnitude. The regularization parameter then has no effect on the
    answer at any value, which is worse than having no parameter.

    Method
    ------
    The standard sort-based algorithm: the projection is
    :math:`\max(w_j - \theta, 0)` for the unique threshold :math:`\theta` making
    the result sum to one, found by scanning the descending sort. Cost is one
    sort per call, negligible beside the gradient evaluation.

    References
    ----------
    Duchi, Shalev-Shwartz, Singer and Chandra, *Efficient projections onto the
    l1-ball for learning in high dimensions*, ICML 2008, Fig. 1.
    """

    descending = np.sort(vector)[::-1]
    cumulative = np.cumsum(descending)
    counts = np.arange(1, vector.size + 1, dtype=np.float64)
    admissible = descending - (cumulative - 1.0) / counts > 0.0
    support = int(np.nonzero(admissible)[0][-1]) + 1 if np.any(admissible) else 1
    threshold = (cumulative[support - 1] - 1.0) / support
    projected: np.ndarray = np.maximum(vector - threshold, 0.0)
    return projected


def _projected_gradient_nonnegative_weights(
    system_matrix: np.ndarray,
    observations: np.ndarray,
    *,
    regularization: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if regularization < 0.0:
        raise ValueError("regularization must be non-negative.")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be strictly positive.")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be strictly positive.")
    weights = np.full(system_matrix.shape[1], 1.0 / system_matrix.shape[1], dtype=np.float64)
    gram = system_matrix.T @ system_matrix
    rhs = system_matrix.T @ observations
    lipschitz = float(np.linalg.norm(gram + regularization * np.eye(gram.shape[0]), ord=2))
    lipschitz = max(lipschitz, 1e-12)
    # Stationarity is measured scale-free, and this is not a refinement. The step
    # length is 1/L, so the raw step size ``||w_next - w||`` is proportional to
    # 1/L: on a system whose operator has large entries the very first step is
    # tiny for that reason alone, and a test of the raw step size against a fixed
    # tolerance then declares convergence immediately and returns the uniform
    # starting guess as the answer. Multiplying the step by L recovers the
    # projected-gradient magnitude, and dividing by ``||A^T b||`` makes the
    # comparison dimensionless, so the same tolerance means the same thing
    # whatever units the pole densities are in.
    gradient_scale = max(float(np.linalg.norm(rhs)), 1e-12)
    history = np.empty(max_iterations, dtype=np.float64)
    converged = False
    for iteration in range(max_iterations):
        gradient = gram @ weights - rhs + regularization * weights
        candidate = _project_onto_simplex(weights - gradient / lipschitz)
        residual = system_matrix @ candidate - observations
        history[iteration] = 0.5 * float(residual @ residual) + 0.5 * regularization * float(
            candidate @ candidate
        )
        stationarity = float(np.linalg.norm(candidate - weights)) * lipschitz / gradient_scale
        weights = candidate
        if stationarity <= tolerance:
            history = history[: iteration + 1]
            converged = True
            break
    else:
        history = history[:max_iterations]
    weights = np.ascontiguousarray(weights)
    weights.setflags(write=False)
    history = np.ascontiguousarray(history)
    history.setflags(write=False)
    return weights, history, converged


@dataclass(frozen=True, slots=True)
class KernelSpec:
    """The smoothing kernel and halfwidth used to estimate an ODF.

    Purpose
    -------
    Kernel density estimation on SO(3) needs two decisions, and this makes
    both explicit. The halfwidth is the consequential one: too narrow and the
    ODF reproduces measurement noise, too wide and distinct texture
    components merge. It should reflect the angular resolution of the
    measurement, not be tuned until the figure looks right.

    Attributes
    ----------
    name : str
        ``"de_la_vallee_poussin"`` (default), ``"von_mises_fisher"``,
        ``"gaussian"``, or ``"abel_poisson"``. At equal halfwidth they differ
        mainly in tail weight and in how fast their harmonic coefficients
        decay.
    halfwidth_deg : float
        Angle at which the kernel falls to half its peak value.
    """

    name: str = "de_la_vallee_poussin"
    halfwidth_deg: float = 10.0

    def __post_init__(self) -> None:
        if self.name not in {
            "de_la_vallee_poussin",
            "von_mises_fisher",
            "gaussian",
            "abel_poisson",
        }:
            raise ValueError(
                "Kernel name must be one of 'de_la_vallee_poussin', 'von_mises_fisher', "
                "'gaussian', or 'abel_poisson'."
            )
        if not 0.0 < self.halfwidth_deg < 180.0:
            raise ValueError("Kernel halfwidth must lie strictly between 0 and 180 degrees.")

    def evaluate(self, angles_rad: ArrayLike, *, normalized: bool = False) -> np.ndarray:
        """Kernel value at misorientation angles in radians.

        Parameters
        ----------
        angles_rad : ArrayLike
            Misorientation angles.
        normalized : bool
            Scale by the kernel's SO(3) normalization, so that the kernel
            integrates to one over orientation space. Leave it off for relative
            weighting, where only ratios matter.

        See Also
        --------
        as_so3_kernel : The full spectral kernel object, with Chebyshev
            coefficients and bandwidth estimation.
        """

        angle_array = np.asarray(angles_rad, dtype=np.float64)
        if self.name == "de_la_vallee_poussin":
            dvp = DeLaValleePoussinKernel(self.halfwidth_deg)
            values = dvp._profile(angle_array)
            if normalized:
                values = values * dvp.normalization
        elif self.name == "von_mises_fisher":
            kappa = _vmf_concentration(self.halfwidth_deg)
            values = np.exp(-2 * kappa * np.sin(angle_array / 2) ** 2)
            if normalized:
                values = values / _vmf_mass(kappa)
        else:
            kernel = self.as_so3_kernel()
            values = np.asarray(kernel.evaluate(angle_array), dtype=np.float64)
            if not normalized:
                values = values / float(kernel.evaluate(np.zeros(1))[0])
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def _half_cosine_function(self, *, normalized: bool) -> Callable[[np.ndarray], np.ndarray]:
        """Kernel as a function of ``c = cos(omega / 2)`` in [0, 1], constants bound once.

        Same scale as :meth:`evaluate`. For de la Vallee Poussin it is
        ``c ** (2 kappa)``, with no round trip through the angle.
        """

        if self.name == "de_la_vallee_poussin":
            dvp = DeLaValleePoussinKernel(self.halfwidth_deg)
            exponent = 2.0 * dvp.kappa
            scale = dvp.normalization if normalized else 1.0

            def evaluate_dvp(c: np.ndarray) -> np.ndarray:
                # exp(e log c) is several times faster than a float power and
                # equal to it to rounding; c = 0 gives exp(-inf) = 0 exactly.
                with np.errstate(divide="ignore"):
                    return np.asarray(scale * np.exp(exponent * np.log(c)), dtype=np.float64)

            return evaluate_dvp

        def general(c: np.ndarray) -> np.ndarray:
            angles = 2.0 * np.arccos(np.clip(c, 0.0, 1.0))
            return np.asarray(self.evaluate(angles, normalized=normalized), dtype=np.float64)

        return general

    def _negligible_half_cosine(self) -> float:
        """Largest ``c = cos(omega/2)`` beyond which the kernel is negligible.

        Negligible means below ``1e-16`` of the peak for the closed-form
        kernels, and below ``1e-10`` for the series kernels, whose coefficients
        are truncated at a ``1e-10`` tail and so are no more accurate than that
        anyway (the Gaussian series has a noise floor near ``1.4e-11``). Pairs
        with a smaller half-cosine are skipped by the ODF evaluation; ``0.0``
        means nothing can be skipped (heavy tails).
        """

        relative = 1e-10 if self.name in {"gaussian", "abel_poisson"} else 1e-16
        if self.name == "de_la_vallee_poussin":
            kappa = DeLaValleePoussinKernel(self.halfwidth_deg).kappa
            return float(relative ** (0.5 / kappa))
        omega = np.linspace(0.0, np.pi, 4097)
        values = np.abs(np.asarray(self.evaluate(omega), dtype=np.float64))
        significant = np.flatnonzero(values >= relative * values[0])
        last = int(significant[-1])
        if last + 1 >= omega.size:
            return 0.0
        return float(np.cos(omega[last + 1] / 2.0))

    def pole_response(self, angles_rad: ArrayLike) -> np.ndarray:
        r"""The kernel's pole-figure profile at polar angles, peak 1.

        A pole figure is the Radon transform of the ODF, so a kernel ODF's pole
        figure is a sum of the Radon transforms of its kernels. For a kernel
        :math:`K(\omega) = \sum_l A_l \chi_l(\omega)` that transform is
        :math:`\sum_l A_l P_l(\cos\theta)` (Bunge 1982, sec. 4.4; MTEX's
        ``K.radon``): the characters become Legendre polynomials. For de la
        Vallee Poussin it keeps the closed form :math:`\cos^{2\kappa}(\theta/2)`,
        so ``evaluate`` and ``pole_response`` coincide; for Gaussian and
        Abel-Poisson they do not, and using ``K(theta)`` on the sphere made an
        Abel-Poisson pole figure peak 1.8 times too high.

        The von Mises-Fisher spec has no SO(3) series, but its transform has a
        closed form. On the fibre at polar angle ``theta``,
        ``cos(omega / 2) = cos(theta / 2) |cos(t / 2)|`` for the spin ``t``, so
        averaging ``exp(kappa (cos omega - 1))`` over ``t`` gives
        :math:`e^{\kappa(\cos\theta - 1)}\,
        \tilde I_0(\kappa (1 + \cos\theta) / 2) / \tilde I_0(\kappa)`, with
        :math:`\tilde I_0` the exponentially scaled Bessel function. Using
        ``K(theta)`` instead, as PyTex did before 2026-12-29, was 0.6 % of the
        peak off at a 10-degree halfwidth but 4 % at 25 and 15 % at 40 degrees,
        so a broad von Mises-Fisher ODF disagreed with its own pole figures.

        Values are scaled to 1 at ``theta = 0``, the "response" scale that
        :func:`random_pole_density` converts to multiples of random.
        """

        angle_array = np.asarray(angles_rad, dtype=np.float64)
        if self.name == "von_mises_fisher":
            from scipy.special import i0e

            kappa = _vmf_concentration(self.halfwidth_deg)
            values = (
                np.exp(-2 * kappa * np.sin(angle_array / 2) ** 2)
                * i0e(kappa * np.cos(angle_array / 2) ** 2)
                / float(i0e(kappa))
            )
            return np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        if self.name not in {"gaussian", "abel_poisson"}:
            return np.asarray(self.evaluate(angle_array), dtype=np.float64)
        series_kernel = self.as_so3_kernel()
        assert isinstance(series_kernel, GaussianSO3Kernel | AbelPoissonKernel)
        coefficients = np.asarray(series_kernel._coefficients, dtype=np.float64)
        cosines = np.clip(np.cos(angle_array), -1.0, 1.0)
        values = np.polynomial.legendre.legval(cosines, coefficients)
        peak = float(np.sum(coefficients))
        return np.ascontiguousarray(np.asarray(values, dtype=np.float64) / peak)

    def as_so3_kernel(
        self,
    ) -> DeLaValleePoussinKernel | GaussianSO3Kernel | AbelPoissonKernel:
        """Return the normalized SO(3) kernel object for this spec.

        Provides the halfwidth <-> bandwidth duality and Chebyshev coefficient
        expansion for every kernel with an SO(3) coefficient representation:
        de la Vallee Poussin (exact coefficients), Gaussian
        (Gauss-Weierstrass spectrum), and Abel-Poisson (geometric spectrum).
        The von Mises-Fisher spec remains an S2 evaluation-only kernel.
        """

        if self.name == "gaussian":
            return GaussianSO3Kernel(self.halfwidth_deg)
        if self.name == "abel_poisson":
            return AbelPoissonKernel(self.halfwidth_deg)
        if self.name != "de_la_vallee_poussin":
            raise ValueError(
                "as_so3_kernel() is only defined for the de la Vallee Poussin kernel; "
                f"got '{self.name}'."
            )
        return DeLaValleePoussinKernel(halfwidth_deg=self.halfwidth_deg)

    def bandwidth(self, *, threshold: float = 1e-3, max_bandwidth: int = 512) -> int:
        """Harmonic bandwidth implied by the kernel halfwidth (dVP only)."""

        return self.as_so3_kernel().bandwidth(threshold=threshold, max_bandwidth=max_bandwidth)
