# ruff: noqa: RUF001
"""Worked examples: crystallite size and microstrain from line broadening.

Every expected value has independent provenance. The Scherrer size and the
Gaussian deconvolution are closed-form arithmetic done by hand; the Caglioti
coefficients and the Williamson-Hall size and strain are the values the exact
synthetic widths were generated from, so recovering them tests the inversion
rather than repeating it.

None of them is a copied output of this code.

See :doc:`../../theory/line_profile_analysis`.
"""

from __future__ import annotations

from ..framework import ExampleGroup, SeeAlso, SymbolUse, WorkedExample

_THEORY = SeeAlso("Line-profile analysis: size and strain", "../../theory/line_profile_analysis")

_BETA = SymbolUse(r"\beta", "Specimen-only full width at half maximum, in radians.")
_K = SymbolUse(r"K", "Scherrer shape factor, 0.9 for equiaxed crystallites.")
_D = SymbolUse(r"D", "Apparent crystallite size.")
_EPS = SymbolUse(r"\varepsilon", "Microstrain, the Williamson-Hall slope.")
_UVW = SymbolUse(r"U, V, W", "Caglioti coefficients of the instrumental width.")

_CITATION_SCHERRER = (
    "Scherrer, Nachr. Ges. Wiss. Göttingen (1918) 98; Langford & Wilson, J. Appl. Cryst. 11 "
    "(1978) 102, doi:10.1107/S0021889878012844."
)
_CITATION_WH = (
    "Williamson & Hall, Acta Metall. 1 (1953) 22, doi:10.1016/0001-6160(53)90006-6."
)
_CITATION_CAGLIOTI = (
    "Caglioti, Paoletti & Ricci, Nucl. Instrum. 3 (1958) 223, doi:10.1016/0369-643X(58)90029-X."
)

SCHERRER_SIZE = WorkedExample(
    id="line-profile-scherrer-size",
    title="The Scherrer size of one reflection",
    domain="line-profile-analysis",
    scenario=(
        "A specimen-only width of 0.5° at 2θ = 40° measured with Cu Kα1 (λ = 1.5406 Å). With "
        "K = 0.9, D = Kλ/(β cos θ) = 0.9 × 1.5406 Å / (0.0087266 rad × cos 20°) = "
        "1.38654 Å / 0.0082004 = 169.08 Å = 16.908 nm. Scherrer attributes all the breadth to "
        "size, so this is a lower bound whenever strain is present."
    ),
    setup="from pytex.diffraction.xrd_instrument import scherrer_size_nm\n",
    code=(
        "result = float(scherrer_size_nm(0.5, 40.0, wavelength_angstrom=1.5406, "
        "shape_factor=0.9)[0])"
    ),
    expected=16.9083,
    unit="nm",
    tolerance=1e-3,
    reference=(
        "0.9 × 1.5406 / (0.5 × π/180 × cos 20°) = 169.083 Å, by hand with a calculator."
    ),
    citation=_CITATION_SCHERRER,
    symbols=(_BETA, _K, _D),
    see_also=(_THEORY,),
    result_format="{:.4f}",
)

GAUSSIAN_DECONVOLUTION = WorkedExample(
    id="line-profile-gaussian-deconvolution",
    title="Removing a Gaussian instrument width",
    domain="line-profile-analysis",
    scenario=(
        "For two Gaussian profiles the squared widths add, so a measured 0.5° peak on an "
        "instrument whose own width at that angle is 0.3° has a specimen width of "
        "√(0.5² − 0.3²) = √0.16 = 0.4° — the 3-4-5 triangle. Subtracting the widths "
        "directly would give 0.2°, half the true specimen breadth and twice its size."
    ),
    setup=(
        "import numpy as np\n"
        "from pytex.diffraction.xrd_instrument import (\n"
        "    InstrumentBroadening, deconvolve_instrument_width,\n"
        ")\n"
        "instrument = InstrumentBroadening(caglioti_u=0.0, caglioti_v=0.0, caglioti_w=0.09)\n"
    ),
    code=(
        "result = float(deconvolve_instrument_width(np.array([0.5]), instrument, "
        "np.array([40.0]), mode='gaussian')[0])"
    ),
    expected=0.4,
    unit="deg",
    tolerance=1e-9,
    reference="√(0.25 − 0.09) = 0.4 exactly; W = 0.09 deg² makes the instrument width 0.3°.",
    citation=_CITATION_CAGLIOTI,
    symbols=(_BETA,),
    see_also=(_THEORY,),
    result_format="{:.6f}",
)

CAGLIOTI_RECOVERY = WorkedExample(
    id="line-profile-caglioti-recovery",
    title="Calibrating the instrument from a standard",
    domain="line-profile-analysis",
    scenario=(
        "Widths generated from U = 0.004, V = −0.002, W = 0.006 deg² at nine angles of a "
        "LaB6-like standard. FWHM² is linear in U, V and W, so least squares on the squared "
        "widths recovers them exactly; U is the coefficient checked."
    ),
    setup=(
        "import numpy as np\n"
        "from pytex.diffraction.xrd_instrument import (\n"
        "    InstrumentBroadening, calibrate_instrument_broadening,\n"
        ")\n"
        "truth = InstrumentBroadening(caglioti_u=0.004, caglioti_v=-0.002, caglioti_w=0.006)\n"
        "angles = np.array([21.4, 30.4, 37.5, 43.6, 53.9, 67.6, 79.3, 95.2, 115.4])\n"
    ),
    code=(
        "result = calibrate_instrument_broadening(angles, "
        "truth.gaussian_fwhm_deg(angles)).caglioti_u"
    ),
    expected=0.004,
    unit="deg^2",
    tolerance=1e-9,
    reference="The U the widths were generated with.",
    citation=_CITATION_CAGLIOTI,
    symbols=(_UVW,),
    see_also=(_THEORY,),
    result_format="{:.6f}",
)

_SETUP_WH = (
    "import math\n"
    "import numpy as np\n"
    "from pytex.diffraction.xrd_instrument import williamson_hall\n"
    "SIZE_A, STRAIN, K, LAM = 250.0, 0.002, 0.9, 1.5406\n"
    "angles = np.array([30.0, 45.0, 60.0, 75.0, 90.0, 105.0])\n"
    "theta = np.deg2rad(angles / 2)\n"
    "beta = (K * LAM / SIZE_A + 4 * STRAIN * np.sin(theta)) / np.cos(theta)\n"
    "widths = np.rad2deg(beta)\n"
    "analysis = williamson_hall(angles, widths, wavelength_angstrom=LAM, shape_factor=K)\n"
)

WILLIAMSON_HALL_SIZE = WorkedExample(
    id="line-profile-williamson-hall-size",
    title="Williamson-Hall: the size is in the intercept",
    domain="line-profile-analysis",
    scenario=(
        "Widths generated from β cos θ = Kλ/D + 4ε sin θ with D = 25 nm and ε = 0.002 at six "
        "angles. The straight line through (4 sin θ, β cos θ) has intercept Kλ/D, so "
        "D = Kλ/intercept returns the 25 nm the widths were made with."
    ),
    setup=_SETUP_WH,
    code="result = analysis.crystallite_size_nm",
    expected=25.0,
    unit="nm",
    tolerance=1e-9,
    reference="The size the synthetic widths were generated from.",
    citation=_CITATION_WH,
    symbols=(_BETA, _K, _D),
    see_also=(_THEORY,),
    result_format="{:.6f}",
)

WILLIAMSON_HALL_STRAIN = WorkedExample(
    id="line-profile-williamson-hall-strain",
    title="Williamson-Hall: the strain is the slope",
    domain="line-profile-analysis",
    scenario=(
        "The same six reflections. Because the abscissa is already 4 sin θ, the fitted slope is "
        "ε itself, not 4ε: it returns the 0.002 the widths were generated with."
    ),
    setup=_SETUP_WH,
    code="result = analysis.microstrain",
    expected=0.002,
    unit="",
    tolerance=1e-12,
    reference="The strain the synthetic widths were generated from.",
    citation=_CITATION_WH,
    symbols=(_EPS,),
    see_also=(_THEORY,),
    result_format="{:.6f}",
)


GROUP = ExampleGroup(
    slug="line-profile-analysis",
    title="Line-profile analysis: crystallite size and microstrain",
    summary=(
        "The Scherrer size of one reflection and the Gaussian removal of an instrument width, "
        "both checked against arithmetic done by hand; the Caglioti calibration and the "
        "Williamson-Hall size and strain, checked against the values exact synthetic widths "
        "were generated from."
    ),
    examples=(
        SCHERRER_SIZE,
        GAUSSIAN_DECONVOLUTION,
        CAGLIOTI_RECOVERY,
        WILLIAMSON_HALL_SIZE,
        WILLIAMSON_HALL_STRAIN,
    ),
)
