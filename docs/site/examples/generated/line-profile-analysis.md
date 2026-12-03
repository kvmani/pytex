<!-- GENERATED FILE. Do not edit by hand.
     Source of truth: worked_examples/ (rendered by scripts/generate_worked_examples.py).
     Run `python scripts/generate_worked_examples.py` to regenerate. -->

# Line-profile analysis: crystallite size and microstrain

The Scherrer size of one reflection and the Gaussian removal of an instrument width, both checked against arithmetic done by hand; the Caglioti calibration and the Williamson-Hall size and strain, checked against the values exact synthetic widths were generated from.

```{note}
Every number on this page is computed live from the public PyTex API when the documentation is regenerated, then checked against an independently known reference value by `tests/unit/test_worked_examples.py`. The code shown is exactly the code that produced the computed value, so you can copy any snippet and reproduce the tabulated output.
```

## The Scherrer size of one reflection

A specimen-only width of 0.5° at 2θ = 40° measured with Cu Kα1 (λ = 1.5406 Å). With K = 0.9, D = Kλ/(β cos θ) = 0.9 × 1.5406 Å / (0.0087266 rad × cos 20°) = 1.38654 Å / 0.0082004 = 169.08 Å = 16.908 nm. Scherrer attributes all the breadth to size, so this is a lower bound whenever strain is present.

**Symbols**

- $\beta$ &mdash; Specimen-only full width at half maximum, in radians.
- $K$ &mdash; Scherrer shape factor, 0.9 for equiaxed crystallites.
- $D$ &mdash; Apparent crystallite size.


:::{dropdown} Setup (imports and object construction)

```python
from pytex.diffraction.xrd_instrument import scherrer_size_nm
```

:::

**Compute**

```python
result = float(scherrer_size_nm(0.5, 40.0, wavelength_angstrom=1.5406, shape_factor=0.9)[0])
```

**Result**

| Quantity | Computed (live) | Expected (reference) | Unit | Deviation | Tolerance | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `line-profile-scherrer-size` | 16.9083 | 16.9083 | nm | 2.84e-05 | 1e-03 | ✅ pass |

**Why this value**: 0.9 × 1.5406 / (0.5 × π/180 × cos 20°) = 169.083 Å, by hand with a calculator.

**Citation**: Scherrer, Nachr. Ges. Wiss. Göttingen (1918) 98; Langford & Wilson, J. Appl. Cryst. 11 (1978) 102, doi:10.1107/S0021889878012844.

**See also**: {doc}`Line-profile analysis: size and strain <../../theory/line_profile_analysis>`

## Removing a Gaussian instrument width

For two Gaussian profiles the squared widths add, so a measured 0.5° peak on an instrument whose own width at that angle is 0.3° has a specimen width of √(0.5² − 0.3²) = √0.16 = 0.4° — the 3-4-5 triangle. Subtracting the widths directly would give 0.2°, half the true specimen breadth and twice its size.

**Symbols**

- $\beta$ &mdash; Specimen-only full width at half maximum, in radians.


:::{dropdown} Setup (imports and object construction)

```python
import numpy as np
from pytex.diffraction.xrd_instrument import (
    InstrumentBroadening, deconvolve_instrument_width,
)
instrument = InstrumentBroadening(caglioti_u=0.0, caglioti_v=0.0, caglioti_w=0.09)
```

:::

**Compute**

```python
result = float(deconvolve_instrument_width(np.array([0.5]), instrument, np.array([40.0]), mode='gaussian')[0])
```

**Result**

| Quantity | Computed (live) | Expected (reference) | Unit | Deviation | Tolerance | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `line-profile-gaussian-deconvolution` | 0.400000 | 0.400000 | deg | < 1e-11 | 1e-09 | ✅ pass |

**Why this value**: √(0.25 − 0.09) = 0.4 exactly; W = 0.09 deg² makes the instrument width 0.3°.

**Citation**: Caglioti, Paoletti & Ricci, Nucl. Instrum. 3 (1958) 223, doi:10.1016/0369-643X(58)90029-X.

**See also**: {doc}`Line-profile analysis: size and strain <../../theory/line_profile_analysis>`

## Calibrating the instrument from a standard

Widths generated from U = 0.004, V = −0.002, W = 0.006 deg² at nine angles of a LaB6-like standard. FWHM² is linear in U, V and W, so least squares on the squared widths recovers them exactly; U is the coefficient checked.

**Symbols**

- $U, V, W$ &mdash; Caglioti coefficients of the instrumental width.


:::{dropdown} Setup (imports and object construction)

```python
import numpy as np
from pytex.diffraction.xrd_instrument import (
    InstrumentBroadening, calibrate_instrument_broadening,
)
truth = InstrumentBroadening(caglioti_u=0.004, caglioti_v=-0.002, caglioti_w=0.006)
angles = np.array([21.4, 30.4, 37.5, 43.6, 53.9, 67.6, 79.3, 95.2, 115.4])
```

:::

**Compute**

```python
result = calibrate_instrument_broadening(angles, truth.gaussian_fwhm_deg(angles)).caglioti_u
```

**Result**

| Quantity | Computed (live) | Expected (reference) | Unit | Deviation | Tolerance | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `line-profile-caglioti-recovery` | 0.004000 | 0.004000 | deg^2 | < 1e-11 | 1e-09 | ✅ pass |

**Why this value**: The U the widths were generated with.

**Citation**: Caglioti, Paoletti & Ricci, Nucl. Instrum. 3 (1958) 223, doi:10.1016/0369-643X(58)90029-X.

**See also**: {doc}`Line-profile analysis: size and strain <../../theory/line_profile_analysis>`

## Williamson-Hall: the size is in the intercept

Widths generated from β cos θ = Kλ/D + 4ε sin θ with D = 25 nm and ε = 0.002 at six angles. The straight line through (4 sin θ, β cos θ) has intercept Kλ/D, so D = Kλ/intercept returns the 25 nm the widths were made with.

**Symbols**

- $\beta$ &mdash; Specimen-only full width at half maximum, in radians.
- $K$ &mdash; Scherrer shape factor, 0.9 for equiaxed crystallites.
- $D$ &mdash; Apparent crystallite size.


:::{dropdown} Setup (imports and object construction)

```python
import math
import numpy as np
from pytex.diffraction.xrd_instrument import williamson_hall
SIZE_A, STRAIN, K, LAM = 250.0, 0.002, 0.9, 1.5406
angles = np.array([30.0, 45.0, 60.0, 75.0, 90.0, 105.0])
theta = np.deg2rad(angles / 2)
beta = (K * LAM / SIZE_A + 4 * STRAIN * np.sin(theta)) / np.cos(theta)
widths = np.rad2deg(beta)
analysis = williamson_hall(angles, widths, wavelength_angstrom=LAM, shape_factor=K)
```

:::

**Compute**

```python
result = analysis.crystallite_size_nm
```

**Result**

| Quantity | Computed (live) | Expected (reference) | Unit | Deviation | Tolerance | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `line-profile-williamson-hall-size` | 25.000000 | 25.000000 | nm | < 1e-11 | 1e-09 | ✅ pass |

**Why this value**: The size the synthetic widths were generated from.

**Citation**: Williamson & Hall, Acta Metall. 1 (1953) 22, doi:10.1016/0001-6160(53)90006-6.

**See also**: {doc}`Line-profile analysis: size and strain <../../theory/line_profile_analysis>`

## Williamson-Hall: the strain is the slope

The same six reflections. Because the abscissa is already 4 sin θ, the fitted slope is ε itself, not 4ε: it returns the 0.002 the widths were generated with.

**Symbols**

- $\varepsilon$ &mdash; Microstrain, the Williamson-Hall slope.


:::{dropdown} Setup (imports and object construction)

```python
import math
import numpy as np
from pytex.diffraction.xrd_instrument import williamson_hall
SIZE_A, STRAIN, K, LAM = 250.0, 0.002, 0.9, 1.5406
angles = np.array([30.0, 45.0, 60.0, 75.0, 90.0, 105.0])
theta = np.deg2rad(angles / 2)
beta = (K * LAM / SIZE_A + 4 * STRAIN * np.sin(theta)) / np.cos(theta)
widths = np.rad2deg(beta)
analysis = williamson_hall(angles, widths, wavelength_angstrom=LAM, shape_factor=K)
```

:::

**Compute**

```python
result = analysis.microstrain
```

**Result**

| Quantity | Computed (live) | Expected (reference) | Unit | Deviation | Tolerance | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `line-profile-williamson-hall-strain` | 0.002000 | 0.002000 | &mdash; | < 1e-12 | 1e-12 | ✅ pass |

**Why this value**: The strain the synthetic widths were generated from.

**Citation**: Williamson & Hall, Acta Metall. 1 (1953) 22, doi:10.1016/0001-6160(53)90006-6.

**See also**: {doc}`Line-profile analysis: size and strain <../../theory/line_profile_analysis>`
