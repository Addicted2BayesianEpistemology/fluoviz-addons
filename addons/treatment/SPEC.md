# Treatment add-on: what it computes

One add-on with two pages. They share the read-outs, the PARAFAC model behind them, the calculation of what a peak is made of, and most warnings. Two add-ons would need two copies of that code or a third package.

## Read-outs (`core/readouts.py`)

A point is interpolated, a window is its highest value, a region or box is a volume, all with the functions of FluoViz's own feature page. For a read-out `j` and component `k`, `s_jk` is the read-out of the component's picture (highest value 1). With `c_k` = Fmax, the component gives `c_k s_jk` of the signal. A window is not linear: its components are read at the emission wavelength of the maximum of each sample.

## Removals (`core/removal.py`)

* `eta = 1 - after / before` for each pair. Replicates on a side are averaged first.
* Shares at the inlet: `w_jk = c_k s_jk / sum_l c_l s_jl`. For a linear read-out `eta_j = sum_k w_jk eta_k` exactly; the page shows this sum beside the measured removal.
* Contrast of `j` (stands for component `a`) and `j'` (stands for `b`; by default the main components): `alpha = ((w_ja - w_j'a) + (w_j'b - w_jb)) / 2`. With two components `eta_j - eta_j' = alpha (eta_a - eta_b)`. About `1 / alpha^2` times as many pairs are needed as with the components.
* Interval of the mean: Student's t, or percentiles of 4000 resamplings of the pairs. P-values of the differences: paired t, adjusted by Holm's method over all rows.

## Dose series (`core/dose.py`)

* `S(D) = S0 [f + (1 - f) / (1 + (D / D50)^h)]`, `S0` a parameter, dose-zero bottles in the fit, `0.2 <= h <= 8`. Errors in proportion to the signal (logarithms) or of one size.
* Profile intervals: the smallest sum of squares of the curves through `(D, v)`, over `h`, `f` and `S0`, on a grid refined five times. A value is inside when the sum of squares is below `SSE (1 + F_{0.95}(1, nu) / nu)`.

## Apparent isotherm (`core/isotherm.py`)

* `S0 - S = D K S^(1/n)`, solved for `S` and fitted against `D`; as a fraction `t + kappa D t^m = 1`, `m = 1/n`, `kappa = K S0^(m - 1)`, `0.05 <= m <= 8`. A second fit has a part `f` that does not adsorb; an F test compares the two.
* The usual line: least squares of `log10((S0 - S) / D)` on `log10 S`. Its bias is simulated from the fitted isotherm with the scatter that was found (400 draws).
* Warnings: exponent above 1; downward usual line; a part that does not adsorb (p < 0.05); interval of the exponent open or wider than a factor 3, or fewer than four doses that remove 20 to 90 %.
* Dilutions: own parameters for every series against one `K, m`, and against one `kappa, m`, by F tests.

## Not in this version

Intervals for clustered pairs, uncertainty of the shares, ratios of removals between read-outs at one dose, transfer to micropollutants, drift of a sensor, breakthrough curves, multi-component and spectral adsorption models, text for a report.
