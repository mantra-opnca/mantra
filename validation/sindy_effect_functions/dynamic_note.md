# Dynamic feasibility note (issue #227, optional; not production)

This note asks one narrow question and claims nothing for production: is weak-form or implicit
identification of a dynamical right-hand side relevant to noisy, sparsely sampled concentration
profiles? It is outside the issue's proposal engine, which regresses no state derivative.

`validation/scripts/sindy_effect_dynamic_note.py` simulates 40 subjects after an
intravenous bolus with Michaelis-Menten elimination, `dC/dt = -Vmax C / (Km + C)`
(`Vmax = 2.0`, `Km = 4.0`, `C0 = 20.0` over 24 h), and pools them into the implicit
regression `Km C' + C C' + Vmax C = 0`, once with `C'` from centred finite differences and once
in the weak form, where test functions take the derivative instead of the data. Each cell is the
median relative error of `Km` and of `Vmax` over 100 simulated studies. Made at
`b59e2b17` (working tree dirty).

| Sampling | Noise (log SD) | IIV in Vmax (log SD) | Finite differences: Km / Vmax | Weak form: Km / Vmax |
|:---|---:|---:|---:|---:|
| 25 samples | 0.0 | 0.0 | 0.00 / 0.00 | 0.01 / 0.29 |
| 25 samples | 0.0 | 0.3 | 1.77 / 0.46 | 1.71 / 0.63 |
| 25 samples | 0.05 | 0.0 | 2.02 / 0.48 | 1.83 / 0.62 |
| 25 samples | 0.05 | 0.3 | 2.63 / 0.65 | 2.48 / 0.76 |
| 25 samples | 0.15 | 0.0 | 3.90 / 0.91 | 3.83 / 0.96 |
| 25 samples | 0.15 | 0.3 | 3.94 / 0.92 | 3.86 / 0.97 |
| 9 samples | 0.0 | 0.0 | 0.02 / 0.00 | 0.14 / 0.27 |
| 9 samples | 0.0 | 0.3 | 1.71 / 0.49 | 1.56 / 0.69 |
| 9 samples | 0.05 | 0.0 | 0.37 / 0.10 | 0.20 / 0.34 |
| 9 samples | 0.05 | 0.3 | 1.77 / 0.49 | 1.61 / 0.69 |
| 9 samples | 0.15 | 0.0 | 1.85 / 0.47 | 1.69 / 0.66 |
| 9 samples | 0.15 | 0.3 | 2.39 / 0.64 | 2.22 / 0.79 |
| 5 samples | 0.0 | 0.0 | 0.10 / 0.07 | 1.02 / 0.64 |
| 5 samples | 0.0 | 0.3 | 1.39 / 0.51 | 1.40 / 0.75 |
| 5 samples | 0.05 | 0.0 | 0.25 / 0.11 | 4.20 / 1.50 |
| 5 samples | 0.05 | 0.3 | 1.44 / 0.52 | 1.44 / 0.76 |
| 5 samples | 0.15 | 0.0 | 0.95 / 0.30 | 4.38 / 1.53 |
| 5 samples | 0.15 | 0.3 | 1.64 / 0.56 | 1.69 / 0.79 |

What the numbers show (the script asserts each before it writes this page):

- On an exact, densely sampled profile finite differences recover both parameters. The weak form
  recovers `Km` and is about 30% off in `Vmax`: the trapezoid rule's error on its test functions
  enters a regression whose two columns are nearly collinear while elimination is saturated.
- Multiplicative noise of 5%, an assay's size, moves `Km` by a factor of about two or more in both
  forms at 25 samples. The noisy concentration is in every regressor, and the weak form, whose
  stated purpose is noise, is no better here.
- Between-subject variability in `Vmax` biases the pooled regression in both forms by more than
  100% in `Km` with no noise at all. A mixed-effects estimate of the right-hand side is a
  different method, not a setting of this one.
- At five samples per profile the weak form has too few points per test function and is worse
  than finite differences.

Neither form identified this right-hand side at the sampling density and noise of a
pharmacokinetic study, and the weak form's advantage did not appear.

So a follow-up on discovering dynamics from clinical profiles would not be a library swap in the
proposal engine. It would have to define, separately: which states are observed and how the
others are reconstructed; how the weak form (or any derivative) is built across doses, infusions
and other event discontinuities; where random effects enter the regression; and how a discovered
right-hand side is written in the model grammar. Discovery of unknown dynamics, for neural
components in particular, stays `gen:X`.

References: Mangan et al. 2016 (implicit SINDy for rational dynamics); Messenger and Bortz 2021
(weak SINDy).
