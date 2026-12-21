# QSP surrogate screening and ABC-SMC against independent references (issue #329, slice 5, research)

This study holds `mantra qsp abc` and `mantra qsp surrogate-cohort`
([`docs/qsp-sbi.md`](../../docs/qsp-sbi.md)) to references that share none of their code
(`validation/scripts/qsp_sbi.py`). The model is the closed binding `L + R <-> C`, whose complex
has a closed form: a Riccati equation solved exactly. That closed form is the reference
simulator, checked once against scipy.

1. **Simulation-based calibration** (Talts et al.). Each replicate draws the binding constants
   from the prior and observes the closed form plus noise uniform in the ball of the final
   tolerance under the request's distance. Under that noise the ABC posterior is the exact
   posterior, so each axis's weighted rank of the truth among the particles is uniform when the
   sampler is right.
2. **Grid quadrature.** One replicate's ABC posterior is compared with a grid quadrature of the
   same target: the prior times the indicator of the tolerance ball, on an 801 by 801 grid in
   the axes' charts. The comparison reads the grid's distribution function at each of the
   ABC's weighted quantiles, in binomial standard errors at the run's effective sample size.
3. **The surrogate screen.** The screen runs at three values of `z` against the plain cohort of
   the same 2000 candidates. The realized share of plausible candidates it rejected past the
   hold-out is set against the hold-out's estimate, with its 99% Clopper-Pearson interval. Every
   row the screen did not spare must equal the plain cohort's.

The criteria were stated in the script before the first run (`CRITERIA`). Run the study on a
clean tree with `just on-demand qsp-sbi`, which takes about two minutes.

<!-- generated:qsp-sbi:begin -->
Recorded at `de174fbf9b`, MANTRA under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-12`. SBC: 200 replicates of 100 particles under tolerances 8, 4, 2, 1, final effective sample sizes from 88 (median 99), 42 s in all.

| check | measured | criterion | holds |
|---|---|---|---|
| closed form against scipy | 5.0e-13 | at most 1e-08 | yes |
| SBC, KON | chi-square p 0.684, KS p 0.659 | both at least 0.005 | yes |
| SBC, KOFF | chi-square p 0.911, KS p 0.820 | both at least 0.005 | yes |
| grid, KON | worst level 1.55 standard errors | at most 4 | yes |
| grid, KOFF | worst level 1.44 standard errors | at most 4 | yes |

![Simulation-based calibration](assets/sbc.svg)

![The ABC posterior against the grid](assets/grid.svg)

The surrogate screen on 2000 candidates (pilot 200, hold-out 300), against the plain cohort of the same candidates:

| z | simulations | hold-out false rejects, 99% interval | realized past the hold-out | inside the interval | unscreened rows identical |
|---:|---:|---|---|---|---|
| 0 | 1185 of 2000 | 0.029 [0.005, 0.087] | 0.017 (12 of 693) | yes | yes |
| 1 | 1202 of 2000 | 0.000 [0.000, 0.037] | 0.004 (3 of 693) | yes | yes |
| 2 | 1216 of 2000 | 0.000 [0.000, 0.037] | 0.000 (0 of 693) | yes | yes |

![The screen's errors and savings](assets/surrogate.svg)
<!-- generated:qsp-sbi:end -->
