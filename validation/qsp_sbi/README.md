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
<!-- generated:qsp-sbi:end -->
