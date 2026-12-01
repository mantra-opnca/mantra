# PostRe's many-covariate stage: effect sizes (issue #318)

Many covariates at once, with effects of different sizes, and the question of how well each method
estimates them, not only which it selects (`docs/postre.md` section 10).

- **Populations.** Simulated by numpy alone: a one-compartment IV bolus model, 150 subjects, twelve
  continuous covariates in three blocks correlated at 0.5, each acting on clearance and on volume.
  Per parameter about 15% of the covariates have a large effect and 25% a small one; the rest have
  none. Three scenarios (rich sampling, sparse sampling, and rich with 20% of the last block's
  values missing completely at random), twenty replicates each.
- **On the draw bank, with no model refit.** The full model (FFEM) and FREM as effect-size
  estimators, and the selection methods: draw stepwise, SCM+, COSSAC-like, SAMBA-like, the draw
  LASSO, draw AALASSO under PsN's rule and at the one-SE penalty, and projection predictive
  selection with a cross-validated Gaussian reference, read against the reference and against the
  path's best size.
- **By model refits.** The full fixed-effects model, native FREM, and stepwise with every structure
  refitted.

On complete data the full model and FREM are two readings of one model, on the bank and refitted:

<!-- identity:start -->
<!-- identity:end -->

Each effect against the truth, by the truth's size class. A negative bias is shrinkage toward zero. A selection method is read as "select, then estimate": a pair it leaves out is an effect of zero.

<!-- effects:start -->
<!-- effects:end -->

The pairs each method selects:

<!-- selection:start -->
<!-- selection:end -->

Seconds per replicate by method:

<!-- cost:start -->
<!-- cost:end -->

Each bank method beside its counterpart by model refits:

<!-- cost_ratio:start -->
<!-- cost_ratio:end -->

A method that fails stays in its denominator:

<!-- failures:start -->
<!-- failures:end -->

<!-- figures:start -->
<!-- figures:end -->

Run `just on-demand postre-many`.
