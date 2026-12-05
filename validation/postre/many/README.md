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

## What the run shows

- **The bank reproduces the refits.**
  - The full model and FREM on the bank have the refitted models' bias, RMSE and coverage to the
    third decimal in every scenario.
  - Draw stepwise selected the refitted stepwise's set in all 38 replicates where both ran.
- **Estimating every effect beats selecting first, for the small effects.** A small effect's RMSE is
  0.028 to 0.031 under the full model or FREM and 0.043 to 0.053 under a search method, which sets
  the ones it leaves out to zero (a bias of -0.007 to -0.027 along the truth's sign). The search
  methods are better on the pairs with no effect (0.009 to 0.016 against 0.027 to 0.032), and the
  large effects come out about the same.
- **Intervals hold.** Coverage of the 95% intervals is 0.91 to 0.97 across estimators, size classes
  and scenarios, with 72 to 280 intervals behind each number.
- **Selection.** No method recovers all ten true pairs often: six are small (0.05 to 0.09 per
  covariate SD) at 150 subjects.
  - Stepwise and SCM+ find 71% to 79% of the true pairs at a false-positive rate near 0.02.
  - COSSAC-like and SAMBA-like find a few more (73% to 85%) at 0.03 to 0.05.
  - The LASSO family finds the most (79% to 96%) and adds the most: the draw LASSO selects 29% to
    51% of the null pairs. AALASSO at the one-SE penalty has about half the false positives of
    PsN's rule (0.08 to 0.18 against 0.16 to 0.29).
  - Projpred against its reference is the most conservative (53% to 67% of true pairs).
- **Missing covariates.** With 20% of one block missing, FREM on the bank marginalizes the missing
  values and matches the refitted FREM. The full model on the bank imputes them at the reference;
  its bias on the pairs with no effect is +0.006 against FREM's +0.001. The refitted full model is
  not run there and the refitted stepwise is refused by name: a production model cannot read a
  covariate with missing values.
- **Run time.** The base model here fits in under a second, so a refit is cheap and the bank's
  advantage is smaller than on PMX-CovEval: FREM on the bank is about 17 times faster than the refitted
  FREM on complete data and 6 times with missing values, draw stepwise 3 to 4 times faster than
  the refitted stepwise, and the full model about 2.4 times. Three replicates ran at a time, so every
  time carries the same contention.
- **Failures.** Two sparse replicates have no bank: their base fits were not qualified (one did not
  converge), and a bank requires a qualified fit. They are counted as failures of every method.

Each replicate's base-fit objective and the digest of its simulated events were copied into the
report after the run, from the run's own work files, so that a later run adding methods can check it
has the same populations before merging (`row_identity` in the report).

## Tables

On complete data the full model and FREM are two readings of one model, on the bank and refitted:

<!-- identity:start -->
| pair of readings | largest difference in an effect (complete data) |
|---|---:|
| full model and FREM on the bank | 4.70e-09 |
| full model and FREM, refitted | 2.51e-07 |
<!-- identity:end -->

Each effect against the truth, by the truth's size class. A negative bias is shrinkage toward zero. A selection method is read as "select, then estimate": a pair it leaves out is an effect of zero.

<!-- effects:start -->
| scenario | method | true effect | estimates | bias along the truth's sign | RMSE | 95% coverage | intervals |
|---|---|---|---:|---:|---:|---:|---:|
| `rich` | full model on the bank (FFEM) | none | 280 | +0.0024 | 0.0274 | 0.936 | 280 |
| `rich` | full model on the bank (FFEM) | small | 120 | -0.0056 | 0.0283 | 0.908 | 120 |
| `rich` | full model on the bank (FFEM) | large | 80 | -0.0021 | 0.0304 | 0.925 | 80 |
| `rich` | FREM on the bank | none | 280 | +0.0024 | 0.0274 | 0.936 | 280 |
| `rich` | FREM on the bank | small | 120 | -0.0056 | 0.0283 | 0.908 | 120 |
| `rich` | FREM on the bank | large | 80 | -0.0021 | 0.0304 | 0.925 | 80 |
| `rich` | full model, refitted (FFEM) | none | 280 | +0.0025 | 0.0274 | 0.936 | 280 |
| `rich` | full model, refitted (FFEM) | small | 120 | -0.0056 | 0.0283 | 0.908 | 120 |
| `rich` | full model, refitted (FFEM) | large | 80 | -0.0021 | 0.0304 | 0.925 | 80 |
| `rich` | FREM, refitted | none | 280 | +0.0025 | 0.0274 | 0.936 | 280 |
| `rich` | FREM, refitted | small | 120 | -0.0056 | 0.0283 | 0.908 | 120 |
| `rich` | FREM, refitted | large | 80 | -0.0021 | 0.0304 | 0.925 | 80 |
| `rich` | draw stepwise | none | 280 | +0.0004 | 0.0101 |  |  |
| `rich` | draw stepwise | small | 120 | -0.0262 | 0.0497 |  |  |
| `rich` | draw stepwise | large | 80 | -0.0092 | 0.0339 |  |  |
| `rich` | draw SCM+ | none | 280 | +0.0009 | 0.0116 |  |  |
| `rich` | draw SCM+ | small | 120 | -0.0265 | 0.0502 |  |  |
| `rich` | draw SCM+ | large | 80 | -0.0087 | 0.0340 |  |  |
| `rich` | draw COSSAC-like | none | 280 | +0.0012 | 0.0123 |  |  |
| `rich` | draw COSSAC-like | small | 120 | -0.0182 | 0.0430 |  |  |
| `rich` | draw COSSAC-like | large | 80 | -0.0050 | 0.0314 |  |  |
| `rich` | draw SAMBA-like | none | 280 | +0.0010 | 0.0136 |  |  |
| `rich` | draw SAMBA-like | small | 120 | -0.0198 | 0.0443 |  |  |
| `rich` | draw SAMBA-like | large | 80 | -0.0053 | 0.0321 |  |  |
| `rich` | stepwise, every structure refitted | none | 280 | +0.0004 | 0.0101 |  |  |
| `rich` | stepwise, every structure refitted | small | 120 | -0.0262 | 0.0497 |  |  |
| `rich` | stepwise, every structure refitted | large | 80 | -0.0092 | 0.0339 |  |  |
| `rich` | COSSAC, Laplace refits | none | 280 | +0.0014 | 0.0151 |  |  |
| `rich` | COSSAC, Laplace refits | small | 120 | -0.0184 | 0.0434 |  |  |
| `rich` | COSSAC, Laplace refits | large | 80 | -0.0031 | 0.0308 |  |  |
| `rich` | SAMBA, Laplace refits | none | 280 | +0.0010 | 0.0125 |  |  |
| `rich` | SAMBA, Laplace refits | small | 120 | -0.0201 | 0.0449 |  |  |
| `rich` | SAMBA, Laplace refits | large | 80 | -0.0062 | 0.0328 |  |  |
| `rich` | covSAMBA, Laplace refits | none | 280 | +0.0015 | 0.0130 |  |  |
| `rich` | covSAMBA, Laplace refits | small | 120 | -0.0192 | 0.0441 |  |  |
| `rich` | covSAMBA, Laplace refits | large | 80 | -0.0053 | 0.0320 |  |  |
| `sparse` | full model on the bank (FFEM) | none | 252 | -0.0005 | 0.0312 | 0.929 | 252 |
| `sparse` | full model on the bank (FFEM) | small | 108 | +0.0029 | 0.0313 | 0.972 | 108 |
| `sparse` | full model on the bank (FFEM) | large | 72 | -0.0032 | 0.0284 | 0.958 | 72 |
| `sparse` | FREM on the bank | none | 252 | -0.0005 | 0.0312 | 0.929 | 252 |
| `sparse` | FREM on the bank | small | 108 | +0.0029 | 0.0313 | 0.972 | 108 |
| `sparse` | FREM on the bank | large | 72 | -0.0032 | 0.0284 | 0.958 | 72 |
| `sparse` | full model, refitted (FFEM) | none | 252 | -0.0005 | 0.0312 | 0.929 | 252 |
| `sparse` | full model, refitted (FFEM) | small | 108 | +0.0030 | 0.0312 | 0.972 | 108 |
| `sparse` | full model, refitted (FFEM) | large | 72 | -0.0031 | 0.0285 | 0.958 | 72 |
| `sparse` | FREM, refitted | none | 252 | -0.0005 | 0.0312 | 0.929 | 252 |
| `sparse` | FREM, refitted | small | 108 | +0.0030 | 0.0312 | 0.972 | 108 |
| `sparse` | FREM, refitted | large | 72 | -0.0031 | 0.0285 | 0.958 | 72 |
| `sparse` | draw stepwise | none | 252 | -0.0011 | 0.0137 |  |  |
| `sparse` | draw stepwise | small | 108 | -0.0182 | 0.0528 |  |  |
| `sparse` | draw stepwise | large | 72 | -0.0037 | 0.0294 |  |  |
| `sparse` | draw SCM+ | none | 252 | -0.0011 | 0.0137 |  |  |
| `sparse` | draw SCM+ | small | 108 | -0.0182 | 0.0528 |  |  |
| `sparse` | draw SCM+ | large | 72 | -0.0037 | 0.0294 |  |  |
| `sparse` | draw COSSAC-like | none | 252 | -0.0015 | 0.0163 |  |  |
| `sparse` | draw COSSAC-like | small | 108 | -0.0106 | 0.0464 |  |  |
| `sparse` | draw COSSAC-like | large | 72 | -0.0036 | 0.0278 |  |  |
| `sparse` | draw SAMBA-like | none | 252 | -0.0012 | 0.0147 |  |  |
| `sparse` | draw SAMBA-like | small | 108 | -0.0159 | 0.0501 |  |  |
| `sparse` | draw SAMBA-like | large | 72 | -0.0042 | 0.0298 |  |  |
| `sparse` | stepwise, every structure refitted | none | 252 | -0.0011 | 0.0138 |  |  |
| `sparse` | stepwise, every structure refitted | small | 108 | -0.0182 | 0.0528 |  |  |
| `sparse` | stepwise, every structure refitted | large | 72 | -0.0036 | 0.0295 |  |  |
| `sparse` | COSSAC, Laplace refits | none | 252 | -0.0015 | 0.0163 |  |  |
| `sparse` | COSSAC, Laplace refits | small | 108 | -0.0106 | 0.0464 |  |  |
| `sparse` | COSSAC, Laplace refits | large | 72 | -0.0035 | 0.0279 |  |  |
| `sparse` | SAMBA, Laplace refits | none | 252 | -0.0012 | 0.0132 |  |  |
| `sparse` | SAMBA, Laplace refits | small | 108 | -0.0107 | 0.0453 |  |  |
| `sparse` | SAMBA, Laplace refits | large | 72 | -0.0029 | 0.0273 |  |  |
| `sparse` | covSAMBA, Laplace refits | none | 252 | -0.0015 | 0.0135 |  |  |
| `sparse` | covSAMBA, Laplace refits | small | 108 | -0.0134 | 0.0476 |  |  |
| `sparse` | covSAMBA, Laplace refits | large | 72 | -0.0038 | 0.0296 |  |  |
| `missing` | full model on the bank (FFEM) | none | 280 | +0.0062 | 0.0315 | 0.939 | 280 |
| `missing` | full model on the bank (FFEM) | small | 120 | +0.0036 | 0.0276 | 0.967 | 120 |
| `missing` | full model on the bank (FFEM) | large | 80 | -0.0014 | 0.0310 | 0.950 | 80 |
| `missing` | FREM on the bank | none | 280 | +0.0014 | 0.0316 | 0.939 | 280 |
| `missing` | FREM on the bank | small | 120 | +0.0004 | 0.0287 | 0.958 | 120 |
| `missing` | FREM on the bank | large | 80 | +0.0034 | 0.0350 | 0.912 | 80 |
| `missing` | FREM, refitted | none | 280 | +0.0014 | 0.0316 | 0.939 | 280 |
| `missing` | FREM, refitted | small | 120 | +0.0004 | 0.0287 | 0.958 | 120 |
| `missing` | FREM, refitted | large | 80 | +0.0034 | 0.0350 | 0.912 | 80 |
| `missing` | draw stepwise | none | 280 | +0.0008 | 0.0091 |  |  |
| `missing` | draw stepwise | small | 120 | -0.0132 | 0.0497 |  |  |
| `missing` | draw stepwise | large | 80 | +0.0064 | 0.0314 |  |  |
| `missing` | draw SCM+ | none | 280 | +0.0008 | 0.0091 |  |  |
| `missing` | draw SCM+ | small | 120 | -0.0132 | 0.0497 |  |  |
| `missing` | draw SCM+ | large | 80 | +0.0064 | 0.0314 |  |  |
| `missing` | draw COSSAC-like | none | 280 | +0.0025 | 0.0139 |  |  |
| `missing` | draw COSSAC-like | small | 120 | -0.0074 | 0.0441 |  |  |
| `missing` | draw COSSAC-like | large | 80 | +0.0030 | 0.0296 |  |  |
| `missing` | draw SAMBA-like | none | 280 | +0.0016 | 0.0127 |  |  |
| `missing` | draw SAMBA-like | small | 120 | -0.0096 | 0.0455 |  |  |
| `missing` | draw SAMBA-like | large | 80 | +0.0043 | 0.0304 |  |  |
| `missing` | COSSAC, Laplace refits | none | 280 | +0.0004 | 0.0130 |  |  |
| `missing` | COSSAC, Laplace refits | small | 120 | -0.0418 | 0.0588 |  |  |
| `missing` | COSSAC, Laplace refits | large | 80 | -0.0472 | 0.1053 |  |  |
<!-- effects:end -->

The pairs each method selects:

<!-- selection:start -->
| scenario | method | planned | failed | TPR (pair) | FPR (pair) | exactly the truth |
|---|---|---:|---:|---:|---:|---:|
| `rich` | draw stepwise | 20 | 0 | 0.725 | 0.018 | 0.000 |
| `rich` | draw SCM+ | 20 | 0 | 0.720 | 0.025 | 0.000 |
| `rich` | draw COSSAC-like | 20 | 0 | 0.800 | 0.039 | 0.100 |
| `rich` | draw SAMBA-like | 20 | 0 | 0.785 | 0.043 | 0.000 |
| `rich` | draw LASSO | 20 | 0 | 0.910 | 0.350 | 0.000 |
| `rich` | draw AALASSO (PsN rule) | 20 | 0 | 0.935 | 0.171 | 0.100 |
| `rich` | draw AALASSO (one-SE) | 20 | 0 | 0.860 | 0.111 | 0.100 |
| `rich` | draw projpred (CV Gaussian) | 20 | 0 | 0.525 | 0.004 | 0.000 |
| `rich` | draw projpred (CV Gaussian, best size) | 20 | 0 | 0.680 | 0.014 | 0.000 |
| `rich` | stepwise, every structure refitted | 20 | 0 | 0.725 | 0.018 | 0.000 |
| `rich` | COSSAC, Laplace refits | 20 | 0 | 0.800 | 0.061 | 0.100 |
| `rich` | SAMBA, Laplace refits | 20 | 0 | 0.780 | 0.036 | 0.000 |
| `rich` | covSAMBA, Laplace refits | 20 | 0 | 0.790 | 0.036 | 0.000 |
| `sparse` | draw stepwise | 20 | 2 | 0.710 | 0.021 | 0.100 |
| `sparse` | draw SCM+ | 20 | 2 | 0.710 | 0.021 | 0.100 |
| `sparse` | draw COSSAC-like | 20 | 2 | 0.760 | 0.043 | 0.100 |
| `sparse` | draw SAMBA-like | 20 | 2 | 0.730 | 0.029 | 0.150 |
| `sparse` | draw LASSO | 20 | 2 | 0.845 | 0.293 | 0.000 |
| `sparse` | draw AALASSO (PsN rule) | 20 | 2 | 0.835 | 0.164 | 0.050 |
| `sparse` | draw AALASSO (one-SE) | 20 | 2 | 0.785 | 0.082 | 0.050 |
| `sparse` | draw projpred (CV Gaussian) | 20 | 2 | 0.565 | 0.007 | 0.000 |
| `sparse` | draw projpred (CV Gaussian, best size) | 20 | 2 | 0.680 | 0.025 | 0.100 |
| `sparse` | stepwise, every structure refitted | 20 | 2 | 0.710 | 0.021 | 0.100 |
| `sparse` | COSSAC, Laplace refits | 20 | 2 | 0.760 | 0.043 | 0.100 |
| `sparse` | SAMBA, Laplace refits | 20 | 2 | 0.760 | 0.025 | 0.150 |
| `sparse` | covSAMBA, Laplace refits | 20 | 2 | 0.745 | 0.021 | 0.150 |
| `missing` | draw stepwise | 20 | 0 | 0.785 | 0.018 | 0.000 |
| `missing` | draw SCM+ | 20 | 0 | 0.785 | 0.018 | 0.000 |
| `missing` | draw COSSAC-like | 20 | 0 | 0.845 | 0.046 | 0.050 |
| `missing` | draw SAMBA-like | 20 | 0 | 0.830 | 0.039 | 0.050 |
| `missing` | draw LASSO | 20 | 0 | 0.960 | 0.507 | 0.000 |
| `missing` | draw AALASSO (PsN rule) | 20 | 0 | 0.960 | 0.293 | 0.000 |
| `missing` | draw AALASSO (one-SE) | 20 | 0 | 0.890 | 0.175 | 0.000 |
| `missing` | draw projpred (CV Gaussian) | 20 | 0 | 0.665 | 0.057 | 0.000 |
| `missing` | draw projpred (CV Gaussian, best size) | 20 | 0 | 0.815 | 0.118 | 0.000 |
| `missing` | stepwise, every structure refitted | 20 | 20 |  |  |  |
| `missing` | COSSAC, Laplace refits | 20 | 0 | 0.500 | 0.036 | 0.000 |
| `missing` | SAMBA, Laplace refits | 20 | 20 |  |  |  |
| `missing` | covSAMBA, Laplace refits | 20 | 20 |  |  |  |
<!-- selection:end -->

What each conventional search (issue #365, `mantra search-covariates`: every structure fitted, every
subject's conditional distribution sampled at the fit) ran on, by its declared estimator:

<!-- conventional:start -->
| scenario | method | objective | runs | samples per subject | sample sets (median) | failed fits | failed proposals | runs whose selected fit carries a note | standard error of the selected objective (median) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rich` | COSSAC, Laplace refits | `LaplaceContinuous` | 20 | 5 | 11 | 0 | 0 | 0 |  |
| `rich` | SAMBA, Laplace refits | `LaplaceContinuous` | 20 | 1 | 2 | 0 | 0 | 0 |  |
| `rich` | covSAMBA, Laplace refits | `LaplaceContinuous` | 20 | 5 | 2 | 0 | 0 | 0 |  |
| `sparse` | COSSAC, Laplace refits | `LaplaceContinuous` | 18 | 10 | 10 | 0 | 0 | 0 |  |
| `sparse` | SAMBA, Laplace refits | `LaplaceContinuous` | 18 | 1 | 2 | 0 | 0 | 0 |  |
| `sparse` | covSAMBA, Laplace refits | `LaplaceContinuous` | 18 | 10 | 2 | 0 | 0 | 0 |  |
| `missing` | COSSAC, Laplace refits | `LaplaceContinuous` | 20 | 5 | 7 | 534 | 0 | 0 |  |
| `missing` | SAMBA, Laplace refits | `LaplaceContinuous` | 20 | 1 | 1 | 20 | 0 | 0 |  |
| `missing` | covSAMBA, Laplace refits | `LaplaceContinuous` | 20 | 5 | 1 | 20 | 0 | 0 |  |
<!-- conventional:end -->

On `missing` the dictionary imputes a lacking value at its reference, but an exact fit reads the
events, and a model cannot yet read a covariate a subject lacks (issue #187). Every structure with
such a term fails by name and is counted: COSSAC's 534 failed fits are its candidates on those
covariates, none of which it could accept, and SAMBA and covSAMBA failed in all 20 runs because the
structure their regression chose held one. The draw-bank arms read the imputed columns and run.

Seconds per replicate by method:

<!-- cost:start -->
| stage or method | replicates | median (s) | max (s) | median structure fits |
|---|---:|---:|---:|---:|
| base model fit | 60 | 0.80 | 2.48 |  |
| draw bank build | 58 | 0.34 | 0.70 |  |
| full model on the bank (FFEM) | 58 | 1.22 | 2.17 |  |
| FREM on the bank | 58 | 3.76 | 16.82 |  |
| full model, refitted (FFEM) | 38 | 3.57 | 7.42 |  |
| FREM, refitted | 58 | 49.66 | 81.23 |  |
| draw stepwise | 58 | 49.33 | 142.61 | 214 |
| draw SCM+ | 58 | 40.38 | 106.48 | 159 |
| draw COSSAC-like | 58 | 5.74 | 11.72 | 14 |
| draw SAMBA-like | 58 | 1.04 | 2.70 | 2 |
| draw LASSO | 58 | 25.92 | 36.91 |  |
| draw AALASSO (PsN rule) | 58 | 29.55 | 63.26 |  |
| draw AALASSO (one-SE) | 58 | 30.21 | 66.16 |  |
| draw projpred (CV Gaussian) | 58 | 75.88 | 103.43 |  |
| draw projpred (CV Gaussian, best size) | 58 | 75.88 | 103.43 |  |
| stepwise, every structure refitted | 38 | 166.94 | 268.59 | 209 |
| COSSAC, Laplace refits | 58 | 7.17 | 28.53 | 16 |
| SAMBA, Laplace refits | 58 | 0.79 | 3.40 | 2 |
| covSAMBA, Laplace refits | 58 | 0.77 | 1.99 | 2 |
<!-- cost:end -->

Each bank method beside its counterpart by model refits:

<!-- cost_ratio:start -->
| scenario | on the bank | by model refits | bank method (s) | bank build + method (s) | refits (s) | refits / (bank build + method) |
|---|---|---|---:|---:|---:|---:|
| `rich` | full model on the bank (FFEM) | full model, refitted (FFEM) | 1.12 | 1.48 | 3.70 | 2.5 |
| `rich` | FREM on the bank | FREM, refitted | 2.43 | 2.79 | 49.67 | 17.8 |
| `rich` | draw stepwise | stepwise, every structure refitted | 55.66 | 56.02 | 175.79 | 3.1 |
| `rich` | draw COSSAC-like | COSSAC, Laplace refits | 6.02 | 6.38 | 8.59 | 1.3 |
| `rich` | draw SAMBA-like | SAMBA, Laplace refits | 1.20 | 1.57 | 0.97 | 0.6 |
| `sparse` | full model on the bank (FFEM) | full model, refitted (FFEM) | 1.23 | 1.56 | 3.55 | 2.3 |
| `sparse` | FREM on the bank | FREM, refitted | 2.56 | 2.89 | 48.14 | 16.6 |
| `sparse` | draw stepwise | stepwise, every structure refitted | 40.92 | 41.24 | 163.94 | 4.0 |
| `sparse` | draw COSSAC-like | COSSAC, Laplace refits | 4.54 | 4.87 | 7.17 | 1.5 |
| `sparse` | draw SAMBA-like | SAMBA, Laplace refits | 0.92 | 1.25 | 0.89 | 0.7 |
| `missing` | full model on the bank (FFEM) | full model, refitted (FFEM) | 1.32 | 1.71 |  |  |
| `missing` | FREM on the bank | FREM, refitted | 8.22 | 8.60 | 53.34 | 6.2 |
| `missing` | draw stepwise | stepwise, every structure refitted | 61.19 | 61.57 |  |  |
| `missing` | draw COSSAC-like | COSSAC, Laplace refits | 5.74 | 6.12 | 3.64 | 0.6 |
| `missing` | draw SAMBA-like | SAMBA, Laplace refits | 0.96 | 1.35 | 0.10 | 0.1 |
<!-- cost_ratio:end -->

A method that fails stays in its denominator:

<!-- failures:start -->
| scenario | stage | replicates | count | named failure |
|---|---|---|---:|---:|
| `sparse` | bank | 0 | 1 | mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified |
| `sparse` | bank | 18 | 1 | mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit na |
| `missing` | covsamba | 0 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X11:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X09:linear + V |
| `missing` | exact_stepwise | all | 20 | mantra postre stepwise: Error: validation error: covariate 'X09' is read by the model but declared with non-forbidden missingness; a model cannot yet branch on  |
| `missing` | samba | 0 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X09:linear + V_i~X10:linear` has |
| `missing` | covsamba | 1 | 1 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has no fit: validation error: covariate |
| `missing` | samba | 1, 17, 18 | 3 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has no fit: validation error: covariate |
| `missing` | covsamba | 2 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validati |
| `missing` | samba | 2 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validati |
| `missing` | covsamba | 3 | 1 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validation error: covariate 'X10' is read by |
| `missing` | samba | 3 | 1 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validation error: covariate 'X10' is read by |
| `missing` | covsamba | 4 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X04:linear + V_i~X07:linear + V_i~X08:linear + V |
| `missing` | samba | 4 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X04:linear + V_i~X07:linear + V_i~X08:linear + V |
| `missing` | covsamba | 5, 18 | 2 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has |
| `missing` | samba | 5 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has |
| `missing` | covsamba | 6 | 1 | `CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has no fit: validatio |
| `missing` | samba | 6, 16 | 2 | `CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has no fit: validatio |
| `missing` | covsamba | 7 | 1 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X05:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X11:linear` has no fit: validation |
| `missing` | samba | 7 | 1 | `CL_i~X07:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X05:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X11:linear` has no fit: validation |
| `missing` | covsamba | 8, 19 | 2 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V |
| `missing` | samba | 8 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V |
| `missing` | covsamba | 9 | 1 | `CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validation error: covariat |
| `missing` | samba | 9 | 1 | `CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear` has no fit: validation error: covariat |
| `missing` | covsamba | 10 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X12:linear` has no fit: validation error: covariat |
| `missing` | samba | 10 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X12:linear` has no fit: validation error: covariat |
| `missing` | covsamba | 11 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X03:linear + V_i~X07:linear + V_i~X08:linear + V |
| `missing` | samba | 11 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X03:linear + V_i~X07:linear + V_i~X08:linear + V |
| `missing` | covsamba | 12 | 1 | `CL_i~X03:linear + CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has |
| `missing` | samba | 12 | 1 | `CL_i~X03:linear + CL_i~X05:linear + CL_i~X07:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V |
| `missing` | covsamba | 13, 14 | 2 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has |
| `missing` | samba | 13, 14 | 2 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has |
| `missing` | covsamba | 15 | 1 | ear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X09:linear + CL_i~X10:linear + CL_i~X11:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linea |
| `missing` | samba | 15 | 1 | ear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X09:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linea |
| `missing` | covsamba | 16 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X12:linear` has no fit: validati |
| `missing` | covsamba | 17 | 1 | `CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X10:linear + V_i~X12:linear` has no fit: validatio |
| `missing` | samba | 19 | 1 | `CL_i~X05:linear + CL_i~X07:linear + CL_i~X08:linear + CL_i~X10:linear + CL_i~X12:linear + V_i~X01:linear + V_i~X07:linear + V_i~X08:linear + V_i~X09:linear + V |
<!-- failures:end -->

<!-- figures:start -->
![Estimated against true effects, by effect-size estimator](assets/effects.png)

![RMSE of each method's effects by the truth's size](assets/error.png)

![Coverage of the 95% intervals](assets/coverage.png)

![Pair selection by method](assets/selection.png)

![Run time by method, on the bank and by model refits](assets/cost.png)
<!-- figures:end -->

Run `just on-demand postre-many`. To add a method without rerunning the rest, give the script a recorded
report and the methods to run: `postre_many_covariates.py . --mode full --reuse
validation/postre/many/reports/many.json --run METHOD ...`. A replicate is carried over only where its
base-fit objective and events digest match the recorded ones to the bit.

<!-- evidence-tier: full -->
