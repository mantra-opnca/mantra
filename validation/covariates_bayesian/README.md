# Bayesian covariate search, and the group LASSO as an optimizer (issues #379, #368)

Does a grouped regularized horseshoe or a Bayesian group LASSO, as a prior on covariate
coefficients, keep weak effects, shrink null ones and predict held-out subjects better than the
conventional searches; and how much does PostRe's draw bank change the answer against a direct fit
of the records? The design follows Pourzanjani and Davis (doi 10.1002/psp4.70198): a
two-compartment infusion, four parameters by ten correlated covariates, sparsity and sample size
varied, every method read as a distribution against the truth. The same page holds the evidence
for `mantra fit --optimizer group-lasso` (issue #368).

The protocol (`protocol.json`) was frozen before the recorded run; the runner refuses to start
under another digest and the verify script checks it. This page's tables and figures are rendered
from `reports/` by `validation/scripts/render_covariates_bayesian.py`. The every-commit slice is
[`README.smoke.md`](README.smoke.md).

## Findings and decision

The recorded run is 47 datasets over 15 cells (`reports/study.json`) and 200 calibration
replicates per arm (`reports/sbc.json`). It ran from a binary built at `f2c69b13`; the reports are
stamped with a later head whose commits touch nothing the run reads (no file under `crates/`, none
of this study's scripts).

1. **Shrinkage posteriors against the unpenalized estimators.** Neither prior selected a null
   relationship in 12 of the 15 cells, and the worst cell's Type 1 error is 0.05. The full model
   and FREM select about half the nulls at 12 subjects (0.44 to 0.73) and reach the nominal 0.05
   only at 300. The price is power: at 12 subjects both priors miss every effect in the 50% and
   70% cells, where the full model misses about half and exaggerates what it finds five to
   fifteen times (Type M); at 300 subjects the priors miss 0.10 to 0.15 where the full model
   misses 0.10. The horseshoe's mean-square error is below the full model's and FREM's in every
   cell; SCM+ and COSSAC are lower still in some cells with few effects.
2. **Held-out density.** At 12 subjects with paper-size effects the full model's held-out density
   collapses (to below -1e97 nats against the covariate-free model) and every selection method
   loses to the covariate-free model; the horseshoe gains 188 and 236 nats in the 10% and 50%
   cells and loses 467 at 70%. From 40 subjects every method gains, the two priors most or within
   12% of the best (COSSAC at 40 subjects and 50%).
3. **The bank against the direct fit** (reduced grid, 12 and 40 subjects; the bank references were
   not run at 300, section 1). 17 of 18 comparisons are inside the frozen tolerance (median
   absolute z below 0.5, standard-deviation ratio in [0.8, 1.25]); the one outside is a group-LASSO
   prior at 12 subjects with a ratio of 1.26. The direct horseshoe with the nuisance held as the
   bank holds it and the free one differ by less than the bank does from either, so recycling, not
   the held nuisance, is what the bank changes, and it changes little where a bank exists.
4. **Where a bank exists.** Over both grids a bank was built in 41 of 47 datasets but passed
   its own check at the base fit in 13, all of them cells with few or weak effects (section 4):
   the covariate-free model is the wrong centre for the draws once the effects are large. This is
   the limit of the route, not a defect to tune.
5. **The samplers are calibrated, and the horseshoe's Gibbs chain does not qualify.** No quantity
   leaves the calibration band under either sampler and either prior, and the deliberately wrong
   control is caught (section 7). But the declared qualification rule (R-hat, effective sample
   size) fails in all 47 direct horseshoe fits under Metropolis-within-Gibbs (median R-hat 1.31
   and bulk ESS 11 at 12 subjects; 1.03 and about 170 to 300 at 40 and 300), and passes in 17 of
   47 group-LASSO fits, whose hyperparameters are drawn exactly. The horseshoe's results above
   are therefore read from chains that did not meet the rule; where NUTS ran beside it (one
   dataset) the two agree to a median absolute z of 0.02.
6. **Failures** are counted, never dropped: 120 arm failures against 407 arms that ran. They
   concentrate where an unpenalized method is asked for 40 coefficients from 12 subjects (the
   full model and FREM, on the bank and exactly) and where the covariate-free fit under large
   unmodelled effects is not one a bank accepts. Three kinds are not of that sort: the
   covariate-free fit stalling in six datasets, the exact LASSO's seven failures, and two fits at
   300 subjects that did not finish in the protocol's 30 minutes.
7. **The group LASSO as a catalog optimizer** (section 6): in 31 of 35 datasets the catalog fit is
   the path's solution at the same penalty (in one of them with a group of norm 2e-8 the path
   has at exactly zero). In four it converges to an objective 8 to 34 nats higher at the same
   coefficients: one subject's conditional distribution has two modes, the catalog fit starts its
   mode searches cold and finds the other one (issue #392, which is a property of every cold
   evaluation and not of this optimizer).

8. **Against the published study and against Stan** (section 8). At 40 and 300 subjects the
   horseshoe recovers the effects of size 1 (mean posterior mean 1.00 and 0.99 in the 50% cells,
   every one selected), and Type 1, Type M and the stepwise methods' exaggeration at 12 subjects
   are as Pourzanjani and Davis report. At 12 subjects their Figure 4 has the horseshoe's
   posterior means of a size-1 effect near 0.9 at every sparsity; here they are 0.74 at 10%
   non-zero and 0.05 and 0.06 at 50% and 70%, with none selected, while COSSAC on the same data
   estimates 0.85 and selects 83% of them at 50%. That is the posterior this study's setup
   defines, not a sampler's failure: on three of the 50% datasets Stan, given the same model and
   prior, puts the same effects at 0.03, 0.02 and 0.10, as do MANTRA's Gibbs sampler started at
   the covariate-free fit and at the generating values, and NUTS from both. Two choices of the
   setup make it so, and neither is the paper's:
   - *The exported prior leaves the between-subject variances flat.* With 12 subjects the
     posterior then explains clearance by a variance near 10 (the truth is 0.09) and no
     covariate. Under an inverse-gamma on each variance (mode 0.1, three degrees of freedom) the
     same effects are 0.34 to 0.37 in Stan and 0.38 to 0.55 in MANTRA.
   - *The generator puts every effect of size 1 on clearance.* Sizes and parameters are dealt
     with the same period of four, so clearance carries five effects of size 1 at once, where the
     paper balances sizes over parameters. With the sizes balanced and the variance prior, the
     effects of size 1 are 0.89, 0.61 and 0.68 in Stan and 0.89, 0.62 and 0.69 in MANTRA, three
     of five selected by both in each dataset: the paper's behaviour.

   Findings 1 and 2 at 12 subjects with 50% and 70% non-zero are therefore properties of this
   grid's generator and variance prior. The recorded grid was not rerun under the other choices.

**Decision.** Neither route is promoted; both stay research. The priors do what the question asked
(null effects shrunk, held-out density kept where unpenalized estimators lose it), but the
horseshoe has no sampler here that both qualifies and is affordable (NUTS took about ten minutes
a fit at 12 subjects without converging in the pilot; the Gibbs chain's scale walks mix too
slowly), and the bank route is confined to weak or few effects. The group-LASSO prior under
Gibbs is the nearest to usable. `mantra fit --optimizer group-lasso` (issue #368) is delivered as
built; its agreement with the path is section 6.

The implementation is consistent with Stan where the two were compared (section 8: the largest
difference over 40 coefficients is within 0.25 of Stan's posterior standard deviations in 11 of 12
comparisons and 0.42 in the other), so the paper's analysis can be run as it describes with what is
here: the horseshoe factor, a proper prior on each variance declared beside it in the same prior
document (`postre export` writes those factors flat; replace them), and either sampler. It stays
research: the qualification rule is still not met, and only 12 posteriors were compared.

Not done, against the plan: a rerun of the grid with balanced sizes and a proper variance prior,
the Stan comparison beyond section 8's six datasets, the PMX-CovEval scenarios, the many-covariate
rich and sparse scenarios, prediction-interval coverage of held-out observations, `postre refit`
from an export record, and retained reference draws as a separate NDJSON artifact (they are
inline). SCM+ on exact refits ran on one dataset.

The grid rerun was closed without running (#398). Section 8 shows what it would most likely find:
on six datasets under that setup, Stan and MANTRA put the size-1 effects at 0.6 to 0.9 and select
three of five. The rerun would turn that into selection and size rates over the whole grid,
comparable with the paper's tables, and still has value for anyone who needs those rates
(about 15.5 hours).

## 1. Design, arms and priors

Two grids, one protocol:

- **The paper's grid**: effects of 1, 0.5, 0.25 and 0.05 on the log scale. It is where the
  direct fits and the conventional comparators are read. The bank arms are attempted and their
  failures counted: at these sizes the covariate-free model leaves a log-scale variance near 5 on
  clearance, and its fit is rarely one a bank accepts (section 4).
- **The reduced grid**: every effect at 0.3 of its size, where every pilot base fit qualified. It
  is where the bank is compared with the direct fit.

The arms that do not read a bank (the direct fits, the full model, COSSAC, SCM+ on exact refits,
the exact LASSO, FREM) take their structure from the fit and the request alone (`postre export`
with no `--bank`), so a base fit the bank refuses costs only the bank arms.

<!-- design:start -->
Two-compartment infusion (500 mg over 1 h, samples at 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 36, 48 h), simulated by NumPy alone; CL_i, V1_i, Q_i, V2_i by 10 standardized covariates (40 relationships), non-zero effects of 1, 0.5, 0.25, 0.05 on the log scale. Cells (replicates): 12 subjects at 0% non-zero (6); 40 subjects at 0% non-zero (3); 300 subjects at 0% non-zero (1); 12 subjects at 10% non-zero (6); 40 subjects at 10% non-zero (3); 300 subjects at 10% non-zero (1); 12 subjects at 50% non-zero (6); 40 subjects at 50% non-zero (3); 300 subjects at 50% non-zero (1); 12 subjects at 70% non-zero (6); 40 subjects at 70% non-zero (3); 300 subjects at 70% non-zero (1); 12 subjects at 50% non-zero, every effect at 0.3 of its size (4); 40 subjects at 50% non-zero, every effect at 0.3 of its size (2); 300 subjects at 50% non-zero, every effect at 0.3 of its size (1); a test set of 300 subjects per cell. Samplers: 4 chains of 500 warm-up and 1000 kept transitions (Metropolis-within-Gibbs four times as long); draw banks of 1000 draws per subject.

Priors: regularized horseshoe `{'kind': 'regularized_horseshoe', 'global': {'kind': 'half_cauchy', 'scale': 0.032}, 'local': {'kind': 'half_cauchy', 'scale': 1.0}, 'slab': {'kind': 'student_t', 'df': 3.0, 'scale': 0.5}}`; Bayesian group LASSO `{'kind': 'bayesian_group_lasso', 'rate': {'kind': 'gamma', 'shape': 1.0, 'rate': 0.001}}` (the rate from the prior predictive grid below).

A posterior arm selects a relationship where its central 95% interval excludes zero; an estimator arm where its normal 95% interval does; a selection arm reports its selected set, refitted without penalty, so its intervals are conditional on the selection and a relationship it left out is an effect of zero with no interval. Type S and Type M errors are over the non-zero relationships an arm selected. The held-out gain is the test set's log predictive density over the base model's: posterior predictive for a sample, plug-in for a fit, by one estimator (`mantra held-out-density`).

![What each arm says of four relationships against the truth](assets/posteriors.png)

![Metrics by arm and cell](assets/metrics.png)

![Prior predictive sparsity over each prior's hyperparameter](assets/prior_grid.png)
<!-- design:end -->

## 2. Each method against the truth

Bias and mean-square error of the estimate over every relationship; Type 1 and Type 2 error of
the selection; Type S and Type M error of what was selected; the gain in held-out log predictive
density over the covariate-free model on the cell's test set (`mantra held-out-density`, one
estimator for posterior draws and for point estimates). An arm that failed in a replicate is
counted in "ran" and enters no average.

<!-- metrics:start -->
**12 subjects, 0 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 6 of 6 | 0.000 | 0.0001 | 0.00 | n/a | n/a | n/a | -18.4 | 25.0 |
| group LASSO prior, direct (Gibbs) | 6 of 6 | 0.000 | 0.0001 | 0.00 | n/a | n/a | n/a | -23.3 | 23.2 |
| horseshoe, direct, held as the bank | 6 of 6 | 0.000 | 0.0001 | 0.00 | n/a | n/a | n/a | n/a | 24.8 |
| full model (FFEM) | 6 of 6 | -0.008 | 0.1352 | 0.49 | n/a | n/a | n/a | -9753438725143196208201728.0 | n/a |
| full model, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 1 of 6 | 0.043 | 0.1729 | 0.33 | n/a | n/a | n/a | n/a | 24.8 |
| SCM+, draw bank | 6 of 6 | -0.001 | 0.0005 | 0.01 | n/a | n/a | n/a | -124.7 | 2.0 |
| COSSAC | 6 of 6 | -0.001 | 0.0035 | 0.08 | n/a | n/a | n/a | -1262.3 | 1.9 |
| group LASSO, then refit | 6 of 6 | 0.000 | 0.0000 | 0.00 | n/a | n/a | n/a | 0.0 | 742.9 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.392e4 against the largest 6.169e5, along Q_i~X08:SCR28_1 (0.51), Q_i~X10:SCR30_1 (0.36), Q_i~X07:SCR27_1 (0.33), V2_i~`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -2.050e0 against the largest 1.345e5, along omega_log_cholesky_3_3 (0.79), omega_log_cholesky_1_1 (0.44), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -2.197e1 against the largest 1.092e5, along Q_i~X03:SCR23_1 (0.40), Q_i~X10:SCR30_1 (0.31), V2_i~X03:SCR33_1 (0.28), Q_i~`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -2.452e4 against the largest 6.702e5, along V1_i~X10:SCR20_1 (0.47), V1_i~X04:SCR14_1 (0.37), V2_i~X07:SCR37_1 (0.28), V1`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -4.434e0 against the largest 1.071e5, along omega_log_cholesky_3_3 (0.73), omega_log_cholesky_2_2 (0.54), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -9.053e1 against the largest 7.606e4, along Q_i~X04:SCR24_1 (0.46), Q_i~X05:SCR25_1 (0.30), V2_i~X04:SCR34_1 (0.30), Q_i~`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite (after 8 redraw round(s))`
- `native_frem: the FREM fit did not converge in 1000 iterations`

**40 subjects, 0 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 3 of 3 | -0.001 | 0.0001 | 0.00 | n/a | n/a | n/a | -4.2 | 66.6 |
| group LASSO prior, direct (Gibbs) | 3 of 3 | -0.001 | 0.0002 | 0.00 | n/a | n/a | n/a | -18.2 | 63.6 |
| horseshoe, direct, held as the bank | 3 of 3 | -0.001 | 0.0001 | 0.00 | n/a | n/a | n/a | n/a | 62.1 |
| full model (FFEM) | 3 of 3 | -0.006 | 0.0066 | 0.07 | n/a | n/a | n/a | -384.4 | n/a |
| full model, draw bank | 3 of 3 | -0.006 | 0.0066 | 0.07 | n/a | n/a | n/a | n/a | 0.2 |
| FREM, draw bank | 3 of 3 | -0.006 | 0.0066 | 0.08 | n/a | n/a | n/a | n/a | 1.3 |
| FREM | 3 of 3 | -0.006 | 0.0066 | 0.08 | n/a | n/a | n/a | n/a | 23.8 |
| SCM+, draw bank | 3 of 3 | -0.000 | 0.0004 | 0.02 | n/a | n/a | n/a | -50.5 | 6.2 |
| COSSAC | 3 of 3 | -0.000 | 0.0007 | 0.05 | n/a | n/a | n/a | -101.1 | 4.7 |
| group LASSO, then refit | 3 of 3 | 0.000 | 0.0000 | 0.00 | n/a | n/a | n/a | 0.0 | 388.2 |

**300 subjects, 0 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | -0.000 | 0.0000 | 0.00 | n/a | n/a | n/a | -0.6 | 427.7 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | -0.000 | 0.0001 | 0.00 | n/a | n/a | n/a | -5.3 | 469.1 |
| horseshoe, direct, held as the bank | 1 of 1 | -0.000 | 0.0000 | 0.00 | n/a | n/a | n/a | n/a | 396.3 |
| full model (FFEM) | 1 of 1 | -0.000 | 0.0005 | 0.05 | n/a | n/a | n/a | -21.3 | n/a |
| full model, draw bank | 1 of 1 | -0.000 | 0.0005 | 0.05 | n/a | n/a | n/a | n/a | 0.9 |
| FREM, draw bank | 1 of 1 | -0.000 | 0.0005 | 0.05 | n/a | n/a | n/a | n/a | 2.9 |
| FREM | 1 of 1 | -0.000 | 0.0005 | 0.05 | n/a | n/a | n/a | n/a | 164.3 |
| SCM+, draw bank | 1 of 1 | 0.000 | 0.0000 | 0.00 | n/a | n/a | n/a | 0.0 | 67.5 |
| COSSAC | 1 of 1 | 0.001 | 0.0000 | 0.03 | n/a | n/a | n/a | -1.8 | 35.4 |

**12 subjects, 4 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 6 of 6 | 0.002 | 0.0076 | 0.00 | 0.88 | 0.00 | 0.85 | 187.8 | 25.3 |
| group LASSO prior, direct (Gibbs) | 6 of 6 | -0.010 | 0.0240 | 0.00 | 0.96 | 0.00 | 0.60 | -103.3 | 24.4 |
| horseshoe, direct, held as the bank | 6 of 6 | 0.002 | 0.0074 | 0.00 | 0.83 | 0.00 | 0.90 | n/a | 22.7 |
| full model (FFEM) | 6 of 6 | -0.658 | 43.2465 | 0.55 | 0.29 | 0.06 | 3.81 | -331820491146640925485160816107524089957727590487387461051064655513181376185651962981364146055032334018205788059894605152256.0 | n/a |
| full model, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 3 of 6 | -0.002 | 0.1535 | 0.49 | 0.33 | 0.00 | 2.74 | n/a | 238.0 |
| SCM+, draw bank | 5 of 6 | -0.001 | 0.0053 | 0.07 | 0.35 | 0.00 | 0.99 | -497.2 | 8.2 |
| COSSAC | 6 of 6 | -0.002 | 0.0066 | 0.10 | 0.33 | 0.00 | 1.01 | -1062.1 | 9.2 |
| group LASSO, then refit | 5 of 6 | -0.007 | 0.0329 | 0.00 | 1.00 | n/a | n/a | 0.0 | 530.0 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.222e1 against the largest 2.307e5, along omega_log_cholesky_1_1 (0.64), V1_i~X04:SCR14_1 (0.39), omega_log_cholesky_3_`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.455e0 against the largest 2.419e4, along omega_log_cholesky_3_3 (0.57), omega_log_cholesky_2_2 (0.51), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -5.531e0 against the largest 1.820e5, along omega_log_cholesky_0_0 (0.61), omega_log_cholesky_2_2 (0.48), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -8.651e2 against the largest 4.537e4, along V2_i~X06:SCR36_1 (0.37), V2_i~X05:SCR35_1 (0.34), V1_i~X05:SCR15_1 (0.33), V1`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -9.306e2 against the largest 5.309e4, along Q_i~X07:SCR27_1 (0.29), Q_i~X10:SCR30_1 (0.29), Q_i~X08:SCR28_1 (0.25), Q_i~X`
- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite (after 8 redraw round(s))`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified`
- `lasso: no penalty has a held-out score on every subject`
- `native_frem: the FREM fit did not converge in 1000 iterations`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified`

**40 subjects, 4 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 3 of 3 | -0.001 | 0.0006 | 0.00 | 0.42 | 0.00 | 1.03 | 525.5 | 60.6 |
| group LASSO prior, direct (Gibbs) | 3 of 3 | -0.003 | 0.0020 | 0.00 | 0.33 | 0.00 | 0.88 | 456.5 | 62.8 |
| horseshoe, direct, held as the bank | 3 of 3 | -0.001 | 0.0006 | 0.00 | 0.42 | 0.00 | 1.03 | n/a | 61.6 |
| full model (FFEM) | 3 of 3 | -0.005 | 0.0075 | 0.14 | 0.25 | 0.00 | 0.98 | 196.6 | n/a |
| full model, draw bank | 3 of 3 | -0.004 | 0.0075 | 0.11 | 0.25 | 0.00 | 0.98 | n/a | 0.2 |
| FREM, draw bank | 3 of 3 | -0.004 | 0.0073 | 0.10 | 0.25 | 0.00 | 0.98 | n/a | 6.3 |
| FREM | 3 of 3 | -0.004 | 0.0073 | 0.11 | 0.25 | 0.00 | 0.98 | n/a | 27.0 |
| SCM+, draw bank | 3 of 3 | -0.003 | 0.0003 | 0.01 | 0.25 | 0.00 | 1.04 | 560.8 | 10.9 |
| COSSAC | 3 of 3 | -0.004 | 0.0005 | 0.01 | 0.25 | 0.00 | 1.03 | 549.2 | 5.1 |
| group LASSO, then refit | 3 of 3 | -0.001 | 0.0016 | 0.19 | 0.25 | 0.00 | 0.98 | 464.7 | 440.1 |

**300 subjects, 4 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | 0.002 | 0.0001 | 0.00 | 0.25 | 0.00 | 0.97 | 591.3 | 420.2 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | 0.004 | 0.0004 | 0.00 | 0.25 | 0.00 | 0.95 | 583.1 | 433.9 |
| horseshoe, direct, held as the bank | 1 of 1 | 0.002 | 0.0001 | 0.00 | 0.25 | 0.00 | 0.97 | n/a | 399.9 |
| full model (FFEM) | 1 of 1 | 0.005 | 0.0006 | 0.00 | 0.00 | 0.00 | 1.05 | 575.9 | n/a |
| full model, draw bank | 1 of 1 | 0.005 | 0.0006 | 0.00 | 0.00 | 0.00 | 1.05 | n/a | 1.1 |
| FREM, draw bank | 1 of 1 | 0.005 | 0.0006 | 0.00 | 0.00 | 0.00 | 1.05 | n/a | 6.2 |
| FREM | 1 of 1 | 0.005 | 0.0006 | 0.00 | 0.00 | 0.00 | 1.05 | n/a | 177.0 |
| SCM+, draw bank | 1 of 1 | 0.001 | 0.0000 | 0.00 | 0.00 | 0.00 | 1.02 | 594.2 | 130.7 |
| COSSAC | 1 of 1 | 0.003 | 0.0002 | 0.08 | 0.25 | 0.00 | 0.98 | 582.0 | 173.6 |

**12 subjects, 20 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 6 of 6 | -0.022 | 0.1411 | 0.00 | 1.00 | n/a | n/a | 235.6 | 26.3 |
| group LASSO prior, direct (Gibbs) | 6 of 6 | -0.031 | 0.1517 | 0.00 | 1.00 | n/a | n/a | 103.9 | 25.8 |
| horseshoe, direct, held as the bank | 6 of 6 | -0.022 | 0.1409 | 0.00 | 0.99 | 0.00 | 1.24 | n/a | 23.9 |
| full model (FFEM) | 5 of 6 | 0.203 | 24.1791 | 0.44 | 0.41 | 0.19 | 11.51 | -81866224299021771271378784788791846422062825955599137113171799914375722564567652035918419931955200.0 | n/a |
| full model, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 2 of 6 | 0.117 | 1.0822 | 0.42 | 0.42 | 0.35 | 5.22 | n/a | 180.7 |
| SCM+, draw bank | 5 of 6 | -0.003 | 0.1184 | 0.09 | 0.69 | 0.03 | 1.61 | -1277137.5 | 35.6 |
| COSSAC | 6 of 6 | -0.013 | 0.0717 | 0.12 | 0.53 | 0.04 | 1.38 | -5342.3 | 61.2 |
| group LASSO, then refit | 6 of 6 | -0.042 | 0.1648 | 0.02 | 0.98 | 0.50 | 3.53 | -368.9 | 604.5 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.781e0 against the largest 3.164e4, along omega_log_cholesky_3_3 (0.76), omega_log_cholesky_2_2 (0.48), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.822e1 against the largest 3.452e4, along V2_i~X04:SCR34_1 (0.31), V2_i~X02:SCR32_1 (0.28), V1_i~X07:SCR17_1 (0.26), V2`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -2.158e1 against the largest 1.068e4, along Q_i~X01:SCR21_1 (0.59), log_Q (0.54), Q_i~X10:SCR30_1 (0.33), Q_i~X06:SCR26_1`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -3.075e0 against the largest 8.171e4, along omega_log_cholesky_0_0 (0.53), omega_log_cholesky_3_3 (0.53), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: the fit ended outside support`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite (after 8 redraw round(s))`
- `exact_ffem: the fit of exact_ffem's structure did not converge in 1000 iterations`
- `native_frem: the FREM fit did not converge in 1000 iterations`
- `scm_plus: the starting structure has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.255e1 against the largest 1.517e2, along omega_log_cholesky_0_0 (0.96), log_CL (0.22), omega_log_cholesky_3_3 (0.13), log_V2 (0.09)`

**40 subjects, 20 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 3 of 3 | -0.009 | 0.0039 | 0.02 | 0.37 | 0.00 | 1.03 | 1271.7 | 64.1 |
| group LASSO prior, direct (Gibbs) | 3 of 3 | -0.010 | 0.0052 | 0.02 | 0.32 | 0.00 | 1.07 | 1216.5 | 62.2 |
| horseshoe, direct, held as the bank | 3 of 3 | -0.009 | 0.0040 | 0.02 | 0.37 | 0.00 | 1.03 | n/a | 62.6 |
| full model (FFEM) | 2 of 3 | -0.010 | 0.0088 | 0.15 | 0.17 | 0.03 | 1.31 | 1068.5 | n/a |
| full model, draw bank | 0 of 3 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 3 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 1 of 3 | -0.018 | 0.0092 | 0.20 | 0.25 | 0.00 | 1.11 | n/a | 47.1 |
| SCM+, draw bank | 1 of 3 | -0.059 | 0.0345 | 0.05 | 0.60 | 0.00 | 1.15 | 803.8 | 60.3 |
| COSSAC | 2 of 3 | -0.002 | 0.0067 | 0.10 | 0.33 | 0.00 | 1.06 | 1423.5 | 155.7 |
| group LASSO, then refit | 2 of 3 | -0.036 | 0.1561 | 0.07 | 0.82 | 0.14 | 0.94 | 181.2 | 704.0 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: the fit ended outside support`
- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: the fit ended at Support(SupportExit { augmentation_required: 1, refit_required: 0, first_subject: 36 }) (after 4 redraw round(s))`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: the fit ended at Support(SupportExit { augmentation_required: 2, refit_required: 0, first_subject: 4 }) (after 0 redraw round(s))`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `cossac: mantra search-covariates target/covariates_bayesian/full/n40_s50/r002/null.model.json: Error: validation error: a covariate search starts from a converged fit`
- `exact_ffem: the fit of exact_ffem's structure did not converge in 1000 iterations`
- `lasso: mantra postre lasso: Error: numerical failure: the forced groups have no fit: no step along the proximal Newton direction decreased the penalized objective (predicted -4.954e10)`
- `native_frem: the FREM fit did not converge in 1000 iterations`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `scm_plus: the starting structure has no fit: the fit ended outside support`

**300 subjects, 20 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | 0.003 | 0.0007 | 0.00 | 0.15 | 0.00 | 1.04 | 1582.3 | 468.9 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.10 | 0.00 | 1.07 | 1572.0 | 484.2 |
| horseshoe, direct, held as the bank | 1 of 1 | 0.004 | 0.0007 | 0.00 | 0.15 | 0.00 | 1.04 | n/a | 523.9 |
| full model (FFEM) | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.10 | 0.00 | 1.08 | 1579.8 | n/a |
| full model, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.10 | 0.00 | 1.08 | n/a | 217.9 |
| SCM+, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| COSSAC | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Failures, each counted in its arm's denominator:

- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `cossac: the starting structure has no fit: the exact fit did not converge`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`

**12 subjects, 28 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 6 of 6 | 0.116 | 0.1985 | 0.00 | 1.00 | n/a | n/a | -467.1 | 27.9 |
| group LASSO prior, direct (Gibbs) | 6 of 6 | 0.128 | 0.2206 | 0.00 | 1.00 | n/a | n/a | -448.8 | 26.9 |
| horseshoe, direct, held as the bank | 6 of 6 | 0.115 | 0.1955 | 0.00 | 1.00 | n/a | n/a | n/a | 24.9 |
| full model (FFEM) | 2 of 6 | 0.371 | 73.6104 | 0.50 | 0.54 | 0.35 | 14.89 | -14248378333161565079259630135179345341832113142804977533600126454041975334901372682331339574427213602395628810926287230167154688.0 | n/a |
| full model, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 6 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 5 of 6 | 0.050 | 1.2694 | 0.47 | 0.50 | 0.24 | 4.75 | n/a | 149.6 |
| SCM+, draw bank | 2 of 6 | 0.065 | 0.2921 | 0.08 | 0.84 | 0.11 | 1.79 | -1739.9 | 18.6 |
| COSSAC | 5 of 6 | 0.043 | 0.2566 | 0.13 | 0.71 | 0.17 | 1.95 | -3408964172453.2 | 61.3 |
| group LASSO, then refit | 3 of 6 | 0.130 | 0.2301 | 0.00 | 1.00 | n/a | n/a | 0.0 | 618.7 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.078e2 against the largest 3.221e4, along Q_i~X07:SCR27_1 (0.49), Q_i~X09:SCR29_1 (0.34), log_V1 (0.29), V2_i~X04:SCR34`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.139e0 against the largest 6.704e3, along omega_log_cholesky_2_2 (0.54), omega_log_cholesky_3_3 (0.32), V1_i~X03:SCR13_`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -7.469e2 against the largest 3.218e4, along log_Q (0.53), Q_i~X07:SCR27_1 (0.45), Q_i~X09:SCR29_1 (0.43), Q_i~X01:SCR21_1`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -8.628e0 against the largest 1.855e4, along omega_log_cholesky_2_2 (0.46), omega_log_cholesky_1_1 (0.40), omega_log_chole`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: the fit ended outside support`
- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite (after 8 redraw round(s))`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: the fit ended at Support(SupportExit { augmentation_required: 1, refit_required: 0, first_subject: 3 }) (after 0 redraw round(s))`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `cossac: mantra search-covariates target/covariates_bayesian/full/n12_s70/r001/null.model.json: Error: validation error: a covariate search starts from a converged fit`
- `exact_ffem: the fit of exact_ffem's structure did not converge in 1000 iterations`
- `lasso: mantra postre lasso: Error: numerical failure: the forced groups have no fit: no step along the proximal Newton direction decreased the penalized objective (predicted -4.394e9)`
- `lasso: no penalty has a held-out score on every subject`
- `native_frem: the FREM fit did not converge in 1000 iterations`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `scm_plus: the fit of scm_plus's structure did not converge in 1000 iterations`
- `scm_plus: the starting structure has no fit: the fit ended outside support`

**40 subjects, 28 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 3 of 3 | 0.001 | 0.0053 | 0.00 | 0.36 | 0.00 | 0.94 | 1044.0 | 61.1 |
| group LASSO prior, direct (Gibbs) | 3 of 3 | 0.002 | 0.0063 | 0.00 | 0.29 | 0.02 | 0.99 | 1012.6 | 61.0 |
| horseshoe, direct, held as the bank | 3 of 3 | 0.001 | 0.0052 | 0.00 | 0.31 | 0.00 | 0.97 | n/a | 61.0 |
| full model (FFEM) | 2 of 3 | -0.005 | 0.0059 | 0.08 | 0.16 | 0.02 | 1.30 | 804.5 | n/a |
| full model, draw bank | 1 of 3 | -0.013 | 0.0077 | 0.08 | 0.21 | 0.00 | 1.39 | n/a | 3.0 |
| FREM, draw bank | 1 of 3 | -0.015 | 0.0083 | 0.08 | 0.21 | 0.00 | 1.39 | n/a | 37.2 |
| FREM | 3 of 3 | -0.002 | 0.0069 | 0.11 | 0.17 | 0.03 | 1.26 | n/a | 30.7 |
| SCM+, draw bank | 1 of 3 | 0.020 | 0.0811 | 0.17 | 0.57 | 0.00 | 1.06 | 168.1 | 112.9 |
| COSSAC | 2 of 3 | -0.001 | 0.0181 | 0.08 | 0.34 | 0.03 | 1.02 | 924.4 | 380.2 |
| group LASSO, then refit | 1 of 3 | 0.130 | 0.2301 | 0.00 | 1.00 | n/a | n/a | 0.0 | 507.1 |

Failures, each counted in its arm's denominator:

- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_ffem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `bank_frem: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `cossac: mantra search-covariates target/covariates_bayesian/full/n40_s70/r001/null.model.json: Error: validation error: a covariate search starts from a converged fit`
- `exact_ffem: the fit of exact_ffem's structure did not converge in 1000 iterations`
- `lasso: mantra postre lasso: Error: numerical failure: the forced groups have no fit: the proximal Newton iteration did not settle in 100 iterations`
- `lasso: no penalty has a held-out score on every subject`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`
- `scm_plus: no bank: mantra postre bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its conditional-Hessian audit names a block (issue #271); its uncertainty report is not qualified`

**300 subjects, 28 of 40 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | -0.002 | 0.0004 | 0.00 | 0.14 | 0.00 | 1.07 | 1282.6 | 448.4 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | -0.002 | 0.0004 | 0.00 | 0.14 | 0.00 | 1.08 | 1273.1 | 440.1 |
| horseshoe, direct, held as the bank | 1 of 1 | -0.002 | 0.0004 | 0.00 | 0.14 | 0.00 | 1.07 | n/a | 395.3 |
| full model (FFEM) | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| full model, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| SCM+, draw bank | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| COSSAC | 0 of 1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: the fit ended outside support`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: the fit ended at Support(SupportExit { augmentation_required: 11, refit_required: 0, first_subject: 79 }) (after 0 redraw round(s))`
- `cossac: mantra search-covariates target/covariates_bayesian/full/n300_s70/r000/null.model.json: not finished in 1800 s`
- `exact_ffem: mantra fit target/covariates_bayesian/full/n300_s70/r000/exact_ffem.refit.model.json: not finished in 1800 s`
- `native_frem: the FREM fit did not converge in 1000 iterations`
- `scm_plus: the starting structure has no fit: the fit ended outside support`

**12 subjects, 20 of 40 relationships non-zero, every effect at 0.3 of its size.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 4 of 4 | -0.006 | 0.0118 | 0.00 | 1.00 | n/a | n/a | -28.6 | 25.5 |
| group LASSO prior, direct (Gibbs) | 4 of 4 | -0.006 | 0.0126 | 0.00 | 1.00 | n/a | n/a | -10.9 | 23.5 |
| horseshoe, direct (NUTS) | 1 of 4 | -0.011 | 0.0126 | 0.00 | 1.00 | n/a | n/a | -41.8 | 724.5 |
| group LASSO prior, direct (NUTS) | 1 of 4 | -0.012 | 0.0134 | 0.00 | 1.00 | n/a | n/a | -39.3 | 590.8 |
| horseshoe, draw bank | 4 of 4 | -0.002 | 0.0109 | 0.00 | 1.00 | n/a | n/a | n/a | 947.9 |
| group LASSO prior, draw bank | 4 of 4 | -0.003 | 0.0112 | 0.00 | 1.00 | n/a | n/a | n/a | 864.9 |
| horseshoe, direct, held as the bank | 4 of 4 | -0.005 | 0.0118 | 0.00 | 1.00 | n/a | n/a | n/a | 23.6 |
| full model (FFEM) | 4 of 4 | 0.118 | 7.2300 | 0.55 | 0.49 | 0.27 | 9.17 | -316252321321072962391548281015219724161864273101932422303869856822439871091792244216683247158453917362159616.0 | n/a |
| full model, draw bank | 0 of 4 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM, draw bank | 0 of 4 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| FREM | 2 of 4 | 0.017 | 0.1232 | 0.72 | 0.33 | 0.26 | 4.23 | n/a | 227.9 |
| SCM+, draw bank | 4 of 4 | -0.003 | 0.0171 | 0.05 | 0.91 | 0.00 | 2.94 | -571.1 | 9.9 |
| SCM+, exact refits | 1 of 4 | -0.012 | 0.0149 | 0.00 | 0.90 | 0.00 | 2.19 | -619.2 | 989.1 |
| COSSAC | 4 of 4 | 0.004 | 0.0208 | 0.14 | 0.86 | 0.09 | 3.34 | -2892.3 | 4.7 |
| group LASSO, then refit | 4 of 4 | -0.013 | 0.0148 | 0.01 | 0.97 | 0.00 | 4.41 | -147.7 | 784.7 |

Failures, each counted in its arm's denominator:

- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -1.760e4 against the largest 4.032e4, along V2_i~X10:SCR40_1 (0.43), V2_i~X07:SCR37_1 (0.37), V2_i~X09:SCR39_1 (0.36), Q_`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -3.269e3 against the largest 4.752e4, along V2_i~X08:SCR38_1 (0.50), V2_i~X06:SCR36_1 (0.40), log_V2 (0.36), V2_i~X02:SCR`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed where the Hessian is not positive definite: smallest eigenvalue -5.191e2 against the largest 1.576e4, along V1_i~X09:SCR19_1 (0.41), V1_i~X06:SCR16_1 (0.39), V1_i~X03:SCR13_1 (0.24), V1`
- `bank_ffem: mantra postre full-model: Error: the full model has no fit on the bank: not stationary: RadiusCollapsed with a Newton decrement of 2.330e1 nats after 8 redraw round(s)`
- `bank_frem: mantra postre frem: Error: numerical failure: FREM on the bank has no fit: not stationary: RadiusCollapsed where the Hessian is not positive definite (after 8 redraw round(s))`
- `native_frem: the FREM fit did not converge in 1000 iterations`

**40 subjects, 20 of 40 relationships non-zero, every effect at 0.3 of its size.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 2 of 2 | -0.005 | 0.0017 | 0.00 | 0.72 | 0.00 | 0.92 | 343.2 | 62.7 |
| group LASSO prior, direct (Gibbs) | 2 of 2 | -0.003 | 0.0023 | 0.03 | 0.78 | 0.00 | 0.87 | 314.8 | 60.1 |
| horseshoe, draw bank | 2 of 2 | -0.005 | 0.0016 | 0.00 | 0.72 | 0.00 | 0.92 | n/a | 782.1 |
| group LASSO prior, draw bank | 2 of 2 | -0.003 | 0.0022 | 0.03 | 0.72 | 0.00 | 0.88 | n/a | 445.6 |
| horseshoe, direct, held as the bank | 2 of 2 | -0.005 | 0.0017 | 0.00 | 0.75 | 0.00 | 0.93 | n/a | 58.4 |
| full model (FFEM) | 2 of 2 | -0.003 | 0.0054 | 0.07 | 0.47 | 0.00 | 1.55 | 148.7 | n/a |
| full model, draw bank | 2 of 2 | -0.003 | 0.0053 | 0.07 | 0.47 | 0.00 | 1.55 | n/a | 0.2 |
| FREM, draw bank | 2 of 2 | -0.003 | 0.0053 | 0.07 | 0.47 | 0.00 | 1.55 | n/a | 1.9 |
| FREM | 2 of 2 | -0.003 | 0.0054 | 0.07 | 0.47 | 0.00 | 1.54 | n/a | 23.5 |
| SCM+, draw bank | 2 of 2 | -0.004 | 0.0031 | 0.03 | 0.62 | 0.00 | 1.16 | 330.8 | 18.4 |
| COSSAC | 2 of 2 | -0.004 | 0.0028 | 0.03 | 0.57 | 0.00 | 1.16 | 330.7 | 24.7 |
| group LASSO, then refit | 2 of 2 | -0.013 | 0.0148 | 0.00 | 1.00 | n/a | n/a | 0.0 | 489.8 |

**300 subjects, 20 of 40 relationships non-zero, every effect at 0.3 of its size.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | 0.003 | 0.0007 | 0.00 | 0.35 | 0.00 | 0.95 | 426.1 | 396.5 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | 0.004 | 0.0007 | 0.00 | 0.30 | 0.00 | 0.95 | 423.8 | 393.3 |
| horseshoe, direct, held as the bank | 1 of 1 | 0.003 | 0.0007 | 0.00 | 0.35 | 0.00 | 0.95 | n/a | 369.1 |
| full model (FFEM) | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.25 | 0.00 | 1.15 | 417.6 | n/a |
| full model, draw bank | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.25 | 0.00 | 1.16 | n/a | 5.7 |
| FREM, draw bank | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.25 | 0.00 | 1.16 | n/a | 21.4 |
| FREM | 1 of 1 | 0.004 | 0.0009 | 0.05 | 0.25 | 0.00 | 1.15 | n/a | 148.7 |
| SCM+, draw bank | 1 of 1 | 0.000 | 0.0014 | 0.00 | 0.45 | 0.00 | 1.06 | 420.1 | 556.6 |
| COSSAC | 1 of 1 | 0.001 | 0.0008 | 0.05 | 0.35 | 0.00 | 0.96 | 435.5 | 533.3 |
<!-- metrics:end -->

### Interval coverage by effect size

A selection arm's interval is conditional on its selection and is labelled so.

<!-- coverage:start -->
| cell | arm | interval of | effect 0 | effect 1.0 | effect 0.5 | effect 0.25 | effect 0.05 |
|---|---|---|---|---|---|---|---|
| n12_s00 | horseshoe, direct (Gibbs) | posterior | 240 of 240 | n/a | n/a | n/a | n/a |
| n12_s00 | group LASSO prior, direct (Gibbs) | posterior | 240 of 240 | n/a | n/a | n/a | n/a |
| n12_s00 | horseshoe, direct, held as the bank | posterior | 240 of 240 | n/a | n/a | n/a | n/a |
| n12_s00 | full model (FFEM) | sampling law | 123 of 240 | n/a | n/a | n/a | n/a |
| n12_s00 | FREM | sampling law | 27 of 40 | n/a | n/a | n/a | n/a |
| n12_s00 | SCM+, draw bank | post selection | 0 of 3 | n/a | n/a | n/a | n/a |
| n12_s00 | COSSAC | post selection | 0 of 20 | n/a | n/a | n/a | n/a |
| n12_s00 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n40_s00 | horseshoe, direct (Gibbs) | posterior | 120 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | group LASSO prior, direct (Gibbs) | posterior | 120 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | horseshoe, direct, held as the bank | posterior | 120 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | full model (FFEM) | sampling law | 111 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | full model, draw bank | sampling law | 111 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | FREM, draw bank | sampling law | 110 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | FREM | sampling law | 110 of 120 | n/a | n/a | n/a | n/a |
| n40_s00 | SCM+, draw bank | post selection | 0 of 2 | n/a | n/a | n/a | n/a |
| n40_s00 | COSSAC | post selection | 0 of 6 | n/a | n/a | n/a | n/a |
| n40_s00 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n300_s00 | horseshoe, direct (Gibbs) | posterior | 40 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | group LASSO prior, direct (Gibbs) | posterior | 40 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | horseshoe, direct, held as the bank | posterior | 40 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | full model (FFEM) | sampling law | 38 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | full model, draw bank | sampling law | 38 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | FREM, draw bank | sampling law | 38 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | FREM | sampling law | 38 of 40 | n/a | n/a | n/a | n/a |
| n300_s00 | SCM+, draw bank | post selection | n/a | n/a | n/a | n/a | n/a |
| n300_s00 | COSSAC | post selection | 0 of 1 | n/a | n/a | n/a | n/a |
| n12_s10 | horseshoe, direct (Gibbs) | posterior | 216 of 216 | 5 of 6 | 4 of 6 | 6 of 6 | 6 of 6 |
| n12_s10 | group LASSO prior, direct (Gibbs) | posterior | 216 of 216 | 1 of 6 | 1 of 6 | 3 of 6 | 6 of 6 |
| n12_s10 | horseshoe, direct, held as the bank | posterior | 216 of 216 | 5 of 6 | 4 of 6 | 6 of 6 | 6 of 6 |
| n12_s10 | full model (FFEM) | sampling law | 98 of 216 | 0 of 6 | 3 of 6 | 4 of 6 | 4 of 6 |
| n12_s10 | FREM | sampling law | 55 of 108 | 1 of 3 | 1 of 3 | 2 of 3 | 2 of 3 |
| n12_s10 | SCM+, draw bank | post selection | 0 of 13 | 4 of 5 | 4 of 5 | 3 of 3 | n/a |
| n12_s10 | COSSAC | post selection | 0 of 21 | 5 of 6 | 4 of 5 | 5 of 5 | n/a |
| n12_s10 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n40_s10 | horseshoe, direct (Gibbs) | posterior | 108 of 108 | 3 of 3 | 3 of 3 | 3 of 3 | 2 of 3 |
| n40_s10 | group LASSO prior, direct (Gibbs) | posterior | 108 of 108 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| n40_s10 | horseshoe, direct, held as the bank | posterior | 108 of 108 | 3 of 3 | 3 of 3 | 3 of 3 | 2 of 3 |
| n40_s10 | full model (FFEM) | sampling law | 93 of 108 | 3 of 3 | 2 of 3 | 3 of 3 | 3 of 3 |
| n40_s10 | full model, draw bank | sampling law | 96 of 108 | 3 of 3 | 2 of 3 | 3 of 3 | 3 of 3 |
| n40_s10 | FREM, draw bank | sampling law | 97 of 108 | 3 of 3 | 2 of 3 | 3 of 3 | 3 of 3 |
| n40_s10 | FREM | sampling law | 96 of 108 | 3 of 3 | 2 of 3 | 3 of 3 | 3 of 3 |
| n40_s10 | SCM+, draw bank | post selection | 0 of 1 | 3 of 3 | 3 of 3 | 3 of 3 | n/a |
| n40_s10 | COSSAC | post selection | 0 of 1 | 3 of 3 | 3 of 3 | 3 of 3 | n/a |
| n40_s10 | group LASSO, then refit | post selection | 17 of 20 | 3 of 3 | 2 of 3 | 3 of 3 | n/a |
| n300_s10 | horseshoe, direct (Gibbs) | posterior | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | group LASSO prior, direct (Gibbs) | posterior | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | horseshoe, direct, held as the bank | posterior | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | full model (FFEM) | sampling law | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | full model, draw bank | sampling law | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | FREM, draw bank | sampling law | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | FREM | sampling law | 36 of 36 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | SCM+, draw bank | post selection | n/a | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n300_s10 | COSSAC | post selection | 0 of 3 | 1 of 1 | 1 of 1 | 1 of 1 | n/a |
| n12_s50 | horseshoe, direct (Gibbs) | posterior | 120 of 120 | 2 of 30 | 23 of 30 | 19 of 30 | 30 of 30 |
| n12_s50 | group LASSO prior, direct (Gibbs) | posterior | 120 of 120 | 0 of 30 | 7 of 30 | 13 of 30 | 30 of 30 |
| n12_s50 | horseshoe, direct, held as the bank | posterior | 120 of 120 | 1 of 30 | 23 of 30 | 18 of 30 | 30 of 30 |
| n12_s50 | full model (FFEM) | sampling law | 56 of 100 | 17 of 25 | 10 of 25 | 12 of 25 | 12 of 25 |
| n12_s50 | FREM | sampling law | 23 of 40 | 10 of 10 | 3 of 10 | 6 of 10 | 6 of 10 |
| n12_s50 | SCM+, draw bank | post selection | 1 of 9 | 7 of 16 | 3 of 9 | 1 of 4 | 0 of 2 |
| n12_s50 | COSSAC | post selection | 2 of 14 | 18 of 25 | 14 of 19 | 6 of 8 | 1 of 4 |
| n12_s50 | group LASSO, then refit | post selection | 1 of 2 | n/a | n/a | n/a | 0 of 2 |
| n40_s50 | horseshoe, direct (Gibbs) | posterior | 59 of 60 | 15 of 15 | 15 of 15 | 15 of 15 | 14 of 15 |
| n40_s50 | group LASSO prior, direct (Gibbs) | posterior | 59 of 60 | 14 of 15 | 15 of 15 | 15 of 15 | 14 of 15 |
| n40_s50 | horseshoe, direct, held as the bank | posterior | 59 of 60 | 15 of 15 | 15 of 15 | 15 of 15 | 14 of 15 |
| n40_s50 | full model (FFEM) | sampling law | 34 of 40 | 10 of 10 | 9 of 10 | 9 of 10 | 7 of 10 |
| n40_s50 | FREM | sampling law | 16 of 20 | 5 of 5 | 4 of 5 | 4 of 5 | 3 of 5 |
| n40_s50 | SCM+, draw bank | post selection | 0 of 1 | 5 of 5 | 0 of 1 | 2 of 2 | n/a |
| n40_s50 | COSSAC | post selection | 0 of 4 | 9 of 10 | 10 of 10 | 6 of 7 | n/a |
| n40_s50 | group LASSO, then refit | post selection | 2 of 3 | n/a | 2 of 2 | 4 of 4 | 1 of 1 |
| n300_s50 | horseshoe, direct (Gibbs) | posterior | 20 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50 | group LASSO prior, direct (Gibbs) | posterior | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50 | horseshoe, direct, held as the bank | posterior | 20 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50 | full model (FFEM) | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50 | FREM | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n12_s70 | horseshoe, direct (Gibbs) | posterior | 72 of 72 | 11 of 42 | 20 of 42 | 32 of 42 | 41 of 42 |
| n12_s70 | group LASSO prior, direct (Gibbs) | posterior | 72 of 72 | 0 of 42 | 5 of 42 | 12 of 42 | 41 of 42 |
| n12_s70 | horseshoe, direct, held as the bank | posterior | 72 of 72 | 9 of 42 | 22 of 42 | 34 of 42 | 41 of 42 |
| n12_s70 | full model (FFEM) | sampling law | 12 of 24 | 0 of 14 | 1 of 14 | 14 of 14 | 10 of 14 |
| n12_s70 | FREM | sampling law | 32 of 60 | 24 of 35 | 20 of 35 | 11 of 35 | 23 of 35 |
| n12_s70 | SCM+, draw bank | post selection | 0 of 2 | 2 of 3 | 2 of 4 | 1 of 2 | n/a |
| n12_s70 | COSSAC | post selection | 0 of 8 | 4 of 10 | 3 of 11 | 8 of 14 | 1 of 6 |
| n12_s70 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n40_s70 | horseshoe, direct (Gibbs) | posterior | 36 of 36 | 19 of 21 | 21 of 21 | 21 of 21 | 20 of 21 |
| n40_s70 | group LASSO prior, direct (Gibbs) | posterior | 36 of 36 | 19 of 21 | 21 of 21 | 21 of 21 | 20 of 21 |
| n40_s70 | horseshoe, direct, held as the bank | posterior | 36 of 36 | 19 of 21 | 21 of 21 | 21 of 21 | 20 of 21 |
| n40_s70 | full model (FFEM) | sampling law | 22 of 24 | 14 of 14 | 14 of 14 | 14 of 14 | 8 of 14 |
| n40_s70 | full model, draw bank | sampling law | 11 of 12 | 7 of 7 | 7 of 7 | 7 of 7 | 3 of 7 |
| n40_s70 | FREM, draw bank | sampling law | 11 of 12 | 7 of 7 | 7 of 7 | 7 of 7 | 3 of 7 |
| n40_s70 | FREM | sampling law | 32 of 36 | 19 of 21 | 20 of 21 | 21 of 21 | 14 of 21 |
| n40_s70 | SCM+, draw bank | post selection | 0 of 2 | 5 of 6 | 3 of 3 | 3 of 3 | n/a |
| n40_s70 | COSSAC | post selection | 0 of 2 | 14 of 14 | 10 of 10 | 12 of 12 | 0 of 1 |
| n40_s70 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n300_s70 | horseshoe, direct (Gibbs) | posterior | 12 of 12 | 7 of 7 | 7 of 7 | 7 of 7 | 6 of 7 |
| n300_s70 | group LASSO prior, direct (Gibbs) | posterior | 12 of 12 | 7 of 7 | 7 of 7 | 7 of 7 | 6 of 7 |
| n300_s70 | horseshoe, direct, held as the bank | posterior | 12 of 12 | 7 of 7 | 7 of 7 | 7 of 7 | 6 of 7 |
| n12_s50_e30 | horseshoe, direct (Gibbs) | posterior | 80 of 80 | 9 of 20 | 16 of 20 | 18 of 20 | 20 of 20 |
| n12_s50_e30 | group LASSO prior, direct (Gibbs) | posterior | 80 of 80 | 1 of 20 | 13 of 20 | 18 of 20 | 20 of 20 |
| n12_s50_e30 | horseshoe, direct (NUTS) | posterior | 20 of 20 | 2 of 5 | 3 of 5 | 3 of 5 | 5 of 5 |
| n12_s50_e30 | group LASSO prior, direct (NUTS) | posterior | 20 of 20 | 0 of 5 | 3 of 5 | 3 of 5 | 5 of 5 |
| n12_s50_e30 | horseshoe, draw bank | posterior | 80 of 80 | 13 of 20 | 17 of 20 | 17 of 20 | 20 of 20 |
| n12_s50_e30 | group LASSO prior, draw bank | posterior | 80 of 80 | 6 of 20 | 17 of 20 | 18 of 20 | 20 of 20 |
| n12_s50_e30 | horseshoe, direct, held as the bank | posterior | 80 of 80 | 9 of 20 | 17 of 20 | 17 of 20 | 20 of 20 |
| n12_s50_e30 | full model (FFEM) | sampling law | 36 of 80 | 5 of 20 | 6 of 20 | 14 of 20 | 13 of 20 |
| n12_s50_e30 | FREM | sampling law | 11 of 40 | 1 of 10 | 2 of 10 | 5 of 10 | 5 of 10 |
| n12_s50_e30 | SCM+, draw bank | post selection | 0 of 4 | 1 of 2 | 0 of 3 | 0 of 1 | 0 of 1 |
| n12_s50_e30 | SCM+, exact refits | post selection | n/a | n/a | n/a | 1 of 2 | n/a |
| n12_s50_e30 | COSSAC | post selection | 0 of 11 | 1 of 2 | 0 of 4 | 0 of 3 | 1 of 2 |
| n12_s50_e30 | group LASSO, then refit | post selection | 1 of 1 | n/a | n/a | n/a | 1 of 2 |
| n40_s50_e30 | horseshoe, direct (Gibbs) | posterior | 40 of 40 | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| n40_s50_e30 | group LASSO prior, direct (Gibbs) | posterior | 39 of 40 | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| n40_s50_e30 | horseshoe, draw bank | posterior | 40 of 40 | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| n40_s50_e30 | group LASSO prior, draw bank | posterior | 39 of 40 | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| n40_s50_e30 | horseshoe, direct, held as the bank | posterior | 40 of 40 | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| n40_s50_e30 | full model (FFEM) | sampling law | 37 of 40 | 10 of 10 | 9 of 10 | 10 of 10 | 9 of 10 |
| n40_s50_e30 | full model, draw bank | sampling law | 37 of 40 | 10 of 10 | 9 of 10 | 10 of 10 | 9 of 10 |
| n40_s50_e30 | FREM, draw bank | sampling law | 37 of 40 | 10 of 10 | 9 of 10 | 10 of 10 | 9 of 10 |
| n40_s50_e30 | FREM | sampling law | 37 of 40 | 10 of 10 | 9 of 10 | 10 of 10 | 9 of 10 |
| n40_s50_e30 | SCM+, draw bank | post selection | 0 of 1 | 10 of 10 | 3 of 5 | n/a | n/a |
| n40_s50_e30 | COSSAC | post selection | 0 of 1 | 10 of 10 | 4 of 6 | 1 of 1 | n/a |
| n40_s50_e30 | group LASSO, then refit | post selection | n/a | n/a | n/a | n/a | n/a |
| n300_s50_e30 | horseshoe, direct (Gibbs) | posterior | 20 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | group LASSO prior, direct (Gibbs) | posterior | 20 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | horseshoe, direct, held as the bank | posterior | 20 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | full model (FFEM) | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | full model, draw bank | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | FREM, draw bank | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | FREM | sampling law | 19 of 20 | 4 of 5 | 4 of 5 | 5 of 5 | 5 of 5 |
| n300_s50_e30 | SCM+, draw bank | post selection | n/a | 4 of 5 | 3 of 4 | 2 of 2 | n/a |
| n300_s50_e30 | COSSAC | post selection | 0 of 1 | 4 of 5 | 3 of 5 | 3 of 3 | n/a |
<!-- coverage:end -->

## 3. The bank against the direct fit

Each relationship's posterior mean on the bank, as a z-score against the direct fit's posterior
(the difference over the direct fit's standard deviation), the ratio of the standard deviations,
and whether the two select the same relationships. "Held as the bank" is the direct fit with the
nuisance coordinates a bank holds held at the base fit, which isolates the recycling from the
difference in what is sampled.

<!-- paired:start -->
| cell | replicate | posterior | beside | relationships | median abs z | largest abs z | median SD ratio | same selection | both qualified |
|---|---|---|---|---|---|---|---|---|---|
| n12_s50_e30 | 0 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.07 | 0.31 | 1.08 | 40 of 40 | no |
| n12_s50_e30 | 0 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.06 | 0.43 | 1.10 | 40 of 40 | no |
| n12_s50_e30 | 0 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.11 | 0.68 | 1.10 | 40 of 40 | no |
| n12_s50_e30 | 0 | horseshoe, direct (NUTS) | horseshoe, direct (Gibbs) | 40 | 0.02 | 0.08 | 1.00 | 40 of 40 | no |
| n12_s50_e30 | 0 | group LASSO prior, direct (NUTS) | group LASSO prior, direct (Gibbs) | 40 | 0.01 | 0.05 | 1.02 | 40 of 40 | no |
| n12_s50_e30 | 1 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.17 | 0.54 | 1.15 | 40 of 40 | no |
| n12_s50_e30 | 1 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.15 | 0.40 | 1.10 | 40 of 40 | no |
| n12_s50_e30 | 1 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.21 | 0.59 | 1.16 | 40 of 40 | no |
| n12_s50_e30 | 2 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.14 | 0.50 | 1.08 | 40 of 40 | no |
| n12_s50_e30 | 2 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.15 | 0.48 | 1.09 | 40 of 40 | no |
| n12_s50_e30 | 2 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.20 | 0.77 | 1.13 | 40 of 40 | no |
| n12_s50_e30 | 3 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.12 | 0.68 | 1.14 | 40 of 40 | no |
| n12_s50_e30 | 3 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.10 | 0.62 | 1.12 | 40 of 40 | no |
| n12_s50_e30 | 3 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.20 | 1.11 | 1.26 | 40 of 40 | no |
| n40_s50_e30 | 0 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.03 | 0.10 | 0.98 | 39 of 40 | no |
| n40_s50_e30 | 0 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.02 | 0.07 | 0.98 | 40 of 40 | no |
| n40_s50_e30 | 0 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.04 | 0.14 | 0.98 | 38 of 40 | no |
| n40_s50_e30 | 1 | horseshoe, draw bank | horseshoe, direct, held as the bank | 40 | 0.03 | 0.10 | 0.98 | 40 of 40 | no |
| n40_s50_e30 | 1 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 40 | 0.03 | 0.10 | 0.99 | 40 of 40 | no |
| n40_s50_e30 | 1 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 40 | 0.02 | 0.16 | 0.98 | 40 of 40 | no |
<!-- paired:end -->

## 4. Where a bank exists

<!-- bank:start -->
| cell | base fits a bank accepted | banks passing their check at the base fit | smallest ESS (median) | largest Pareto k | importance estimate less Laplace at the base (median, nats) |
|---|---|---|---|---|---|
| n12_s00 | 6 of 6 | 6 of 6 | 710.9 | 0.58 | -0.38 |
| n40_s00 | 3 of 3 | 1 of 3 | 651.2 | 0.71 | -1.34 |
| n300_s00 | 1 of 1 | 0 of 1 | 485.8 | 0.90 | -10.51 |
| n12_s10 | 5 of 6 | 2 of 6 | 301.9 | 1.06 | -0.60 |
| n40_s10 | 3 of 3 | 0 of 3 | 339.9 | 0.87 | -1.70 |
| n300_s10 | 1 of 1 | 0 of 1 | 260.2 | 1.02 | -12.70 |
| n12_s50 | 6 of 6 | 0 of 6 | 169.4 | 1.02 | -0.89 |
| n40_s50 | 2 of 3 | 0 of 3 | 33.0 | 1.06 | -5.20 |
| n300_s50 | 0 of 1 | 0 of 1 | n/a | n/a | n/a |
| n12_s70 | 5 of 6 | 0 of 6 | 81.9 | 1.38 | -1.11 |
| n40_s70 | 1 of 3 | 0 of 3 | 30.9 | 1.33 | -3.24 |
| n300_s70 | 1 of 1 | 0 of 1 | 1.3 | 2.44 | -41.70 |
| n12_s50_e30 | 4 of 4 | 4 of 4 | 651.8 | 0.60 | -0.41 |
| n40_s50_e30 | 2 of 2 | 0 of 2 | 497.2 | 0.82 | -1.57 |
| n300_s50_e30 | 1 of 1 | 0 of 1 | 300.2 | 0.90 | -11.95 |
<!-- bank:end -->

## 5. Samplers

Metropolis-within-Gibbs is the main sampler of both priors in every cell. NUTS (target acceptance
0.99; at the default 0.8 the horseshoe's funnel gave 14% divergent transitions in the calibration
pilot) is a cross-check on the smallest cells' first replicates.

<!-- samplers:start -->
| cell | replicate | arm | draws | qualified | divergences | largest R-hat | smallest bulk ESS | ln tau or ln lambda^2 (mean) | redraw rounds |
|---|---|---|---|---|---|---|---|---|---|
| n12_s00 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.28 | 12 | -4.80 | n/a |
| n12_s00 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 428 | 7.12 | n/a |
| n12_s00 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.25 | 13 | -4.82 | n/a |
| n12_s00 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.46 | 8 | -5.61 | n/a |
| n12_s00 | 1 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 454 | 7.35 | n/a |
| n12_s00 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.37 | 10 | -5.60 | n/a |
| n12_s00 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.37 | 10 | -5.30 | n/a |
| n12_s00 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 332 | 7.27 | n/a |
| n12_s00 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.40 | 10 | -5.40 | n/a |
| n12_s00 | 3 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.35 | 11 | -5.30 | n/a |
| n12_s00 | 3 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 403 | 7.21 | n/a |
| n12_s00 | 3 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.35 | 11 | -5.47 | n/a |
| n12_s00 | 4 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.32 | 11 | -5.22 | n/a |
| n12_s00 | 4 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 419 | 7.25 | n/a |
| n12_s00 | 4 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.25 | 13 | -5.13 | n/a |
| n12_s00 | 5 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.37 | 10 | -5.48 | n/a |
| n12_s00 | 5 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 418 | 7.23 | n/a |
| n12_s00 | 5 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.41 | 9 | -5.35 | n/a |
| n40_s00 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.48 | 8 | -6.30 | n/a |
| n40_s00 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 688 | 7.71 | n/a |
| n40_s00 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.40 | 10 | -6.20 | n/a |
| n40_s00 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.38 | 9 | -5.49 | n/a |
| n40_s00 | 1 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.00 | 750 | 7.54 | n/a |
| n40_s00 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.32 | 11 | -5.49 | n/a |
| n40_s00 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.34 | 10 | -5.75 | n/a |
| n40_s00 | 2 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 709 | 7.66 | n/a |
| n40_s00 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.25 | 13 | -5.70 | n/a |
| n300_s00 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.44 | 9 | -7.07 | n/a |
| n300_s00 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.00 | 1504 | 8.45 | n/a |
| n300_s00 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.39 | 10 | -7.08 | n/a |
| n12_s10 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.17 | 19 | -3.90 | n/a |
| n12_s10 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 170 | 6.49 | n/a |
| n12_s10 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.13 | 25 | -3.87 | n/a |
| n12_s10 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.21 | 15 | -3.41 | n/a |
| n12_s10 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 114 | 5.62 | n/a |
| n12_s10 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.11 | 37 | -3.56 | n/a |
| n12_s10 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.14 | 23 | -3.66 | n/a |
| n12_s10 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 148 | 5.47 | n/a |
| n12_s10 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.10 | 41 | -3.67 | n/a |
| n12_s10 | 3 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.38 | 10 | -4.54 | n/a |
| n12_s10 | 3 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 252 | 6.98 | n/a |
| n12_s10 | 3 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.29 | 12 | -4.34 | n/a |
| n12_s10 | 4 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.12 | 32 | -3.80 | n/a |
| n12_s10 | 4 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 161 | 6.34 | n/a |
| n12_s10 | 4 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.22 | 15 | -3.80 | n/a |
| n12_s10 | 5 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.13 | 26 | -3.36 | n/a |
| n12_s10 | 5 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.05 | 78 | 5.11 | n/a |
| n12_s10 | 5 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.08 | 47 | -3.31 | n/a |
| n40_s10 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.06 | 73 | -4.31 | n/a |
| n40_s10 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 1185 | 4.86 | n/a |
| n40_s10 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.09 | 56 | -4.29 | n/a |
| n40_s10 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.07 | 65 | -4.35 | n/a |
| n40_s10 | 1 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 1004 | 5.03 | n/a |
| n40_s10 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.07 | 61 | -4.27 | n/a |
| n40_s10 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.04 | 117 | -4.06 | n/a |
| n40_s10 | 2 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.00 | 1128 | 4.88 | n/a |
| n40_s10 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.04 | 162 | -3.97 | n/a |
| n300_s10 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.06 | 78 | -4.77 | n/a |
| n300_s10 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 1301 | 5.61 | n/a |
| n300_s10 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.03 | 150 | -4.82 | n/a |
| n12_s50 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.31 | 11 | -3.84 | n/a |
| n12_s50 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.10 | 29 | 5.76 | n/a |
| n12_s50 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.19 | 16 | -3.66 | n/a |
| n12_s50 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.49 | 8 | -4.53 | n/a |
| n12_s50 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.36 | 9 | 6.77 | n/a |
| n12_s50 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.26 | 13 | -4.29 | n/a |
| n12_s50 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.35 | 10 | -2.74 | n/a |
| n12_s50 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.10 | 38 | 5.02 | n/a |
| n12_s50 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.22 | 15 | -2.52 | n/a |
| n12_s50 | 3 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.19 | 15 | -3.07 | n/a |
| n12_s50 | 3 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.08 | 51 | 5.77 | n/a |
| n12_s50 | 3 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.36 | 10 | -3.37 | n/a |
| n12_s50 | 4 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.41 | 9 | -4.20 | n/a |
| n12_s50 | 4 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.03 | 213 | 6.76 | n/a |
| n12_s50 | 4 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.39 | 9 | -4.03 | n/a |
| n12_s50 | 5 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.47 | 8 | -3.61 | n/a |
| n12_s50 | 5 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.06 | 69 | 6.04 | n/a |
| n12_s50 | 5 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.17 | 22 | -3.09 | n/a |
| n40_s50 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 284 | -1.68 | n/a |
| n40_s50 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 761 | 2.70 | n/a |
| n40_s50 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.04 | 89 | -1.67 | n/a |
| n40_s50 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 248 | -1.73 | n/a |
| n40_s50 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 560 | 2.71 | n/a |
| n40_s50 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 358 | -1.73 | n/a |
| n40_s50 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 313 | -1.64 | n/a |
| n40_s50 | 2 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 441 | 2.69 | n/a |
| n40_s50 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.03 | 269 | -1.61 | n/a |
| n300_s50 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.02 | 318 | -2.17 | n/a |
| n300_s50 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 644 | 2.97 | n/a |
| n300_s50 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 321 | -2.17 | n/a |
| n12_s70 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.27 | 14 | -3.42 | n/a |
| n12_s70 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.06 | 55 | 6.42 | n/a |
| n12_s70 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.35 | 11 | -3.46 | n/a |
| n12_s70 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.51 | 8 | -3.35 | n/a |
| n12_s70 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.12 | 31 | 6.24 | n/a |
| n12_s70 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.55 | 8 | -3.37 | n/a |
| n12_s70 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.42 | 9 | -3.56 | n/a |
| n12_s70 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.11 | 32 | 6.33 | n/a |
| n12_s70 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.47 | 8 | -3.15 | n/a |
| n12_s70 | 3 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.30 | 12 | -4.11 | n/a |
| n12_s70 | 3 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.04 | 110 | 6.80 | n/a |
| n12_s70 | 3 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.39 | 10 | -4.30 | n/a |
| n12_s70 | 4 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.33 | 11 | -3.43 | n/a |
| n12_s70 | 4 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.08 | 55 | 5.70 | n/a |
| n12_s70 | 4 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.13 | 26 | -3.18 | n/a |
| n12_s70 | 5 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.42 | 9 | -3.94 | n/a |
| n12_s70 | 5 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.07 | 53 | 6.57 | n/a |
| n12_s70 | 5 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.25 | 15 | -3.48 | n/a |
| n40_s70 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.02 | 300 | -0.95 | n/a |
| n40_s70 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 386 | 2.39 | n/a |
| n40_s70 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 332 | -0.95 | n/a |
| n40_s70 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.04 | 172 | -0.99 | n/a |
| n40_s70 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 421 | 2.43 | n/a |
| n40_s70 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.03 | 151 | -0.98 | n/a |
| n40_s70 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 177 | -0.93 | n/a |
| n40_s70 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 283 | 2.23 | n/a |
| n40_s70 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 226 | -0.91 | n/a |
| n300_s70 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 305 | -1.25 | n/a |
| n300_s70 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 366 | 2.34 | n/a |
| n300_s70 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 341 | -1.25 | n/a |
| n12_s50_e30 | 0 | horseshoe, direct (NUTS) | 4000 | yes | 0 | 1.01 | 685 | -4.28 | n/a |
| n12_s50_e30 | 0 | group LASSO prior, direct (NUTS) | 4000 | no | 0 | 1.01 | 431 | 6.74 | n/a |
| n12_s50_e30 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.22 | 14 | -4.38 | n/a |
| n12_s50_e30 | 0 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 247 | 6.76 | n/a |
| n12_s50_e30 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.21 | 15 | -4.28 | n/a |
| n12_s50_e30 | 0 | horseshoe, draw bank | 4000 | no | 1803 | 1.01 | 635 | -3.99 | 8 |
| n12_s50_e30 | 0 | group LASSO prior, draw bank | 4000 | no | 1345 | 1.01 | 229 | 6.48 | 8 |
| n12_s50_e30 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.25 | 14 | -4.37 | n/a |
| n12_s50_e30 | 1 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.03 | 231 | 6.79 | n/a |
| n12_s50_e30 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.35 | 10 | -4.54 | n/a |
| n12_s50_e30 | 1 | horseshoe, draw bank | 4000 | no | 2977 | 1.04 | 110 | -3.84 | 8 |
| n12_s50_e30 | 1 | group LASSO prior, draw bank | 4000 | no | 2423 | 1.03 | 73 | 6.39 | 8 |
| n12_s50_e30 | 2 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.14 | 22 | -3.87 | n/a |
| n12_s50_e30 | 2 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.01 | 265 | 6.04 | n/a |
| n12_s50_e30 | 2 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.16 | 19 | -3.75 | n/a |
| n12_s50_e30 | 2 | horseshoe, draw bank | 4000 | no | 1694 | 1.01 | 544 | -3.35 | 8 |
| n12_s50_e30 | 2 | group LASSO prior, draw bank | 4000 | no | 1423 | 1.03 | 146 | 5.51 | 8 |
| n12_s50_e30 | 3 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.23 | 14 | -4.02 | n/a |
| n12_s50_e30 | 3 | group LASSO prior, direct (Gibbs) | 16000 | no | 0 | 1.02 | 199 | 6.41 | n/a |
| n12_s50_e30 | 3 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.27 | 13 | -4.13 | n/a |
| n12_s50_e30 | 3 | horseshoe, draw bank | 4000 | no | 2649 | 1.02 | 301 | -3.53 | 8 |
| n12_s50_e30 | 3 | group LASSO prior, draw bank | 4000 | no | 2320 | 1.12 | 24 | 5.80 | 8 |
| n40_s50_e30 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.03 | 218 | -2.82 | n/a |
| n40_s50_e30 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.01 | 1091 | 5.02 | n/a |
| n40_s50_e30 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.03 | 203 | -2.82 | n/a |
| n40_s50_e30 | 0 | horseshoe, draw bank | 4000 | no | 131 | 1.01 | 1523 | -2.80 | 0 |
| n40_s50_e30 | 0 | group LASSO prior, draw bank | 4000 | no | 109 | 1.01 | 810 | 5.00 | 0 |
| n40_s50_e30 | 1 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.02 | 195 | -2.97 | n/a |
| n40_s50_e30 | 1 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.00 | 1204 | 5.10 | n/a |
| n40_s50_e30 | 1 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.02 | 252 | -2.96 | n/a |
| n40_s50_e30 | 1 | horseshoe, draw bank | 4000 | no | 295 | 1.01 | 1433 | -2.99 | 0 |
| n40_s50_e30 | 1 | group LASSO prior, draw bank | 4000 | no | 187 | 1.01 | 852 | 5.14 | 0 |
| n300_s50_e30 | 0 | horseshoe, direct (Gibbs) | 16000 | no | 0 | 1.02 | 354 | -3.04 | n/a |
| n300_s50_e30 | 0 | group LASSO prior, direct (Gibbs) | 16000 | yes | 0 | 1.00 | 1346 | 5.15 | n/a |
| n300_s50_e30 | 0 | horseshoe, direct, held as the bank | 16000 | no | 0 | 1.03 | 281 | -3.03 | n/a |
<!-- samplers:end -->

## 6. The group LASSO as a catalog optimizer (issue #368)

`postre lasso --exact` chooses the penalty by cross-validation; `mantra fit --optimizer
group-lasso` at that penalty is then compared with the path's own solution. A penalty with no fit
on a training fold is counted.

Where "objective less the path's" is not zero the two are at the same coefficients and another
conditional mode of one subject (issue #392): the path's fit carries its modes from the fit it
started at, the catalog fit searches from the prior mean. The catalog fit is then a stationary
point of the objective a cold evaluation gives, which is the higher one in all four cases.

<!-- lasso:start -->
| cell | replicate | lambda | path penalties with no fit | converged | objective | likelihood | path's | penalty | path's | largest coefficient difference | KKT residual | same groups | uncertainty refused | objective less the path's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n12_s00 | 0 | 28.447 | 25 | yes | `lasso(LaplaceContinuous)` | 157.1945 | 157.1945 | 0.0000 | 0.0000 | 0.0e+00 | 4.6e-05 | yes | yes | -6.2e-07 |
| n12_s00 | 1 | 20.940 | 27 | yes | `lasso(LaplaceContinuous)` | 127.5291 | 127.5291 | 0.0000 | 0.0000 | 0.0e+00 | 1.5e-05 | yes | yes | +1.7e-07 |
| n12_s00 | 2 | 26.589 | 26 | yes | `lasso(LaplaceContinuous)` | 154.0380 | 154.0380 | 0.0000 | 0.0000 | 0.0e+00 | 1.3e-05 | yes | yes | +2.6e-07 |
| n12_s00 | 3 | 27.799 | 23 | yes | `lasso(LaplaceContinuous)` | 155.7076 | 155.7076 | 0.0000 | 0.0000 | 0.0e+00 | 1.0e-05 | yes | yes | +2.0e-07 |
| n12_s00 | 4 | 21.287 | 26 | yes | `lasso(LaplaceContinuous)` | 156.6192 | 156.6192 | 0.0000 | 0.0000 | 0.0e+00 | 9.8e-06 | yes | yes | +1.7e-07 |
| n12_s00 | 5 | 36.420 | 27 | yes | `lasso(LaplaceContinuous)` | 144.5578 | 144.5578 | 0.0000 | 0.0000 | 0.0e+00 | 2.6e-06 | yes | yes | -4.4e-07 |
| n40_s00 | 0 | 42.255 | 0 | yes | `lasso(LaplaceContinuous)` | 551.2799 | 551.2799 | 0.0000 | 0.0000 | 0.0e+00 | 1.1e-04 | yes | yes | +2.4e-07 |
| n40_s00 | 1 | 62.222 | 0 | yes | `lasso(LaplaceContinuous)` | 495.6507 | 495.6507 | 0.0000 | 0.0000 | 0.0e+00 | 7.2e-09 | yes | yes | +1.8e-07 |
| n40_s00 | 2 | 62.088 | 0 | yes | `lasso(LaplaceContinuous)` | 524.0264 | 524.0264 | 0.0000 | 0.0000 | 0.0e+00 | 1.3e-05 | yes | yes | +2.1e-07 |
| n12_s10 | 0 | 25.948 | 25 | yes | `lasso(LaplaceContinuous)` | 146.0392 | 146.0392 | 0.0000 | 0.0000 | 0.0e+00 | 1.5e-05 | yes | yes | -2.6e-07 |
| n12_s10 | 1 | 18.567 | 27 | yes | `lasso(LaplaceContinuous)` | 148.6605 | 148.6605 | 0.0000 | 0.0000 | 0.0e+00 | 1.5e-05 | yes | yes | +7.5e-07 |
| n12_s10 | 2 | 22.768 | 27 | yes | `lasso(LaplaceContinuous)` | 72.5877 | 72.5877 | 0.0000 | 0.0000 | 0.0e+00 | 4.0e-05 | yes | yes | +8.7e-08 |
| n12_s10 | 3 | 18.548 | 28 | yes | `lasso(LaplaceContinuous)` | 115.2981 | 115.2981 | 0.0000 | 0.0000 | 0.0e+00 | 1.6e-05 | yes | yes | +3.7e-07 |
| n12_s10 | 4 | 22.018 | 25 | yes | `lasso(LaplaceContinuous)` | 153.6740 | 153.6740 | 0.0000 | 0.0000 | 2.1e-08 | 6.1e-04 | no | yes | -1.1e-08 |
| n40_s10 | 0 | 26.136 | 0 | yes | `lasso(LaplaceContinuous)` | 447.0148 | 447.0148 | 41.8775 | 41.8775 | 1.0e-06 | 1.7e-04 | yes | yes | -9.5e-08 |
| n40_s10 | 1 | 25.931 | 0 | yes | `lasso(LaplaceContinuous)` | 377.7972 | 377.7972 | 40.0401 | 40.0401 | 2.5e-07 | 7.1e-05 | yes | yes | -1.7e-07 |
| n40_s10 | 2 | 20.716 | 0 | yes | `lasso(LaplaceContinuous)` | 322.8217 | 322.8217 | 43.5181 | 43.5181 | 2.2e-07 | 1.3e-04 | yes | yes | -2.9e-07 |
| n12_s50 | 0 | 21.518 | 29 | yes | `lasso(LaplaceContinuous)` | -57.7035 | -57.7035 | 0.0000 | 0.0000 | 0.0e+00 | 5.3e-05 | yes | yes | +5.3e-07 |
| n12_s50 | 1 | 10.905 | 28 | yes | `lasso(LaplaceContinuous)` | 97.2847 | 97.2847 | 0.0000 | 0.0000 | 0.0e+00 | 1.0e-05 | yes | yes | +1.7e-06 |
| n12_s50 | 2 | 15.709 | 24 | yes | `lasso(LaplaceContinuous)` | 139.5838 | 108.4562 | 8.4834 | 8.4834 | 2.9e-11 | 4.2e-05 | yes | yes | +3.1e+01 |
| n12_s50 | 3 | 15.528 | 28 | yes | `lasso(LaplaceContinuous)` | 29.1056 | 29.1056 | 0.0000 | 0.0000 | 0.0e+00 | 2.2e-05 | yes | yes | +8.6e-07 |
| n12_s50 | 4 | 30.449 | 16 | yes | `lasso(LaplaceContinuous)` | 236.5213 | 236.5213 | 0.0000 | 0.0000 | 0.0e+00 | 2.2e-05 | yes | yes | +7.1e-08 |
| n12_s50 | 5 | 31.317 | 22 | yes | `lasso(LaplaceContinuous)` | 147.8506 | 128.7717 | 0.0000 | 0.0000 | 0.0e+00 | 4.6e-04 | yes | yes | +1.9e+01 |
| n40_s50 | 0 | 34.867 | 24 | yes | `lasso(LaplaceContinuous)` | 485.7914 | 485.7914 | 0.0000 | 0.0000 | 0.0e+00 | 1.7e-05 | yes | yes | +1.2e-06 |
| n40_s50 | 1 | 14.467 | 25 | yes | `lasso(LaplaceContinuous)` | 168.4976 | 134.5613 | 8.6868 | 8.6847 | 6.7e-05 | 4.2e-04 | yes | yes | +3.4e+01 |
| n12_s70 | 0 | 17.819 | 26 | yes | `lasso(LaplaceContinuous)` | 123.1616 | 123.1616 | 0.0000 | 0.0000 | 0.0e+00 | 4.0e-06 | yes | yes | -1.4e-06 |
| n12_s70 | 4 | 18.305 | 28 | yes | `lasso(LaplaceContinuous)` | -7.7184 | -7.7184 | 0.0000 | 0.0000 | 0.0e+00 | 1.5e-05 | yes | yes | +1.7e-06 |
| n12_s70 | 5 | 17.134 | 27 | yes | `lasso(LaplaceContinuous)` | 159.6711 | 159.6711 | 0.0000 | 0.0000 | 0.0e+00 | 3.6e-05 | yes | yes | +1.4e-06 |
| n40_s70 | 2 | 25.748 | 29 | yes | `lasso(LaplaceContinuous)` | -262.2515 | -270.6831 | 0.0008 | 0.0000 | 2.9e-05 | 6.9e-04 | no | yes | +8.4e+00 |
| n12_s50_e30 | 0 | 32.490 | 24 | yes | `lasso(LaplaceContinuous)` | 126.5022 | 126.5022 | 0.0000 | 0.0000 | 0.0e+00 | 4.5e-06 | yes | yes | +1.4e-07 |
| n12_s50_e30 | 1 | 22.978 | 21 | yes | `lasso(LaplaceContinuous)` | 163.6603 | 163.6603 | 2.5173 | 2.5173 | 8.2e-08 | 1.1e-06 | yes | yes | +9.4e-08 |
| n12_s50_e30 | 2 | 22.185 | 17 | yes | `lasso(LaplaceContinuous)` | 180.6767 | 180.6767 | 0.0000 | 0.0000 | 0.0e+00 | 1.2e-05 | yes | yes | +4.0e-07 |
| n12_s50_e30 | 3 | 21.415 | 27 | yes | `lasso(LaplaceContinuous)` | 147.5775 | 147.5775 | 0.0000 | 0.0000 | 0.0e+00 | 2.0e-05 | yes | yes | +1.4e-07 |
| n40_s50_e30 | 0 | 42.187 | 0 | yes | `lasso(LaplaceContinuous)` | 606.0630 | 606.0630 | 0.0000 | 0.0000 | 0.0e+00 | 1.4e-05 | yes | yes | -1.7e-07 |
| n40_s50_e30 | 1 | 51.660 | 0 | yes | `lasso(LaplaceContinuous)` | 503.4012 | 503.4012 | 0.0000 | 0.0000 | 0.0e+00 | 3.3e-05 | yes | yes | -1.0e-07 |
<!-- lasso:end -->

## 7. Calibration of the samplers

Simulation-based calibration on a one-compartment model with two coefficient groups: prior draws
from `ShrinkagePrior::draw`, rank statistics of every population coordinate and hyperparameter,
and a control arm whose prior is deliberately wrong (the global scale a tenth of the declared
one), which the same test must catch.

<!-- sbc:start -->
| arm | prior | sampler | ranked | unqualified | divergences | failed transitions or proposals | quantities outside the band |
|---|---|---|---|---|---|---|---|
| rhs_nuts | rhs | rhs | 195 of 200 | 175 | 539 | 7252 | none |
| rhs_gibbs | rhs | rhs | 197 of 200 | 26 | 0 | 0 | none |
| bgl_nuts | bgl | bgl | 200 of 200 | 73 | 829 | 0 | none |
| bgl_gibbs | bgl | bgl | 200 of 200 | 1 | 0 | 0 | none |
| control | rhs | rhs | 200 of 200 | 95 | 0 | 0 | `B_CL_X1`, `B_V_X1`, `ln_tau`, `ln_lambda[CL~X23]` |

![Calibration, rhs](assets/sbc_rhs.png)

![Calibration, bgl](assets/sbc_bgl.png)
<!-- sbc:end -->

## 8. Against Stan

`just on-demand covariates-bayesian-stan` (`reports/stan.json`). The question was whether the
12-subject dense cells' posteriors, which disagree with the published study, are what the model and
prior define. Three datasets of the 12-subject, 50% cell are regenerated from the study's seeds, and
three more with the same relationships and signs but the sizes dealt so that every parameter has
every size. Each is sampled under the exported prior and again with an inverse-gamma on each
between-subject variance (mode 0.1, three degrees of freedom) in place of the flat factor:

- by Stan, from the same model and prior written by hand (`fixtures/horseshoe.stan`), four chains
  of 1000 after 1000 at `adapt_delta` 0.99, two started at the covariate-free fit and two at the
  generating values. From Stan's default random starts every chain stayed where it began, with 70%
  to 100% of its transitions divergent; those runs are not reported;
- by MANTRA's Metropolis-within-Gibbs sampler from each of the same two starts (four chains of 8000
  after 4000);
- on the first dataset under the exported prior, by MANTRA's NUTS from each start (about 13 minutes
  a fit, which is why it is one dataset).

MANTRA's samples were made by the binary the recorded run used and kept under `target/`; the
run that wrote this report read them and ran Stan. A coefficient is selected when its 95% interval excludes zero. No MANTRA arm meets the declared
qualification rule (R-hat up to 1.11), as in the recorded grid; the agreement below is what the
unqualified chains are worth.

<!-- stan:start -->
CmdStan 2.36 through cmdstanpy 1.2.5.

| design | dataset | prior on the variances | Stan: mean of the size-1 effects | Gibbs, from the base fit / from the truth | NUTS, from the base fit / from the truth | selected, Stan / Gibbs | clearance variance, Stan / Gibbs | largest difference over the 40 coefficients, in Stan's posterior SDs | Stan divergences, largest R-hat |
|---|---|---|---|---|---|---|---|---|---|
| as the study generates | 0 | as exported: variances flat | 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0 / 0 of 5 | 10.49 / 10.29 | 0.19 | 0, 1.010 |
| as the study generates | 0 | inverse-gamma on each variance | 0.37 | 0.55 / 0.54 | not run | 0 / 0 of 5 | 3.17 / 2.16 | 0.42 | 1, 1.025 |
| as the study generates | 1 | as exported: variances flat | 0.02 | 0.02 / 0.02 | not run | 0 / 0 of 5 | 8.83 / 9.37 | 0.12 | 0, 1.008 |
| as the study generates | 1 | inverse-gamma on each variance | 0.34 | 0.42 / 0.42 | not run | 0 / 0 of 5 | 2.45 / 2.13 | 0.20 | 0, 1.020 |
| as the study generates | 2 | as exported: variances flat | 0.10 | 0.10 / 0.11 | not run | 0 / 0 of 5 | 4.68 / 4.67 | 0.12 | 0, 1.010 |
| as the study generates | 2 | inverse-gamma on each variance | 0.36 | 0.38 / 0.38 | not run | 0 / 0 of 5 | 0.71 / 0.65 | 0.11 | 0, 1.003 |
| sizes balanced over parameters | 0 | as exported: variances flat | 0.64 | 0.64 / 0.64 | not run | 1 / 1 of 5 | 2.76 / 2.70 | 0.09 | 2, 1.012 |
| sizes balanced over parameters | 0 | inverse-gamma on each variance | 0.89 | 0.89 / 0.89 | not run | 3 / 3 of 5 | 0.34 / 0.36 | 0.09 | 5, 1.002 |
| sizes balanced over parameters | 1 | as exported: variances flat | 0.42 | 0.42 / 0.43 | not run | 0 / 0 of 5 | 1.35 / 1.51 | 0.08 | 0, 1.008 |
| sizes balanced over parameters | 1 | inverse-gamma on each variance | 0.61 | 0.62 / 0.62 | not run | 3 / 3 of 5 | 0.23 / 0.22 | 0.09 | 0, 1.004 |
| sizes balanced over parameters | 2 | as exported: variances flat | 0.53 | 0.54 / 0.54 | not run | 1 / 1 of 5 | 0.72 / 0.72 | 0.06 | 0, 1.015 |
| sizes balanced over parameters | 2 | inverse-gamma on each variance | 0.68 | 0.69 / 0.69 | not run | 3 / 3 of 5 | 0.24 / 0.23 | 0.13 | 1, 1.004 |

![Stan against MANTRA](assets/stan.png)
<!-- stan:end -->

<!-- evidence-tier: full -->
