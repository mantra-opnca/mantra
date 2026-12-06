# Preregistration: FREM association geometry and observed-data information (issue #213)

`protocol.json` holds every value below and its `frozen_digest`. The held-out runner
(`frem_geometry_evidence.py --mode full --phase held_out`) refuses to run unless the protocol's
status is `frozen` and that digest is the protocol's own, and the renderer refuses to write the
outcome unless the report was computed under the same digest at a clean tree. A change after
freezing is an amendment in `protocol.json` with its date and reason and a new digest, never an
edit.

**Status: frozen 2026-12-05** from the development pilot (`reports/pilot.json`, computed at
`ea26bbf730` on a clean tree; 20 replicates of 100 subjects per cell on the development seed),
before any held-out replicate was generated.

## What the pilot settled

Everything below was decided on development seeds, and is why the values in `protocol.json` are
what they are.

- **The sparse design.** A first sparse design of two samples per subject has as many records as
  random effects: the residual scale collapsed to zero in about half of its fits. The gated sparse
  design has three samples, and the two-sample design is kept as the `saturated` stress cell. A
  one-sample cell, in which no fit converged, was dropped.
- **The oracle's quadrature.** Sixteen nodes per effect, with the error read against thirty-two.
  In the `noisy` cell sixteen nodes moved the information by 5% of its scale, so that cell uses
  thirty-two against sixty-four. Stretching the rule's scale was tried and made the information
  worse at every node count.
- **Louis' identity on a FREM plan.** With the whitened effects held as the latent vector, an
  Omega coordinate acts through every record and its entries had no digits (an entry of 2214
  estimated as -392 with a standard error of 1750). Production now holds the effects themselves
  (`docs/saem.md`, section 4). At the production default of four chains of 500 draws the estimate
  sat outside its own reported error in places, so the study runs that setting and a longer one
  and reads the decision on the longer one.
- **What is gated.** A gate on the fitted association against the gain realized on fresh subjects
  was considered and made a reported quantity instead: the gap is in-sample optimism, which the
  fraction explained that `frem report` already states shares.
- **Size and cost.** 200 held-out replicates per cell (the owner's choice among 100, 200 and 300),
  five of them with the Louis estimates, within two hours of wall time.

## Questions

1. Do the association summaries (`A(S)`, `A(T | S)`, the canonical correlations) of a fitted
   baseline FREM earn a section of `frem report`? That needs them to be computed correctly, to be
   the same for the same model in other coordinates, and to come with intervals that cover.
2. Does a FREM fit need an observed-data information beyond the observed Hessian of its
   `LaplaceContinuous` objective? That needs the Laplace-based standard errors or intervals to
   depart from those of the exact marginal likelihood somewhere, and an alternative that works.

Neither question is about replacing the estimator, selecting covariates, clinical thresholds or
causal claims.

## Design

One nonlinear model: one-compartment oral, log-normal clearance and volume, known absorption
rate, proportional error. Two covariates in every cell: log weight at 70 kg and age at 40 years.
Each cell is a response design, a joint covariance, a covariate mask and a residual standard
deviation; the joint covariance is held fixed while the response design changes.

- **Designs.** `rich`: 0.5, 1, 2, 4, 8, 12, 24 h. `sparse`: 1, 6, 24 h. `saturated`: 2, 12 h, as
  many records as random effects, where the residual scale and the covariance are not separately
  identified (a stress case).
- **Joint covariances.** `moderate`: age explains little alone and much given weight.
  `redundant`: weight and age correlated 0.85 with each other.
- **Masks.** None, or `fixed`: weight missing for subject index 4 mod 5, age for index 0, 1, 2 mod
  10. A mask is by subject index and depends on no parameter and no value.
- **Residual standard deviation.** 0.15, or 0.5 in the `noisy` cell (more shrinkage at the same
  sampling).

Splits: the pilot and the smoke tier use the development seed, the held-out phase its own; a
replicate's stream is keyed by the split's seed, the cell's position and the replicate.

## What is computed

Per replicate: `mantra frem construct`, `mantra fit` (default `Rtr`, the protocol's iteration
cap), then `crates/mantra-frem/examples/frem_geometry.rs` at the estimates and at the truth. The
example and what each quantity is are described in `README.md`, section 4. The production Louis
information is computed on the first replicates of each cell (`louis_replicates`), under each
declared setting.

## Outcomes

Every outcome is over **every planned replicate** of its cell. A construction, fit or audit that
fails is a status; a fit that did not converge, and an information matrix with no Cholesky factor,
give no interval and count as a miss.

- Primary, question 1: the coverage of the 95% delta-method interval of each of `A(WT)`, `A(AGE)`,
  `A(WT+AGE)`, `A(AGE | WT)` and `A(WT | AGE)`, from the fit's observed Laplace Hessian, on the
  declared scale.
- Primary, question 2: the median over replicates of the Laplace standard error over the exact
  one, for the association summaries, the pair's conditional coefficients and remaining variances,
  and the structural and residual chart coordinates; and the coverage of the Laplace and exact
  intervals of the first two groups.
- Secondary, reported and never gated: bias and spread of every estimand; the Laplace objective
  and estimate against the exact likelihood's (objective difference, one Newton step in exact
  standard errors); the cell's expected information from the exact score; the fitted association
  against the log predictive density gain realized on fresh subjects; marginal summaries against
  the pair; the variants of section 9 of the page that are not the same model; the Louis estimate's
  error, diagnostics and cost per setting; the quadrature's node-doubling error; run time.

## Decision rule

Read on the held-out phase, over the cells not marked `stress`.

**Association section in `frem report`: `go`** only if all three hold, otherwise `no_go`:

- **G1.** In every replicate, the summaries computed through `mantra-frem`'s conditioning are
  within `oracle_agreement` of the oracle's.
- **G2.** Each same-model variant (other recorded units; other transform references) whose two
  fits converged moves no `A` by more than `invariance_nats`, at least one such variant is read,
  and none fails to fit.
- **G3.** Every primary association interval's coverage of planned replicates is inside
  `coverage_band`.

**An observed-data information beyond the Laplace Hessian:**

- **I1 (need).** For some quantity in some cell, the median standard-error ratio is outside
  `standard_error_ratio_band`, or the Laplace interval's coverage is outside `coverage_band` while
  the exact one's is inside.
- **I2 (feasible).** Under the setting named `interval_setting`, every requested Louis estimate
  succeeded and, in every cell, at least `louis_share_within_t` of the entries are inside their own
  95% Student's t interval about the exact information.

`go` if I1 and I2; `needed_not_feasible` if I1 alone; `not_needed` otherwise. A `not_needed` is a
finding about the cells tested, not a claim that the Laplace Hessian is adequate everywhere.

## Numerical-error and cost limits

- The oracle's quadrature: no subject refused at a converged fit, and doubling the nodes moves the
  information by at most `integration_information` of its largest entry. The page's renderer fails
  otherwise.
- Cost: the held-out phase is planned within the wall time stated in `protocol.json`
  (`cost_limit_wall_hours`); a run that exceeds it is reported as such and is not rerun at a
  smaller size.
