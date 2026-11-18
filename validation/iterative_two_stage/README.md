# The iterative two-stage recovery stage (issue #307)

`IterativeTwoStageGaussian` (optimizer `iterative-two-stage`, `docs/iterative-two-stage.md`) is an
EM iteration: each E-step is a complete production `LaplaceContinuous` evaluation read as a
Gaussian at each subject's conditional mode, and the M-step is the shared one that SAEM (#54) and
importance-sampling EM (#304) are to call unchanged (`mantra-fit`'s `expectation_maximization/`):
Omega in closed form through its factor, the mu-referenced population parameters (and their
time-invariant covariate coefficients) by GLS in the whitened basis, and the declared
`ConditionalGaussianMomentSurrogate` for everything else. It is a recovery stage: its result is an
initializer for a `LaplaceContinuous` stage, never a final estimate, and carries no uncertainty.

`just iterative-two-stage` (run by `just validation`) writes `reports/evidence.json` from the
release example `iterative_two_stage_evidence` and the figure; the tables below are rendered from
the report by `render_iterative_two_stage.py`, which fails when a bound stated here no longer holds.

![The stage against the reference EM and ECM, and its LaplaceContinuous trace](assets/iterative_two_stage.png)

## Against independent EM

On a linear Gaussian model (`y = A_i + B_i t + e`, a dense Omega over the two effects, 40
simulated subjects) the E-step is exact, the Laplace value is the exact marginal likelihood and the
surrogate is the exact EM objective, so the stage, with its conditional maximization run to
convergence, must be EM. `mantra-reference`'s `em.rs` writes EM from its textbook closed forms,
with its own linear algebra and no production code; with a time-invariant covariate on `A`
(`A_i = A + BETA X + ETA_A`), whose coefficient the stage regresses as part of the mu, the
reference is the same ECM (the GLS of the posterior means at the current Omega, then Omega and
sigma). Each of the first six iterates is compared; the fixed point's exact marginal score is
scaled by each coordinate's own scale (a mean by its effect's standard deviation, an Omega cell by
`sqrt(w_ii w_jj)`, sigma^2 by itself). The bounds the renderer holds are `1e-8` on the sequence and
`1e-4` on the score.

<!-- oracles:start -->
| case | reference | iterates compared | largest relative difference | fixed point | regressed coefficients | largest marginal score (scaled) | Laplace minus exact (nats) |
|---|---|---:|---:|---|---|---:|---:|
| `linear_gaussian` | EM | 6 | 5.6e-10 | `laplace_resolved` after 15 | - | 1.8e-05 | 5.3e-12 |
| `linear_gaussian_with_covariate` | ECM (GLS of the posterior means at the current Omega, then Omega and sigma^2) | 6 | 6.9e-10 | `laplace_resolved` after 15 | `BETA` | 1.8e-05 | 4.0e-12 |
<!-- oracles:end -->

`crates/mantra-fit/tests/iterative_two_stage.rs` holds the same cases and fails under removing
either spread term (the E-step covariance in the Omega moments, or `1/2 tr(C A)` in the
surrogate), checks the structured M-step (block-diagonal, `same` replicas beside effects that are
not mu-referenced) by the complete-data likelihood's own stationarity under finite differences,
refuses every unsupported feature by name, names a failed subject and keeps it in the denominator,
leaves a time-varying covariate's coefficient to the surrogate with its reason, and holds the
stage bitwise identical at 1, 2, 4 and 8 threads.

## The hand-over into Laplace

Each case runs the stage (50 iterations at most, its default policy) and then a Laplace stage
(`rtr`, 200 iterations at most) from the transferred values, once starting its mode searches from
the stage's latent seed and once with the seed discarded, beside a direct Laplace fit from the
same start. Evaluations are population-objective evaluations of the Laplace stage.

<!-- handover:start -->
| fixture and start | stage stop | stage end above the Laplace fit (nats) | Laplace from the seed: iterations (evaluations) | Laplace after the stage, seed discarded | direct Laplace | seeded minus direct objective (nats) |
|---|---|---:|---:|---:|---:|---:|
| oral_combined, CL x1.5, V x0.8 | `budget` after 50 | 0.154 | 18 (51) | 18 (51) | 33 (86) | 8.6e-09 |
| basic one-compartment, declared start | `laplace_increase` after 6 | 0.002 | 2 (3) | 2 (3) | 7 (8) | 2.0e-08 |
<!-- handover:end -->

The stage moves the population values most of the way, but its fixed point is not the Laplace
optimum (the M-step's surrogate drops the log-determinant's implicit term), and EM's linear rate
can leave it short of its own fixed point within the budget. From the far start the Laplace stage
that follows needs fewer iterations than a direct fit. Starting its searches from the seed changes
nothing here: every mode search runs to its own convergence either way, and these modes are cheap
to find from the prior mean. Whether the stage improves recovery from poor starts is the
preregistered ablation's question (`validation/first_order_recovery`, amendment 1).
