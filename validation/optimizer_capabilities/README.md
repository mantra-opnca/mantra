# What each optimizer takes

Issue #308. Every optimizer and stage of the catalog is run for a few iterations on one small plan
per model feature. A cell is `runs`, or `refused` with the text the user gets. Running is not
evidence that the estimate is right: the tests listed below hold the results.

`crates/mantra-fit/tests/capability_matrix.rs` writes `reports/matrix.json` and fails when it
differs from what the code does (`just check-heavy`; `MANTRA_UPDATE_GOLDEN=1` rewrites it). Its
columns are `OptimizerKind::ALL`, and its rows are held to exhaustive matches over the latent
structures and likelihood families, so a new optimizer, structure or family does not compile
without a row or column. It also fails on a refusal that gives no reason ("not yet", "first
release", "not shown" and the like).

## The matrix

Each stage in the third table has an objective of its own (`docs/fit-pipeline.md`): two that run
the same feature do not estimate the same quantity.

<!-- matrix:start -->
<!-- matrix:end -->

## Why each refused cell is refused

<!-- refusals:start -->
<!-- refusals:end -->

## What holds the results

| Rows | Evidence |
| --- | --- |
| Occasion, group and combined effects, marginal optimizers | `validation/structured_optimizers`: every optimizer that runs reaches `rtr`'s objective |
| Occasion effects, EM stages and importance sampling | `tests/occasion_em_stages.rs`: a normal marginal density written out |
| Lumped occasion effects | the same file: equal to the occasion form step by step, and the sampler's target against an RK4 solution |
| Likelihood families and censored records | `tests/draw_m_step_families.rs` (SAEM and importance-sampling EM recover the estimate of a quadrature), `tests/record_family_consumers.rs` (the two-stage, variational, posterior and NPAG stages against each family's density), `validation/likelihood_library` (marginal optimizers) |
| Hidden Markov likelihood | `tests/hidden_markov_em.rs`: evaluation and one two-stage step; recovery by an EM stage is not shown |
| `time_to_event` | `tests/time_to_event_stages.rs` |
| Population mixture | `validation/population_mixture`, `tests/mixture_em_stages.rs` for the EM stages (a sum of normal densities written out), `tests/importance_mixture.rs` for the evaluation |
| FREM | `validation/frem`, `tests/frem_fit.rs`, `tests/frem_categorical_fit.rs` |
| Model-triggered events | `validation/model_events`, `tests/model_event_stages.rs` |
| Omega read in an expression | `tests/omega_sigma_recovery.rs`; the refusals in `tests/iterative_two_stage.rs` |

Test files are under `crates/mantra-fit/`.
