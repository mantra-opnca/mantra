# Group-hub (issue #81 axis 1) parameter uncertainty

Parameter uncertainty reporting for a model with a group-level random-effect block (the gap phase
4b-ii-G's completion note named): `mantra fit` on a group-level plan estimates uncertainty from a
dedicated expected-information module for the group hub (RQ3's module-design question).

## What was built

- `mantra_information::group_information` (phase 4b-ii-D-ii) — a new expected-information module,
  the group-hub sibling of `occasion_information.rs`, answering RQ3's module-design question
  (**a dedicated module**, not a generalization of `occasion_information.rs`). The linearization
  unit is one *group*'s whole joint `[kappa_g; eta_1; ...; eta_m]` conditional mode rather than one
  subject's, since a group's `kappa_g` couples several member subjects jointly — unlike occasion's
  Pi block, which nests *within* one subject. `Sigma_latent` for one group is
  `blockdiag(Sigma_group, Omega, ..., Omega)`: one shared *outer* `Sigma_group` block (`kappa_g`
  occurs once per group, not once per member) and one repeated `Omega` block per member; the only
  source of cross-member coupling in `V` is `Sigma_group`.
- `GroupMetricField`/`estimate_group_parameter_uncertainty`
  (`crates/mantra-fit/src/geometric_uncertainty_group.rs`/`group_uncertainty.rs`, phase
  4b-ii-D-iii) — the group-hub sibling of `OccasionMetricField`/
  `estimate_occasion_parameter_uncertainty`, on the chart `[fixed_log; omega_log_cholesky;
  sigma_group_log_cholesky; residual_log]` — already exactly what the general `JointCoordinates`
  flattening produces for a group-only plan, so no new coordinate plumbing was needed.
- `mantra fit-group` (since issue #185, `mantra fit` on a group-level plan) estimates uncertainty
  by default (the same `--uncertainty-request`/`--uncertainty-draws`/`--uncertainty-d-ofv`/
  `--no-uncertainty` flags as every fit), and writes a run bundle with `--bundle`/`--overwrite`.

## Evidence

**Unit-level (every commit):**
`group_information::tests::fixed_omega_blocks_match_the_eta_only_oracle_when_sigma_group_variance_is_negligible`
(an independent-oracle check: as `Sigma_group`'s true variance shrinks toward zero, the group-hub
fixed/Omega blocks converge to what a genuinely group-free sibling model computes on the same
cohort), `sigma_group_information_scales_with_group_size` (a monotonicity check: more subjects per
group carries more `Sigma_group` information), and
`group_uncertainty::tests::round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv` (fits a
group-hub fixture, estimates uncertainty with draws and dOFV enabled, and checks the report
qualifies and a nonzero, symmetric Omega x Sigma_group cross term survives into the reported
metric).

**Independent Monte Carlo cross-check (`just group-uncertainty-full`,
`crates/mantra-fit/examples/group_uncertainty_monte_carlo.rs`):** a one-compartment IV-bolus
group-hub fixture (`CL_i = CL * exp(eta_CL + kappa_SITE)`) on a design held fixed across
replicates. Independent replicate cohorts are simulated at the truth with fresh `N(0, omega^2)`/
`N(0, sigma_group^2)` latent draws and fresh `N(0, SIGMA_ADD^2)` observation noise per replicate
(`KeyedRng`, seeded and reproducible), each refit from the same perturbed start. Every replicate's outcome — converged,
non-converged, or errored — is counted and reported; none are silently dropped. The empirical
covariance of the converged replicates' fitted natural values is compared against the analytic
covariance `GroupMetricField` computes once at the truth on the shared design, pushed to the
natural scale by the same first-order Jacobian delta method the production report uses.

<!-- monte-carlo:start -->
Design: 16 groups x 4 subjects; truth `CL 5, SIGMA_ADD 0.3, V 20, omega_variance 0.04, sigma_group_variance 0.09`; start `CL 3, SIGMA_ADD 0.6, V 20, omega_variance 0.16, sigma_group_variance 0.25`.

**Result (200 replicates, seed 20260926): 200 converged, 0 non-converged, 0 errored.**

| parameter | analytic SD | empirical SD | empirical / analytic |
|---|--:|--:|--:|
| `CL` | 0.408 | 0.408 | 1.00 |
| `V` | 0.176 | 0.183 | 1.04 |
| `omega_variance` | 0.0125 | 0.0143 | 1.15 |
| `sigma_group_variance` | 0.0372 | 0.0384 | 1.03 |
| `SIGMA_ADD` | 0.0187 | 0.0190 | 1.01 |

`CL`, `V`, `omega_variance`, `sigma_group_variance`, `SIGMA_ADD` calibrate close to 1 (empirical/analytic SD ratio 1.00–1.15), on a single-seed run rather than a repeated-seed sweep; the occasion tier's comparators are in [`../iov_uncertainty`](../iov_uncertainty/README.md#evidence).
<!-- monte-carlo:end -->

<!-- cl-ratio:start -->
**`CL`'s empirical/analytic SD ratio is 1.00** (analytic SD 0.408, empirical SD 0.408). Before issue #330 it was 4.11 (analytic SD 0.0991, empirical SD 0.408; `reports/group_uncertainty_monte_carlo_13b10a03.json`).
<!-- cl-ratio:end -->

The analytic fixed block is the linearized marginal law's information at each group's joint
conditional mode, `dmu^T V^-1 dmu` with the `V` the Omega, Sigma_group and residual blocks read
(`GroupExpectedInformationBlocks::fixed_linearized_marginal`, issue #330), and the production
`GroupMetricField` reads the same block. Until issue #330 the report read `J^T R^-1 J` at
`latent = 0` (`group_fixed_information_at_zero`), the information conditional on the random
effects: a fixed effect sharing a random effect's direction (`CL exp(eta + kappa)`) was reported
as if every group's and subject's effect were known, which is the earlier ratio quoted above. The fit's
own metric still reads that block (`FixedEffectMetric`), an optimization device rather than a
reported uncertainty. A bound that reads no MANTRA code holds the new block per tier
(`the_linearized_marginal_fixed_block_is_bounded_by_the_random_effects_variance` and its
siblings: on `CL`'s log chart at most `G / (sigma_group + omega / m)`).

## Reproducing

```sh
just group-uncertainty-full
```

Regenerates `reports/group_uncertainty_monte_carlo.json` (the full replicate-by-replicate record
and per-parameter SD comparison), and the checked-in schema fixtures
`fixtures/group.uncertainty-request.json`/`reports/group_uncertainty_round_trip.json`;
`python3 validation/scripts/render_group_uncertainty.py .` renders the design, the result and the
SD table above from the report.
