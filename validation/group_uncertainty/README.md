# Group-hub (issue #81 axis 1) parameter uncertainty

Closes the gap phase 4b-ii-G's own completion note flagged as not yet built: parameter
uncertainty reporting for a model with a group-level random-effect block. Before this round,
`mantra fit-group` could not estimate uncertainty at all, and no expected-information machinery
existed for the group hub (RQ3's own module-design question).

## What this round built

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
- `mantra fit-group` now estimates uncertainty by default (the same `--uncertainty-request`/
  `--uncertainty-draws`/`--uncertainty-d-ofv`/`--no-uncertainty` flags `mantra fit`/
  `mantra fit-occasion` have), and gained `--bundle`/`--overwrite` run-bundle writing.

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
group-hub fixture (`CL_i = CL * exp(eta_CL + kappa_SITE)`, truth `CL 5, V 20, omega^2 0.04,
sigma_group^2 0.09, SIGMA_ADD 0.3`), 16 groups x 4 subjects, held fixed across replicates. 200
independent replicate cohorts are simulated at the truth with fresh `N(0, omega^2)`/
`N(0, sigma_group^2)` latent draws and fresh `N(0, SIGMA_ADD^2)` observation noise per replicate
(`KeyedRng`, seeded and reproducible), each refit from the same perturbed start (`CL 3, V 20,
omega^2 0.16, sigma_group^2 0.25, SIGMA_ADD 0.6`). Every replicate's outcome — converged,
non-converged, or errored — is counted and reported; none are silently dropped. The empirical
covariance of the converged replicates' fitted natural values is compared against the analytic
covariance `GroupMetricField` computes once at the truth on the shared design, pushed to the
natural scale by the same first-order Jacobian delta method the production report uses.

**Result (200 replicates, seed 20260926): 199 converged, 1 non-converged, 0 errored.**

| parameter | analytic SD | empirical SD | empirical / analytic |
|---|--:|--:|--:|
| `V` | 0.176 | 0.183 | 1.04 |
| `omega_variance` | 0.0125 | 0.0143 | 1.15 |
| `sigma_group_variance` | 0.0372 | 0.0380 | 1.02 |
| `SIGMA_ADD` | 0.0187 | 0.0190 | 1.01 |

`V`, `omega_variance`, `sigma_group_variance`, and `SIGMA_ADD` all calibrate close to 1
(empirical/analytic SD ratio 1.01–1.15) — a tighter result than axis 2's own 0.89–1.06 band for a
comparable design, though on a single-seed run rather than a repeated-seed sweep.

**`CL`'s empirical/analytic SD ratio is 4.12** — the same documented phenomenon
`validation/iov_uncertainty/README.md` reports for `CL` at ratio ~5 one tier up (a fixed effect
under a lognormal-multiplicative random effect, information evaluated at `latent = 0` per
`group_fixed_information_at_zero`'s own declared approximation), now compounded by a *second*
variance-component tier (`Sigma_group`, on top of `Omega`) contributing real finite-sample
averaging noise to the fixed-effect estimate that a Gauss-Newton sensitivity evaluated at the
population-typical individual does not capture. Left as a known, reported limitation of the shared
`..._at_zero` fixed-block convention (not new to this round, not specific to the group-hub path),
not attempted here — the same posture `validation/iov_uncertainty/README.md` already takes.

## Reproducing

```sh
just group-uncertainty-full
```

Regenerates `reports/group_uncertainty_monte_carlo.json` (the full replicate-by-replicate record
and per-parameter SD comparison), and the checked-in schema fixtures
`fixtures/group.uncertainty-request.json`/`reports/group_uncertainty_round_trip.json`.
