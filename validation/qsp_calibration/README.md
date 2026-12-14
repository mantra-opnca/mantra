# QSP calibration across a protocol's experiments (issue #329)

**Status: in progress.** This directory holds the independent oracle of the QSP demonstrator, the
generator of its data and the external Fujita benchmark (on demand). The demonstrator's calibration
study is not recorded yet: both objectives and their gradients against the oracle, recovery of the
generating values, profiles and multistart searches. Nothing here claims them beyond the tests
listed below.

## What is here

| File | Role |
|---|---|
| `oracle.py` | The demonstrator's right-hand side written by hand from its build script (`examples/models/qsp-ligand-receptor-signal/build.sh`), never read from the package, solved by scipy's Radau at rtol 1e-10. It gives trajectories under any condition and bolus schedule, where a record at a dose's time reads the state before the dose, and the proportional-normal negative log likelihood. Nothing in it calls MANTRA. |
| `generate_demonstrator.py` | Writes the demonstrator's `measurements.json` from the oracle at generating values away from the package's (seed 329, 10% proportional error), one row missing and one excluded. |
| `fujita/build.sh`, `fujita/model.json` | MANTRA's transcription of the Fujita et al. (2010) network, written with `mantra model` commands, every value 1.0 (see "An external benchmark"). |

## What is checked now

These tests run with `cargo test -p mantra-qsp` on every commit:

- `tests/compile.rs`: the compiled trajectories under two conditions and across the re-challenge
  dose match the oracle to a relative 1e-6. The example's `events.json` is a fresh compile.
- `tests/trajectories.rs`: `mantra qsp simulate` matches the oracle to a relative 1e-6 for each
  experiment, including the validation experiment and the post-dose segment. Its bytes are the same
  at 1, 2 and 8 threads, and a failed experiment keeps its place with its failure.
- `tests/fit.rs`: `mantra qsp fit` under `DeterministicMechanisticLikelihood` gives the value
  and estimates of `FixedEffectsLikelihood` on the compiled events read back from disk, bit for bit.
  Its ledger reconciles with the total. A calibration experiment that fails at the start leaves the
  total undefined and is named, although the engine's captured partial sum exists. Changing the
  validation experiment's data moves nothing, and the result is the same at 1, 2 and 8 threads.
- `tests/wrc.rs`: `WeightedResidualCost` with weights `1/sigma^2` equals the Gaussian negative
  log likelihood less its constant, to a relative 1e-9 at tight solver tolerances. The
  value-only solve that scores search candidates gives the same cost, to 1e-9 tight and 1e-6 at
  the default tolerances. Its gradient
  matches central differences. Fitted under `relative` weights on the log scale, it recovers the
  eight rate constants within 15% with a qualified covariance, and its two residual parameters are
  reported as not read. From a start the data barely see (`KON` at `1e8`), the trust region's
  first trial stays within `1e3` chart units (it was `1e7` with `J'WJ` alone as its norm) and the
  fit ends at the package start's cost. An optimizer other than its trust region is refused, a failed experiment
  is named, and the result is the same at 1, 2 and 8 threads.
- `tests/search.rs`: a multistart whose box reaches where the model cannot be solved keeps those
  starts as failed candidates, polishes only scored ones and reaches the local fit's optimum,
  under both objectives (the likelihood objective's in `just check-heavy`: the best-scored start
  alone converges to another, higher optimum in that box, so it takes two polish fits). The
  residual cost's search is the same bytes at 1 and 8 threads (also in
  `just stochastic-invariance-smoke`).
- `tests/profile.rs`: `mantra qsp profile` scores the declared objective under its own name,
  never `LaplaceContinuous`. The likelihood objective's profile of `log_KON` is a closed Wilks
  interval about the estimate, with a full-rank observed Hessian. When a second parameter
  multiplies `KACT`, so the data see only their product, `J'WJ` has one null direction,
  `log_KACT - log_SCALE`, and the profile of the scale is flat to both ends of its range, with no
  crossing. A Wilks set on a cost with relative weights, and an evaluand naming another objective,
  are refused by name.
- `tests/view.rs`: `mantra qsp simulate --fit` gives back the fit from its records. The likelihood
  objective's residuals, with the fitted proportional SDs, rebuild the fit's total. The residual
  cost's weighted residuals rebuild its cost. Both agree to a relative 1e-6: the fit's solve
  carries sensitivities, the view's does not. The drawn 90% band lies within 8% of
  `h +/- 1.645 sigma`; the cost's closed-form band is checked on the log scale, and a band under
  `relative` weights is refused. Validation records are labelled held-out protocol predictions.
  Missing and excluded records keep their places. The view is the same bytes at 1 and 8 threads,
  and a fit of other measurements is refused. `mantra-plot`'s `tests/qsp.rs` checks that each
  record state is its own layer; `mantra-plot-render`'s `tests/layout.rs` checks that an error
  bar's legend entry is a whisker.

## An external benchmark: Fujita et al. (2010)

`just on-demand qsp-fujita` (`validation/scripts/qsp_fujita.py`) runs `mantra qsp` on
Fujita_SciSignal2010 from the PEtab benchmark collection. This is an EGF-EGFR-Akt-S6 mass-action
network of nine species and eleven reactions, observed as three scaled totals under six step doses
of EGF (Sci. Signal. 3(132):ra56, doi:10.1126/scisignal.2000810).

The collection's BSD-3-Clause licence covers its own content and refers the model and data to the
publication, so **no file of the collection is committed**. The script fetches them at a pinned
commit, refuses any whose sha256 differs from the pinned digest, and writes MANTRA's protocol,
measurements and nominal package in a temporary directory. What is committed is MANTRA's own
transcription: `fujita/build.sh` writes `fujita/model.json` with `mantra model` commands from the
published reactions, with every value 1.0. The script also holds an oracle, the same network written
by hand in numpy and solved by scipy's Radau at rtol 1e-12.

The benchmark's noise is a known SD per record. Each record is carried as a `WeightedResidualCost`
weight `1/sigma^2` under `known_inverse_variance`, and the cost is compared with a log likelihood
only through the identity `log L = -(C + sum 0.5 ln(2 pi sigma^2))`. The reference value is the log
likelihood AMICI's benchmark tests record at the nominal parameters, an independent CVODES
evaluation.

Every tolerance was written into the script before the first run. Two findings of the first run
decided how the checks are stated, and neither tolerance was changed.

- **The comparison names its solver tolerances.** Under the defaults (`--generic-ode-rtol 1e-8`,
  `--generic-ode-atol 1e-10`), `pS6_tot` deviated from the oracle by 1.04e-5 relative, above the 1e-6
  tolerance. `pS6` is about 1e-5 in the model's units and is observed scaled by about 8e4, so the
  absolute tolerance alone allows that error. As the tolerances tighten the deviation falls to 3e-8
  and then to 7e-10, so the translation is not at fault. The check runs at rtol 1e-10 and atol
  1e-14, and the default run is recorded beside it. `docs/qsp.md` ("Solver tolerances") states the
  rule.
- **The published values are not a local optimum of the benchmark's own objective.** A local fit
  from them raises the log likelihood by about 0.69 nats. It does so along the near-null directions
  of `J'WJ`: `reaction_2_k1` and `reaction_2_k2` together, `init_S6` against `reaction_5_k1`, and
  `init_AKT` against `scaling_pAkt_tot`. The oracle, evaluated at MANTRA's estimates, gives the same
  value, so the gain is real. The check that assumed the nominal values were an optimum is reported
  as not holding. The multistart's criterion is read one-sided, as at least as good as the nominal
  values less 1e-2; that reading was settled after the local fit.

<!-- generated:qsp-fujita:begin -->
Recorded at `d213909341` on 6 experiments, 144 records and 19 estimated parameters; Benchmark-Models-PEtab at `49900951a5`, every file checked against its pinned sha256 and none committed. The declared solver tolerances are `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-14`.

| Check | MANTRA | Reference | Tolerance | Holds |
|---|---:|---:|---:|---|
| Trajectories, largest relative deviation from the oracle | 3.20e-08 | scipy Radau, rtol 1e-12 | 1e-06 | yes |
| Trajectories under the default policy (recorded, not checked) | 1.04e-05 | the same |  |  |
| log L at the nominal values, against AMICI | 53.083767 | 53.083777 | 1e-03 | yes |
| log L at the nominal values, against the oracle | 53.083767 | 53.083767 | 1e-05 | yes |
| log L at the nominal values, default policy (recorded) | 53.083860 | 53.083777 |  |  |
| Local fit from the nominal values: log L | 53.210820 | 53.083767 | gain at most 1e-03 | no |
| The oracle at the local fit's estimates | 53.210820 | 53.210820 |  | confirms |
| Multistart over the collection's box: best log L | 53.205031 | 53.083767 | at least the nominal less 1e-02 | yes |
| Local multistart, starts within 2 decades: best log L | 53.229732 | 53.083767 | at least the nominal less 1e-02 | yes |

**What this shows.** The objective is right: MANTRA's log L at the published values agrees with AMICI's and the oracle's, and a fit started there ends at log L 53.21, the published optimum or just above it. That identifies the objective, not an optimizer that finds its optimum. From starts drawn over the collection's box, 1 of 10 polishes reached the published optimum (start 29). That one is start 29, the start this run's step and gradient settings were chosen from, so it shows the settings work where they were tuned, not that they fit this model from an unknown start. From unknown starts, this optimum is found rarely by every method tried here and in the published benchmarks. In a scratch comparison (#413), a multistart polishing every start under the conventional trust-region step reached it in 2 of 250 polishes (2 of 5 runs of 50); fides from the same starts reached it in 3 of the 58 it could evaluate, against MANTRA's 2 of the same 100. Population searches (GAGE, CMA-ES) did not reach it in 121 polishes. A large multistart with a bound-aware trust-region polish is the established practice, and MANTRA's matches it; no method, here or published, makes a single fit from an unknown start reliable. 6 polishes met the stop test far below it (log L down to -10011, 2 at the start itself): where the observables barely respond to the parameters the predicted decrease is small, and a gradient test cannot tell such a flat region from an optimum. "converged" below is the stop test's verdict, not a claim that the point is an optimum. Within 2 decades of the published values, 9 of 10 polishes reached it. What the search lacks, and a comparison with fides from the same starts, are recorded on #413.

![The local fit's trajectories against the records](assets/fujita_fit.svg)

Each bar is its record's interval under the declared measurement law at the local fit: the prediction plus or minus the record's noise SD from the benchmark's measurement table (a 68% band), so a measurement outside its bar lies more than one SD from the model. At the published values `pEGFR_tot` decays within a few hundred seconds while its records stay raised to 900-1800 s, many of them outside their bars; this is the published model's fit, which AMICI's value and the oracle's both reproduce, not a property of this solve.

The local fit ran under `--generic-ode-rtol 1e-8 --generic-ode-atol 1e-12 --generic-ode-sensitivity-error-control excluded`, as the multistarts' polishes do, and its point was evaluated again under the declared tolerances (log L 53.210873 under the search's). Run under the declared tolerances throughout in an earlier run, under `rtr`'s Riemannian step, the same 1000 iterations ran past 35 minutes and were stopped. It stopped after 278 iterations on `gradient_tolerance` (converged: true), with 0.0073 of cost still predicted by a full step; `J'WJ` at the declared tolerances has numerical rank 15 of 19 (4 numerically zero).

Both multistarts searched under `--generic-ode-rtol 1e-8 --generic-ode-atol 1e-12 --generic-ode-sensitivity-error-control excluded` (far from the optimum the declared tolerances need many times the solver's steps) and each polished its 10 best-scored starts for at most 1000 iterations; each best point is evaluated again under the declared tolerances, and only that value is compared above. Starts are drawn uniformly on the log scale (seed 2010): the global search over `[1e-08, 1e+08]` for every parameter, the local one within 2 decades of each nominal value.

![Each polish's start and end against the published optimum](assets/fujita_waterfall.svg)

**The step and the gradient.** Every fit above takes `rtr`'s conventional trust-region step (Coleman and Li's interior step with fides's acceptance and radius rules, issue #413) over the box its search draws from, and its first-order solve leaves the sensitivities out of its step-size control (`--generic-ode-sensitivity-error-control excluded`, issue #414), as fides's forward-mode gradient does. Both were chosen after the previous run, under `rtr`'s Riemannian step with the sensitivities in the step control, in which no polish from the collection's box reached the published optimum; a probe of that run's start 29 alone under these settings reached a cost of 380.41, the cost fides 0.8.2 reaches from the same start. The predicted decrease below is read from the conventional step's measure, the metric gradient norm under the box's scaling, which is g'G⁻¹g where no side binds.

**What "converged" means here.** Every fit above declares a stop test (`predicted_decrease_tolerance` 0.01): it is converged where the decrease a full step predicts, g'G⁻¹g/2, falls below 0.01 of cost. Under these known-variance weights that is 0.01 log-likelihood units, about 0.5% of the 1.92 a 95% profile interval spans. A fit reported not converged ran out of its 1000 iterations (`max_iterations`) or had its trust region collapse (`radius_collapsed`) first; the table gives the decrease it still predicted. That is a statement about the stop test, not necessarily a failed fit: the trust region creeps along this model's curved valleys (#413), and the cost's own evaluation noise under the search tolerances, about 3e-6, sets a floor below which no step is resolved. The trust region's default test, a gradient norm below 1e-8 (a predicted decrease near 5e-17), sits far below that floor: in a run stopped before this one, the local fit ended on a collapsed radius after 975 iterations with 3e-3 still predicted, and every polish could only end on its budget or a collapsed radius.

Global multistart: 50 starts scored, 50 finite and 0 failed; 398 s.

| Start | Start cost | Converged | Stopped on | Iterations | Predicted decrease left | log L | Failure |
|---:|---:|---|---|---:|---:|---:|---|
| 5 | 9333.81 | yes | `gradient_tolerance` | 274 | 7.2e-03 | -950.7784 |  |
| 42 | 10411.56 | yes | `gradient_tolerance` | 146 | 9.3e-03 | -949.1207 |  |
| 3 | 10413.16 | no | `radius_collapsed` | 782 | 2.8e+00 | -2435.5718 |  |
| 45 | 10444.29 | no | `radius_collapsed` | 294 | 9.3e-02 | -2858.8403 |  |
| 23 | 10444.98 | no | `max_iterations` | 1000 | 4.8e-01 | -83.3619 |  |
| 9 | 10445.08 | yes | `gradient_tolerance` | 121 | 8.9e-03 | -3993.8672 |  |
| 29 | 10445.10 | yes | `gradient_tolerance` | 600 | 8.8e-03 | 53.2051 |  |
| 11 | 10445.11 | yes | `gradient_tolerance` | 22 | 2.5e-03 | -9838.8498 |  |
| 35 | 10445.11 | yes | `gradient_tolerance` | 0 | 1.7e-03 | -10011.4967 |  |
| 2 | 10445.11 | yes | `gradient_tolerance` | 0 | 7.1e-07 | -10011.4967 |  |

Local multistart: 50 starts scored, 50 finite and 0 failed; 205 s.

| Start | Start cost | Converged | Stopped on | Iterations | Predicted decrease left | log L | Failure |
|---:|---:|---|---|---:|---:|---:|---|
| 22 | 7278.10 | yes | `gradient_tolerance` | 177 | 5.8e-03 | 53.2137 |  |
| 47 | 8246.10 | yes | `gradient_tolerance` | 233 | 8.3e-03 | 53.2244 |  |
| 42 | 8756.02 | yes | `gradient_tolerance` | 170 | 6.2e-03 | 53.2132 |  |
| 45 | 9214.30 | yes | `gradient_tolerance` | 219 | 8.1e-03 | 53.2078 |  |
| 39 | 9533.84 | yes | `gradient_tolerance` | 222 | 9.8e-03 | 53.2095 |  |
| 4 | 9835.46 | yes | `gradient_tolerance` | 248 | 8.7e-03 | 53.2232 |  |
| 0 | 9880.54 | yes | `gradient_tolerance` | 240 | 5.1e-03 | 53.2282 |  |
| 44 | 9945.67 | yes | `gradient_tolerance` | 54 | 4.9e-03 | 53.0624 |  |
| 29 | 10127.80 | yes | `gradient_tolerance` | 175 | 8.9e-03 | 53.2124 |  |
| 33 | 10153.16 | yes | `gradient_tolerance` | 234 | 4.4e-03 | 53.2298 |  |
<!-- generated:qsp-fujita:end -->

The oracle's values are written into the tests, so they need no Python at test time. To rerun the
generator:

```sh
uv run python3 validation/qsp_calibration/generate_demonstrator.py
```
