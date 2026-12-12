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
<!-- generated:qsp-fujita:end -->

The oracle's values are written into the tests, so they need no Python at test time. To rerun the
generator:

```sh
uv run python3 validation/qsp_calibration/generate_demonstrator.py
```
