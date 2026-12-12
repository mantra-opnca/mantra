# QSP calibration across a protocol's experiments (issue #329)

**Status: in progress.** This directory holds the independent oracle of the QSP demonstrator and the
generator of its data. The calibration study is not recorded yet: both objectives and their
gradients against the oracle, recovery of the generating values, profiles and multistart searches.
Nothing here claims them.

## What is here

| File | Role |
|---|---|
| `oracle.py` | The demonstrator's right-hand side written by hand from its build script (`examples/models/qsp-ligand-receptor-signal/build.sh`), never read from the package, solved by scipy's Radau at rtol 1e-10. It gives trajectories under any condition and bolus schedule, where a record at a dose's time reads the state before the dose, and the proportional-normal negative log likelihood. Nothing in it calls MANTRA. |
| `generate_demonstrator.py` | Writes the demonstrator's `measurements.json` from the oracle at generating values away from the package's (seed 329, 10% proportional error), one row missing and one excluded. |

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
  log likelihood less its constant, to a relative 1e-9 at tight solver tolerances. Its gradient
  matches central differences. Fitted under `relative` weights on the log scale, it recovers the
  eight rate constants within 15% with a qualified covariance, and its two residual parameters are
  reported as not read. An optimizer other than its trust region is refused, a failed experiment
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

The oracle's values are written into the tests, so they need no Python at test time. To rerun the
generator:

```sh
uv run python3 validation/qsp_calibration/generate_demonstrator.py
```
