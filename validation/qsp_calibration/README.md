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

The oracle's values are written into the tests, so they need no Python at test time. To rerun the
generator:

```sh
uv run python3 validation/qsp_calibration/generate_demonstrator.py
```
