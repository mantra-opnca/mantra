# Test coverage

What share of each crate's production code the tests that gate a change actually execute. It is a
floor and a ratchet, not a proof of correctness: a covered line says a test ran it, and the
[testing philosophy](../README.md) is what says the test would fail under the wrong implementation.

## The rule

- **Measured** by `just coverage`: `cargo llvm-cov` over the tests `just check` runs (library, binary and
  integration tests of every crate, and the one example with a test), reduced by
  `validation/scripts/coverage_summary.py` to lines, regions and functions of `crates/*/src`, per crate and
  per file ([`reports/coverage.json`](reports/coverage.json), stamped with its revision). Tests, examples and
  `crates/support` are not counted. The heavy tests (`just check-heavy`) and the on-demand studies are not run,
  so a path only they reach reads as uncovered. Test modules inside `src/` files are counted as lines, which
  lifts the percentages a little.
- **Floor** (the user's choice at issue #174): every crate holds at least **90% of its lines**
  ([`floors.json`](floors.json)). Each crate's floor is its measured value when the floor was last raised.
- **Ratchet**: `validation/scripts/coverage_ratchet.py` (the last step of `just coverage`) fails when a crate is
  more than a tenth of a point under its floor; `--update` raises floors to what the report measures and
  never lowers one. Lowering a floor is an edit to `floors.json` that a reviewer sees.
- **Not in `just check`**: the instrumented build is slow (about 45 minutes the first time). Run
  `just coverage` before closing work that adds or moves code, and commit the report and the floors.

The instrumented tests run on one rayon thread (`RAYON_NUM_THREADS=1`): the profile counters are shared, and
a multi-threaded instrumented fit contends on them (a 2-iteration fit took 44 s on one thread and 223 s on
four). A thread count never changes a result. Two tests that compare `sin` bit for bit between two code
paths are skipped there (the instrumented build compiles them to a result one ulp apart; they pass in
`just check` and in release builds).

## Coverage by crate

<!-- crates:start -->
Measured at a working tree based at `0b719d1f2c` with uncommitted changes to the code.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-api` | 688 / 690 | 99.71% | 99.50% | 100.00% | 99.71% |
| `mantra-authoring` | 2,776 / 2,925 | 94.91% | 94.24% | 88.31% | 94.91% |
| `mantra-cli` | 8,203 / 8,558 | 95.85% | 91.95% | 87.26% | 95.92% |
| `mantra-data` | 5,442 / 5,581 | 97.51% | 96.86% | 95.59% | 97.51% |
| `mantra-design` | 6,037 / 6,536 | 92.37% | 93.64% | 94.05% | 92.37% |
| `mantra-engine` | 77,739 / 84,104 | 92.43% | 92.93% | 93.57% | 92.43% |
| `mantra-exec` | 1,861 / 1,903 | 97.79% | 98.31% | 98.72% | 97.79% |
| `mantra-explore` | 3,629 / 3,963 | 91.57% | 92.48% | 90.36% | 91.57% |
| `mantra-fit` | 25,005 / 27,334 | 91.48% | 91.86% | 93.02% | 91.48% |
| `mantra-geometry` | 3,552 / 3,901 | 91.05% | 93.42% | 95.83% | 91.05% |
| `mantra-identifiability` | 2,485 / 2,693 | 92.28% | 93.51% | 94.72% | 92.28% |
| `mantra-information` | 26,580 / 27,735 | 95.84% | 95.97% | 96.81% | 95.84% |
| `mantra-interop` | 1,101 / 1,127 | 97.69% | 97.02% | 86.46% | 97.69% |
| `mantra-jobs` | 739 / 762 | 96.98% | 96.08% | 93.48% | 96.98% |
| `mantra-manifolds` | 2,901 / 2,963 | 97.91% | 97.69% | 99.00% | 98.01% |
| `mantra-model` | 38,427 / 41,834 | 91.86% | 92.59% | 92.17% | 91.86% |
| `mantra-plot` | 1,723 / 1,731 | 99.54% | 99.21% | 98.08% | 99.54% |
| `mantra-project` | 6,135 / 6,407 | 95.75% | 90.40% | 73.55% | 95.75% |
| `mantra-reference` | 6,231 / 6,348 | 98.16% | 97.72% | 98.88% | 98.16% |
| `mantra-tui` | 5,466 / 5,814 | 94.01% | 93.61% | 90.46% | 94.01% |
| `mantra-types` | 430 / 468 | 91.88% | 90.26% | 87.32% | 91.88% |
| **workspace** | 227,150 / 243,377 | **93.33%** | 93.49% | 92.88% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,413 | 90.66% |
| `crates/mantra-engine/src/ode.rs` | 1,525 | 88.64% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 776 | 81.75% |
| `crates/mantra-engine/src/lib.rs` | 751 | 93.47% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 417 | 81.95% |
| `crates/mantra-engine/src/occasion_execution.rs` | 415 | 93.17% |
| `crates/mantra-engine/src/mammillary.rs` | 297 | 89.58% |
| `crates/mantra-engine/src/transit_absorption.rs` | 257 | 84.28% |
| `crates/mantra-model/src/fixed_jet.rs` | 235 | 78.20% |
| `crates/mantra-cli/src/lib.rs` | 220 | 94.99% |
| `crates/mantra-fit/src/rtr.rs` | 204 | 89.48% |
| `crates/mantra-information/src/lib.rs` | 202 | 96.05% |
| `crates/mantra-engine/src/diagnostics.rs` | 182 | 91.80% |
| `crates/mantra-geometry/src/lib.rs` | 166 | 93.36% |
| `crates/mantra-engine/src/simulate.rs` | 154 | 93.45% |
| `crates/mantra-geometry/src/curvature.rs` | 145 | 83.41% |
| `crates/mantra-data/src/lib.rs` | 138 | 96.93% |
| `crates/mantra-information/src/monte_carlo.rs` | 128 | 92.33% |
| `crates/mantra-model/src/composition/flatten.rs` | 127 | 88.20% |
| `crates/mantra-identifiability/src/assess.rs` | 123 | 87.59% |
<!-- files:end -->

## Regenerate

```sh
just coverage                                   # the report, the HTML under target/llvm-cov/html, the ratchet
python3 validation/scripts/render_coverage.py . # this page from the report and the floors
python3 validation/scripts/coverage_ratchet.py . --update   # raise floors after adding tests
```

## History

- 2026-10-16 (issue #174): first measurement, 90.66% of lines workspace-wide, with mantra-api (75%),
  mantra-cli (78%), mantra-design (84%), mantra-interop (86%) and mantra-fit (87.6%) lowest. The floor was
  set at 90% per crate; tests were added to the crates under it.
