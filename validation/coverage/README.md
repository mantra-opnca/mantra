# Test coverage

What share of each crate's production code the tests that gate a change actually execute. It is a
floor and a ratchet, not a proof of correctness: a covered line says a test ran it, and the
[testing philosophy](../README.md) is what says the test would fail under the wrong implementation.

## The rule

- **Measured** by `just coverage`: `cargo llvm-cov` over the tests `just check` runs (library, binary and
  integration tests of every crate, and the one example with a test), merged binary by binary by
  `validation/scripts/coverage_merge.py` and reduced by `validation/scripts/coverage_summary.py` to lines,
  regions and functions of `crates/*/src`, per crate and per file ([`reports/coverage.json`](reports/coverage.json), stamped with its revision). Tests, examples and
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

**Why the binaries are merged one by one.** `cargo llvm-cov report` hands every test binary to one `llvm-cov`
call, and `llvm-cov` keeps the first record of a function it meets. A binary that links a crate without calling
one of its inlinable functions (`#[inline]`, or small enough that rustc inlines it across crates) carries an
unused record of it with no counts, and when that binary sorts first the function reads as never run: the TUI's
`compare` test binary hid `transport_coordinate_tangent` from the manifolds test that calls it, so a crate's
number moved with tests added to other crates (mantra-manifolds read 0.09 under its floor at `458544c9d4` and
0.24 under it at `96fd97d7`, with no change of its own). The profile's counts are global, so a binary that used
a function reports its whole count: `coverage_merge.py` asks `llvm-cov` for each binary alone and keeps, per
function, its best-covered record, the rule `llvm-cov` applies to the instantiations of one function. For a single
binary its numbers equal `llvm-cov`'s own, file by file. `target/llvm-cov/html` is still `cargo llvm-cov`'s
single-call view and can show such a function as unrun.

The instrumented tests run on one rayon thread (`RAYON_NUM_THREADS=1`): the profile counters are shared, and
a multi-threaded instrumented fit contends on them (a 2-iteration fit took 44 s on one thread and 223 s on
four). A thread count never changes a result. Two tests that compare `sin` bit for bit between two code
paths are skipped there (the instrumented build compiles them to a result one ulp apart; they pass in
`just check` and in release builds).

## Coverage by crate

<!-- crates:start -->
Measured at `458544c9d4`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-authoring` | 3,027 / 3,125 | 96.86% | 96.00% | 90.54% | 96.86% |
| `mantra-cli` | 8,434 / 8,751 | 96.38% | 92.44% | 87.78% | 96.38% |
| `mantra-data` | 5,442 / 5,581 | 97.51% | 96.86% | 95.59% | 97.51% |
| `mantra-design` | 6,037 / 6,536 | 92.37% | 93.64% | 94.05% | 92.37% |
| `mantra-engine` | 78,181 / 84,534 | 92.48% | 93.00% | 93.60% | 92.48% |
| `mantra-exec` | 1,865 / 1,907 | 97.80% | 98.27% | 98.72% | 97.80% |
| `mantra-explore` | 3,629 / 3,963 | 91.57% | 92.49% | 90.36% | 91.57% |
| `mantra-fit` | 25,311 / 27,669 | 91.48% | 91.89% | 93.04% | 91.48% |
| `mantra-geometry` | 3,556 / 3,901 | 91.16% | 93.44% | 95.83% | 91.16% |
| `mantra-identifiability` | 3,191 / 3,385 | 94.27% | 95.17% | 95.62% | 94.27% |
| `mantra-information` | 26,683 / 27,840 | 95.84% | 95.99% | 96.83% | 95.84% |
| `mantra-interop` | 1,105 / 1,132 | 97.61% | 97.04% | 86.60% | 97.69% |
| `mantra-jobs` | 782 / 802 | 97.51% | 96.65% | 93.88% | 97.51% |
| `mantra-manifolds` | 2,918 / 2,980 | 97.92% | 97.69% | 99.00% | 98.01% |
| `mantra-model` | 38,437 / 41,852 | 91.84% | 92.58% | 92.15% | 91.86% |
| `mantra-plot` | 1,723 / 1,731 | 99.54% | 99.21% | 98.08% | 99.54% |
| `mantra-project` | 6,413 / 6,669 | 96.16% | 90.96% | 75.07% | 96.16% |
| `mantra-reference` | 6,247 / 6,364 | 98.16% | 97.73% | 98.88% | 98.16% |
| `mantra-screening` | 5,421 / 5,590 | 96.98% | 96.74% | 93.28% | 96.98% |
| `mantra-tui` | 5,466 / 5,814 | 94.01% | 93.61% | 90.46% | 94.01% |
| `mantra-types` | 528 / 573 | 92.15% | 90.71% | 89.22% | 92.15% |
| **workspace** | 234,396 / 250,699 | **93.50%** | 93.64% | 92.97% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,417 | 90.64% |
| `crates/mantra-engine/src/ode.rs` | 1,526 | 88.64% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 785 | 81.57% |
| `crates/mantra-engine/src/lib.rs` | 751 | 93.47% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 417 | 81.95% |
| `crates/mantra-engine/src/occasion_execution.rs` | 415 | 93.18% |
| `crates/mantra-engine/src/mammillary.rs` | 305 | 90.21% |
| `crates/mantra-engine/src/transit_absorption.rs` | 257 | 84.28% |
| `crates/mantra-model/src/fixed_jet.rs` | 239 | 77.83% |
| `crates/mantra-fit/src/rtr.rs` | 204 | 89.48% |
| `crates/mantra-cli/src/lib.rs` | 203 | 95.55% |
| `crates/mantra-information/src/lib.rs` | 202 | 96.05% |
| `crates/mantra-geometry/src/lib.rs` | 162 | 93.52% |
| `crates/mantra-engine/src/simulate.rs` | 162 | 93.24% |
| `crates/mantra-engine/src/diagnostics.rs` | 160 | 92.88% |
| `crates/mantra-geometry/src/curvature.rs` | 145 | 83.41% |
| `crates/mantra-data/src/lib.rs` | 138 | 96.93% |
| `crates/mantra-information/src/monte_carlo.rs` | 130 | 92.68% |
| `crates/mantra-model/src/composition/flatten.rs` | 127 | 88.20% |
| `crates/mantra-engine/src/occasions.rs` | 115 | 93.61% |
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
