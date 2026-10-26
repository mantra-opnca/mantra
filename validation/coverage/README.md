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
Measured at `96ab862e1f`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-authoring` | 5,212 / 5,350 | 97.42% | 96.80% | 92.02% | 97.42% |
| `mantra-cli` | 8,849 / 9,168 | 96.52% | 92.51% | 87.39% | 96.52% |
| `mantra-data` | 5,908 / 6,052 | 97.62% | 97.19% | 95.94% | 97.62% |
| `mantra-design` | 10,364 / 10,933 | 94.80% | 95.44% | 94.90% | 94.80% |
| `mantra-engine` | 79,950 / 86,257 | 92.69% | 93.15% | 93.83% | 92.69% |
| `mantra-exec` | 1,866 / 1,907 | 97.85% | 98.31% | 98.72% | 97.85% |
| `mantra-explore` | 3,586 / 3,860 | 92.90% | 92.86% | 90.54% | 92.90% |
| `mantra-fit` | 31,993 / 34,649 | 92.33% | 92.76% | 93.28% | 92.33% |
| `mantra-frem` | 3,502 / 3,633 | 96.39% | 96.76% | 96.11% | 96.39% |
| `mantra-geometry` | 3,587 / 3,912 | 91.69% | 93.47% | 95.83% | 91.69% |
| `mantra-identifiability` | 3,207 / 3,401 | 94.30% | 95.20% | 95.64% | 94.30% |
| `mantra-information` | 30,424 / 31,587 | 96.32% | 96.66% | 96.89% | 96.32% |
| `mantra-interop` | 1,111 / 1,130 | 98.32% | 97.54% | 88.66% | 98.32% |
| `mantra-jobs` | 782 / 802 | 97.51% | 96.65% | 93.88% | 97.51% |
| `mantra-manifolds` | 3,216 / 3,278 | 98.11% | 97.78% | 99.39% | 98.11% |
| `mantra-model` | 43,716 / 47,221 | 92.58% | 93.30% | 92.98% | 92.58% |
| `mantra-plot` | 1,733 / 1,740 | 99.60% | 99.38% | 98.08% | 99.60% |
| `mantra-project` | 6,427 / 6,683 | 96.17% | 90.98% | 75.10% | 96.17% |
| `mantra-reference` | 7,341 / 7,471 | 98.26% | 97.89% | 98.96% | 98.26% |
| `mantra-screening` | 7,169 / 7,353 | 97.50% | 96.86% | 94.62% | 97.50% |
| `mantra-tui` | 5,508 / 5,831 | 94.46% | 93.96% | 90.81% | 94.46% |
| `mantra-types` | 528 / 573 | 92.15% | 90.71% | 89.22% | 92.15% |
| **workspace** | 265,979 / 282,791 | **94.05%** | 94.17% | 93.49% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,390 | 90.79% |
| `crates/mantra-engine/src/ode.rs` | 1,532 | 88.82% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 785 | 81.57% |
| `crates/mantra-engine/src/lib.rs` | 685 | 94.11% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 418 | 81.94% |
| `crates/mantra-engine/src/occasion_execution.rs` | 414 | 93.20% |
| `crates/mantra-engine/src/mammillary.rs` | 305 | 90.21% |
| `crates/mantra-engine/src/transit_absorption.rs` | 257 | 84.28% |
| `crates/mantra-model/src/fixed_jet.rs` | 239 | 77.83% |
| `crates/mantra-fit/src/rtr.rs` | 204 | 89.48% |
| `crates/mantra-cli/src/lib.rs` | 203 | 95.80% |
| `crates/mantra-engine/src/simulate.rs` | 160 | 93.56% |
| `crates/mantra-engine/src/diagnostics.rs` | 159 | 92.96% |
| `crates/mantra-geometry/src/lib.rs` | 145 | 94.23% |
| `crates/mantra-geometry/src/curvature.rs` | 145 | 83.41% |
| `crates/mantra-data/src/lib.rs` | 134 | 97.26% |
| `crates/mantra-information/src/lib.rs` | 132 | 97.43% |
| `crates/mantra-model/src/composition/flatten.rs` | 128 | 88.15% |
| `crates/mantra-fit/src/geometric_uncertainty.rs` | 123 | 94.65% |
| `crates/mantra-engine/src/occasions.rs` | 115 | 93.69% |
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
