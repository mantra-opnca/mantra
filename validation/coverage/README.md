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
Measured at `927493e211`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-authoring` | 6,542 / 6,885 | 95.02% | 95.17% | 91.01% | 97.42% |
| `mantra-benchmark` | 1,381 / 1,518 | 90.97% | 89.95% | 85.71% | 90.97% |
| `mantra-cli` | 13,413 / 15,603 | 85.96% | 81.55% | 73.82% | 96.52% |
| `mantra-data` | 6,610 / 6,916 | 95.58% | 95.39% | 95.14% | 97.62% |
| `mantra-design` | 10,574 / 11,275 | 93.78% | 94.58% | 94.39% | 94.80% |
| `mantra-engine` | 91,834 / 100,408 | 91.46% | 92.15% | 92.87% | 92.69% |
| `mantra-exec` | 1,899 / 1,943 | 97.74% | 98.21% | 98.14% | 97.85% |
| `mantra-explore` | 3,451 / 3,743 | 92.20% | 92.37% | 90.08% | 92.90% |
| `mantra-fit` | 46,732 / 52,287 | 89.38% | 90.32% | 91.64% | 92.33% |
| `mantra-frem` | 3,594 / 3,728 | 96.41% | 96.73% | 96.16% | 96.39% |
| `mantra-geometry` | 3,589 / 3,945 | 90.98% | 93.15% | 95.83% | 91.69% |
| `mantra-identifiability` | 3,426 / 3,652 | 93.81% | 95.25% | 95.91% | 94.30% |
| `mantra-information` | 32,305 / 33,788 | 95.61% | 96.12% | 96.40% | 96.32% |
| `mantra-interop` | 1,140 / 1,159 | 98.36% | 97.63% | 89.32% | 98.32% |
| `mantra-jobs` | 782 / 802 | 97.51% | 96.65% | 93.88% | 97.51% |
| `mantra-manifolds` | 3,216 / 3,278 | 98.11% | 97.78% | 99.39% | 98.11% |
| `mantra-model` | 50,514 / 55,490 | 91.03% | 91.83% | 91.63% | 92.58% |
| `mantra-plot` | 7,484 / 9,522 | 78.60% | 79.94% | 81.66% | 99.60% |
| `mantra-plot-render` | 2,529 / 2,820 | 89.68% | 88.76% | 88.84% | none |
| `mantra-plot-spec` | 2,049 / 2,298 | 89.16% | 88.49% | 92.91% | none |
| `mantra-predictive-check` | 2,513 / 6,818 | 36.86% | 38.30% | 41.91% | none |
| `mantra-project` | 7,665 / 8,433 | 90.89% | 87.27% | 74.03% | 96.17% |
| `mantra-reference` | 8,287 / 8,490 | 97.61% | 97.15% | 98.37% | 98.26% |
| `mantra-screening` | 7,106 / 7,302 | 97.32% | 96.79% | 94.47% | 97.50% |
| `mantra-tui` | 5,529 / 5,910 | 93.55% | 92.84% | 87.14% | 94.46% |
| `mantra-tuning` | 2,382 / 2,571 | 92.65% | 90.93% | 71.43% | 92.65% |
| `mantra-types` | 1,468 / 1,598 | 91.86% | 91.39% | 75.83% | 92.15% |
| **workspace** | 328,014 / 362,182 | **90.57%** | 90.79% | 90.09% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,730 | 90.09% |
| `crates/mantra-engine/src/ode.rs` | 1,397 | 90.45% |
| `crates/mantra-predictive-check/src/derived.rs` | 1,284 | 0.00% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 802 | 81.43% |
| `crates/mantra-engine/src/lib.rs` | 777 | 93.64% |
| `crates/mantra-predictive-check/src/lib.rs` | 613 | 18.05% |
| `crates/mantra-predictive-check/src/categorical.rs` | 574 | 17.41% |
| `crates/mantra-engine/src/derived_metrics/extended.rs` | 553 | 55.76% |
| `crates/mantra-cli/src/plot_cli.rs` | 544 | 46.67% |
| `crates/mantra-predictive-check/src/nca.rs` | 518 | 27.25% |
| `crates/mantra-model/src/parameter_relations.rs` | 476 | 78.16% |
| `crates/mantra-predictive-check/src/binless.rs` | 471 | 31.94% |
| `crates/mantra-plot/src/vpc_derived.rs` | 465 | 0.00% |
| `crates/mantra-plot/src/vpc_discrete.rs` | 454 | 0.00% |
| `crates/mantra-plot/src/nca.rs` | 433 | 0.00% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 419 | 81.91% |
| `crates/mantra-engine/src/occasion_execution.rs` | 414 | 93.35% |
| `crates/mantra-cli/src/lib.rs` | 409 | 93.19% |
| `crates/mantra-engine/src/processed.rs` | 365 | 81.98% |
| `crates/mantra-engine/src/mammillary.rs` | 354 | 89.78% |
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
