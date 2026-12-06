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
  `just coverage` before closing work that adds a crate or a large module, and commit the report and the floors.
- **A floor for every crate** (issue #324): `just check` runs `coverage_ratchet.py . --check-crates`, which
  needs no build and fails on a crate directory with neither a floor nor a reason under `no_executable_lines`
  in [`floors.json`](floors.json) (`mantra-api` only re-exports).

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
Measured at `f491c609e3`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-authoring` | 14,213 / 14,504 | 97.99% | 97.37% | 94.59% | 98.01% |
| `mantra-benchmark` | 1,373 / 1,514 | 90.69% | 89.87% | 85.61% | 91.02% |
| `mantra-causal-er` | 2,027 / 2,222 | 91.22% | 93.15% | 94.35% | 91.22% |
| `mantra-cli` | 18,601 / 20,007 | 92.97% | 88.85% | 80.71% | 93.09% |
| `mantra-data` | 7,162 / 7,212 | 99.31% | 98.40% | 96.66% | 99.33% |
| `mantra-design` | 11,865 / 12,482 | 95.06% | 95.47% | 94.78% | 95.06% |
| `mantra-effect-discovery` | 3,186 / 3,511 | 90.74% | 91.94% | 85.06% | 90.41% |
| `mantra-engine` | 103,582 / 112,966 | 91.69% | 92.47% | 93.12% | 91.81% |
| `mantra-evidence` | 1,079 / 1,181 | 91.36% | 91.88% | 89.80% | 91.36% |
| `mantra-exec` | 1,918 / 1,944 | 98.66% | 98.80% | 99.07% | 98.71% |
| `mantra-explore` | 3,662 / 3,887 | 94.21% | 93.68% | 90.51% | 94.21% |
| `mantra-fit` | 59,787 / 66,116 | 90.43% | 91.19% | 92.21% | 90.53% |
| `mantra-frem` | 3,699 / 3,828 | 96.63% | 96.80% | 96.28% | 96.60% |
| `mantra-geometry` | 3,864 / 4,138 | 93.38% | 94.63% | 95.99% | 93.39% |
| `mantra-identifiability` | 3,477 / 3,649 | 95.29% | 96.13% | 95.91% | 95.29% |
| `mantra-information` | 37,041 / 38,477 | 96.27% | 96.56% | 96.64% | 96.42% |
| `mantra-interop` | 1,185 / 1,204 | 98.42% | 97.73% | 90.18% | 98.42% |
| `mantra-jobs` | 994 / 1,013 | 98.12% | 97.08% | 95.38% | 98.21% |
| `mantra-manifolds` | 3,183 / 3,248 | 98.00% | 97.38% | 99.34% | 98.00% |
| `mantra-model` | 58,401 / 63,624 | 91.79% | 92.68% | 91.82% | 91.77% |
| `mantra-plot` | 15,347 / 15,829 | 96.95% | 97.18% | 95.82% | 96.95% |
| `mantra-plot-render` | 6,202 / 6,290 | 98.60% | 97.98% | 96.55% | 98.60% |
| `mantra-plot-spec` | 3,528 / 3,582 | 98.49% | 98.01% | 98.35% | 98.49% |
| `mantra-postre` | 11,110 / 11,663 | 95.26% | 94.41% | 93.36% | 95.26% |
| `mantra-predictive-check` | 6,773 / 6,942 | 97.57% | 97.44% | 95.56% | 97.57% |
| `mantra-project` | 7,685 / 8,474 | 90.69% | 87.14% | 74.09% | 91.02% |
| `mantra-reference` | 11,620 / 11,776 | 98.68% | 98.31% | 99.70% | 98.77% |
| `mantra-screening` | 10,373 / 10,650 | 97.40% | 96.88% | 95.23% | 97.77% |
| `mantra-sites` | 1,491 / 1,609 | 92.67% | 90.89% | 76.67% | 92.67% |
| `mantra-tui` | 10,860 / 11,073 | 98.08% | 97.13% | 89.23% | 98.18% |
| `mantra-tuning` | 2,438 / 2,608 | 93.48% | 91.63% | 71.90% | 93.48% |
| `mantra-types` | 1,534 / 1,621 | 94.63% | 94.11% | 78.69% | 94.63% |
| **workspace** | 429,260 / 458,844 | **93.55%** | 93.73% | 92.50% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,651 | 90.79% |
| `crates/mantra-engine/src/ode.rs` | 1,590 | 90.18% |
| `crates/mantra-engine/src/lib.rs` | 856 | 93.32% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 792 | 81.67% |
| `crates/mantra-model/src/parameter_relations.rs` | 465 | 78.66% |
| `crates/mantra-cli/src/lib.rs` | 460 | 93.78% |
| `crates/mantra-engine/src/occasion_execution.rs` | 428 | 93.44% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 419 | 82.02% |
| `crates/mantra-engine/src/processed.rs` | 376 | 81.75% |
| `crates/mantra-engine/src/mammillary.rs` | 366 | 89.88% |
| `crates/mantra-engine/src/derived_metrics/extended.rs` | 361 | 71.39% |
| `crates/mantra-engine/src/derived_metrics/compute.rs` | 307 | 79.41% |
| `crates/mantra-engine/src/derived_metrics/sensitivity.rs` | 290 | 77.31% |
| `crates/mantra-engine/src/derived_metrics/series.rs` | 246 | 71.82% |
| `crates/mantra-engine/src/transit_absorption.rs` | 237 | 85.75% |
| `crates/mantra-model/src/processed_values.rs` | 232 | 78.42% |
| `crates/mantra-postre/src/library_search.rs` | 226 | 79.34% |
| `crates/mantra-model/src/fixed_jet.rs` | 225 | 80.74% |
| `crates/mantra-cli/src/tuning_cli.rs` | 222 | 74.83% |
| `crates/mantra-fit/src/rtr.rs` | 210 | 89.72% |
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
- 2026-11-10 (issue #324): the ratchet had failed on 21 crates since at least `d800e750`. The measurement
  had not changed since the floors were last raised (`35bec8e7`): the recipe and the merge are the same, and
  crates whose code did not change read the same lines (mantra-jobs 782 / 802, mantra-manifolds
  3,216 / 3,278). Coverage had fallen: `crates/*/src` grew from 282,791 to 362,182 lines over about 260
  commits without a `just coverage`, and its uncovered lines from 16,812 to 34,168. Most of that was #87's VPC,
  NCA and plot code, which only `just validation` ran (mantra-predictive-check 36.9%, mantra-plot 78.6%), and
  three crates had no floor. Tests were added to every crate under its floor, and the floors set:
  - **back above their old floors**: authoring, data, design, exec, explore, geometry, identifiability,
    information, reference, screening, tui, types. Their floors were raised to what they measure now.
  - **first floors**: mantra-plot-render 97.13, mantra-plot-spec 97.26, mantra-predictive-check 97.57.
  - **lowered to what they measure**: mantra-cli 96.52 → 92.26, mantra-engine 92.69 → 91.75, mantra-fit
    92.33 → 90.31, mantra-model 92.58 → 91.06, mantra-plot 99.60 → 95.59, mantra-project 96.17 → 90.89.
    Getting back to each old floor would have taken 400 to 2,000 more covered lines per crate, nearly all
    of it in code `just validation`'s studies already run. Each of these is above the 90% minimum.

  The workspace is at 93.12% of lines. `just check` now fails on a crate with no floor
  (`coverage_ratchet.py --check-crates`), so the next new crate is caught at the commit that adds it. The
  tests found ten defects, fixed in the same change, among them VPCs of occasion and group plans read
  with their effects ignored, and a derived series view that counted a censored value as a failed
  simulation.
- 2026-11-18 (issue #54): measured at `f6f666ce`, 93.23% of lines workspace-wide. The ratchet failed on four
  crates by less than a point. Treat these numbers as a minimum, not a clean measurement:
  - **Patched run.** `mantra-tui`'s remote-job test needs `target/debug/mantra`, which a `cargo clean` before the
    run had removed. The tests of `mantra-tui`, `mantra-tuning` and `mantra-types` were rerun on their own without
    a clean. That rerun's feature set rebuilt 56 crates, and `llvm-cov` reported 744 functions with mismatched
    data. The report's `working_tree_dirty` is from uncommitted validation scripts, not source.
  - **Drops in unchanged files.** mantra-plot-spec (97.21 against 97.35, `labels.rs` +3 uncovered lines) and
    mantra-tuning (91.83 against 92.65, `plan.rs` +20) dropped in files with no change since the last measurement.
  - **Gaps from #54.** mantra-geometry (92.66 against 92.78) and mantra-project (90.76 against 90.90) are down by
    the refusal arms #54 added: the geometry chart's `CompleteDataLouis` refusal, and `fit_estimates_of`'s SAEM
    and importance-sampling refusals. Tests for both were added after this measurement
    (`geometry_refuses_the_louis_information_by_name`,
    `a_search_seed_from_a_saem_or_importance_attempt_is_refused_by_name`).
  - **Floors.** The floors were not changed. The next full `just coverage` is the measurement to raise them from.
- 2026-11-20 (issue #339): measured at `59435c01` on a clean tree, 93.21% of lines workspace-wide, in one pass:
  the recipe now builds `target/debug/mantra` before the instrumented run, so `mantra-tui`'s tests ran with
  the rest and nothing was patched. `llvm-cov` still reported 444 functions with mismatched data. Every test
  passed, and the floors of 12 crates were raised to what they measure. Two crates were below their floors:
  - **mantra-manifolds** (98.00 against 98.15). `eigen.rs` (552 of 557 lines covered) moved to
    `mantra-model`, which leaves a smaller crate with the same uncovered lines: no remaining file lost a
    covered line. Its floor was lowered by hand to 98.00.
  - **mantra-tui** (97.94 against 98.17). The new uncovered lines are the stage-result display #344 added
    (`open.rs` 28 → 38 uncovered, `views/details.rs` 5 → 21). A test for it was added after this
    measurement and is not measured here
    (`a_stage_bundle_shows_its_stage_a_marginal_stage_its_fit_and_a_pipeline_is_named_ambiguous`). The floor
    was not changed, so the next full `just coverage` checks it.
