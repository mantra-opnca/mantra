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
- **Not in `just check`**: the instrumented build and the instrumented tests are slow. Run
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

**Code that needs a device** (issue #480). `mantra-kernel-cuda` is under the minimum here: `device.rs`,
`gradient_device.rs`, `value_device.rs` and `nvrtc.rs` run only where a CUDA device and its compiler are. It is
listed under `needs_a_device` in [`floors.json`](floors.json) with that reason, and its floor is what the tests
reach without a device. On 2026-12-26 the crate was also measured on Linux with an RTX 4070 SUPER, by hand and not
stamped: its tests (all but `installed`, stopped at its 20-minute limit) and the modes of `examples/gate.rs` (all
but `ode-joint`, stopped at 4 minutes) reached 2,181 of its 2,316 lines (94.2%).

The instrumented tests run on one rayon thread (`RAYON_NUM_THREADS=1`): the profile counters are shared, and
a multi-threaded instrumented fit contends on them (a 2-iteration fit took 44 s on one thread and 223 s on
four). A thread count never changes a result. Two tests that compare `sin` bit for bit between two code
paths are skipped there (the instrumented build compiles them to a result one ulp apart; they pass in
`just check` and in release builds).

**Batch 29 (2026-12-30) was measured on Linux, not here.** Coverage and `just check-heavy` ran on a cloud
machine to save time, so the table below is still the last macOS measurement. What that run covers:

- **The commit:** `e3c36d9ea` plus the corrected and new tests of `02c2cb280` and `134fed143`. Every heavy test
  that finished passed.
- **Changed since, and tested on their own:** the checkpointed adjoint's record data (`d1d5de08e`), the
  binder's hint for a covariate's missing code (`667fa678c`) and a check removed from the dose sensitivity
  (`013a5ff3f`). The heavy tests were not run again after them.
- **Under their floors in that run:** `mantra-data` (99.12%), `mantra-design` (95.07%) and `mantra-tui`
  (97.92%). For `mantra-data`, two more refusals were tested and measured in that crate alone, which puts it
  back above. For `mantra-design`, the 11 missed lines were the check since removed. For `mantra-tui`, 39
  lines of `main.rs` are reached only by tests that run on macOS. None of the three was measured again over
  the whole workspace.
- **New crates:** the floors of `mantra-geometric-residuals` and `mantra-model-text` come from that run.

**Batch 30 (2026-12-31) was measured on Linux too**, so the table below is still the last macOS measurement.

- **The commit:** `9c3c248df`, all 1,010 test programs. One failed, on a stale example report; the report was
  regenerated and that program passed.
- **Under their floors in that run:** eight crates, by 0.12 to 1.07 points. The tests of `1e6206fe9`,
  `c167b9998`, `55e763e98` and `8fc0ea269` were added for them, and only the changed programs were run again
  and merged with that run. Five then hold their floors. The other three read low for these reasons:
  - `mantra-engine` (91.81%) and `mantra-geometric-residuals` (92.61%): the merged report counts both the old and
    the new version of the functions `1e6206fe9` changed. Read from the new programs alone,
    `mantra-geometric-residuals` rises 3.4 points. The engine's other files did not move; it was at 91.99% in the
    full run, within the gate's 0.1-point allowance.
  - `mantra-tui` (97.93%): 39 lines of `main.rs` are reached only by tests that run on macOS. With them it is at
    98.18% against 98.19%, within the allowance.
- **Not measured again:** the engine's own unit tests after `1e6206fe9`, the refusal of an observation at no
  finite distance. They pass.

## Coverage by crate

<!-- crates:start -->
Measured at `2b1181db53`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-aggregation` | 3,144 / 3,272 | 96.09% | 96.34% | 97.81% | 96.12% |
| `mantra-authoring` | 20,939 / 21,344 | 98.10% | 97.51% | 95.00% | 98.08% |
| `mantra-averaging` | 1,599 / 1,748 | 91.48% | 91.17% | 91.38% | 91.44% |
| `mantra-benchmark` | 1,434 / 1,524 | 94.09% | 91.72% | 86.36% | 94.09% |
| `mantra-causal-er` | 4,356 / 4,736 | 91.98% | 93.68% | 93.01% | 91.97% |
| `mantra-cli` | 34,122 / 36,609 | 93.21% | 89.35% | 80.13% | 93.09% |
| `mantra-data` | 11,828 / 11,914 | 99.28% | 98.38% | 97.39% | 99.33% |
| `mantra-design` | 14,991 / 15,760 | 95.12% | 95.29% | 94.67% | 95.20% |
| `mantra-discrimination` | 3,284 / 3,553 | 92.43% | 92.32% | 88.54% | 92.43% |
| `mantra-document` | 7,163 / 7,261 | 98.65% | 98.28% | 95.44% | 98.65% |
| `mantra-effect-discovery` | 3,909 / 4,273 | 91.48% | 92.18% | 85.77% | 91.48% |
| `mantra-engine` | 141,089 / 153,316 | 92.02% | 92.73% | 93.24% | 92.02% |
| `mantra-evidence` | 1,063 / 1,163 | 91.40% | 91.84% | 89.25% | 91.38% |
| `mantra-exchange` | 6,862 / 7,101 | 96.63% | 95.22% | 88.56% | 96.49% |
| `mantra-exec` | 2,045 / 2,069 | 98.84% | 98.87% | 98.30% | 98.84% |
| `mantra-explore` | 4,290 / 4,405 | 97.39% | 96.15% | 92.54% | 97.09% |
| `mantra-fit` | 84,739 / 92,562 | 91.55% | 92.14% | 93.28% | 91.28% |
| `mantra-frem` | 3,984 / 4,112 | 96.89% | 96.91% | 96.11% | 96.89% |
| `mantra-geometric-residuals` | 474 / 497 | 95.37% | 94.80% | 97.78% | 92.80% |
| `mantra-geometry` | 4,243 / 4,528 | 93.71% | 94.69% | 96.22% | 93.80% |
| `mantra-identifiability` | 4,353 / 4,564 | 95.38% | 95.98% | 95.45% | 95.39% |
| `mantra-information` | 41,649 / 43,219 | 96.37% | 96.56% | 96.60% | 96.42% |
| `mantra-interop` | 1,480 / 1,507 | 98.21% | 97.35% | 90.34% | 98.26% |
| `mantra-jobs` | 1,080 / 1,093 | 98.81% | 97.77% | 96.60% | 98.81% |
| `mantra-kernel-cuda` | 1,849 / 3,010 | 61.43% | 60.44% | 56.89% | 59.72% |
| `mantra-kernel-jit` | 786 / 811 | 96.92% | 96.57% | 87.76% | 96.92% |
| `mantra-lua` | 339 / 350 | 96.86% | 90.75% | 80.95% | 96.38% |
| `mantra-macros` | 546 / 583 | 93.65% | 90.72% | 76.62% | 92.77% |
| `mantra-manifolds` | 3,453 / 3,514 | 98.26% | 97.64% | 99.39% | 98.26% |
| `mantra-mmf` | 3,746 / 3,978 | 94.17% | 92.29% | 90.95% | 94.17% |
| `mantra-model` | 78,048 / 84,593 | 92.26% | 93.08% | 92.68% | 92.18% |
| `mantra-model-text` | 12,626 / 13,187 | 95.75% | 94.89% | 95.10% | 95.66% |
| `mantra-pbpk` | 4,229 / 4,575 | 92.44% | 91.25% | 82.61% | 92.44% |
| `mantra-plot` | 22,216 / 22,779 | 97.53% | 97.59% | 96.67% | 97.53% |
| `mantra-plot-render` | 6,464 / 6,552 | 98.66% | 98.07% | 96.66% | 98.66% |
| `mantra-plot-spec` | 3,624 / 3,674 | 98.64% | 98.27% | 98.93% | 98.64% |
| `mantra-postre` | 12,740 / 13,183 | 96.64% | 95.78% | 94.65% | 96.70% |
| `mantra-predictive-check` | 9,640 / 9,850 | 97.87% | 97.68% | 94.82% | 97.91% |
| `mantra-project` | 8,949 / 9,690 | 92.35% | 88.90% | 75.59% | 92.41% |
| `mantra-qsp` | 9,609 / 10,362 | 92.73% | 93.37% | 93.55% | 92.63% |
| `mantra-reference` | 16,354 / 16,548 | 98.83% | 98.59% | 99.60% | 98.85% |
| `mantra-screening` | 10,439 / 10,673 | 97.81% | 97.20% | 95.80% | 97.84% |
| `mantra-sites` | 1,699 / 1,826 | 93.04% | 91.19% | 79.67% | 93.04% |
| `mantra-tui` | 15,265 / 15,545 | 98.20% | 97.58% | 93.92% | 98.19% |
| `mantra-tuning` | 2,439 / 2,609 | 93.48% | 91.64% | 71.90% | 93.48% |
| `mantra-types` | 1,821 / 1,907 | 95.49% | 94.95% | 82.21% | 95.25% |
| **workspace** | 631,001 / 671,929 | **93.91%** | 93.89% | 92.64% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,731 | 91.37% |
| `crates/mantra-engine/src/ode.rs` | 1,819 | 90.65% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 835 | 81.46% |
| `crates/mantra-engine/src/lib.rs` | 706 | 94.82% |
| `crates/mantra-kernel-cuda/src/device.rs` | 464 | 5.50% |
| `crates/mantra-cli/src/lib.rs` | 461 | 94.25% |
| `crates/mantra-model/src/parameter_relations.rs` | 459 | 78.94% |
| `crates/mantra-engine/src/occasion_execution.rs` | 452 | 93.40% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 421 | 82.33% |
| `crates/mantra-engine/src/mammillary.rs` | 386 | 89.82% |
| `crates/mantra-engine/src/derived_metrics/extended.rs` | 361 | 71.75% |
| `crates/mantra-engine/src/processed.rs` | 328 | 84.08% |
| `crates/mantra-engine/src/derived_metrics/compute.rs` | 303 | 83.65% |
| `crates/mantra-engine/src/derived_metrics/sensitivity.rs` | 288 | 77.46% |
| `crates/mantra-engine/src/derived_metrics/series.rs` | 243 | 72.16% |
| `crates/mantra-model/src/processed_values.rs` | 241 | 78.31% |
| `crates/mantra-fit/src/rtr.rs` | 231 | 89.08% |
| `crates/mantra-cli/src/tuning_cli.rs` | 219 | 76.48% |
| `crates/mantra-engine/src/transit_absorption.rs` | 218 | 87.20% |
| `crates/mantra-cli/src/plot_cli.rs` | 214 | 91.38% |
<!-- files:end -->

## The slowest test binaries

`just coverage` builds the instrumented test binaries once and runs them concurrently, the slowest first by the
last run's times (`validation/scripts/coverage_run.py`, issue #431): run one at a time, the suite had grown to
about four hours. What is measured is unchanged: the same binaries, the same filters, one rayon thread each,
and profiles whose counts are sums, so the order and the overlap change no count.

<!-- binaries:start -->
1029 test binaries, 7 at a time: 59 minutes of wall time for 395 minutes of binary time.

| Test binary | Seconds | Status |
|---|---:|---|
| `mantra-kernel-cuda::installed` | 2,775 | passed |
| `mantra-postre::library_search` | 1,985 | passed |
| `mantra-causal-er::followups` | 950 | passed |
| `mantra-engine::kernel_program` | 888 | passed |
| `mantra-fit::condition_events_fit` | 626 | passed |
| `mantra-postre::projpred` | 602 | passed |
| `mantra-kernel-jit::passes` | 573 | passed |
| `mantra-information::network_forward_gradient` | 530 | passed |
| `mantra-engine::tape_program` | 478 | passed |
| `mantra-fit::global_field` | 424 | passed |
| `mantra-screening::invariance` | 412 | passed |
| `mantra-engine::mammillary_matrix_exponential_backend` | 384 | passed |
| `mantra-engine::lib` | 342 | passed |
| `mantra-postre::search` | 324 | passed |
| `mantra-engine::tsit45_jet` | 323 | passed |
<!-- binaries:end -->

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
- 2026-12-09 (issues #379, #368): a full run at `4fe67788` merged with the profiles of the tests added
  after it, 93.65% of lines workspace-wide. The full run alone left `mantra-cli` (91.59), `mantra-postre`
  (96.40), `mantra-project` and `mantra-tui` under their floors: the R parity cases were the only callers of
  `postre export`, `postre decide` and `held-out-density`, and nothing reached the group-LASSO branches
  #368 added to the comparison, the information criteria, the request page and the benchmark's refusals.
  Tests for each were added (`crates/mantra-cli/tests/postre_export_cli.rs` and one test in each of the
  other crates) and rerun under the full run's build (`cargo llvm-cov --no-report --workspace --lib --bins
  --tests -- NAMES`): profiles from a `-p CRATE` build are of a binary with another feature set, whose
  records the merge keeps apart, so they credited few of the new lines. The report says the tree was dirty
  because those tests were uncommitted when it was summarized; no source under `crates/*/src` was. Four
  crates stay below their floors, as at the last measurement (#376): `mantra-benchmark` (90.75, up from
  90.69), `mantra-engine` (91.70), `mantra-information` (96.26) and `mantra-screening` (97.40). The floors
  were not changed.
- 2026-12-11 (example-library batches 1-4: #382-#396, #402, #403, #405): a full run at `3de4d61e` merged with
  the profiles of the tests added after it, 93.66% of lines workspace-wide. The full run alone left nine crates
  under their floors. Five of them had lost lines to the batches' code:
  - `mantra-authoring` (96.39): the grammar text form and the chain, rule and register operations, which only
    the R parity cases reached;
  - `mantra-cli` (92.83) and `mantra-model` (91.67): the new `model` subcommands and the shared chain's
    refusals;
  - `mantra-discrimination` (91.72): a chain left out with its members;
  - `mantra-predictive-check` (97.36): the hidden-Markov derived-metric refusal and an observed record of an
    undeclared endpoint.

  Tests for each were added and rerun under the full run's build (`grammar_text::tests`,
  `chain_rule_register_operations.rs`, `shared_chain_refusals.rs`, and one test in each of the CLI, engine,
  discrimination and predictive-check suites). The grammar text tests found two defects, both fixed in the same
  commit: an enum written as several alternatives refused a wrong word naming only the last alternative, and a
  quoted field name the writer prints did not read back. `mantra-engine` (91.71) is back above its floor.
  Three crates stay below their floors (#376): `mantra-benchmark` (90.75), `mantra-screening` (97.40), both
  unchanged since the last measurement, and `mantra-information` (96.23, from 96.26). Information's new
  uncovered lines are the prior-floored grid anchor's derivative paths in `agq_closure.rs` (#403), which only
  the heavy tests run (`just check-heavy`). Five floors were raised; none was lowered.
- 2026-12-18 (issues #433-#436): a full run at `a98935ab` on a clean tree, 93.85% of lines workspace-wide,
  every crate at or above its floor. The first full run of the batch, at `c9bd04ef`, left `mantra-types` at
  94.25 against 94.63: the new `JointPassRealization`'s name parser had no test and its name accessor no
  caller. The test was added and the accessor removed (`every_offered_joint_pass_name_parses_and_no_other_does`).
  Rerunning only that test under the full run's build credited the crate with 90.83, because removing the
  accessor changed the crate's source and so its instrumented build. A change to source, not only to tests,
  needs a full run, which this one is. `mantra-information` (96.32) sits exactly on its floor less the slack.
  The batch's new files measure `factored_adjoint.rs` 97.16%, `tsit45_jet.rs` 92.17%, `factored_joint.rs`
  86.74% and `factored_dynamics.rs` 86.33% (the last two: refusals by name of plans the factored pass does not
  cover). 19 floors were raised; none was lowered.
- 2026-12-29 (batch 27: #401, #57, #19, #332, the Lua job profiles): a full run at `10aacb0e6` on a clean tree
  (all 962 test programs passed) merged with the profiles of the tests added after it, 93.88% of lines
  workspace-wide, every one of 44 crates at or above its floor. The full run alone left five crates short:
  `mantra-pbpk` (75.74 against 90.00; its tests were the heavy ones and the R parity cases), `mantra-causal-er`
  (83.70 against 91.22; the joint route ran only under `just check-heavy`), `mantra-cli` (92.25; no test ran
  `mantra pbpk`), `mantra-information` (96.24) and `mantra-predictive-check` (97.77). Tests were added for each
  (`crates/mantra-pbpk/tests/documents.rs` and `paths.rs`, `crates/mantra-cli/tests/pbpk_cli.rs`,
  `crates/mantra-causal-er/tests/routes.rs`, a joint run short enough for every commit in `followups.rs`, and
  cases in `event_time_information.rs` and `event_process_summary.rs`) and rerun under the full run's build
  (`cargo llvm-cov --no-report --workspace --test NAME...`); no source under `crates/*/src` changed after the
  full run. A second round was needed for `mantra-causal-er`: the merge credits a function with the lines of
  the one test program that covers it best, never the union, so refusals split between the crate's unit tests
  and an integration test counted for less than either list suggests, and the request's refusals are now in
  one table in `routes.rs`. The line-level pages (`cargo llvm-cov report --html`) show the union and
  understate what is missing; `llvm-cov show -name-regex` on the best program shows what the merge counts.
  `mantra-pbpk` now measures 92.44, `mantra-causal-er` 91.97, `mantra-information` 96.32 (on its floor less the
  slack, as on 2026-12-18). 30 floors were raised; none was lowered.
