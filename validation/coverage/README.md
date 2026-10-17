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
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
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
