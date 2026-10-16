# Opt-In Per-Subject Failure Capture & Error Handling Validation

Validation evidence for MANTRA's opt-in per-subject failure capture, adversarial subject rejection, partial population recovery, and total population failure reporting.

## Scientific Invariants & Principles

1. **Denominators and Reports Remain Intact:**
   - As mandated by MANTRA's core invariants, estimator failures and failed simulation replicates remain in denominators and reports.
   - Population evaluations explicitly record `total_subjects`, `evaluated_subjects`, `failed_subjects`, and a detailed `failures` vector containing every un-evaluable subject's stage, error classification, and partial optimizer state.
2. **Default Short-Circuiting (No Silent Dropping):**
   - By default (`capture_subject_failures: false`, the default in `RuntimePolicy` and CLI), any individual subject evaluation or simulation failure triggers an immediate error.
   - No subject data is silently ignored or omitted without explicit user consent.
   - The returned error provides an actionable hint explaining how to opt in to failure capture.
3. **Acceptance vs. Repair Semantics:**
   - Opting in via `--capture-failures` (or `RuntimePolicy.capture_subject_failures = true` / `SimulationConfig.capture_failures = true`) means *accepting* the individual subject failure and continuing evaluation if and only if the remaining subjects support a stable population/individual model.
   - Opting in does **not** fix or repair the underlying numerical defect; it accepts the failure, excludes the invalid subject from the objective sum and parameter updates, and documents the full failure context in the result object.
4. **Total Population Failure Representation:**
   - If *all* subjects in a population fail, or if the population model itself cannot be evaluated, the result object documents a total failure:
     - `status`: `PopulationStatus::Failed` (`"failed"`)
     - `objective`: `None` (`null` in JSON, rather than an erroneous `0.0` or arbitrary penalty)
     - `evaluated_subjects`: `0`
     - `failed_subjects`: `total_subjects`
     - `population_failure`: `Some("all N subjects in the population failed numerical evaluation")`
   - This prevents downstream optimization or geometry routines from misinterpreting complete numerical breakdown as zero objective or spurious convergence.

---

## Validation Fixtures

- [`fixtures/oral_lognormal.model.json`](fixtures/oral_lognormal.model.json): One-compartment oral absorption model with log-normal residual likelihood (`sigma_log = 0.1`). Because oral concentration at $t=0$ is identically zero ($A_{\text{central}}(0) = 0$), any observation at $t=0$ requires evaluating $\ln(0)$, which is strictly invalid for a log-normal likelihood and provably triggers a numerical domain failure.
- [`fixtures/mixed_population.events.json`](fixtures/mixed_population.events.json): Population of 3 subjects:
  - `subject-1`: Valid post-dose PK timecourse ($t = 0.5, 1.0, 2.0, 4.0, 8.0, 24.0$ h).
  - `subject-2`: Adversarial subject with an observation at $t = 0.0$ h following extravascular dose.
  - `subject-3`: Valid post-dose PK timecourse ($t = 0.5, 1.0, 2.0, 4.0, 8.0, 24.0$ h).
- [`fixtures/all_adversarial_population.events.json`](fixtures/all_adversarial_population.events.json): Population of 2 subjects, both possessing adversarial observations at $t = 0.0$ h.

---

## Summary of Results

The captured rows are rendered from the four reports by `validation/scripts/render_error_handling.py`
(`just check` fails if the page is not what they render to). The two default rows write no report;
their exit code and error text are asserted by `crates/mantra-cli/tests/error_handling_cli.rs`.

<!-- summary:start -->
| Workflow | Population Fixture | CLI Arguments / Flags | Exit Code | Result Status | Total Subj | Eval Subj | Fail Subj | Objective ($\text{NLL}$) | Diagnostic / Failure Context |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Population Evaluation (Default)** | Mixed (3 subjects: 2 valid, 1 adversarial) | `mantra evaluate-population oral_lognormal.model.json mixed_population.events.json` | `1` | `Err` | n/a | n/a | n/a | n/a | Short-circuits on `subject-2` and writes no report. The error names the subject and the stage and gives an actionable hint to opt in via `--capture-failures` (asserted by `crates/mantra-cli/tests/error_handling_cli.rs`). |
| **Population Evaluation (Captured)** | Mixed (3 subjects: 2 valid, 1 adversarial) | `mantra evaluate-population ... --capture-failures --output reports/evaluation_partial_success.json` | `0` | `partial_success` | 3 | 2 | 1 | `-0.381458` | `subject-2` captured in `failures` at `conditional_mode_search` with `prediction_failed` and partial state $\eta = [0, 0, 0]$. `subject-1` and `subject-3` converged. |
| **Population Evaluation (All Fail)** | All Adversarial (2 subjects: 2 adversarial) | `mantra evaluate-population ... --capture-failures --output reports/evaluation_total_failure.json` | `0` | `failed` | 2 | 0 | 2 | `null` | All 2 subjects documented in `failures`. `population_failure` is `"all 2 subjects in the population failed numerical evaluation"`; the objective is `null` (avoiding a false zero loss). |
| **Stochastic Simulation (Default)** | Mixed (3 subjects: 2 valid, 1 adversarial) | `mantra simulate oral_lognormal.model.json mixed_population.events.json --with-variability` | `1` | `Err` | n/a | n/a | n/a | N/A | Short-circuits on `subject-2` during observation noise generation and writes no report. The error names the replicate and subject and gives an actionable hint (asserted by the same test file). |
| **Stochastic Simulation (Captured)** | Mixed (3 subjects: 2 valid, 1 adversarial) | `mantra simulate ... --with-variability --capture-failures --output reports/simulation_partial_success.json` | `0` | `Ok` | 3 | 2 | 1 | N/A | 12 simulated records generated for `subject-1` and `subject-3`. `subject-2` recorded in `failures` with `observation_noise_failed`. |
| **Stochastic Simulation (All Fail)** | All Adversarial (2 subjects: 2 adversarial) | `mantra simulate ... --with-variability --capture-failures --output reports/simulation_total_failure.json` | `0` | `Ok` | 2 | 0 | 2 | N/A | 0 records generated. All 2 subjects documented in `failures`. `simulation_failure` is `"all 2 simulation tasks failed"`. |
<!-- summary:end -->

---

## Generated Reports

<!-- reports:start -->
- [`reports/evaluation_partial_success.json`](reports/evaluation_partial_success.json): Partial success population evaluation report demonstrating preserved denominators (`total_subjects: 3`, `evaluated_subjects: 2`, `failed_subjects: 1`), evaluated subjects array, and detailed subject failure record.
- [`reports/evaluation_total_failure.json`](reports/evaluation_total_failure.json): Total population failure report demonstrating `status: "failed"`, `objective: null`, `evaluated_subjects: 0`, and explicit `population_failure` string.
- [`reports/simulation_partial_success.json`](reports/simulation_partial_success.json): Stochastic simulation report with partial failure capture (12 records, 1 failure).
- [`reports/simulation_total_failure.json`](reports/simulation_total_failure.json): Stochastic simulation report with total failure capture (0 records, 2 failures).
<!-- reports:end -->
