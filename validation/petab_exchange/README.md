# PEtab exchange (issue #329, slice 3)

`mantra exchange petab-import` (`docs/exchange.md`, crate `mantra-exchange`) reads a PEtab v2
problem into the four inputs of a QSP calibration (`docs/qsp.md`). The tests in
`crates/mantra-exchange/tests/petab_import.rs` hold a problem against its closed form and PEtab's
density formulas, and every refusal by name, on every commit. This layer holds the external check:
the PEtab test suite's v2 SBML cases, each a problem with its log-likelihood and simulations
computed by the suite's authors, imported and evaluated by MANTRA.

`just on-demand petab-test-suite` (`validation/scripts/petab_test_suite.py`, class `record`)
fetches the suite's archive at a pinned commit, checks its sha256 and commits nothing of it. Each
case is imported with `--allow-lossy` (PEtab's tables carry no units; priors are dropped, the
suite's `llh` being the likelihood alone), evaluated at the nominal values (`mantra qsp fit` with
`max_iterations` 0 and no trust-region box, which moves nothing; a start on a bound is valid for
PEtab and refused by the box) and its records' predictions written (`mantra qsp simulate
--fit`). Stated before the first run, the suite's own criteria: `|llh - expected| < tol_llh` and
the mean absolute prediction error over the measurement rows below `tol_simulations`. No case that imports may fail; a construct outside the subset is refused by
name, at import or, for an equilibrium whose conserved total no reaction declares, at evaluation.
Stated before the recorded run of issue #479, from its development runs: at least 30 of the 34 cases
pass (23 before it).

Beside the suite, Fujita_SciSignal2010 (the benchmark of `validation/qsp_calibration`, fetched at
that study's pinned digests) is converted from the collection's PEtab v1 by
`validation/scripts/petab_v1.py` (each noise law kept exactly or refused by name), imported, and evaluated at its nominal values under the Fujita
study's declared solver tolerances; stated before the run, its log-likelihood holds AMICI's
recorded value within 1e-3 and the hand translation's within 1e-5 nats.

What the run is not: the suite's own runner, a claim of PEtab compliance, or a check of the
derivatives, priors (`unnorm_log_posterior`) or `chi2`.

`just on-demand petab-collection` (`validation/scripts/petab_collection.py`, class `record`, issue
#479) takes the whole PEtab benchmark collection: every published problem at a pinned commit,
converted by the same script, imported as it stands, and its log-likelihood read at the nominal
values from a copy that estimates nothing (the same model, data and values, with no derivative to
solve for), at two solver tolerances. Stated before the recorded run: a problem holds where the
tighter evaluation is within 1e-3 nats of the log-likelihood AMICI's authors record for it. One
AMICI records no value for is `unverified`, a number and never evidence. Every problem stays in the
table, refused, unevaluated or not, with its reason.

## Result

<!-- generated:petab-test-suite:begin -->
Recorded at `e4ff593c90` on the PEtab test suite at `ea4203023e38` (archive `a3c9dc67665d`, fetched and checked, never committed): 34 v2 SBML cases.

| outcome | cases |
|---|---:|
| passed (llh and simulations within the case's own tolerances) | 23 |
| refused by name at import | 10 |
| refused by name at evaluation | 1 |
| imported and failed | 0 |

No case that imported failed: every construct outside the subset was refused by name. The largest log-likelihood error of a passing case is 2e-13 and its largest single prediction error 2.1e-14.

| case | what it tests (the suite's words) | outcome | detail |
|---|---|---|---|
| 0001 | Simulation. Nothing special. | passed | llh error 5.4e-15; largest row error 1.4e-15 |
| 0002 | Simulation. Two conditions. Numeric parameter override. | passed | llh error 1.8e-15; largest row error 2.6e-15 |
| 0003 | Simulation. Numeric observable parameter overrides in measurement table. | passed | llh error 3.6e-15; largest row error 8.9e-16 |
| 0004 | Simulation. Observable parameters only defined in parameter table. | passed | llh error 1.8e-15; largest row error 8.9e-16 |
| 0005 | Simulation. Condition-specific parameters only defined in parameter table. | passed | llh error 8.9e-16; largest row error 1.3e-15 |
| 0006 | Simulation. Time-point specific numeric observable and noise parameter overrides, with and without scaling in the noise formula. | passed | llh error 7.1e-15; largest row error 2.1e-14 |
| 0007 | Simulation. Log-normal noise. | passed | llh error 1.3e-15; largest row error 1.7e-15 |
| 0008 | Simulation. Replicate measurements. | passed | llh error 3.8e-15; largest row error 1.4e-15 |
| 0009 | Simulation. Preequilibration. | passed | llh error 5e-15; largest row error 9.4e-16 |
| 0010 | Simulation. Preequilibration. One species reinitialized, one not. InitialAssignment to species overridden. | passed | llh error 2e-15; largest row error 1.7e-15 |
| 0011 | Simulation. InitialAssignment to species overridden. | passed | llh error 1.9e-14; largest row error 4e-15 |
| 0012 | Simulation. Initial compartment size in condition table. | passed | llh error 1.6e-13; largest row error 1.1e-14 |
| 0013 | Simulation. Species with InitialAssignment overridden by parameter. | passed | llh error 1.3e-13; largest row error 9.8e-15 |
| 0014 | Simulation. Multiple numeric noise parameter overrides. | passed | llh error 3.1e-15; largest row error 1.4e-15 |
| 0015 | Simulation. Single parametric noise parameter override. | passed | llh error 8.9e-16; largest row error 1.4e-15 |
| 0016 | Simultaneous state-dependent re-initialization of compartment size and contained species followed by event. | refused | a target value reading the state: the target value of S reads the species S: a value that reads the state is not read |
| 0017 | Simulation. Pre-equilibration. One species reinitialized, one not.InitialAssignment to species overridden. | passed | llh error 1.8e-15; largest row error 1.6e-15 |
| 0018 | Simulation. Preequilibration and RateRules. Non-zero simulation start time. InitialAssignment to species overridden. | refused at evaluation | an equilibrium whose conserved total no reaction declares: numerical failure: the state start's equilibration found no root (newton: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root; continuation: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root) |
| 0020 | Simulation. Estimated initial value via conditions table. | passed | llh error 1.4e-13; largest row error 8e-15 |
| 0021 | Observable-dependent noise formula. | passed | llh error 1.8e-15; largest row error 1.4e-15 |
| 0022 | Simultaneous re-initialization of compartment size and contained species. | refused | a later period changing a parameter: experiment experiment1's period at 10 changes default_compartment: a QSP condition is one set of covariate values, so a later change of a parameter is not read |
| 0023 | Events during steady-state simulations. | refused | SBML events: the SBML model _model.xml: SBML events are not read (a model event rule is MANTRA's own grammar; translate them by hand) |
| 0024 | Truncated prior distributions. | refused | an estimated parameter only a prior reads: parameter p_cauchy is estimated and read by nothing: no model expression, observable, noise formula or condition reads it, so only a prior could inform it |
| 0025 | Non-truncated prior distributions. | refused | an estimated parameter only a prior reads: parameter p_cauchy is estimated and read by nothing: no model expression, observable, noise formula or condition reads it, so only a prior could inform it |
| 0026 | Simulation. Estimated initial value via math expressions in conditions table. | refused | a start outside its bounds: parameter initial_A1: nominalValue 0.5 lies outside [1, 10] |
| 0027 | Simulation. Condition-specific parameters defined via math expressions in the parameter table. | passed | llh error 8.9e-16; largest row error 1.3e-15 |
| 0028 | Simulation. None t0 condition applied at time-point without measurements. | refused | a target value reading the state: the target value of A reads the species A: a value that reads the state is not read |
| 0029 | Simulation. Non-zero simulation start time | passed | llh error 6.2e-15; largest row error 1.3e-15 |
| 0030 | Simultaneous trigger of PEtab condition and SBML event. | refused | a target value reading the state: the target value of S reads the species S: a value that reads the state is not read |
| 0031 | Simulation. Two PEtab conditions applied at the same time point. | refused | a target value reading the state: the target value of A reads the species A: a value that reads the state is not read |
| 0032 | Simulation. A parameter to estimate both sets initial value and appears in observable formulas | passed | llh error 2e-13; largest row error 8e-15 |
| 0033 | Simulation. Single numeric noise parameter override in non-trivial noise formula. | passed | llh error 3.1e-15; largest row error 1.4e-15 |
| 0044 | Simulation. Parameter table entries replace InitialAssignments to parameters. | passed | llh error 0; largest row error 2e-15 |
| 0045 | Simulation. Initial assignments to a parameter and a species are evaluated once, after the first period's condition changes. Condition changes replace initial assignments. | refused | a later period changing a parameter: experiment e_override's period at 10 changes k: a QSP condition is one set of covariate values, so a later change of a parameter is not read |

**Fujita through PEtab.** Fujita_SciSignal2010, converted from the collection's PEtab v1 by this script, imported and evaluated at its nominal values under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-14`:

| log L | value | tolerance | holds |
|---|---:|---:|---|
| imported through PEtab | 53.083769 |  |  |
| AMICI's recorded value | 53.083777 | 1e-03 | yes |
| the hand translation (`qsp-fujita` at `de174fbf9b`) | 53.083767 | 1e-05 | yes |
<!-- generated:petab-test-suite:end -->

## The benchmark collection

<!-- generated:petab-collection:begin -->
<!-- generated:petab-collection:end -->
