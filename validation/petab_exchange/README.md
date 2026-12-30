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
Recorded at `5f932f3716` on the PEtab test suite at `ea4203023e38` (archive `a3c9dc67665d`, fetched and checked, never committed): 34 v2 SBML cases.

| outcome | cases |
|---|---:|
| passed (llh and simulations within the case's own tolerances) | 31 |
| refused by name at import | 2 |
| refused by name at evaluation | 1 |
| imported and failed | 0 |

No case that imported failed: every construct outside the subset was refused by name. The largest log-likelihood error of a passing case is 2.6e-07 and its largest single prediction error 2e-07.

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
| 0016 | Simultaneous state-dependent re-initialization of compartment size and contained species followed by event. | passed | llh error 1.5e-11; largest row error 8.5e-14 |
| 0017 | Simulation. Pre-equilibration. One species reinitialized, one not.InitialAssignment to species overridden. | passed | llh error 1.8e-15; largest row error 1.6e-15 |
| 0018 | Simulation. Preequilibration and RateRules. Non-zero simulation start time. InitialAssignment to species overridden. | refused at evaluation | an equilibrium whose conserved total no reaction declares: numerical failure: the state start's equilibration found no root (newton: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root; continuation: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root) |
| 0020 | Simulation. Estimated initial value via conditions table. | passed | llh error 1.4e-13; largest row error 8e-15 |
| 0021 | Observable-dependent noise formula. | passed | llh error 1.8e-15; largest row error 1.4e-15 |
| 0022 | Simultaneous re-initialization of compartment size and contained species. | passed | llh error 2.6e-07; largest row error 9.8e-08 |
| 0023 | Events during steady-state simulations. | refused | an event beside an equilibration: the model has events and experiment experiment1 starts from an equilibration: an event beside an equilibration is not read |
| 0024 | Truncated prior distributions. | passed | llh error 2.8e-15; largest row error 0 |
| 0025 | Non-truncated prior distributions. | passed | llh error 2.8e-15; largest row error 0 |
| 0026 | Simulation. Estimated initial value via math expressions in conditions table. | passed | llh error 1.4e-13; largest row error 8e-15 |
| 0027 | Simulation. Condition-specific parameters defined via math expressions in the parameter table. | passed | llh error 8.9e-16; largest row error 1.3e-15 |
| 0028 | Simulation. None t0 condition applied at time-point without measurements. | passed | llh error 3.8e-08; largest row error 2e-07 |
| 0029 | Simulation. Non-zero simulation start time | passed | llh error 6.2e-15; largest row error 1.3e-15 |
| 0030 | Simultaneous trigger of PEtab condition and SBML event. | passed | llh error 1.5e-11; largest row error 8.5e-14 |
| 0031 | Simulation. Two PEtab conditions applied at the same time point. | passed | llh error 2.5e-07; largest row error 3.4e-09 |
| 0032 | Simulation. A parameter to estimate both sets initial value and appears in observable formulas | passed | llh error 2e-13; largest row error 8e-15 |
| 0033 | Simulation. Single numeric noise parameter override in non-trivial noise formula. | passed | llh error 3.1e-15; largest row error 1.4e-15 |
| 0044 | Simulation. Parameter table entries replace InitialAssignments to parameters. | passed | llh error 0; largest row error 2e-15 |
| 0045 | Simulation. Initial assignments to a parameter and a species are evaluated once, after the first period's condition changes. Condition changes replace initial assignments. | refused | an event beside an equilibration: experiment e_override's period at 10 changes a parameter or reads the state, which makes it an event of the model, and experiment e_preeq starts from an equilibration: an event beside an equilibration is not read |

**Fujita through PEtab.** Fujita_SciSignal2010, converted from the collection's PEtab v1 by this script, imported and evaluated at its nominal values under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-14`:

| log L | value | tolerance | holds |
|---|---:|---:|---|
| imported through PEtab | 53.083769 |  |  |
| AMICI's recorded value | 53.083777 | 1e-03 | yes |
| the hand translation (`qsp-fujita` at `de174fbf9b`) | 53.083767 | 1e-05 | yes |
<!-- generated:petab-test-suite:end -->

## The benchmark collection

<!-- generated:petab-collection:begin -->
Recorded at `5f932f3716` on the collection at `49900951a559` (archive `0acf9d5e21af`, fetched and checked, never committed) against AMICI's values at `3470cbae9a69`: 35 problems.

| outcome | problems |
|---|---:|
| within 1e-3 nats of AMICI's value (`holds`) | 12 |
| evaluated, and further than 1e-3 nats from AMICI's value (`differs`) | 1 |
| evaluated, and AMICI records no value: not evidence (`unverified`) | 13 |
| imported, and no value (`not_evaluated`) | 7 |
| refused by name at import (`refused`) | 2 |
| refused by name by the conversion from PEtab v1 (`not_converted`) | 0 |

The largest error of a problem that holds is 0.00044 nats. "Solver" is the difference between the evaluations at `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-12` and `--generic-ode-rtol 1e-12 --generic-ode-atol 1e-16`; the error is the second's.

| problem | outcome | records | log L | AMICI | error | solver | detail |
|---|---|---:|---:|---:|---:|---:|---|
| Alkan_SciSignal2018 | unverified | 1733 | -68.6507 |  |  | 4e-08 |  |
| Armistead_CellDeathDis2024 | unverified | 58 | 301.916 |  |  | 0 |  |
| Bachmann_MSB2011 | holds | 541 | 418.406 | 418.406 | 1.3e-05 | 3.3e-07 |  |
| Beer_MolBioSystems2014 | holds | 27132 | 58622.9 | 58622.9 | 0.00044 | 4.2e-07 |  |
| Bertozzi_PNAS2020 | unverified | 22 | -158.864 |  |  | 1.7e-10 |  |
| Blasi_CellSystems2016 | unverified | 252 | 642.827 |  |  | 0 |  |
| Boehm_JProteomeRes2014 | holds | 48 | -138.222 | -138.222 | 8.1e-07 | 6e-08 |  |
| Borghans_BiophysChem1997 | not evaluated | 111 |  | 83.3237 |  |  | ode solver failure (StepBudgetExceeded): generic_ode solve exceeded the 5000-step budget without reaching the target time |
| Brannmark_JBC2010 | holds | 43 | -141.889 | -141.889 | 9.1e-05 | 7.6e-08 |  |
| Bruno_JExpBot2016 | holds | 77 | 46.6882 | 46.6882 | 4.4e-06 | 0 |  |
| Chen_MSB2009 | not evaluated | 120 |  | -115700 |  |  | ode solver failure (StepBudgetExceeded): generic_ode solve exceeded the 5000-step budget without reaching the target time |
| Crauste_CellSystems2017 | differs | 21 | -190.964 | -190.965 | 0.0012 | 1.6e-10 |  |
| Elowitz_Nature2000 | not evaluated | 58 |  | 63.2028 |  |  | ode solver failure (StepBudgetExceeded): generic_ode solve exceeded the 5000-step budget without reaching the target time |
| Fiedler_BMCSystBiol2016 | holds | 72 | 58.5839 | 58.5839 | 3.1e-05 | 2.5e-09 |  |
| Froehlich_CellSystems2018 | not evaluated | 9169 |  |  |  |  | stopped over 8 GiB |
| Fujita_SciSignal2010 | holds | 144 | 53.0838 | 53.0838 | 1.1e-05 | 2.6e-05 |  |
| Giordano_Nature2020 | not evaluated | 313 |  |  |  |  | unsupported feature: subject pred1#1: a switch of a generic_ode at a time that moves with the parameters falls at 4, together with another switch; its derivative there is one-sided (issue #303) |
| Isensee_JCB2018 | not evaluated | 687 |  | -3949.38 |  |  | numerical failure: the state start's equilibration found no root (newton: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root; continuation: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root) |
| Lang_PLOSComputBiol2024 | refused | 9600 |  |  |  |  | parameter kDpApc_1's start 0 is not positive, which its bounds [0.000000000000000000000001, 0.03] and the log chart need |
| Laske_PLOSComputBiol2019 | unverified | 42 | -315.906 |  |  | 4.3e-10 |  |
| Liu_IFACPapersOnLine2025 | unverified | 100 | -723.357 |  |  | 1.4e-10 |  |
| Lucarelli_CellSystems2018 | holds | 1755 | -1681.61 | -1681.61 | 7.9e-06 | 9.7e-09 |  |
| Okuonghae_ChaosSolitonsFractals2020 | unverified | 92 | -470491 |  |  | 2.7e-05 |  |
| Oliveira_NatCommun2021 | unverified | 120 | -9.6234e+06 |  |  | 0.00033 |  |
| Perelson_Science1996 | unverified | 16 | -432.039 |  |  | 0 |  |
| Rahman_MBS2016 | unverified | 23 | -21.1535 |  |  | 1.6e-11 |  |
| Raia_CancerResearch2011 | unverified | 205 | -346.09 |  |  | 3.2e-08 |  |
| Raimundez_PCB2020 | not evaluated | 627 |  |  |  |  | numerical failure: the state start's equilibration found no root (newton: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root; continuation: numerical failure: the Jacobian of the dynamics, each declared conserved total in place of a row, is singular: a conserved total the model does not declare, or a degenerate root) |
| SalazarCavazos_MBoC2020 | unverified | 18 | -367.188 |  |  | 6e-09 |  |
| Schwen_PONE2014 | holds | 286 | -943.999 | -943.999 | 1.9e-06 | 3.7e-10 |  |
| Smith_BMCSystBiol2013 | refused |  |  | -888198 |  |  | the SBML model model.xml: reaction `R16f`: a piecewise condition that reads a species or other state (a switch the solver would have to locate) is not held |
| Sneyd_PNAS2002 | holds | 135 | 319.792 | 319.792 | 1.1e-06 | 0 |  |
| Weber_BMC2015 | holds | 135 | -296.202 | -296.202 | 7e-06 | 1.7e-09 |  |
| Zhao_QuantBiol2020 | unverified | 82 | -777.344 |  |  | 6.6e-09 |  |
| Zheng_PNAS2012 | holds | 60 | 278.334 | 278.334 | 1.1e-06 | 0 |  |
<!-- generated:petab-collection:end -->
