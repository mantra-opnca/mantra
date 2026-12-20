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

Beside the suite, Fujita_SciSignal2010 (the benchmark of `validation/qsp_calibration`, fetched at
that study's pinned digests) is converted from the collection's PEtab v1 by the script (the subset
it uses, anything else refused), imported, and evaluated at its nominal values under the Fujita
study's declared solver tolerances; stated before the run, its log-likelihood holds AMICI's
recorded value within 1e-3 and the hand translation's within 1e-5 nats.

What the run is not: the suite's own runner, a claim of PEtab compliance, or a check of the
derivatives, priors (`unnorm_log_posterior`) or `chi2`.

## Result

<!-- generated:petab-test-suite:begin -->
<!-- generated:petab-test-suite:end -->
