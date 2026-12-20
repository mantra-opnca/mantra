# SBML exchange (issue #329, slice 3)

`mantra exchange sbml-import` (`docs/exchange.md`, crate `mantra-exchange`) reads the SBML Core
subset into a model package with a translation certificate. The tests in
`crates/mantra-exchange/tests/sbml_import.rs` hold closed forms and every refusal by name on every
commit. This layer holds the external check: the SBML Test Suite's semantic cases, each a model with
its expected time course computed by the suite's authors, imported and simulated by MANTRA.

`just on-demand sbml-test-suite` (`validation/scripts/sbml_test_suite.py`, class `record`) fetches
the suite's release archive, checks its sha256 against the pinned digest and commits nothing of it.
For each time-course case it imports the first level the importer reads (L3V2, L3V1, then L2V4) with
`--allow-lossy` (most cases declare no units), observes each variable of the case's settings as an
amount, a concentration or as SBML math reads it, as the settings list it, simulates the package at
every expected time with `mantra simulate`, and compares each value with the suite's own criterion,
`|simulated - expected| <= absolute + relative * |expected|` from the case's settings. Stated before
the first run: no case that imports may fail; a construct outside the subset is refused by name.

What the run is not: the suite's own test runner, a claim of SBML compliance, or a check of the
derivatives (the cases state values only; the package's derivatives are the engine's, held by its
own tests). The test cases' observations are declared by the study (`--observe`), not read from the
model, as SBML has no observation model.

## Result

<!-- generated:sbml-test-suite:begin -->
<!-- generated:sbml-test-suite:end -->

## What the refusals mean

Every refused case is refused at import with one sentence naming the construct, recorded in the
report under `cases[].reason`. The largest groups (events, the packages, variable stoichiometry,
algebraic rules, varying compartments, delays) are outside the subset `docs/exchange.md` declares;
a model event rule or a declared reaction is how MANTRA writes the first by hand. A case with no
species and no rate rule (only assignment rules over time) has no state for a `generic_ode`
component to hold, and is refused rather than given a placeholder state.
