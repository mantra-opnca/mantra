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
Recorded at `c49803a965` on SBML Test Suite release 3.5.0 (`523bed258b38`, fetched and checked, never committed): 1823 semantic cases, 1789 of them time courses.

| outcome | cases |
|---|---:|
| passed (every value within the case's own tolerance) | 639 |
| refused by name at import | 1148 |
| imported and failed | 2 |
| not a time course (flux balance, stochastic) | 34 |
| no level the importer reads | 0 |

**2 cases imported and failed** (listed in the report): the importer is wrong on them. The largest error of a passing case is 0.408 of its bound. The passing cases were read at L3V2 (623), L3V1 (10), L2V4 (6); 638 of them imported with a lossy entry (units the document does not give).

**Round trip.** Each passing case's package was exported (`mantra exchange sbml-export`), imported again observing the same outputs, simulated and held to the same criterion:

| round trip | cases |
|---|---:|
| export refused | 56 |
| passed | 583 |

The largest error of a passing round trip is 0.408 of its bound. Round trips that did not pass: 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpybldxghc/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpcgu0p8g7/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpwzmxpn8n/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpoebszo86/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpewp5fo4a/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpg_gvw3rn/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp_gl6cwhn/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp3_jonlmr/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpr6z1lpl7/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpktc9zsbc/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpmjekvrpw/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp1hgt__ml/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp88_sbyhj/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp9ddd6wbb/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmptfjuy8vr/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp3vf9earv/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp00i8ucy6/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpptrvvrnp/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp2qcdtx9_/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpbvspi_gj/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpdw45h611/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpnmsjv8xk/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpl7cfja5a/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpbni3nkjv/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpb3g2ywf6/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmplu7h3_st/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpu1cskk4a/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpjm1ohxhm/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpnhf00wa9/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp_4q02gww/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp8yzmh1mx/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpruct_ys3/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpcs3jsm0_/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp4n9ctoje/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpk9j6xgih/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp5ntw_89e/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpq16lcudl/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpo8i80gue/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp90myv2g8/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp3a3oz_4o/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpmbq12oz7/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpie15jpfg/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpdldhrtj2/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpv2a4vi1r/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp420k_okt/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpa_8d2feq/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp2yf8q39s/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp5_3vj73h/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp045963_w/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp34esw_c7/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpv2xnlve7/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp93w4soj8/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmp3oe2rxha/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpdnewspvz/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpwyx56qug/model.json: the component declares `algebraic`, which SBML export does not write; 1 x Error: /var/folders/sv/4bvqm_v97854tnh2ccfw_cc40000gn/T/tmpxdg78dl6/model.json: the component declares `algebraic`, which SBML export does not write.

Refusals, by the construct the sentence names:

| construct refused | cases |
|---|---:|
| events | 449 |
| a required package | 125 |
| variable stoichiometry | 116 |
| no state (only rules or constants) | 102 |
| varying compartment | 93 |
| conversion factor | 73 |
| compartment without a size | 32 |
| fast reaction | 29 |
| MathML outside the subset | 28 |
| rateOf | 25 |
| piecewise reading a state | 19 |
| delay | 18 |
| rate rule on another kind of symbol | 16 |
| reaction rate read as a symbol | 6 |
| the unit check | 5 |
| a declaration without math | 4 |
| no structural parameter | 3 |
| algebraic rule | 3 |
| a value that is not finite | 1 |
| a negative initial state | 1 |

By the suite's component tags (time courses only; a case counts under each of its tags):

| component tag | cases | passed | refused | failed |
|---|---:|---:|---:|---:|
| `Compartment` | 1457 | 613 | 842 | 2 |
| `Species` | 1420 | 613 | 805 | 2 |
| `Reaction` | 1342 | 599 | 741 | 2 |
| `Parameter` | 1597 | 587 | 1008 | 2 |
| `AssignmentRule` | 390 | 127 | 263 | 0 |
| `RateRule` | 411 | 125 | 286 | 0 |
| `FunctionDefinition` | 206 | 103 | 102 | 1 |
| `InitialAssignment` | 316 | 92 | 224 | 0 |
| `AlgebraicRule` | 125 | 56 | 67 | 2 |
| `CSymbolTime` | 254 | 30 | 224 | 0 |
| `CSymbolAvogadro` | 23 | 2 | 21 | 0 |
| `CSymbolDelay` | 54 | 0 | 54 | 0 |
| `CSymbolRateOf` | 62 | 0 | 62 | 0 |
| `EventNoDelay` | 277 | 0 | 277 | 0 |
| `EventPriority` | 61 | 0 | 61 | 0 |
| `EventWithDelay` | 230 | 0 | 230 | 0 |
| `StoichiometryMath` | 70 | 0 | 70 | 0 |
| `comp:Deletion` | 14 | 0 | 14 | 0 |
| `comp:ExternalModelDefinition` | 10 | 0 | 10 | 0 |
| `comp:ModelDefinition` | 115 | 0 | 115 | 0 |
| `comp:Port` | 16 | 0 | 16 | 0 |
| `comp:ReplacedBy` | 16 | 0 | 16 | 0 |
| `comp:ReplacedElement` | 99 | 0 | 99 | 0 |
| `comp:SBaseRef` | 18 | 0 | 18 | 0 |
| `comp:Submodel` | 123 | 0 | 123 | 0 |

By the suite's test tags:

| test tag | cases | passed | refused | failed |
|---|---:|---:|---:|---:|
| `Amount` | 1308 | 541 | 765 | 2 |
| `InitialValueReassigned` | 666 | 181 | 483 | 2 |
| `NonUnityCompartment` | 298 | 127 | 171 | 0 |
| `BoundaryCondition` | 213 | 113 | 100 | 0 |
| `NonUnityStoichiometry` | 308 | 75 | 233 | 0 |
| `Concentration` | 110 | 72 | 38 | 0 |
| `HasOnlySubstanceUnits` | 114 | 53 | 61 | 0 |
| `LocalParameters` | 94 | 53 | 41 | 0 |
| `NonConstantParameter` | 431 | 43 | 388 | 0 |
| `ReversibleReaction` | 63 | 40 | 23 | 0 |
| `ConstantSpecies` | 56 | 37 | 19 | 0 |
| `MultiCompartment` | 39 | 18 | 21 | 0 |
| `SpeciesReferenceInMath` | 45 | 11 | 34 | 0 |
| `DefaultValue` | 85 | 6 | 79 | 0 |
| `0D-Compartment` | 39 | 1 | 38 | 0 |
| `AssignedConstantStoichiometry` | 127 | 0 | 127 | 0 |
| `AssignedVariableStoichiometry` | 73 | 0 | 73 | 0 |
| `BoolNumericSwap` | 11 | 0 | 11 | 0 |
| `ConversionFactors` | 81 | 0 | 81 | 0 |
| `DelayInEventAssignment` | 4 | 0 | 4 | 0 |
| `DelayInTrigger` | 4 | 0 | 4 | 0 |
| `EventIsNotPersistent` | 37 | 0 | 37 | 0 |
| `EventIsPersistent` | 46 | 0 | 46 | 0 |
| `EventT0Firing` | 40 | 0 | 40 | 0 |
| `EventUsesAssignmentTimeValues` | 30 | 0 | 30 | 0 |
| `EventUsesTriggerTimeValues` | 37 | 0 | 37 | 0 |
| `FastReaction` | 35 | 0 | 35 | 0 |
| `L3v2MathML` | 13 | 0 | 13 | 0 |
| `MultipleFastReactions` | 2 | 0 | 2 | 0 |
| `NoMathML` | 27 | 0 | 27 | 0 |
| `NonConstantCompartment` | 78 | 0 | 78 | 0 |
| `RandomEventExecution` | 15 | 0 | 15 | 0 |
| `UncommonMathML` | 57 | 0 | 57 | 0 |
| `VolumeConcentrationRates` | 19 | 0 | 19 | 0 |
| `comp:ConversionFactor` | 12 | 0 | 12 | 0 |
| `comp:ExtentConversionFactor` | 13 | 0 | 13 | 0 |
| `comp:SubmodelOutput` | 83 | 0 | 83 | 0 |
| `comp:TimeConversionFactor` | 21 | 0 | 21 | 0 |

One case per component tag, the lowest-numbered time course carrying it (chosen before the run, whatever its outcome): Reaction 00001 (passed), RateRule 00031 (passed), AssignmentRule 00029 (refused), InitialAssignment 00027 (passed), FunctionDefinition 00025 (passed), CSymbolTime 00851 (passed).

![SBML Test Suite cases against their expected values](assets/test_suite_cases.svg)
<!-- generated:sbml-test-suite:end -->

## What the refusals mean

Every refused case is refused at import with one sentence naming the construct, recorded in the
report under `cases[].reason`. The largest groups (events, the packages, variable stoichiometry,
algebraic rules, varying compartments, delays) are outside the subset `docs/exchange.md` declares;
a model event rule or a declared reaction is how MANTRA writes the first by hand. A case with no
species and no rate rule (only assignment rules over time) has no state for a `generic_ode`
component to hold, and is refused rather than given a placeholder state.
