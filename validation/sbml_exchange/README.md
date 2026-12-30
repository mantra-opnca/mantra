# SBML exchange (issue #329, slice 3)

`mantra exchange sbml-import` (`docs/exchange.md`, crate `mantra-exchange`) reads the SBML Core
subset into a model package with a translation certificate. The tests in
`crates/mantra-exchange/tests/sbml_import.rs` hold closed forms and every refusal by name on every
commit. This layer holds the external check: the SBML Test Suite's semantic cases, each a model with
its expected time course computed by the suite's authors, imported and simulated by MANTRA.

`just on-demand sbml-test-suite` (`validation/scripts/sbml_test_suite.py`, class `record`) fetches
the suite's release archive, checks its sha256 against the pinned digest and commits nothing of it.
For each time-course case it imports the first level the importer reads (L3V2, L3V1, then L2V5, L2V4 and L2V3) with
`--allow-lossy` (most cases declare no units), observes each variable of the case's settings as an
amount, a concentration or as SBML math reads it, as the settings list it, simulates the package at
every expected time with `mantra simulate`, and compares each value with the suite's own criterion,
`|simulated - expected| <= absolute + relative * |expected|` from the case's settings. Stated before
the first run: no case that imports may fail; a construct outside the subset is refused by name.
Stated before the recorded run of issue #479, from its development runs: at least 1,480 cases pass
(806 before it), no case that passed before is lost, and none gives a wrong value. Two events due
together that no priority orders are a refusal of the solve and not of the import, since only the
solve knows which coincide; the suite's expected values for them are one order drawn at random.

What the run is not: the suite's own test runner, a claim of SBML compliance, or a check of the
derivatives (the cases state values only; the package's derivatives are the engine's, held by its
own tests). The test cases' observations are declared by the study (`--observe`), not read from the
model, as SBML has no observation model.

## Result

<!-- generated:sbml-test-suite:begin -->
Recorded at `5f932f3716` on SBML Test Suite release 3.5.0 (`523bed258b38`, fetched and checked, never committed): 1823 semantic cases, 1789 of them time courses.

| outcome | cases |
|---|---:|
| passed (every value within the case's own tolerance) | 1488 |
| refused by name at import | 283 |
| refused by name where the solve met it | 17 |
| imported and gave a wrong value | 0 |
| imported, and the simulation stopped with an error | 1 |
| not a time course (flux balance, stochastic) | 34 |
| no level the importer reads | 0 |

No case that imported gave a value outside the criterion. The criterion stated above is still not met, because the simulation stopped with an error in case 01395 (`Error: ode solver failure (MinimumStepSizeReached): generic_ode solve failed: ODE solver error: Step size is too small at time = 0.0000046740002764603465`). The largest error of a passing case is 0.769 of its bound. The passing cases were read at L3V2 (1396), L3V1 (13), L2V5 (79); 1468 of them imported with a lossy entry (units the document does not give).

**Round trip.** Each passing case's package was exported (`mantra exchange sbml-export`), imported again observing the same outputs, simulated and held to the same criterion:

| round trip | cases |
|---|---:|
| export refused | 406 |
| passed | 1082 |

The largest error of a passing round trip is 0.408 of its bound. Round trips that did not pass: 406 x the model declares `model_events`, which SBML export does not write.

Refusals, by the construct the sentence names:

| construct refused | cases |
|---|---:|
| a required package | 123 |
| delay | 49 |
| fast reaction | 35 |
| piecewise reading a state | 24 |
| events beside an algebraic rule | 19 |
| MathML outside the subset | 17 |
| events due together that no priority orders | 15 |
| algebraic rule | 11 |
| an event value read where it fires, for a compartment that resizes | 3 |
| a trigger left undecided by its own event's jump | 2 |
| the unit check | 1 |
| a value that is not finite | 1 |

By the suite's component tags (time courses only; a case counts under each of its tags):

| component tag | cases | passed | refused | failed |
|---|---:|---:|---:|---:|
| `Parameter` | 1597 | 1333 | 263 | 1 |
| `Compartment` | 1457 | 1262 | 194 | 1 |
| `Species` | 1420 | 1239 | 180 | 1 |
| `Reaction` | 1342 | 1184 | 157 | 1 |
| `RateRule` | 411 | 347 | 64 | 0 |
| `AssignmentRule` | 390 | 290 | 99 | 1 |
| `InitialAssignment` | 316 | 284 | 32 | 0 |
| `EventNoDelay` | 277 | 221 | 56 | 0 |
| `EventWithDelay` | 230 | 202 | 28 | 0 |
| `FunctionDefinition` | 206 | 180 | 26 | 0 |
| `CSymbolTime` | 254 | 169 | 85 | 0 |
| `AlgebraicRule` | 125 | 86 | 39 | 0 |
| `StoichiometryMath` | 70 | 67 | 3 | 0 |
| `CSymbolRateOf` | 62 | 57 | 5 | 0 |
| `EventPriority` | 61 | 36 | 25 | 0 |
| `CSymbolAvogadro` | 23 | 23 | 0 | 0 |
| `CSymbolDelay` | 54 | 0 | 54 | 0 |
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
| `Amount` | 1308 | 1137 | 170 | 1 |
| `InitialValueReassigned` | 666 | 529 | 136 | 1 |
| `NonConstantParameter` | 431 | 286 | 144 | 1 |
| `NonUnityStoichiometry` | 308 | 282 | 26 | 0 |
| `NonUnityCompartment` | 298 | 270 | 28 | 0 |
| `BoundaryCondition` | 213 | 192 | 21 | 0 |
| `AssignedConstantStoichiometry` | 127 | 122 | 5 | 0 |
| `Concentration` | 110 | 102 | 8 | 0 |
| `HasOnlySubstanceUnits` | 114 | 92 | 22 | 0 |
| `LocalParameters` | 94 | 90 | 4 | 0 |
| `DefaultValue` | 85 | 79 | 6 | 0 |
| `ConversionFactors` | 81 | 72 | 9 | 0 |
| `NonConstantCompartment` | 78 | 71 | 7 | 0 |
| `AssignedVariableStoichiometry` | 73 | 66 | 7 | 0 |
| `ReversibleReaction` | 63 | 56 | 7 | 0 |
| `ConstantSpecies` | 56 | 50 | 6 | 0 |
| `EventIsPersistent` | 46 | 40 | 6 | 0 |
| `0D-Compartment` | 39 | 39 | 0 | 0 |
| `EventT0Firing` | 40 | 37 | 3 | 0 |
| `UncommonMathML` | 57 | 36 | 21 | 0 |
| `EventUsesTriggerTimeValues` | 37 | 31 | 6 | 0 |
| `SpeciesReferenceInMath` | 45 | 29 | 16 | 0 |
| `EventUsesAssignmentTimeValues` | 30 | 27 | 3 | 0 |
| `MultiCompartment` | 39 | 26 | 13 | 0 |
| `NoMathML` | 27 | 25 | 2 | 0 |
| `EventIsNotPersistent` | 37 | 18 | 19 | 0 |
| `VolumeConcentrationRates` | 19 | 14 | 5 | 0 |
| `BoolNumericSwap` | 11 | 11 | 0 | 0 |
| `L3v2MathML` | 13 | 9 | 4 | 0 |
| `DelayInEventAssignment` | 4 | 0 | 4 | 0 |
| `DelayInTrigger` | 4 | 0 | 4 | 0 |
| `FastReaction` | 35 | 0 | 35 | 0 |
| `MultipleFastReactions` | 2 | 0 | 2 | 0 |
| `RandomEventExecution` | 15 | 0 | 15 | 0 |
| `comp:ConversionFactor` | 12 | 0 | 12 | 0 |
| `comp:ExtentConversionFactor` | 13 | 0 | 13 | 0 |
| `comp:SubmodelOutput` | 83 | 0 | 83 | 0 |
| `comp:TimeConversionFactor` | 21 | 0 | 21 | 0 |

One case per component tag, the lowest-numbered time course carrying it (chosen before the run, whatever its outcome): Reaction 00001 (passed), RateRule 00031 (passed), AssignmentRule 00029 (passed), InitialAssignment 00027 (passed), FunctionDefinition 00025 (passed), CSymbolTime 00851 (passed).

![SBML Test Suite cases against their expected values](assets/test_suite_cases.svg)
<!-- generated:sbml-test-suite:end -->

## The case that stops

Case 01395 has Hill terms `(p / Kd)^h` whose exponent is a parameter, over proteins that start at
zero. The solver's rounding takes such a protein slightly below zero, and MANTRA's `pow` refuses a
negative base even under an integer exponent (`docs/model-ir.md`), so the steps shrink until the
solve stops with an error. The import itself is right: with `--generic-ode-atol 1e-8` the package
solves and all 11,009 points meet the criterion, the largest error 0.09 of its bound. It is luck of the
steps and no rule: at `1e-7` the solve stops too, and at `1e-6` it runs and misses 34 points.

## What the refusals mean

Every refused case is refused at import with one sentence naming the construct, recorded in the
report under `cases[].reason`. The largest groups (events, the packages, models with no state,
varying compartments) are outside the subset `docs/exchange.md` declares;
a model event rule or a declared reaction is how MANTRA writes the first by hand. A case with no
species and no rate rule (only assignment rules over time) has no state for a `generic_ode`
component to hold, and is refused rather than given a placeholder state.
