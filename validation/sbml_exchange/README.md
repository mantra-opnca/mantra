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
Recorded at `e4ff593c90` on SBML Test Suite release 3.5.0 (`523bed258b38`, fetched and checked, never committed): 1823 semantic cases, 1789 of them time courses.

| outcome | cases |
|---|---:|
| passed (every value within the case's own tolerance) | 806 |
| refused by name at import | 982 |
| imported and gave a wrong value | 0 |
| imported, and the simulation stopped with an error | 1 |
| not a time course (flux balance, stochastic) | 34 |
| no level the importer reads | 0 |

No case that imported gave a value outside the criterion. The criterion stated above is still not met, because the simulation stopped with an error in case 01395 (`Error: ode solver failure (MinimumStepSizeReached): generic_ode solve failed: ODE solver error: Step size is too small at time = 0.0000046740002764603465`). The largest error of a passing case is 0.408 of its bound. The passing cases were read at L3V2 (735), L3V1 (12), L2V4 (59); 805 of them imported with a lossy entry (units the document does not give).

**Round trip.** Each passing case's package was exported (`mantra exchange sbml-export`), imported again observing the same outputs, simulated and held to the same criterion:

| round trip | cases |
|---|---:|
| passed | 806 |

The largest error of a passing round trip is 0.408 of its bound.

Refusals, by the construct the sentence names:

| construct refused | cases |
|---|---:|
| events | 466 |
| a required package | 125 |
| no state (only rules or constants) | 102 |
| varying compartment | 73 |
| MathML outside the subset | 32 |
| compartment without a size | 32 |
| fast reaction | 32 |
| rateOf | 32 |
| delay | 24 |
| rate rule on another kind of symbol | 22 |
| piecewise reading a state | 19 |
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
| `Compartment` | 1457 | 780 | 676 | 1 |
| `Species` | 1420 | 780 | 639 | 1 |
| `Reaction` | 1342 | 763 | 578 | 1 |
| `Parameter` | 1597 | 732 | 864 | 1 |
| `InitialAssignment` | 316 | 177 | 139 | 0 |
| `AssignmentRule` | 390 | 146 | 243 | 1 |
| `RateRule` | 411 | 146 | 265 | 0 |
| `FunctionDefinition` | 206 | 118 | 88 | 0 |
| `AlgebraicRule` | 125 | 72 | 53 | 0 |
| `StoichiometryMath` | 70 | 53 | 17 | 0 |
| `CSymbolTime` | 254 | 44 | 210 | 0 |
| `CSymbolAvogadro` | 23 | 6 | 17 | 0 |
| `CSymbolDelay` | 54 | 0 | 54 | 0 |
| `CSymbolRateOf` | 62 | 0 | 62 | 0 |
| `EventNoDelay` | 277 | 0 | 277 | 0 |
| `EventPriority` | 61 | 0 | 61 | 0 |
| `EventWithDelay` | 230 | 0 | 230 | 0 |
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
| `Amount` | 1308 | 699 | 608 | 1 |
| `InitialValueReassigned` | 666 | 299 | 366 | 1 |
| `NonUnityStoichiometry` | 308 | 192 | 116 | 0 |
| `NonUnityCompartment` | 298 | 146 | 152 | 0 |
| `BoundaryCondition` | 213 | 123 | 90 | 0 |
| `AssignedConstantStoichiometry` | 127 | 92 | 35 | 0 |
| `Concentration` | 110 | 81 | 29 | 0 |
| `HasOnlySubstanceUnits` | 114 | 64 | 50 | 0 |
| `LocalParameters` | 94 | 64 | 30 | 0 |
| `DefaultValue` | 85 | 59 | 26 | 0 |
| `NonConstantParameter` | 431 | 59 | 371 | 1 |
| `ReversibleReaction` | 63 | 46 | 17 | 0 |
| `ConstantSpecies` | 56 | 37 | 19 | 0 |
| `ConversionFactors` | 81 | 37 | 44 | 0 |
| `AssignedVariableStoichiometry` | 73 | 21 | 52 | 0 |
| `MultiCompartment` | 39 | 18 | 21 | 0 |
| `SpeciesReferenceInMath` | 45 | 15 | 30 | 0 |
| `0D-Compartment` | 39 | 1 | 38 | 0 |
| `BoolNumericSwap` | 11 | 0 | 11 | 0 |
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
