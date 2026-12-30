# Model exchange: SBML import and export (issue #329, slice 3)

`mantra exchange sbml-import` reads an SBML document into a `mantra.model-package/v1alpha5`
package with one `generic_ode` component, and writes a translation certificate beside it
(`mantra-interop`'s `TranslationCertificate`, adapter `mantra.sbml-import`). The crate is
`mantra-exchange` (`sbml.rs`, `mathml.rs`).

```sh
mantra exchange sbml-import model.xml --output model.json --certificate certificate.json \
  --observe Complex --observe 'amount(Ligand)' [--time-unit h] [--dose-compartment Ligand] [--allow-lossy]
```

## Levels

SBML Level 3 Version 1 or 2 Core, and Level 2 Versions 3, 4 and 5 by the declared version (many
benchmark models are written in one of them). The level and version read are recorded in the certificate
(`sbml_level_version`). Every other level, and a namespace that is not one of these cores, is
refused by name.

## What maps

| SBML | Package |
|---|---|
| species not fixed by a rule | a state, held in **amount**; where SBML math reads it as a concentration (`hasOnlySubstanceUnits="false"`) it reads `amount / size` of its compartment |
| constant or boundary species no rule changes | a state that no reaction changes (derivative zero), read as SBML reads it |
| reaction | a declared reaction (`docs/model-ir.md`, "Reactions"): its kinetic law is the rate in amount per time (`basis` amount), its stoichiometry the products minus the reactants over the non-boundary species |
| derivatives | written as `N v` from the reactions by the grammar's own writer, so the compiler's structural proof holds |
| rate rule on a species or parameter | a one-state reaction of stoichiometry one, `rate_rule_<id>`, whose rate is the rule (times the compartment size where the species is read as a concentration); an equivalent rewrite in the certificate |
| constant parameter, compartment size | a fixed parameter (a non-constant one that no rule or event changes is one too) |
| event (#479) | a model event rule triggered by a condition (`docs/model-events.md`): its trigger with `initialValue` and `persistent`, its delay, its priority (the largest first in both), and its assignments, given at once (a concentration is read in the size the compartment has just before them). `useValuesFromTriggerTime` is the rule's `state_read`. One without a trigger, math or assignments does nothing and is left out, by name |
| parameter, compartment or stoichiometry an event or a rate rule changes (#479) | a state, held as its change from its initial value where that may be negative |
| compartment that changes size (#479) | what it holds is kept in amount, so a concentration follows the size. A rate rule on a concentration `c` in a size `V` gives the amount the rate `V * rule + c * V'` |
| reaction id read in math, `rateOf` (#479) | the reaction's rate, and the derivative of a species, parameter or compartment as SBML reads it |
| model with nothing that changes (#479) | one state, `no_state`, that stays at zero |
| conversion factor of a species or the model (#479) | multiplies the rate, so the parameter keeps its derivatives; the species' own factor replaces the model's. A reaction whose species have different factors is declared as one reaction per factor (`<id>`, `<id>_part_2`, ...), an equivalent rewrite in the certificate. A factor that is not a constant parameter is refused |
| stoichiometry set by an initial assignment, an assignment rule or `stoichiometryMath` (#479) | multiplies the rate of a one-species reaction of its own, by the same rewrite. One that is a number stays a number, whatever its `constant` attribute, where nothing changes it |
| species reference id read in math | its stoichiometry: a number, the individual parameter its initial assignment is, or its rule inlined |
| kinetic-law local parameter | a fixed parameter `<reaction>_<id>`, read in its own law only |
| initial assignment of a constant | an individual parameter of the same id |
| `time` in an initial assignment | 0, the instant it is evaluated at, once (an equivalent rewrite). A PEtab problem whose experiment starts at another time is refused |
| `power` with a literal integer exponent, 1 to 8 in size | a product (its reciprocal for a negative exponent): the grammar's `pow` refuses a negative base under every exponent, and `(-2)^2` is 4 |
| a function of numbers alone (`arcsin(1)`) | its number; arithmetic is kept as written |
| assignment rule | inlined wherever its variable is read; a loop through rules is refused as algebraic |
| function definition | inlined at each call |
| algebraic rule (issue #22) | a constraint of an algebraic variable (`docs/model-ir.md`, "Algebraic variables"): each non-constant species or parameter that no reaction, rate rule or assignment rule sets and that an algebraic rule reads is a variable, its declared initial value only the Newton guess; an `EquivalentRewrite` in the certificate |
| initial amount, initial concentration, initial assignment of a species | the state's initial amount (a concentration as a fixed parameter `<id>_initial_concentration` times the size) |
| unit definitions | UCUM where they are a product of `second` (with multiplier 60, 3600 or 86400: `min`, `h`, `d`), `litre`, `mole`, `gram`, `metre`, `kilogram` and `dimensionless` with integer exponents and a decimal prefix |
| MathML | `cn`, `ci`, `time`, `avogadro`, `pi`, `exponentiale`, `plus`, `minus`, `times`, `divide`, `power`, `root`, `exp`, `ln`, `log`, `abs`, `min`, `max`, the trigonometric and hyperbolic functions, their reciprocals and their inverses, `floor`, `ceiling`, `factorial`, `quotient` and `rem` of numbers alone, and `piecewise` as nested `select`s over `gt`, `geq`, `lt`, `leq`, `eq`, `neq`, `and`, `or`, `not`, `xor`, `implies`, `true` and `false`, a relation of several arguments holding where each neighbouring pair does. A boolean read as a number is 0 or 1, and a number read as a boolean holds unless it is 0 |

## What is refused by name

Algebraic rules that do not determine exactly one symbol each, or whose system is not of
index one (`docs/differential-dae.md`), and events beside one; the `delay` symbol; a
fast reaction; math that reads the size of a compartment that declares none; a piecewise whose
condition reads a state (a switch the solver would have to locate), or a parameter and not the time
(its branch would jump where the parameter crosses a value; beside the time a parameter sets a
switch instant, which the grammar carries with its derivatives, `docs/model-ir.md`); a piecewise
with no `otherwise`, unless its last piece holds exactly where an earlier one does not; a required
package the document uses (one it only declares changes nothing and is an exact entry, #479); a
MathML element or function outside the list above; a model
element the subset does not name.

An event is refused where it changes what a rule sets, and where it gives a concentration computed at
its trigger in a compartment whose size may be another when it is given. What only the trajectory
shows is refused by the solve, for the subject: two events due together whose order SBML leaves to
chance and that do not commute, and a trigger that is touched and not crossed.

## What is lossy

Annotations and notes, a package the document uses and does not mark required, constraints, and a
declaration that carries no SBML unit or one UCUM cannot express. Units checked on some
declarations and not on others would refuse a consistent model at the first expression mixing
the two, so where any declaration's unit is missing, every parameter is declared dimensionless
(`1`) and no unit is checked. A `time` read must carry its unit, so there each one is multiplied by
an individual parameter `per_time_unit`, which is 1 per unit of time: the time is then the number it
is in that unit, as SBML's math reads it. A comparison of the time with numbers alone stays as it is.
Each is an entry of class `lossy`; the import refuses until `--allow-lossy` accepts them, and the
certificate records `lossy_approved`.

## What the import declares

SBML has no observation model and no dosing. Each `--observe` entry (at least one) becomes an
output and an endpoint with an additive normal error whose SD (`SD_<id>`, value 1) the caller
sets, for example with `mantra model set-residual-error`. An entry is a species, parameter,
compartment or assignment-rule variable read as SBML math reads it (endpoint `<id>`, or
`<id>_observed` for a parameter or compartment, whose id the parameter keeps), or a species read
as `amount(ID)` (endpoint `<id>_amount`) or `concentration(ID)` (`<id>_concentration`), a
species a rule sets included. Doses enter `--dose-compartment`, or the first
state. These are listed under `declared_by_import` in the certificate file and printed as
warnings; they are additions, never presented as translations. SBML's time reads the model's
`timeUnits` where it maps to UCUM, else `--time-unit`; a model that reads time with neither is
refused by name.

## Export

`mantra exchange sbml-export model.json --output model.xml --certificate certificate.json
[--allow-lossy]` writes a package's one `generic_ode` component as SBML Level 3 Version 2 Core
(`sbml_export.rs`, adapter `mantra.sbml-export`).

| Package | SBML |
|---|---|
| state | a species held in amount (`hasOnlySubstanceUnits="true"`) in one dimensionless compartment of size one, `mantra_compartment`; its initial amount the literal, or an initial assignment reading the individual parameter; a state whose derivative is the literal zero and that no reaction changes is a constant species with no rule |
| declared reactions | reactions whose kinetic law is each reaction's flux in amount per time (`reaction_flux`), the stoichiometry split into reactants and products; the derivatives, proved equal to `N v`, are not written apart |
| derivatives with no reactions | a rate rule per species |
| fixed parameter | a constant parameter with its value |
| individual parameter | a constant parameter set by an initial assignment |
| algebraic variable (#22) | a non-constant parameter with its guess as the value, determined by an `algebraicRule` holding the constraint, renamed `<id>_state` where an output shares its id; the import reads it back as the same variable (exact) |
| output | a parameter set by an assignment rule, in the unit of the endpoints that observe it where they declare one; where an output shares a state's id (SBML has one namespace), the species is written `<id>_state`, an equivalent rewrite |
| unit | a unit definition where the UCUM symbol is a product of `s`, `min`, `h`, `d`, `L`, `mol`, `g`, `m` with integer exponents and a decimal prefix (one parenthesized group per `/`) |
| model id | its `SId`, other characters written `_`, the id kept as the model's name |

Refused by name: any component kind but `generic_ode`, or several; a covariate, a clock other
than event time, a data leaf, a special function, a network or linear-algebra node, a smoothed
switch; an id that is not an SBML `SId`; input ports; any other model section (model events,
FREM, hidden chains, processed values, unit definitions). Lossy, accepted with `--allow-lossy`:
endpoints with their likelihoods and residual parameters (SBML has no observation model),
dosing, random effects (read at zero, their mean), parameter domains, and units with no
definition here.

## Evidence

`crates/mantra-exchange/tests/sbml_import.rs` imports documents written there and simulates the
packages with the engine against closed forms: a reversible reaction read in concentration
(`A <-> B` in a compartment of size 2, with `A + B` found as the conserved moiety); a function
definition, a local parameter, a rate rule on a parameter, an assignment rule and a piecewise
input over time. It holds every refusal above by name, the lossy refusal and its acceptance, and
byte determinism. `tests/sbml_events.rs` beside it holds events, changing compartments and
stoichiometries, rates and empty models to closed forms. `crates/mantra-exchange/tests/sbml_export.rs` exports the ligand-receptor reaction
fixture (its covariates replaced by parameters), the reversible one written as rate rules and the
same pair with its back flux held as an algebraic variable, imports each document back and compares every output's prediction with the package's, and
holds the export's refusals and lossy entries by name.

The external check is the SBML Test Suite's semantic cases (`validation/sbml_exchange/`,
`just on-demand sbml-test-suite`): every time-course case imported, simulated and compared with
its expected results under the case's own tolerances, each refusal grouped by the construct it
names, and every passing case exported, imported again and held to the same tolerances. Its first development runs found a model-level conversion factor imported silently wrong
(now refused), and an observed parameter's endpoint colliding with the parameter's id, a missing
unit refusing consistent models, and reaction and species-reference ids read as undeclared (each
fixed above).

## PEtab v2 import

`mantra exchange petab-import problem.yaml --output-dir DIR [--time-unit U] [--allow-lossy]
[--residual-tolerance 1e-8] [--absolute-floor 1e-8] [--max-iterations 100]` reads a PEtab v2
problem (`petab.rs`, `petab_math.rs`, adapter `mantra.petab-import`) into the four inputs of a QSP
calibration (`docs/qsp.md`): `model.json`, `protocol.json`, `measurements.json`, `request.json`,
and `certificate.json`. The four must compile together (`mantra qsp` compile) before any is
written.

| PEtab v2 | QSP calibration |
|---|---|
| the one SBML model | `sbml-import`, after the problem's model-side declarations are written into the document (below), so every symbol is read as SBML reads it |
| observable | an endpoint whose output is an assignment rule `petab_obs_<id>` written into the SBML; one endpoint `<id>__<k>` per distinct set of observable-placeholder values (an equivalent rewrite, the values written into the formula) |
| noise distribution `normal`, `log-normal`, `laplace`, `log-laplace` | a `custom` likelihood: the distribution's full negative log density as PEtab writes it, its Fisher weight where the noise reads neither the prediction nor a shared parameter |
| noise formula | the likelihood's scale; the observable's own id reads the prediction; it may read the observable's placeholders beside its own (#479); a symbol of the model reads what the model's own math reads (#479): a parameter, a covariate, or a species in its compartment's size; a noise parameter one endpoint reads is a residual parameter, one several endpoints read a structural parameter read through `fixed`; numeric noise-placeholder values are per-record values (`record_value`), parameter-valued ones split the endpoint |
| parameter-table entry the model does not declare | a constant SBML parameter (observable formulas and target values) or a noise parameter |
| condition target: constant parameter or compartment | a covariate the protocol's conditions set; the SBML import reads it through `covariate` where it read the parameter, so a piecewise may compare it with time (its value is data, not a parameter) |
| condition target: constant parameter whose value under some condition reads an estimated parameter | an assignment rule `T = sum_k petab_select_<T>__<k> e_k` over its distinct values (`e_0` its model value, a value of 0 with no term), each selector a covariate the conditions set to 1 or 0 (an equivalent rewrite: a condition stays one set of numbers and the derivatives in the estimated parameters come through the rule) |
| condition target: parameter the model computes by an initial assignment (#479) | the same selection, its model value a parameter `petab_model_<T>` that takes the initial assignment (an equivalent rewrite) |
| condition target: species, or a parameter a rate rule makes a state | a declared state assignment `<condition>` (value `petab_<condition>__<species>`, an SBML initial assignment, times the compartment's size for a species read in concentration), applied by a reset at the period's start |
| experiment period at `-inf` | an equilibrated start, `auto`, at the declared tolerances; its condition is the `pre_condition` where its covariate values differ from the next period's, and its species targets the equilibration's `assignment`, applied to the declared state before the root is found. Dynamics that switch at an instant (a step input) settle after their last switch, and that is the root (#479, `docs/qsp.md`) |
| a model with no state | a state `petab_constant_state` with rate 0 (declared), since the solve needs one |
| the first period after `-inf` | keeps every parameter value the equilibration set and it does not (PEtab v2, "Reinitialization semantics"): its condition holds both. A constant the model computes from a changed parameter by an initial assignment, or a reset value that reads one, would need the value before the change and is refused |
| a later period | its species targets as resets where their values read no state |
| a later period that changes a parameter or a compartment, or whose value reads the state (#479) | an event of the model at the period's start in its own experiment (a covariate `petab_in_<experiment>` says which), written into the SBML. Its values are read just before it and given at once. Two things differ from an SBML event (PEtab v2, "Reinitialization semantics"): it goes before every event of the model at its instant, by the largest priority; and where it changes a compartment's size, each species given as a concentration keeps its concentration, not its amount |
| condition target nothing reads (#479) | left out, an exact entry: a constant no expression of the model or the tables reads |
| measurement at `time` `inf` | the experiment's start, where its only period is at `-inf` (the state is at its steady state from then on). An experiment with one period from a finite time and no measurement but at `inf` is read the same way, as the steady state that period runs to (an equivalent rewrite, #479) |
| a measurement at a period's start | ordered after the period's reset, as PEtab reads it |
| measurement with no experiment | the experiment `petab_model`: the model as it is, from 0 |
| parameter table | `estimate` false: held at `nominalValue`; true: its start (`nominalValue`, else the model's value, else the middle of its bounds on its chart, declared), its domain from its bounds (`lowerBound > 0`: `positive`, boxed on `log_<id>` where `upperBound` is finite; finite both otherwise: `real`, boxed on the identity chart with unit 1; one side infinite: `greater_than`/`less_than`), the box the conventional trust region's (`rtr`, `docs/conventional-trust-region.md`) |
| objective | `DeterministicMechanisticLikelihood`, PEtab's `L_ML` with every constant |

Refused by name: PEtab v1 and any other major version; a required extension; several models, or
one in a language other than SBML; a file named by URL; a mapping-table alias; a target listed in
the parameter table, set by an assignment rule, a compartment a rate rule changes, or neither a
species nor a constant; a first period's value reading a species or `time`; a selected value reading
a target another condition sets; an event, the model's or a later period's, beside an equilibrated
start; a steady-state measurement after several periods or beside a time course; a symbol neither the model nor a table declares; a placeholder count that does not match;
an `estimate` other than `true`/`false`; an estimated start on a bound its domain holds (a
`positive` or shifted-log chart). A start on a box's side is declared: the conventional trust
region steps from inside its box, so a fit moves it inward first. A start outside its bounds is
declared too: it is evaluated where the problem puts it, and a fit refuses it. The bounds of a
parameter that is not estimated are not read, and one that nothing reads is left out by an exact
entry (#479). An estimated parameter nothing but a prior reads is
left out by a lossy entry. A period's event and an event of the model that declares a priority while
others declare none have an open order at one instant, which the solve refuses. An equilibrium whose conserved
total no reaction declares (a closed system written as rate rules) imports and is refused by name
when it is solved. Lossy, accepted with
`--allow-lossy`: priors (the objective is the likelihood, never the posterior), label and
undefined columns, mapping annotations, an optional extension, an observable no measurement gives
placeholder values, and the SBML import's own losses, among them units: PEtab's tables carry none,
so a model reading a parameter the problem adds cannot have its units checked. Declared by the
import (`declared_by_import`): the context of use, the equilibration tolerances, a start the
problem does not give, a start on its box's side, the unit of an identity-chart coordinate, and
the state added to a model with none.

Evidence: `crates/mantra-exchange/tests/petab_import.rs` imports a problem written there around
`A <-> B` in concentration (a species target at the start, a pre-equilibration under another
rate, a reset mid-experiment, placeholder splits, per-record log-normal noise; and a variant whose
condition sets the rate to an estimated parameter and whose pre-equilibration also sets a species)
and holds every prediction to the closed form and the objective to PEtab's density formulas; every
refusal by name; losses refused until accepted; byte determinism. The external check is the PEtab
test suite's v2 SBML cases (`validation/petab_exchange/`, `just on-demand petab-test-suite`):
each case imported, evaluated at its nominal values and held to the suite's log-likelihood and
simulations under the case's own tolerances; and Fujita_SciSignal2010, converted from the
collection's PEtab v1 by the study, imported and held at its nominal values to AMICI's recorded
log-likelihood and to the hand translation's (`validation/qsp_calibration`). Every other problem of
the PEtab benchmark collection is read the same way (#479, `just on-demand petab-collection`), and
each that imports is held to AMICI's value or says why it is not. Its development runs found a covariate read only by
an output port left unbound by the model (`ExecutableModelPlan::covariate_ids` now reads output
ports, issue #34's contract), an ordered state start colliding with a reset's order at time 0,
and the constructs this section now reads (selected values, rate-rule states, a pre-equilibration
species, a model with no state). `petab_math.rs`'s tests hold the grammar's
precedence and refusals.

## OMEX export

`mantra exchange omex-export model.json protocol.json --output archive.omex --certificate
certificate.json [--fit fit.json --measurements m.json --request r.json] [--allow-lossy]` writes a
QSP protocol's simulations as a COMBINE archive (`omex.rs`, adapter `mantra.omex-export`). With
`--fit`, the package's values are the fit's estimates (`qsp::profile::fitted_package`, the fit
checked against its inputs' digests). The archive holds:

| Member | What it is |
|---|---|
| `manifest.xml` | the OMEX manifest, the SED-ML its master file |
| `model.xml` | the model as `sbml-export` writes it, each covariate the model reads a constant parameter at its first condition's value |
| `simulation.sedml` | SED-ML Level 1 Version 5: the tasks below |
| `mantra/model.json`, `mantra/protocol.json` | the package and protocol written |
| `mantra/provenance.json` | `mantra.omex-provenance/v1alpha1`: each member's SHA-256 (but its own and the manifest's), the inputs' digests, the solver MANTRA's simulation runs and the KiSAO term written for it, each report's rows, every experiment or task not written with its reason, and the translation's entries |

Capability matrix:

| Protocol | SED-ML |
|---|---|
| a condition's covariate values | a model per experiment: `model.xml` with a `changeAttribute` of each covariate parameter's `value` (a number; a categorical covariate the model reads is refused) |
| an experiment from its declared state | a `uniformTimeCourse` from its state start, over the coarsest uniform grid holding every declared output time (each time's decimal digits read exactly; past 100000 steps refused), and a report of time and each requested endpoint (an output port's assignment-rule parameter or a state's species); the provenance gives each output time's row |
| an equilibrated start, `newton` or `auto` | a `steadyState` under the pre-condition's values (or its own), with a report of every state at the root; its time course is not written (chaining a steady state into a time course needs a repeated task) |
| `integrate` or an equilibration from a declared assignment | not written |
| a dose or a reset | the experiment is not written (SED-ML Level 1 Version 5 has no dose; a state change needs a repeated task) |
| a measurement set, a calibration request | not written: the archive states simulations, not an objective |

Every part not written is a lossy entry by name, accepted with `--allow-lossy` together with the
SBML export's; a protocol with nothing left to write is refused. The algorithm is the KiSAO term
(checked against KiSAO at `f0417f87fa`) of the method MANTRA's value-only solve runs: BDF the
generic `KISAO:0000288` (never CVODE, which MANTRA does not run), Rodas4 a Rosenbrock method
(`KISAO:0000033`), the explicit pairs embedded Runge-Kutta methods (`KISAO:0000302`), ESDIRK a
Runge-Kutta based method (`KISAO:0000064`), and `auto` or a component proved affine (solved by
the matrix exponential) the generic ODE solver (`KISAO:0000694`); with the relative
(`KISAO:0000209`) and absolute (`KISAO:0000211`) tolerances. A steady state names a Newton-type
method (`KISAO:0000408`, `newton`) or the general steady-state method (`KISAO:0000630`, `auto`)
and the iteration limit (`KISAO:0000486`); MANTRA's root test, a scaled residual, has no KiSAO
term and is in the provenance only. The archive is stored, uncompressed, with fixed timestamps,
so the same inputs give the same bytes.

Evidence: `crates/mantra-exchange/tests/omex_export.rs` (members and digests, changes, grids and
rows, KiSAO terms, the steady state, each refusal and lossy entry, byte determinism) and the
on-demand `validation/omex_exchange/` (`just on-demand omex-exchange`): an independent reader on
libcombine, libsedml, libsbml and libroadrunner, in its own pinned environment, reads each
archive and solves it, and every output time and root state is held to MANTRA's own value. In
development, tellurium's SED-ML runner applied a covariate change after loading the model, so an
initial assignment reading it kept its first value; the reader applies the change to the
document, as SED-ML states.

## Not built

Repeated tasks (doses, resets and a time course after a steady state), CellML and PK-Sim/MoBi
exchange are not built.
