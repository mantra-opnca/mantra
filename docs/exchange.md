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

SBML Level 3 Version 1 or 2 Core, and Level 2 Version 4 by its declared version (many benchmark
models are written in it). The level and version read are recorded in the certificate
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
| constant parameter, compartment size | a fixed parameter (a non-constant parameter no rule changes is one too) |
| species reference id read in math | its constant stoichiometry, as a number |
| kinetic-law local parameter | a fixed parameter `<reaction>_<id>`, read in its own law only |
| initial assignment of a constant | an individual parameter of the same id |
| assignment rule | inlined wherever its variable is read; a loop through rules is refused as algebraic |
| function definition | inlined at each call |
| initial amount, initial concentration, initial assignment of a species | the state's initial amount (a concentration as a fixed parameter `<id>_initial_concentration` times the size) |
| unit definitions | UCUM where they are a product of `second` (with multiplier 60, 3600 or 86400: `min`, `h`, `d`), `litre`, `mole`, `gram`, `metre`, `kilogram` and `dimensionless` with integer exponents and a decimal prefix |
| MathML | `cn`, `ci`, `time`, `avogadro`, `pi`, `exponentiale`, `plus`, `minus`, `times`, `divide`, `power`, `root`, `exp`, `ln`, `log`, `abs`, `min`, `max`, the trigonometric and hyperbolic functions and their inverses, and `piecewise` as nested `select`s over `gt`, `geq`, `lt`, `leq`, `eq`, `neq`, `and`, `or`, `not` |

## What is refused by name

Events; algebraic rules; the `delay` and `rateOf` symbols; a compartment whose size changes; a
fast reaction; a variable stoichiometry (a species reference that is assigned, `stoichiometryMath`,
or `constant="false"`), and math reading one; math reading a reaction's id (its rate); a species
or model conversion factor; a piecewise whose condition reads a state (a switch the solver would
have to locate) or a parameter (a `select` compares time and constants); a piecewise with no
`otherwise`; a required package; a MathML element or function outside the list above; a model
element the subset does not name.

## What is lossy

Annotations and notes, a package the document does not mark required, constraints, and a
declaration that carries no SBML unit or one UCUM cannot express. Units checked on some
declarations and not on others would refuse a consistent model at the first expression mixing
the two, so where any declaration's unit is missing, every parameter is declared dimensionless
(`1`) and no unit is checked. An assigned parameter is inlined and its unit follows from its math,
so its missing unit loses nothing and does not count. Time keeps its unit (a `time` read must carry
one), so math that multiplies time by a parameter with no unit fails the model's unit check by name.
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
| state | a species held in amount (`hasOnlySubstanceUnits="true"`) in one dimensionless compartment of size one, `mantra_compartment`; its initial amount the literal, or an initial assignment reading the individual parameter |
| declared reactions | reactions whose kinetic law is each reaction's flux in amount per time (`reaction_flux`), the stoichiometry split into reactants and products; the derivatives, proved equal to `N v`, are not written apart |
| derivatives with no reactions | a rate rule per species |
| fixed parameter | a constant parameter with its value |
| individual parameter | a constant parameter set by an initial assignment |
| output | a parameter set by an assignment rule; where an output shares a state's id (SBML has one namespace), the species is written `<id>_state`, an equivalent rewrite |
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
byte determinism. `crates/mantra-exchange/tests/sbml_export.rs` exports the ligand-receptor reaction
fixture (its covariates replaced by parameters) and the reversible one written as rate rules,
imports each document back and compares every output's prediction with the package's, and
holds the export's refusals and lossy entries by name.

The external check is the SBML Test Suite's semantic cases (`validation/sbml_exchange/`,
`just on-demand sbml-test-suite`): every time-course case imported, simulated and compared with
its expected results under the case's own tolerances, each refusal grouped by the construct it
names, and every passing case exported, imported again and held to the same tolerances. Its first development runs found a model-level conversion factor imported silently wrong
(now refused), and an observed parameter's endpoint colliding with the parameter's id, a missing
unit refusing consistent models, and reaction and species-reference ids read as undeclared (each
fixed above).

## Not built

PEtab 2.0 import and SED-ML and COMBINE/OMEX export are later work of issue #329. PEtab 2.0
assigns a condition's target values to states at each period's start, pre-equilibrates by a
period at `-inf` and measures at steady state (`inf`), which need protocol features the QSP
protocol does not have (`docs/qsp.md`). Nothing here claims them.
