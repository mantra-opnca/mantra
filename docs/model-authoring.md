# Model authoring: `mantra model`

Issue #59. A model package (`mantra.model-package/v1alpha5`, [`model-ir.md`](model-ir.md)) is a
typed JSON graph, and that graph is the model: portable, hashed, executed. Writing it by hand is
slow — an expression is a tree of `{"op": ...}` objects, every structural slot wants an individual
parameter, and nothing tells you what a component kind needs. `mantra model` is the command surface
over that file, and the R package has the same functions (`mantra_model_add_parameter(...)`, one
per leaf, which pipe). Nothing new "is" the model: a command rewrites the package, an expression
written as text is parsed into the graph at the command boundary and never stored, and `show`
prints the graph back as text.

To read or write a whole model at once instead of editing it step by step, see the `.mantra`
documents of [`model-text.md`](model-text.md), which use the same expressions and specs.

## One vocabulary, two entry points

Every edit is a typed operation of `crates/mantra-authoring`'s `TransformOperation` — the same
closed vocabulary `mantra project transform` records as a revision's derivation
([`project-contract.md`](project-contract.md) section 15). `apply_operations(bytes, operations,
gate)` applies a list to a complete package and returns the package, a structural diff, and the
compile status; the two entry points differ only in the gate:

- `Gate::Compile` (`project transform`): the result must load and compile, or the whole list is
  refused by name and nothing is registered. A revision is complete.
- `Gate::Load` (`mantra model`): the result must load against the grammar — every type refuses an
  unknown field — and whether it compiles is **reported** (`compiles`, `compile_error`,
  `semantic_hash`), never a refusal. A model under construction has no component yet; it is still
  a package, written and read back.

A list that changes nothing is refused under either gate. The report of an edit carries the
operations it applied, so `mantra model apply --op @ops.json` and `mantra project transform --op
@ops.json` take the same file, and what a session of `mantra model` did can be replayed as a
revision.

| `kind` | what it does |
|---|---|
| `set_initial`, `set_covariance`, `add_peripheral`, `set_residual_error`, `add_covariate_effect`, `json_patch` | issue #274's operations, unchanged |
| `add_covariate_term {individual_parameter, covariate, term, entry, coefficients}` | a covariate term with one new coefficient per function (issue #85): `term` is `linear {chart, reference}`, `fractional_polynomial {powers, reference}` (`x^p - 1`, `ln x` at `p = 0`, a repeated power times `ln x` once more, `x = c / reference`), `restricted_cubic_spline {chart, knots, reference}` (the linear function and one truncated cubic per interior knot, linear beyond the boundary knots, knots in chart coordinates) or `treatment_contrasts {levels, reference_level}`; `chart` is `identity`, `log` or `logit {lower, upper}`; every function is zero at the reference; `entry` is declared, `multiplicative` (`P * exp(sum theta_k f_k)`), `additive` (`P + sum theta_k f_k`) or `chart` (issue #299: appended to the parameter's `bounded_variability.chart_terms`, so it enters on the chart beside the random effects; the only entry a bounded-variability parameter accepts, refused for any other). `mantra screen-covariates` writes its candidates with it |
| `add_parameter {id, value, unit, domain, role}` | declares a population parameter (the id is new in every class) |
| `set_parameter {id, value?, unit?, domain?}` | changes one; at least one field |
| `remove_parameter {id}` | removes one; a reference left behind is what the compile status says |
| `add_random_effect {effect, block, variance}` | adds an effect; the block's covariance grows by a zero row and column (its Cholesky factor by a `sqrt(variance)` pivot, a block-diagonal structure by a singleton); an absent block is declared at subject level |
| `remove_random_effect {effect}` | drops the row and column; an emptied block goes; an effect in a `same` group or an `iov_lumped` declaration, or not the last of a factor-declared block, is refused |
| `add_individual {id, unit, expression}`, `set_expression {individual, expression}`, `remove_individual {id}` | the expression is the grammar's own type |
| `set_component {component}` | the single structural component, replaced or set |
| `add_endpoint {endpoint}`, `remove_endpoint {id}` | a residual parameter another endpoint owns is refused; one no likelihood reads afterwards is removed |
| `rename {class, from, to}` | one id of one class, everywhere the package reads it (below) |
| `relate_parameters {id, relation, dependent, source, block?, auxiliary?, form?}` | a parameter relation (issue #98, `docs/model-ir.md` "Parameter relations"): `relation` is `same`, `factor`, `lt`, `le`, `gt` or `ge`; every kind but `same` declares its `auxiliary` with the domain, unit and role the relation requires and the value the stored dependents and sources give, and values no auxiliary satisfies (a dependent on the wrong side of its source) are refused. Afterwards `set_initial`/`set_parameter` on a member keeps the relation: a new dependent value derives the auxiliary, a new source or auxiliary value writes the dependents |
| `remove_relation {id}` | removes a relation; its dependents keep their values and become free, and its auxiliary goes unless a `fixed` read elsewhere names it |
| `add_population_mixture {id, classes, weights, split}` | a population mixture (issue #176; `mantra model add-mixture`): `classes` in order, `weights` the grammar's `fixed {values}` or `fit {initial}`, and each `split {parameter, values}` turns the parameter into `<parameter>_<class>` (one value per class; its unit, domain and role) with every read of it a chain of `mixture_select` over the classes, the last class the final branch; a model with a mixture, a parameter no expression reads or one a relation names is refused. A mixture's class count is then a tuning axis (`docs/tuning.md`) |
| `remove_population_mixture {keep}` | removes the mixture (`mantra model remove-mixture`): every `mixture_select` or `mixture_condition` over it becomes the branch `keep` takes, and the parameters only the other classes read are removed; a kept class that overrides a block's covariance is refused |
| `add_network {id, inputs, hidden, outputs, bias, method, seed}` | a feed-forward network (issue #56, `docs/neural-networks.md`; `mantra model add-network`): `inputs` with their unit and `(x - center) / scale`, `hidden` layers `{width, activation}` in order, then an identity output layer of one unit per entry of `outputs`; every weight (and with `bias` every bias) a new structural, real-domain, dimensionless parameter `<id>_L<l>_W<j>_<k>`/`<id>_L<l>_B<j>`, valued by the Glorot `method`'s draw from `seed` and recorded with the draw's digest. No call is written: read an output with `network(ID, [inputs...], OUTPUT)` |
| `apply_network {edit}` | one network whose slots are stated, inserted or replaced with every expression that calls it (issue #447, `docs/neural-networks.md` "Programmed networks"; `mantra model apply-network`): `edit` is a `mantra.network-edit/v1alpha1` made against one named base. Unlike the other operations it is refused where the result does not compile |
| `set_dose_value {slot, source}` | one slot of `dose_values`; `event` clears it |
| `add_occasion_effect {effect, block, individual_parameter, rule, variance}` | an occasion-level random effect (issue #52; `mantra model add-occasion-effect`): `effect` with `variance` in the occasion-level `block`, declared under `rule` where the model has no occasion block (an existing one grows by a zero row and column and keeps its rule, which `rule` must equal; a second occasion-level block is refused), the parameter multiplied by `exp(effect)` |
| `add_output {id, unit?, expression}`, `remove_output {id}` | an output port of the interface (issue #396; `add-output`, `remove-output`): a named quantity over the model's states, parameters, effects and covariates, which an endpoint observes with `prediction: {"output": {"id": ...}}`; the interface is declared where the model has none and dropped once it has no port; a port id already used and removing a port an endpoint observes (named) are refused |
| `add_input {id, covariate, unit}`, `remove_input {id}` | an input port (issue #396; `add-input`, `remove-input`): the covariate a composition may connect a signal to, in the port's unit; a port id already used and a covariate another input names are refused |
| `add_hidden_chain {chain}`, `remove_hidden_chain {id}` | a hidden chain several endpoints share (issues #386, #396; `add-hidden-chain`, `remove-hidden-chain`): its states, logits and correlations, written as text; a chain id already used and removing a chain an endpoint is a member of (named) are refused |
| `add_reaction {reaction, declare_only}`, `remove_reaction {id, declare_only}`, `derive_derivatives` | a `generic_ode` component's declared reactions (issue #329; `add-reaction`, `remove-reaction`, `derive-derivatives`; `docs/model-ir.md` "Reactions"): adding one adds its `n v` terms to the derivatives unless `declare_only`; removing one first verifies the derivatives are `N v` and rewrites them without it (`--declare-only` drops the declaration alone); `derive_derivatives` writes every derivative as `N v`. A duplicate id, an unknown state and a component that is not a `generic_ode` are refused by name |
| `add_model_event_rule {rule}`, `remove_model_event_rule {id}`, `add_model_event_register {register}`, `remove_model_event_register {id}` | a model-event rule (issues #194, #396; `add-model-event`, `remove-model-event`), appended after the declared rules and written as text, and a register (`add-model-event-register ID --initial X`, `remove-model-event-register`); an id already used and removing a rule another rule is triggered by (named) are refused |
| `set_block_structure {block, structure?}` | a subject-level block's covariance structure (issue #396; `set-block-structure`): `block_diagonal {blocks}`, groups that partition its effects, or absent for the dense block; every covariance between two groups must already be exactly zero, in the matrix and in a declared factor, and a nonzero cell is refused by name (the compiler's own check, `RandomEffectBlock::check_covariance_structure`), never set to zero |
| `set_covariate_imputation {covariate, imputation}` | a covariate's imputation between its series values (issue #396; `set-imputation`): the grammar's `step_forward`, `step_backward` or `smooth {curve}`, replacing a declaration the covariate has; `step_forward` is written as an entry too, though it is the default |
| `set_block_level {block, level}` | the level a block is drawn at (issue #396; `set-level`): `subject`, `occasion {rule}`, `period {rule}`, `inferred_occasion {process}` or `group {covariate, parent?}`; a second occasion-tier block is refused, and so is a non-subject level for a block with `same` groups or a covariance structure (both subject level only) |
| `add_iov_lumped {id, individual_parameter, block, rule, max_groups, variance, effects?}` | lumped inter-occasion variability (issue #183; `mantra model add-iov-lumped`): one effect per occasion (named in `effects`, else `<id>_OCC1` .. `<id>_OCC<max_groups>`) added to the subject block with `variance`, each a group of its own in the block's covariance structure (declared if the block has none, its other effects staying one group; issue #506), and tied by `same`, the parameter multiplied by `exp` of their sum, and the `iov_lumped` declaration under the occasion `rule`; issue #50's catalog v2 screens it |
| `add_trajectory {covariate, curve, unit, clock, form, parameters, random_effects?, measurement, output, endpoint, domain, window, time_origin, associated_effects?, structural_parameters?, replace_covariate_reads?}` | a FREM curve trajectory (issue #216, `docs/covariate-trajectories.md`): the covariate measured with error over time as an explicit curve in `clock` (a clock leaf). `form` is `linear` (intercept, slope), `exponential` (initial, asymptote, rate), `logistic` (lower, upper, rate, midpoint), `emax` (initial, emax, t50, hill; `x^h / (1 + x^h)`, `x = tau / t50`, defined from time zero) or `restricted_cubic_spline {knots}` (intercept, slope, one coefficient per interior knot, in the clock's unit; each knot is a solver stop where the curve is read by the dynamics); `parameters` gives the slots in that order (rates, t50 and hill `positive`); each of `random_effects` (`{parameter, effect, variance, entry}`, `multiplicative` or `additive`) goes in the subject block as its own block-diagonal group, merged with the groups of `associated_effects`; the curve, an output port that is exactly it, the measurement endpoint with `measurement {scale, error}` (`additive_normal` or `log_normal`) and the `frem.trajectories` entry are written; `structural_parameters` makes it structural, and `replace_covariate_reads` turns every `covariate` read of it into a read of the curve and removes its data declaration and input port |

The typed operations read the document as a `ModelPackage`, change it through the grammar's own
types and write it back, so they can only produce what the grammar holds; `capability_requirements`
is derived from the result (one word per component kind, route, random-effect presence and
covariate use — nothing in production reads the list and the semantic hash leaves it out), kept as
it was where the set is unchanged.

## The command surface

Every editing leaf takes the package path first, rewrites it in place, or at `--output PATH`, or
nowhere under `--dry-run`, and prints one JSON report:

```text
{"schema_version", "scientific_model", "model", "output", "operations", "diff",
 "compiles", "compile_error", "semantic_hash", "status", "result_digest"}
```

`status` is the draft's status (below), `result_digest` the SHA-256 of the bytes written, and a
report gains `macro`, `batch` or `preview` where the edit was one (below). Every editing leaf also
takes `--require compiles`, `--summary`, `--to-batch FILE`, `--preview` and `--expect-digest D`.

```text
mantra model new MODEL [--id ID] [--template NAME] [--force]
mantra model show MODEL [--format text|json]
mantra model check MODEL                      # exits 1 when it does not compile
mantra model status MODEL [--format json|text]  # what a draft lacks; exits 0
mantra model review MODEL [--events EVENTS [--evaluate]] [--require interpreted|evaluated] [--format json|text]
mantra model explain component|likelihood|expression|operation [KIND] [--format json|text]
mantra model kinds                            # component kinds with required and optional fields
mantra model templates
mantra model apply MODEL --op JSON|@FILE ...  # the vocabulary above
mantra model patch MODEL --patch JSON|@FILE   # RFC 6902
mantra model add-parameter MODEL ID VALUE --unit U [--domain D] [--role structural|residual]
mantra model set-parameter MODEL ID [--value] [--unit] [--domain]
mantra model remove-parameter MODEL ID
mantra model add-structural MODEL ID VALUE --unit U --individual ID_i
    --mapping none|exponential|additive|proportional [--effect ETA --block B (--variance V | --sd S)]
mantra model add-effect MODEL EFFECT --block B (--variance V | --sd S)
mantra model remove-effect MODEL EFFECT
mantra model set-covariance MODEL ROW COLUMN (VALUE | --correlation R)
mantra model add-individual MODEL ID --unit U --expression TEXT
mantra model set-expression MODEL ID --expression TEXT
mantra model remove-individual MODEL ID
mantra model add-component MODEL KIND ID [--set KEY=VALUE]... [--state S]... [--derivative S=TEXT]...
                                         [--dosing SPEC] [--json JSON|@FILE] [--scaffold ID[,INDIVIDUAL]=VALUE:UNIT[:DOMAIN]]...
mantra model add-endpoint MODEL ID --component C --prediction P --likelihood KIND|TEXT [--residual KEY=ID]...
                                         [--new-residual KEY=ID=VALUE:UNIT[:DOMAIN]]...
                                         [--likelihood-json JSON|@FILE] [--unit U]
mantra model set-residual-error MODEL ENDPOINT --likelihood KIND|TEXT [--residual KEY=ID]...
                                         [--new-residual KEY=ID=VALUE:UNIT[:DOMAIN]]...
mantra model add-covariate-effect MODEL INDIVIDUAL COVARIATE --form power|linear|exponential
                                         --reference X --coefficient ID=VALUE:UNIT[:DOMAIN]
mantra model add-covariate-term MODEL INDIVIDUAL COVARIATE --term linear|fractional_polynomial|
    restricted_cubic_spline|treatment_contrasts --entry multiplicative|additive|chart
    [--chart identity|log|logit:L,U] [--reference X] [--powers P,...] [--knots K,...]
    [--levels L,...] [--reference-level L] --coefficient ID=VALUE:UNIT[:DOMAIN]...
mantra model add-trajectory MODEL COVARIATE CURVE --unit U --form linear|exponential|logistic|emax|rcs [--knots K,...]
    --clock TEXT --parameter ID=VALUE:UNIT[:DOMAIN]... [--random-effect P=ETA:VARIANCE[:additive]]...
    --error ID=VALUE:UNIT --window START,END [--structural B1,B2] [--associated ETA,...] [--replace-covariate-reads]
mantra model add-network MODEL ID --input NAME:UNIT:CENTER:SCALE... [--hidden WIDTH:ACTIVATION]...
    --network-output NAME:UNIT:TRANSFORM[:OFFSET:SCALE]... --seed S [--init glorot_uniform|glorot_normal] [--no-bias]
mantra model apply-network MODEL --request EDIT
mantra model remove-endpoint MODEL ID
mantra model set-dose-value MODEL SLOT --source event|individual:ID|literal:X
mantra model add-output MODEL ID --expression TEXT [--unit U]
mantra model remove-output MODEL ID
mantra model add-input MODEL ID --covariate COVARIATE --unit U
mantra model remove-input MODEL ID
mantra model set-block-structure MODEL BLOCK (--group E1,E2,... ... | --dense)
mantra model set-imputation MODEL COVARIATE step_forward|step_backward|smooth[:linear|log]
mantra model set-level MODEL BLOCK subject|group:COVARIATE[:PARENT]|occasion|period|inferred_occasion
    [--trigger T --sharing S --before-first-boundary P [--missing-value M]] [--process JSON|@FILE]
mantra model add-occasion-effect MODEL EFFECT INDIVIDUAL --block B --variance V
    --trigger T --sharing S --before-first-boundary P [--missing-value M]
mantra model add-iov-lumped MODEL ID INDIVIDUAL --block B --variance V --max-groups N [--effects A,B,...]
    --trigger T --sharing S --before-first-boundary P [--missing-value M]
mantra model add-hidden-chain MODEL --chain TEXT|@FILE
mantra model remove-hidden-chain MODEL ID
mantra model add-reaction MODEL --reaction TEXT|@FILE [--declare-only]
mantra model remove-reaction MODEL ID [--declare-only]
mantra model derive-derivatives MODEL
mantra model add-model-event MODEL --rule TEXT|@FILE
mantra model remove-model-event MODEL ID
mantra model add-model-event-register MODEL ID --initial X
mantra model remove-model-event-register MODEL ID
mantra model add-mixture MODEL ID --class C... --weights W,... [--fixed-weights]
    --split PARAMETER=[ID:]V1,[ID:]V2,...
mantra model remove-mixture MODEL --keep CLASS
mantra model rename MODEL --class C FROM TO
mantra model relate MODEL ID same|factor|lt|le|gt|ge --dependent B... --source A... [--auxiliary D]
                                         [--form ratio|difference|variance|sd] [--block BLOCK]
mantra model remove-relation MODEL ID
```

A domain is `positive`, `real`, `nonnegative`, `bounded:L,U`, `greater-than:L` or `less-than:U`.
A prediction is `central_concentration`, `compartment=ID` or `output=ID`. A `--dosing` is `direct`, `direct:STATE` (a `generic_ode`),
`direct:route=iv_bolus` (a mammillary component) or `MODE:KEY=VALUE,...`. A `--set` value is a
word, a number, or a JSON literal (`--set 'peripherals=[{"clearance":"Q_i","volume":"V2_i"}]'`),
so every field of every kind is reachable; `--json` gives the whole component and the flags apply
on top. A normal-family likelihood may be written by kind and `--residual` (or `--new-residual`);
every likelihood kind is written as text in the grammar's own shape (issue #396), which `show`
prints:

```text
--likelihood 'proportional_normal(sigma_prop = SIGMA_PROP)'
--likelihood 'distribution(family = neg_binomial_2, parameters = {mu = prediction(link = log), phi = PHI})'
--likelihood 'custom(observed_nll = CH - log(prediction), right_censored_nll = CH)'
--likelihood 'hidden_markov_member(chain = copd, emissions = [{state = remission, emission =
              distribution(family = normal, parameters = {mu = prediction(), sigma = SIG_F})}, ...])'
```

A tagged variant is a call on its tag with its fields named (`kind(field = value, ...)`, or `tag(value)`
for a variant that wraps one value), a struct or a map is `{field = value, ...}`, a list is `[...]`,
and a field the grammar types as an expression takes expression text under the model's declarations.
Two sugars, decided by position: where the grammar accepts a `constant` (or `literal`) value, a number
is that constant; where it accepts `residual {id}`, a bare word that is no other alternative's word is
that residual parameter. A field left out takes the grammar's default, and `show` leaves out every field
at its default. The form is read from the grammar's generated schema (`mantra-authoring`'s
`grammar_text.rs`), so a new kind or field needs no change to it; a wrong field is refused naming the
fields the kind has. `--likelihood-json` stays, an escape hatch no example uses. A hidden chain shared by
several endpoints (#386) and a model-event rule (#194) take the same form:

```text
mantra model add-hidden-chain MODEL --chain '{id = copd, states = [remission, exacerbation],
    initial = [{state = remission}, {state = exacerbation, logit = PI_E}], transitions = [...],
    correlations = [{members = [FEV1, PRO], states = [{state = remission, rho = RHO_R}, ...]}]}'
mantra model add-model-event MODEL --rule '{id = rescue, lifecycle = once, trigger =
    threshold(direction = falling, expression = A / V_i, threshold = 10.0), events = [{action =
    dose(administration = iv, amount = 500.0), delay = 1.0, unit = {symbol = h}}]}'
mantra model add-model-event-register MODEL ID --initial X
```

with `remove-hidden-chain` (refused while an endpoint is a member, naming it), `remove-model-event`
(refused while another rule is triggered by it) and `remove-model-event-register`. Every likelihood
kind's `model explain` example gives its commands, and a test runs them through the binary to the
same package bytes as the example's operations.

An occasion rule is given in the grammar's own words (issue #396): `--trigger` is `dose`,
`dose:every_nth=N`, `dose:administration_change`, `dose:tag_change=TAG`, `series_occurrence:SERIES`
or `series_change:SERIES`; `--sharing` is `independent` or `pooled_by_key:series_value=SERIES`,
`pooled_by_key:dose_tag=TAG` or `pooled_by_key:administration`; `--before-first-boundary` is
`reject`, `own_occasion` or `join_first`; `--missing-value` is `reject` or `as_level`. The first
three are required, as the grammar requires them, and a rule flag on a level that takes none is
refused. `mantra-authoring`'s `spec_text.rs` parses these and the structure, imputation and level
specs, and prints them back for `show`. An output's expression reads a closed-form component's
states by the names of the `generic_ode` it solves (`central`, `depot`, `peripheral_1`, ...), and
the model then compiles as that `generic_ode` while the package keeps the closed form (issue #388).

The oral one-compartment fixture, from nothing (`validation/model_authoring/` runs this and holds
the result's semantic hash equal to the committed fixture's):

```text
mantra model new m.json --id oral-one-compartment
mantra model add-parameter m.json CL 4.0 --unit L/h
mantra model add-parameter m.json V 20.0 --unit L
mantra model add-parameter m.json Ka 1.2 --unit 1/h
mantra model add-parameter m.json SIGMA_ADD 0.05 --unit mg/L --domain nonnegative --role residual
mantra model add-parameter m.json SIGMA_PROP 0.1 --unit 1 --domain nonnegative --role residual
mantra model add-effect m.json ETA_CL --block IIV --variance 0.09
mantra model add-effect m.json ETA_V --block IIV --variance 0.09
mantra model add-effect m.json ETA_KA --block IIV --variance 0.16
mantra model set-covariance m.json ETA_CL ETA_V 0.01
mantra model add-individual m.json CL_i --unit L/h --expression "CL * exp(ETA_CL)"
mantra model add-individual m.json V_i --unit L --expression "V * exp(ETA_V)"
mantra model add-individual m.json Ka_i --unit 1/h --expression "Ka * exp(ETA_KA)"
mantra model add-component m.json one_compartment_linear PK --set clearance=CL_i --set volume=V_i \
    --set absorption_rate=Ka_i --set administration=extravascular_first_order
mantra model add-endpoint m.json DV --component PK --prediction central_concentration \
    --likelihood combined_normal --residual sigma_add=SIGMA_ADD --residual sigma_prop=SIGMA_PROP
mantra model check m.json
mantra model show m.json
```

Every step before the endpoint reports `compiles: false` with the compiler's reason; the last
reports the hash. With the macros below the same package, to the hash, is six edits:

```text
mantra model new m.json --id oral-one-compartment
mantra model add-structural m.json CL 4.0 --unit L/h --individual CL_i --mapping exponential \
    --effect ETA_CL --block IIV --variance 0.09
mantra model add-structural m.json V 20.0 --unit L --individual V_i --mapping exponential \
    --effect ETA_V --block IIV --variance 0.09
mantra model add-structural m.json Ka 1.2 --unit 1/h --individual Ka_i --mapping exponential \
    --effect ETA_KA --block IIV --variance 0.16
mantra model set-covariance m.json ETA_CL ETA_V 0.01
mantra model add-component m.json one_compartment_linear PK --set clearance=CL_i --set volume=V_i \
    --set absorption_rate=Ka_i --set administration=extravascular_first_order
mantra model add-endpoint m.json DV --component PK --prediction central_concentration \
    --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L \
    --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
```

In R the granular chain is

```text
mantra_model_new("m.json", id = "oral-one-compartment") |>
  mantra_model_add_parameter("CL", 4, unit = "L/h") |>
  ...
  mantra_model_add_endpoint("DV", component = "PK", prediction = "central_concentration",
    likelihood = "combined_normal", residuals = c(sigma_add = "SIGMA_ADD", sigma_prop = "SIGMA_PROP"))
```

since an editing function's result is the package it wrote (class `mantra_model`, `$path`), which
every other function takes as `model`. The CLI spec marks each command's `result` (`model`, `text`
for `show`, `report` for the rest), and that is what the R package reads to know not to route an
editing leaf's output through a temporary file.

### Presumed parameters

A component kind's slots are its fields: `mantra model kinds` lists each kind's required and
optional fields from the grammar's own schema, and `add-component` refuses an incomplete one naming
every field (`component kind one_compartment_linear is not complete: missing field volume; it
requires clearance, volume and may take absorption_rate, administration, initial_state, routes`).
A slot names an individual parameter; `--scaffold VMAX=10:mg/h` declares the population parameter
`VMAX` and `VMAX_i = VMAX` in the same edit, so a structural parameter without variability is one
flag. `new --template NAME` starts from a complete, compiling package (`mantra model templates`:
one and two compartments, IV and oral, and a one-compartment `generic_ode`).

A `generic_ode` is written as its states and derivative text:

```text
mantra model add-component m.json generic_ode PK --state Central \
    --derivative "Central=-(VMAX_i * Central) / (KM_i + Central)" --dosing direct:Central \
    --scaffold VMAX=10:mg/h --scaffold KM=5:mg
```

## Expressions as text

`crates/mantra-authoring/src/expression_text.rs` reads and prints the text form. It is an input
and a view: the package stores the typed graph (`docs/model-ir.md` is explicit that the grammar is
not a textual DSL and never embeds one in a value), and `mantra model show` prints the graph back.

```text
expr    := sum
sum     := prod (("+" | "-") prod)*        ; a "+" chain is one n-ary add, "-" is binary subtract
prod    := unary (("*" | "/") unary)*      ; a "*" chain is one n-ary multiply, "/" is binary divide
unary   := "-" unary | power               ; negate — except "-" glued to a digit, a negative constant
power   := atom ("^" unary)?               ; right-associative pow
atom    := number | ident | ident "(" args ")" | "(" expr ")" | keyword
args    := (arg ("," arg)*)? ; arg := expr | ident "=" value
value   := expr | string | "[" (value ("," value)*)? "]"
keyword := prediction | observation | lloq | uloq | lag | has_lag | dt
```

- A bare identifier is **resolved by the model**: a population parameter is `fixed`, a random
  effect `random_effect`, an individual parameter `individual`, a covariate (declared, an interface
  input, a group level's, or one an expression of the model already reads) `covariate`, a
  `generic_ode` compartment `state`. A name in none of those classes is refused naming them
  (`Q is not declared as a population parameter, random effect, individual parameter, covariate or
  state; write covariate(Q) to read it as data, or declare it first`); a name in more than one is
  refused naming the explicit forms (`fixed(X)` or `individual(X)`), which always work. A keyword
  shadows a declaration. A composed model's ids keep their dots (`pk.CL`). A covariate needs no
  declaration in the grammar, so its first reading in a model is written `covariate(WT)`; once any
  expression of the model reads it, bare `WT` resolves and `show` prints it bare
  (`validation/model_authoring/` types the covariate fixture that way).
- Every other node is a **call with the grammar's own field names**, positional where a field
  order is obvious (`exp(x)`, `min(a, b)`, `pow(a, b)` which is `a ^ b`, `condition(WT,
  less_than=70, then=1, otherwise=0)`, `omega(IIV, ETA_CL, ETA_V, form=variance)`,
  `sigma(SIGMA_ADD, form=variance)`, `summary(mean)`, `select(cmp=gt, lhs=observation, rhs=lloq,
  then=..., otherwise=...)`, `linear_algebra(function=solve, n=2, matrix=[...], vector=[...],
  index=0)`). A scalar field takes a word, a number, a quoted string or a list of those. The node
  table is held equal to the generated schema by a test, and an unknown field is refused at its
  column with the node's fields.
- The printer is the parser's inverse — `parse(print(e)) == e` for every expression root of every
  model fixture in the repository, by value — with minimal parentheses by precedence, a
  same-operator child of an n-ary node always parenthesised (`(a + b) + c` stays nested, `a + b +
  c` is one `add`), `-(3.0)` for a negated constant against `-3.0` the negative one, and numbers
  written as serde_json writes them (`70.0`, `0.1`, `1e+21`), read back bit-exactly. Setting an
  individual parameter's expression to its own printed text is a no-op, and refused as one.

## `show`

The text view is fixed-width, terminal-independent and deterministic: the id and schema, whether
the package compiles (and the hash, or the compiler's reason), the parameters as a table (value,
unit, domain, role), each random-effect block with its level, effects and covariance rows,
individual parameters as `id = <text>  [unit]`, the component's kind with its fields (a
`generic_ode` as `states:` and `d(S)/dt = <text>`), the endpoints with their prediction and
likelihood, the optional declarations present, and the compilation notices. A declaration a leaf
writes is printed in the form the leaf takes (issue #396): a block's `level: occasion --trigger dose
--sharing independent --before-first-boundary reject` and `structure: --group ETA_CL,ETA_V --group
ETA_KA`, each covariate's imputation (`WT: smooth:linear`), and the interface as `input WT_IN <- WT
[kg]` and `output CONC = central / V_i  [mg/L]`, and every endpoint's likelihood, shared hidden chain and
model-event rule in the text its leaf takes. A test reads every committed model's forms back to
their declarations (`every_declaration_with_a_leaf_prints_in_its_form_and_reads_back`). `--format json` is
the same content typed: the package, the compilation, and `text`, every expression's text keyed by
its JSON pointer within `scientific_model` (`/individual_parameters/0/expression`). The TUI's
details pane (#189, stage 5) and #223's relation ledger read this rather than rendering their own.

`--view map` prints the compiled model's topology instead (issue #223, [`model-map.md`](model-map.md)):
a matrix read row source -> column target with a relation ledger, in 7-bit ASCII or Unicode
(`--charset`), in tiles of whole columns where the matrix is wider than `--width` (a coordinate
list where not even one column fits), or as
`mantra.model-map/v1alpha2` JSON. A model that does not compile has a listing and no map.

## Rename

`rename {class, from, to}` walks the package as JSON and classifies every string by where it sits:
the id of a population parameter, random effect, individual parameter, block, state, component,
endpoint, covariate, output port (issue #396: the port and every endpoint observing it) or the model
itself, or a string that is never one of those (a unit symbol, an enumeration word,
a label, a data name, a declaration's own id). A string equal to the old id at a position the walk
does not classify refuses the rename naming the position, and a rename whose result does not
compile where its source did is refused the same way: nothing is renamed by guess or in part.
`crates/mantra-authoring/src/tests.rs::rename_reaches_every_position_and_round_trips` renames every
declared id of every class in every model fixture of the repository to a fresh name and back, and
holds the package byte-identical and its compile status unchanged. Output ports and the model's id
are namespaces of their own (a composition names a port after the endpoint or state it carries); a
closed-form component's state names are the grammar's and are not renamed.

## A draft's status, and when an edit is a model

An edit that applies exits 0 whether or not its result compiles: a model is built in steps, and
most steps of a build do not compile. So an exit status of 0 from an editing leaf means **the edit
applied**, never that the model is ready. Three things say whether it is (issue #336):

- **`status`**, in every edit's report, in `check`'s, in `show --format json` and from `mantra
  model status`: `loadable`, `compiles` and `ready` apart (`ready` is exactly `compiles`: the
  production compiler's answer, never this report's own), the compiler's message whole in
  `compile_error`, and three lists. `missing` is every declaration the draft names and does not
  have (no component, no random-effect block, no endpoint, an undeclared individual parameter,
  population parameter, random effect or component), not only the one the compiler stops at;
  `invalid` is the compiler's refusal where no missing declaration explains it (a unit mismatch, a
  covariance that is not positive definite), placed at the declaration its sentence names;
  `unread` is what is declared and nothing reads, which is no error. Each finding carries a
  `code`, a `path` in the diff's form (`scientific_model.endpoints[id=DV].likelihood.sigma_add`),
  what was `found`, what is `allowed` where that is a finite list, a `repair` command with
  upper-case placeholders for what only the author knows, and, where a list of operations was
  traced, the index of the `operation` that introduced it. `next` is the repair commands in order.
  The reference pass reads the id positions `rename` classifies and is held to find nothing
  missing in any committed model that compiles.
- **`--require compiles`** on any editing leaf: a result that does not compile is refused with the
  compiler's message and the findings, nothing is written, and the exit status is 1. A script
  that must not go on with a draft says so on the edit that should have completed it.
- **`mantra model check`** remains the gate: it exits 1 when the model does not compile.

`--summary` prints the status for a person on stderr (`draft: does not compile; 2 missing, 0
invalid`, the first finding, the next command); stdout is the one JSON report either way, and a
binding or the explorer sees nothing new.

A refused construction names the field: `add-component` and `add-endpoint` list, for each
problem, the path, what was found, what is allowed and where to read more
(`scientific_model.components[id=PK].administration: oral is not allowed for administration of
one_compartment_linear; found "oral"; allowed: iv_bolus, infusion, extravascular_first_order; see
mantra model explain component one_compartment_linear`).

## `explain`: what a construction takes

`mantra model explain component|likelihood|expression|operation [KIND]` says what a kind takes,
from the grammar itself (`crates/mantra-authoring/src/explain.rs`): each field's type, whether it
is required, its finite alternatives, the nested definitions it holds with their alternatives,
and the class of declaration a string slot names (read from the table `rename` classifies
positions by, so `clearance` names an individual parameter and `sigma_add` a population
parameter). Two things the grammar does not hold are maintained beside it in
`explain/notes.json` and held to it by tests: the scale a residual parameter is read on
(`combined_normal`: `Var = sigma_add^2 + (sigma_prop pred)^2`, both standard deviations;
`combined_sd_normal`: the standard deviations add) with its unit's role, and one example per
component and likelihood kind, as typed operations on a named starting model, that compiles. The
component examples also give their commands, which the CLI's tests run and hold to the same
package. Without KIND it lists the kinds (seven components, twenty likelihoods, every expression
node with its call syntax, every operation). Nothing is suggested from an id: `explain` never
proposes a value because a parameter is called `CL`.

## Macros

A macro is one declaration an author thinks of as a unit, expanded into the operations above
(`crates/mantra-authoring/src/macros.rs`). It is not an operation: the report's `operations` is
the expansion, which `apply` and `project transform` replay to the same bytes, and `macro` records
what was asked and what it resolved. A macro states what it will not guess:

- `add-structural` declares a population parameter, its individual parameter and, unless
  `--mapping none`, its random effect. `--mapping` is required: `exponential` (`P * exp(eta)`),
  `additive` (`P + eta`), `proportional` (`P * (1 + eta)`) or `none`. A mapping that reads an
  effect without one named, or `none` with one, is refused.
- A random effect's spread is `--variance V` or `--sd S`, exactly one: both, or neither, is
  refused. An SD is squared into the variance the package stores, and the report gives `given`,
  `variance` and `sd`. No coefficient of variation is accepted and none is derived.
- `set-covariance --correlation R` writes `R sqrt(v_row v_column)` at the variances the model
  stores when the edit runs, and reports the covariance, the correlation and both variances.
- `add-endpoint --new-residual FIELD=ID=VALUE:UNIT[:DOMAIN]` declares a residual parameter and
  names it in the likelihood in the same edit; `set-residual-error` replaces an endpoint's
  normal-family error the same way.

`add-covariate-effect` and `add-covariate-term` are leaves for operations that had none; a term's
`--entry`, its `--chart` and its `--reference` are stated, never defaulted.

## Batches and previews

`--to-batch FILE` on any editing leaf appends the leaf's operations to FILE and leaves the model
alone. The edit is checked against the model with the file's operations applied, so a later leaf
reads what an earlier one declared. `mantra model apply MODEL --op @FILE` commits the batch whole
or not at all: a failing operation is named by its index with its JSON, and nothing is written.

`--preview` writes nothing and adds to the report `preview.steps` (per operation: whether the
package loads and compiles after it, the findings it `introduced` and the paths it `resolved`),
the model's listing `before` and `after`, and, as in every report, `result_digest`.
`--expect-digest D` refuses an edit whose bytes do not hash to D, so a commit under a preview's
digest writes exactly the previewed package, and refuses if the model or the batch changed in
between. The batch file is the operations, replayable as a revision by `mantra project transform
--op @FILE`; no text of the model is stored anywhere.

## Names a builder makes

An id carries no meaning in MANTRA (issue #507): nothing reads what a declaration is from how its id
is spelled. An edit that creates a few declarations takes their names, and the diff it prints shows
what it wrote.

| Edit | What it names | Your names | Otherwise |
| --- | --- | --- | --- |
| `add-component --scaffold` | the individual parameter a slot reads | `--scaffold VMAX,vmax_of_subject=10:mg/h` | `VMAX_i` |
| `add_peripheral` | the clearance's and the volume's individual parameters | `individuals: [a, b]` | `<id>_i` |
| `add-mixture --split` | each class's parameter | `--split CL=quick:3,poor:5` | `CL_<class>` |
| `add-iov-lumped` | each occasion's effect | `--effects first_visit,second_visit` | `<id>_OCC<k>` |
| `add-trajectory` | the block of the curve's effects | `--block GROWTH` | `<curve>_IIV` |

Where an edit makes several, name all of them or none; a list of another length is refused.

## The intent review

`mantra model review MODEL` (`mantra.model-review/v1alpha2`,
`crates/mantra-authoring/src/review.rs` and `review/`) gathers the choices a model made, in the
terms the compiler reads them, to be read against what was meant before anything is fit. Text and
JSON are two renderings of one projection; neither infers what the other does not state.

- Each population parameter, effect, output, network and covariate carries its **readers** from one
  reference walk (`review/references.rs`): the consumer (an individual parameter, a component's
  `d(X)/dt` or initial state, an output, an endpoint's likelihood, a hidden chain, a network, the
  FREM covariate model, a covariance block), the typed relation (an equation, a slot, a likelihood
  binding, a prediction source, network weight, ...) and the intermediates it is read through
  (`endpoint CONC prediction.output via output CP`). The walk is transitive through individual
  parameters, outputs and networks and names a cycle. "unused" is said only when the walk
  classified every string of the package; otherwise the listing says it may be incomplete.
- Each population parameter's value, and the scale a fit steps it on with its start there
  (`CL = 4 [L/h] ... estimated on the log scale, from 1.386`), or the relation that determines it.
  `mantra model coordinates MODEL` lists everything a fit would step, random effects' variances
  included, each named as a request names it (`{"kind": "parameter", "id": "CL"}`, `{"kind":
  "variance", "effect": "ETA_CL"}`), and the parameters it would not estimate with why.
  `--held-request` reads the model as the fit would; `--trust-region-bounds` or `--search-request`
  adds the limits that request resolves to, in the model's units and on the coordinate's scale, and
  whether the start is inside them. It evaluates nothing and calls the fit's own resolver, so what it
  refuses a fit refuses.
- Each individual parameter's expression with its `mapping`, recognized only where the expression
  is exactly a named form (`exp(ETA) * CL` is `other`, not a guess).
- Each block's level and each effect's **variance, labelled a variance**, with its standard
  deviation, and every nonzero covariance with its correlation: `0.3` typed where an SD of 0.3
  was meant reads back as `variance 0.3 (sd 0.547723)`.
- Each component's states, its derivatives (`d(A)/dt = ...`) and initial state, its slots, its
  routes and dose quantities (from the model map; `unavailable`, with the reason, where the model
  does not compile); each output's expression and unit.
- Each endpoint's prediction, with the definition of the output it reads beside it
  (`CONC: output CP = A / V  [mg/L]`), and its **law**: lines composed from the likelihood's own
  parts (a family with its link, a mixture's weights, a hidden state's emission, a lag branch, a
  transform), and one row per bound parameter with its value, unit and **meaning** on that
  family's own scale at any depth (a `normal` `sigma` is an `sd` in a mixture inside a hidden
  state; an NB2 `phi` is a dispersion with `variance = mu + mu^2 / phi`; an ordered-logistic `d_k`
  is a cutpoint increment). The meanings are owned by the grammar types
  (`DistributionFamily::parameter_meaning`, `TbsTransform::parameter_meaning`) and the kind notes
  of `mantra model explain`. A binding shared by every state is one row scoped `every state`. A
  member of a shared hidden chain reads as conditional on the chain's state and the subject
  effects, scored jointly with the chain's other members, never as an independent endpoint.
- Shared hidden chains (states, initial and transition logits, joint emissions), networks
  (layers, weight count, initialization), FREM covariates (effect, transform, distribution),
  population mixtures and parameter relations, each in its own section.
- Every covariate the model reads, with its readers and a `binding`: `requires_binding` unless
  events are given. The review never assumes a column, a value or a carry-forward.

**Coverage.** `coverage` lists every leaf field of the scientific model by its JSON pointer, each
`interpreted` (by the section that restated it), `generic` (shown as declared, under "declared, not
interpreted here") or `unavailable` (a string the reference walk could not classify, with the
reason), with the counts and the walk's own completeness, unclassified positions, unresolved
references and cycles. A section claims the fields it restated; a parent summarized never claims a
child it did not read. A grammar field added later is therefore `generic` until a section
interprets it, never silently counted: the extension path is a `Section` variant (the compiler
refuses a new `ScientificModel` field without one), a reference relation for its strings, and a
claim where it is restated.

With `--events EVENTS` each covariate is `declared` (as a covariate, a series or a measured
covariate) or `refused`, and `data` reports the plan's covariate check, the unit boundary's
verified and unverified statements, and the events by kind. `--evaluate` adds a **preview** of the
model's population predictions on those records, random effects at zero and no residual draw, by
running this binary's own `simulate`: never a likelihood, an objective or a fit check. It reports
the record count, the count in each state (`observed`, `censored`, `aggregate`, `missing`,
`excluded`, each listed even at zero; doses are events, not records), `prediction_ranges` per
endpoint in its own unit (endpoints in two units are never pooled), and the first subject's first
records of each endpoint, each row naming its endpoint. A refusal there (a FREM model, a
population mixture) is reported as one.

`--require interpreted` exits 1 unless every field is interpreted and the walk is complete;
`--require evaluated` exits 1 unless the preview ran. Each unmet requirement is named on stderr,
and the report is written either way. Compiling, being interpreted and being evaluated are three
separate facts; none implies another. `mantra.model-review/v1alpha1` (issue #336) is kept as a
read-only legacy schema.

The review is an audit aid and says so in its `notice`: it restates declarations; it verifies no
scientific claim, and a summary can itself mislead. No study of authors using it has been run
(issue #336's moderated study was left out by the owner's decision).

## What is deliberately not here

- No stored text. The package is the model; the text form is an input and a rendering.
- No callbacks: an operation composes the grammar and the compiler judges it. A Lua module
  (issue #19, `docs/model-macros.md`) returns these same operations before a package exists.
- A huge model does not need a second surface: a new component kind arrives with its grammar type,
  which `add-component --set`/`--json` already reaches, and its own operations if it needs them.
  The vocabulary is the stable surface.
