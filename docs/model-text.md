# Models as text: `.mantra` documents

Issue #503. A `.mantra` document says one model in a form a person can read, write and review. It
translates to and from an ordinary `mantra.model-package/v1alpha5` package
([`model-ir.md`](model-ir.md)).

The document is a source and never a second model object. The package built from it is the same typed
graph every other command reads, compiled by the same compiler. Nothing in a package says it came
from text, and its semantic hash is the one the same model has when written by hand.

This page explains the language. [`model-text-reference.md`](model-text-reference.md) lists every
readable row and every diagnostic code, and is generated from the reader's own table.
[`model-text-coverage.md`](model-text-coverage.md) lists every request, operation and command of MANTRA with its
place in a document, or the reason it has none (`mantra dsl reference --coverage`).

The commands are `mantra dsl check`, `build`, `builds`, `fmt`, `export` and `reference`; see "Builds",
"Checking" and "Formatting" below. `mantra dsl fit` makes a build and fits it, and `export --bundle` and
`restore` go back from a run to a document. A document says one model, or a `Composition` of models in other files,
or one figure ("Figures" below).

Headings can be added to the language by an extension. Three come with MANTRA, for a chain of transit
compartments, the emissions of a hidden Markov chain and the items of a scale.
[`model-text-extensions.md`](model-text-extensions.md) describes them, `mantra dsl expand`, and how to write
another.

## Which way to write a model

All of these give the same kind of package, and a model can go from one to another.

| Use | When |
| --- | --- |
| a `.mantra` document | You want to read a whole model, write one from scratch, discuss it with a colleague, or compare two versions line by line. Comments stay with the rows they explain. |
| `mantra model` ([`model-authoring.md`](model-authoring.md)) | You change an existing package by single, recorded edits, from a script, from R or in a project. |
| `mantra model expand` ([`model-macros.md`](model-macros.md)) | The same structure recurs in many models and is worth a Lua module with arguments. |
| an extension ([`model-text-extensions.md`](model-text-extensions.md)) | The same rows recur inside your documents and are worth a heading of their own. |
| `mantra compose` ([`model-composition.md`](model-composition.md)) | A model is put together from smaller models with declared ports. A document can say the same; see "Compositions". |

Some sections are normally written by a command and only read here; see "Sections a command writes". A
document can ask for the command itself with a recipe; see "Builds".

`mantra document` is for the other JSON contracts (requests, bindings, plots) and does not write models.
A document says the model, and beside it what to hold, which prior to use, how to fit it and which events to fit.
Data bindings stay in their own files.

### Four things that are easily confused

| In a document | What it does |
| --- | --- |
| `Capabilities = ...` in `Model` (`Requires` is still read) | Loads nothing. It keeps the package's list of capabilities. Left out, the list is derived; `nothing` stores an empty one. It is part of the package's digest and no part of the semantic hash. |
| `Model pk = "pk.mantra"` in a `Composition` | Reads a child model and checks which one it is. A child gives ports and never syntax. |
| `Expand model`, with the package macros of `mantra model expand` | A recipe. It edits the package, and runs only in a build that names it. A macro adds no heading to the language. See [`model-macros.md`](model-macros.md). |
| `Use DSL extension` | Adds a heading to the language for this document, so every command reads it alike. It edits no package, reads no events and runs no fit. `mantra dsl expand` shows the core rows it stands for. See [`model-text-extensions.md`](model-text-extensions.md). |

A macro named as an extension, or an extension in a `Call`, is an error at that row that says which one it is.

## A first document

```text
Model one-compartment-iv-bolus

Structural parameters
    CL = 5  [L/h] positive
    V  = 50 [L]   positive

Residual parameters
    SIGMA_PROP = 0.1 [1] nonnegative

Subject variability IIV
    Structure = dense
    variance ETA_CL          = 0.09
    variance ETA_V           = 0.04
    covariance ETA_CL, ETA_V = 0  # starting value, free to estimate

Individual parameters
    CL_i = CL * exp(ETA_CL) [L/h]
    V_i  = V * exp(ETA_V) [L]

Component PK
    Type = one compartment linear
    Clearance = CL_i
    Volume = V_i
    Administration = IV bolus

Observe DV from PK
    Prediction = central concentration
    Unit = mg/L
    Likelihood = proportional normal
    sigma_prop = SIGMA_PROP
```

From top to bottom: each parameter has a starting value, a unit and the values it may take. The block
`IIV` gives the variance of each random effect, and says that the two may covary. The individual
parameters combine the two into one patient's clearance and volume. The component turns those into a
concentration, and `Observe` says how a measured concentration varies about it.

## Changing it: a worked session

The task is to add an effect of body weight on clearance, then allow an additive error beside the
proportional one. Start from the package:

```sh
mantra dsl export examples/models/one-compartment-iv-bolus/model.json > draft.mantra
```

**A name nothing declares.** Writing the weight straight into the clearance row is the natural first
try:

<!-- replace: CL_i = CL * exp(ETA_CL) | CL_i = CL * (WT / 70) ^ 0.75 * exp(ETA_CL) -->
```text
draft.mantra:17:18: error [undeclared_name]
        CL_i = CL * (WT / 70) ^ 0.75 * exp(ETA_CL) [L/h]
                     ^^
    `WT` is not declared as a population parameter, random effect, individual parameter, covariate or state; write `covariate(WT)` to read it as data, or declare it first
```

A name is never taken for a covariate because nothing else explains it. A misspelled parameter would
otherwise become a column of data that nobody has. Declaring the weight under `Inputs`, with its unit,
says that it is data and lets the compiler check the arithmetic. Writing the exponent and the reference
weight as parameters gives each a name and a unit.

**A field that is missing.** Changing the likelihood to `combined normal` without its second scale
gives:

<!-- of the next document: Likelihood = combined normal\n    sigma_add = SIGMA_ADD | Likelihood = combined normal -->
```text
draft.mantra:35:18: error [missing_field]
        Likelihood = combined normal
                     ^^^^^^^^^^^^^^^
    a combined normal likelihood needs `sigma_add`
```

With both repaired, `mantra dsl fmt draft.mantra --write` lines the columns up:

```text
Model one-compartment-iv-bolus

Structural parameters
    CL      = 5    [L/h] positive
    V       = 50   [L]   positive
    WT_REF  = 70   [kg]  positive  # reference weight: hold it in the fit
    BETA_WT = 0.75 [1]   real

Residual parameters
    SIGMA_PROP = 0.1 [1]    nonnegative
    SIGMA_ADD  = 0.2 [mg/L] nonnegative

Subject variability IIV
    Structure = dense
    variance ETA_CL          = 0.09
    variance ETA_V           = 0.04
    covariance ETA_CL, ETA_V = 0

Inputs
    WT_IN = covariate(WT) [kg]

Individual parameters
    CL_i = CL * (WT / WT_REF) ^ BETA_WT * exp(ETA_CL) [L/h]
    V_i  = V * exp(ETA_V) [L]

Component PK
    Type = one compartment linear
    Clearance = CL_i
    Volume = V_i
    Administration = IV bolus

Observe DV from PK
    Prediction = central concentration
    Unit = mg/L
    Likelihood = combined normal
    sigma_add = SIGMA_ADD
    sigma_prop = SIGMA_PROP
```

**A name of the wrong kind.** One more mistake is common enough to show: giving a slot the population
parameter where it reads an individual one.

<!-- replace: Clearance = CL_i | Clearance = CL -->
```text
draft.mantra:28:17: error [wrong_class]
        Clearance = CL
                    ^^
    `Clearance` reads an individual parameter; `CL` is a population parameter (line 4)
    `CL` is declared here (line 4)
    could be: CL_i
```

**Building and fitting.** `mantra dsl build` writes the package, and from there on nothing is special about it:

```sh
mantra dsl build draft.mantra > model.json
mantra fit model.json events.json --held-request held.json
```

The fit must hold `WT_REF`. `CL` and `WT_REF` enter only as `CL / WT_REF ^ BETA_WT`, so the data cannot tell
them apart, and a fit left to estimate both has no single answer. To hold it is a decision about the fit, so it is
no part of the model. It can still stand in the document, in a section of its own:

<!-- with examples/models/allometry-maturation/model.json -->
```text
Held parameters
    Parameter = WT_REF
```

[Builds](#builds-one-model-several-analyses) describes such sections. `mantra dsl fit draft.mantra events.json`
then builds the model and fits it with `WT_REF` held, in one command
([Fitting a document](#fitting-a-document)).

## How a document is read

### Lines

- A **heading** opens a section; every row belongs to the heading above it. Indentation, tabs and
  blank lines mean nothing.
- A **row** is `name = value`. Two rows have no `=`: `State A, B [mg]` and `Dose into A`, both under
  `Differential equations`.
- A **sub-heading** (`Initial logits`, `Emissions`, `Regimen`) stands over a table inside a section. Its
  rows run to the next sub-heading or heading, so a section's other rows go above the first one.
- Headings, field names and the grammar's words are read in any case. Identifiers and units keep
  their exact case.
- `#` begins a comment, on its own line or after a row, a heading or a sub-heading, except inside
  quotes or a unit's brackets. The formatter keeps every comment. A package has no place for one, so a
  document exported from a package has none.
- A row continues on the next line while a bracket is open or the line ends with an operator, a
  comma or `=`. A heading always ends it, and so does a line that begins a row of its own, so an
  unfinished formula never swallows what follows.
- `[...]` at the end of an expression is its unit, a UCUM code.
- Order in the document is order in the package. A heading may be given again, which is how
  parameters of two roles stay interleaved.

### Names

A name is letters, digits, `_` and `.`, not beginning with a digit. Any other name is written in
double quotes. A model's own id may hold hyphens without quotes.

An expression reads bare names, looked up in what the document declares: parameters, random effects,
individual parameters, declared covariates and states. The order of sections does not matter for that:
a name may be used above its declaration. An undeclared covariate is read as `covariate(WT)`, which the
compiler notes, because it cannot check a unit it was not given. Where two classes share a name, say
which: `fixed(CL)`, `individual(CL)`.

### Fields and words

A field of the grammar is written as its name in words: `Dose compartment` is `dose_compartment` and
`proportional normal` is `proportional_normal`, with spaces, hyphens and underscores alike. A residual
scale keeps its symbol (`sigma_prop`). These names are read from the grammar's schema, so
`mantra model kinds` and `mantra model explain` describe every one.

Where a field holds a record, most sections have **readable rows** for it, which this page and the
reference show. A field that has none is written in the **systematic form** `mantra model` uses:
`tag(field = value)`, `{field = value}` and `[...]`. A list of records may be given one item to a row,
under the same field name, and a variant that holds one id takes it alone: `output(CP)`. The systematic
form is accepted for every field, so a new field of the grammar can be written before it has a readable
row. An export uses the readable row wherever there is one.

These are the fields a document still writes in the systematic form:

- the absorption submodel of a `mammillary linear` or `transit absorption linear` component, and the stage
  count of a transit chain;
- `Bounded variability`, `Random effect transform`, `Residual effect` and `Parameter relation`, whose fields
  are single values but for a transform's own parameters;
- a `custom` likelihood, `transform both sides`, and a likelihood standing inside another (a `Term`, or
  `After` and `Otherwise`);
- the location law and the inadmissible-count rule of inferred occasions;
- the history of a delayed state where it is not a number or a parameter.

## Sections

| Heading | Rows |
| --- | --- |
| `Model ID` | optional `Language = 1`; optional `Capabilities = a, b` |
| `Structural parameters`, `Residual parameters`, `Covariate mean parameters`, `Covariate level shift parameters`, `Covariate cell logit parameters`, `Covariate threshold parameters` | `CL = 5 [L/h] positive` |
| `Subject variability ID`, `Variability ID` | see "Variability" and "Occasions" |
| `Individual parameters` | `CL_i = CL * exp(ETA_CL) [L/h]` |
| `Inputs` | `CP_IN = covariate(CP) [mg/L]` |
| `Covariates` | `CRCL imputation = step forward` |
| `Component ID` | `Type = ...`, then the type's fields |
| `Differential equations ID` | see "The structural component" |
| `Outputs` | `CP = A / V_i [mg/L]`, the unit optional |
| `Observe DV from PK` | `Prediction`, `Unit`, `Likelihood`, then the likelihood's fields |
| `Lumped occasion variability ID`, `Population mixture ID`, `Hidden Markov chain ID`, `Model event ID`, `Model event register ID`, `Processed value ID`, `Network ID`, `Spatial field ID`, `Gauss-Hermite cohort ID`, `Dose values`, `FREM`, `Unit definitions` | see the sections below |
| `Parameter relation ID`, `Bounded variability ID`, `Random effect transform ID`, `Residual effect ID` | the declaration's own fields |

A domain is `positive`, `nonnegative`, `real`, `between 0 and 1`, `greater than 0` or `less than 1`.

`Capabilities` lists the package's capability requirements. It loads nothing. Without it they are derived
from the model, as `mantra model` derives them, and `Capabilities = nothing` states an empty list; an export
writes the row only where a package lists others. `Requires` is its older spelling and is still read. A
document that has both, saying different things, is refused.

## Variability

A block of two or more effects must say how they vary together:

- `Structure = dense`: every covariance is estimated, one that starts at zero included.
- `Structure = blocks (A, B), (C)`: a covariance between two groups is fixed at zero.

Every free covariance needs a starting value, `covariance A, B = 0.01`. `Other covariances = 0`
starts each one not listed at zero, still free. Leaving either out is an error and never a default. The
two zeros mean different things: a starting value of zero is estimated, and a zero from the structure
is an assumption.

`sd X = 0.3` and `correlation A, B = 0.5` are accepted. The package stores the variance and the
covariance, and the check reports the value given and the value stored. An export always writes
variances and covariances. `factor X = l1, l2, ...` is a row of a declared Cholesky factor, kept to
the bit.

## Occasions

`Subject variability` is drawn once per subject. `Variability` with a `Level` row is drawn per something
else: `occasion`, `period`, `inferred occasion`, `group SITE` or `group SITE within STUDY`. An occasion
or a period then needs the rule that divides a subject's records:

<!-- from examples/models/iov-occasions/model.json -->
```text
Variability IOV
    Level = occasion
    Starts at = each dose
    Before first = reject
    Sharing = independent
    Structure = dense
    variance KAPPA_CL             = 0.04
    variance KAPPA_KA             = 0.09
    covariance KAPPA_CL, KAPPA_KA = 0

Individual parameters
    CL_i = CL * exp(ETA_CL + KAPPA_CL) [L/h]
    V_i  = V * exp(ETA_V) [L]
    Ka_i = Ka * exp(ETA_KA + KAPPA_KA) [1/h]
```

- `Starts at` says when a new occasion begins. `each record of VISIT` begins one at every record of the
  series; `each change of VISIT` only where the value differs from the one in force.
- `Before first` says what happens to records before the first occasion: refuse them, give them an
  occasion of their own, or put them in the first one.
- `Sharing` says which occasions draw the same effect. `independent` is a fresh draw for each; the others
  share a draw between occasions with the same tag, value or route.

A block per site is shorter, because the events say which site a subject is at:

<!-- from examples/models/site-level-effects/model.json -->
```text
Variability IOG
    Level = group SITE
    variance KAPPA_SITE = 0.09
```

**Inferred occasions** ([`segmented-iov.md`](segmented-iov.md)) have no recorded boundary. The block
gives a prior for how many changes there are, here at most two:

<!-- from fixtures/one_compartment_oral_segmented_iov.model.json -->
```text
Variability IOV
    Level = inferred occasion
    Max breakpoints = 2
    Count probabilities = fixed at 0.6, 0.3, 0.1
    Locations = uniform over admissible cut sets
    Inadmissible count = renormalize
    variance KAPPA_CL = 0.04
```

### Lumped occasions, with variability between subjects

A lumped declaration writes occasion variability as ordinary subject-level effects, one for each occasion
a subject can have. All of them stand in the individual parameter, and only the effect of the occasion
in force is active. An effect between subjects can stand beside them.

That is a lot of rows that must agree, so a command writes them. Starting from an ordinary model with
`ETA_CL`, `ETA_V` and `ETA_KA` in one block:

```sh
mantra model add-iov-lumped model.json CL_IOV CL_i --block IIV --variance 0.03 --max-groups 3 \
    --trigger dose --before-first-boundary own_occasion --sharing independent
mantra dsl export model.json
```

The command makes one typed operation, which `mantra model apply --op` also takes:

<!-- operations on fixtures/one_compartment_oral.model.json -->
```json
[
  {"kind": "add_iov_lumped", "id": "CL_IOV", "individual_parameter": "CL_i", "block": "IIV",
   "rule": {"trigger": {"kind": "dose"}, "before_first_boundary": "own_occasion",
            "sharing": {"mode": "independent"}},
   "max_groups": 3, "variance": 0.03}
]
```

<!-- after those operations -->
```text
Subject variability IIV
    Structure = blocks (ETA_CL, ETA_V, ETA_KA), (CL_IOV_OCC1), (CL_IOV_OCC2),
        (CL_IOV_OCC3)
    variance ETA_CL           = 0.09
    variance ETA_V            = 0.09
    variance ETA_KA           = 0.16
    variance CL_IOV_OCC1      = 0.03
    variance CL_IOV_OCC2      = 0.03
    variance CL_IOV_OCC3      = 0.03
    covariance ETA_CL, ETA_V  = 0.01
    covariance ETA_CL, ETA_KA = 0
    covariance ETA_V, ETA_KA  = 0
    Same as CL_IOV_OCC1 = CL_IOV_OCC2, CL_IOV_OCC3

Lumped occasion variability CL_IOV
    Parameter = CL_i
    Occasion effects = CL_IOV_OCC1, CL_IOV_OCC2, CL_IOV_OCC3
    Max occasions = 3
    Starts at = each dose
    Before first = own occasion
    Sharing = independent

Individual parameters
    CL_i = CL * exp(ETA_CL) * exp(CL_IOV_OCC1 + CL_IOV_OCC2 + CL_IOV_OCC3) [L/h]
    V_i  = V * exp(ETA_V) [L]
    Ka_i = Ka * exp(ETA_KA) [1/h]
```

`Same as` ties the three variances, so one variance between occasions is estimated.

The operation gives each occasion effect a group of its own. A model that lets an occasion effect covary with
another effect is refused by the compiler, because its occasions would not be exchangeable.

Where the data have a recorded occasion, prefer `Level = occasion`, which `mantra model
add-occasion-effect` adds. It has no limit on the number of occasions.

## Mixtures

<!-- from examples/models/population-mixture/model.json -->
```text
Population mixture PHENOTYPE
    Weights = estimated
    Class EM = 0.75
    Class PM = 0.25

Individual parameters
    CL_i = PHENOTYPE(EM = CL_EM, PM = CL_PM) * exp(ETA_CL) [L/h]
    V_i  = V * exp(ETA_V) [L]
    Ka_i = Ka * exp(ETA_KA) [1/h]
```

The mixture's name chooses a value by class. Every class is named, or the last value is
`otherwise = ...`. `Class PM covariance of IIV = [[...]]` gives a class its own covariance. The compiler
refuses a mixture beside an occasion-level block. A `Gauss-Hermite cohort` averages a parameter over a
cohort by quadrature: `Parameter = LOG_CL with spread OMEGA_CL, 2 nodes`.

## The structural component

A closed form is a `Component` with a `Type` and an individual parameter for each slot, as in the first
document. A system of equations is written out:

<!-- from validation/differential_classes/fixtures/dde/delayed_inhibition.model.json -->
```text
Differential equations PKPD
    State A, R
    Dose into A
    Initial R = R0_i
    History A = 0

    d(A)/dt = -(K * A)
    d(R)/dt = KOUT * (R0 * IC50 / (IC50 + delayed(A, lag = TAU, unit = h)) - R)
```

`State` lists the states, in the order of the package, with a unit if they have one. `Initial` takes a
number or an individual parameter. `History` belongs to a delayed state and is what it was before the
first record.

Compartments joined by first-order flows can be listed instead of written as equations. This one also takes
doses by two routes, and each dose record says which it used:

<!-- from fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json -->
```text
Component PK
    Type = matrix exponential
    Transfer = Depot -> Central at Ka_i
    Transfer = Central -> Peripheral at k12_i
    Transfer = Peripheral -> Central at k21_i
    Elimination = Central at k10_i
    IV dose = into Central
    Extravascular dose = into Depot
    Compartments = Depot, Central, Peripheral
```

What the model supplies about a dose has its own rows. `Extravascular dose lag = ALAG_i` belongs to one
route of a component; a `Dose values` section with `Lag = TLAG_i` belongs to every dose.

Equations may declare the reactions they come from, and the compiler proves that the two agree:

<!-- from validation/model_reduction/fixtures/fast_equilibrium.model.json -->
```text
Differential equations NET
    State A, B, C [nmol]
    Dose into A
    Reaction binding = A -> B
    Reaction binding forward = KF
    Reaction binding reverse = KR
    Reaction conversion = B -> C
    Reaction conversion forward = KC

    d(A)/dt = KR * B - KF * A
    d(B)/dt = KF * A - KR * B - KC * B
    d(C)/dt = KC * B
```

Algebraic variables, state assignments and process noise are more rows of the same section (`Algebraic X
constraint = ...`, `Assignment wash L = 0`, `Diffusion A by W = SW_i`).

A **spatial field** ([`differential-pde.md`](differential-pde.md)) takes the component's place. Its sensors
are positions, and a record says which sensor it came from by a code:

<!-- from validation/differential_classes/slices/pde/tissue.model.json -->
```text
Spatial field TISSUE
    Domain = planar, length 1 [cm]
    Mesh = 32 uniform cells
    Initial = 0
    Left boundary = exchange with 2 at H
    Right boundary = zero flux
    Sensor output = C_TISSUE
    Sensor selector = sensor
    Sensor SURFACE = code 1 at 0
    Sensor MIDDLE = code 2 at 0.4
    Sensor CORE = code 3 over 0.5 to 1
    Diffusivity = fixed(D)
    Unit = mg/L
    Reaction = -(K * TISSUE)
```

## What is observed

`Prediction` is `central concentration` for a closed form, `compartment(A)` or an output,
`output(CP)`. For the normal-family kinds, `Likelihood` names the kind and the rows after it name its
residual parameters. A distribution is one phrase, with `prediction` inside it where the model's value
goes:

<!-- from examples/models/weibull-tte-exposure/model.json -->
```text
Observe AE_ONSET from PK
    Prediction = output(LOG_LAMBDA)
    Unit = 1
    Likelihood = weibull_ph(k = K, lambda = exp(prediction))
```

A mixture of distributions has a row per component. Here extra zeros are added to a count:

<!-- from examples/models/zero-inflated-counts/model.json -->
```text
Observe SEIZURES from PK
    Prediction = output(MEAN_COUNT)
    Unit = 1
    Likelihood = mixed likelihood
    Component = poisson(lambda = prediction), reference
    Component = point mass at 0, logit weight LOGIT_ZERO
```

An event time reads its prediction as a hazard. `End of follow up` names the covariate that says when a
simulated subject stops being watched:

<!-- from examples/models/joint-pk-tte-alectinib/model.json -->
```text
Observe PFS from PKTTE
    Prediction = output(HAZ)
    Unit = 1/d
    Likelihood = time to event
    End of follow up = FU
```

Competing causes, repeated events, a likelihood that reads the last observation, and summaries of a
whole trial arm (`aggregate likelihood`) have rows of their own in the reference.

### Hidden states

A hidden Markov chain is written as tables under sub-headings. One state in each table is the reference
and the others are logits against it:

<!-- from examples/models/hmm-fev1/model.json -->
```text
Observe FEV1 from DISEASE
    Prediction = output(FEV1R)
    Unit = L
    Likelihood = hidden markov likelihood

    Initial logits
        remission    = reference
        exacerbation = PI_E

    Transition logits from remission
        remission    = reference
        exacerbation = T_RE + ETA_RE - SLP * covariate(TRT)

    Transition logits from exacerbation
        remission    = T_ER
        exacerbation = reference

    Emissions
        remission    = normal(mu = prediction, sigma = SIGMA)
        exacerbation = normal(mu = prediction + SHIFT_E, sigma = SIGMA)
```

`T_RE + ETA_RE - SLP * covariate(TRT)` is the logit of leaving remission, with a random effect and an
effect of treatment. A chain that several endpoints share is a section `Hidden Markov chain ID` with the
first three tables, and each endpoint keeps its own `Emissions`
([`likelihood-library.md`](likelihood-library.md)).

## Doses and decisions the model makes

A **model event** ([`model-events.md`](model-events.md)) has a time, optionally a condition, and one or more
actions. This one gives a rescue dose an hour after the concentration falls below 10:

<!-- from examples/models/model-events-rescue-dosing/model.json -->
```text
Model event rescue
    When = A / V_i falls below 10
    Then = IV dose of 500 after 1 [h]
    Lifecycle = once
```

A rule can remember. A `Model event register` holds a number that rules read and set, here whether dosing
is on hold and how often it has been:

<!-- from validation/model_events/fixtures/platelet.model.json -->
```text
Model event hold
    When = each marker VISIT
    If = 25 > assessed(PLT) and register(hold) = 0 and register(term) = 0
    Then = set count to register(count) + 1 after 0 [h]
    Then = set term to select(cmp = ge, lhs = register(count), rhs = 4, then = 1,
        otherwise = 0) after 0 [h]
    Then = set hold to 1 after 0 [h]
    Priority = 0
```

A **processed value** ([`model-composition.md`](model-composition.md)) is a metric of the model's own output
that the model reads later, such as an average concentration at steady state. `Window` says over which
times, and `Available` from when. With `reference regimen` it is solved from a regimen of its own:

<!-- from validation/model_composition/fixtures/cavg_ss_driven_monolith.model.json -->
```text
Processed value processing.CAVGSS
    Source = pk.central / pk.V_i [mg/L]
    Source label = pk.CP
    Estimand = continuous prediction
    Window = after 0 to before 24
    Available = reference regimen
    Metric = time weighted average
    Unit = mg/L

    Regimen
        Dose               = first dose record at 0
        Period             = 24
        Burn in            = until periodic
        Maximum cycles     = 40
        Consecutive cycles = 2
        Absolute tolerance = 1e-8
        Relative tolerance = 1e-8
```

`after 0` and `before 24` say on which side of a record at that very time the window begins and ends.

## Covariates

`Inputs` declares a covariate with its unit and lets expressions read it bare. `Covariates` says what its
value is between records:

<!-- from examples/models/time-varying-renal-function/model.json -->
```text
Covariates
    CRCL imputation = step forward

Inputs
    CRCL_IN = covariate(CRCL) [mL/min]

Individual parameters
    V_i  = V * exp(ETA_V) [L]
    CL_i = (CLNR + SLOPE * CRCL) * exp(ETA_CL) [L/h]
```

**FREM** ([`frem.md`](frem.md)) models a covariate jointly with the random effects. The model is normally built
from an ordinary one, not written:

```sh
mantra frem construct base.json events.json --request construction-request.json --package model.json
```

The command reads the covariates in the data. From them it adds an effect and a mean for each covariate, with
starting values, and joins the effects to the block of the parameters they may explain. The text form is for
reading what it made:

<!-- from examples/models/frem-covariates/model.json -->
```text
FREM
    Covariate WT = log, reference 70 [kg], effect Z_WT, mean MU_WT
    Covariate AGE = identity, reference 40 [a], effect Z_AGE, mean MU_AGE
```

The other rows it adds are in their usual places: `MU_WT` and `MU_AGE` under `Covariate mean parameters`,
`Z_WT` and `Z_AGE` in the subject block, which has `factor` rows because the package declares the factor.
Those starting values come from the data, so build the model again with the command when the data change.

Categorical covariates (`Categorical SEX = levels F, M, reference F`) and covariates followed over time
(`Trajectory WT = state W, measured by WT_OBS on identity scale`) are rows of the same section.

A **network** ([`neural-networks.md`](neural-networks.md)) is a table of layers. Its weights are ordinary
parameters, and a layer names them by a stem:

<!-- from examples/models/neural-covariate-effect/model.json -->
```text
Network EFF
    Input WT = center 70, scale 15 [kg]
    Input AGE = center 45, scale 15 [a]
    Layer = dense 4 tanh, weights EFF_L1_W, biases EFF_L1_B
    Layer = dense 1 identity, weights EFF_L2_W, biases EFF_L2_B
    Output EFFECT = positive, offset 0, scale 1 [1]
    Initialization = glorot uniform, seed 17,
        digest "sha256:384333adca7169732b154a8904407de9b07b283da76111de0ad09a7963d87835"
```

`weights EFF_L1_W` stands for `EFF_L1_W0_0`, `EFF_L1_W0_1`, ... (unit, then input) and `biases EFF_L1_B` for
`EFF_L1_B0`, `EFF_L1_B1`, .... The document has every weight's value under `Structural parameters`.
`Initialization` records where the starting values came from; nothing is drawn again from the seed.

**Unit definitions** ([`unit-definitions.md`](unit-definitions.md)) declare molar masses and equivalences, one
row each: `Equivalence = 1 oxycodone is 1.5 morphine by mass`.

## Compositions

A document that begins with `Composition NAME` has no model sections of its own. It names models in other files and
says how they are connected, and it means what a composition document means to `mantra compose`
([`model-composition.md`](model-composition.md)): the same code puts the models together.

<!-- composes validation/model_composition/fixtures/auc_window_driven.composition.json -->
```text
Composition auc-window-driven
    Model pk = "pk.mantra"
    Model tox = "tox.mantra"
    Dose into pk
    Connect exposure.AUC24 -> tox.AUC_IN

Exposure AUC24
    Source = pk.CP
    Window = after 0 to before 24 from first dose record
    Available = after window, 0 before
    Metric = integral
    Unit = mg.h/L
```

- `Model NAME = "PATH"` is a `.mantra` document or a package, its path taken from the document that names it.
  The child is the model its file says as written: no build of it is made, and its requests stay its own. A
  child may itself be a composition.
- `Connect CHILD.OUTPUT -> CHILD.INPUT` joins a declared output to a declared input. Units must agree, or the
  row says how they relate: `times 1000 [ug/mg]`, or `converting [UNIT] to [UNIT]`.
- An `Exposure` is a metric of one child's output that another child reads as `exposure.NAME`. Its rows are those
  of a `Processed value`. `Metric = cumulative integral` is the running integral, which only
  `Version = v1alpha1` has.
- `Shared parameter NAME = CHILD.P, CHILD.P at VALUE` makes one parameter of several, and
  `Joint variability = CHILD, CHILD` puts their random effects in one block.

Requests, recipes, settings and `Build` sections stand beside a composition as they stand beside a model, and name
what the composed model has, such as `pk.CL`.

**Pinned models.** `Hash pk = "..."` holds a child to one version of its model. `mantra dsl export` writes the row
for every child. If the file then changes, a check reports `stale_child` at the row with the hash the file has now.
Writing that hash in the row is how a change is accepted; nothing accepts it by itself. A child with no `Hash` row
is read as it is.

**What goes wrong** is reported in the document that says it. An unknown port is listed beside the ports there are,
and a disagreement of units names both files and both units.

`mantra dsl build --out-dir` also writes `composition.json`, each child's package and the composition record, and
`--record FILE` writes the record beside a single package. To go the other way, give the children:

```sh
mantra dsl export pkpd.composition.json --child pk=pk.json --child pd=pd.json -o study.mantra
```

This writes `study.mantra`, `pk.mantra` and `pd.mantra`. An export of the package that `mantra compose` made gives
one document instead, with no other files.

## Figures

Issue #516. A document whose first heading is `Plot` is a figure and not a model. It builds to an ordinary
`mantra.plot-spec/v1alpha2` figure ([`plotting.md`](plotting.md)), the one `mantra plot render` draws. A `Plot` has
its own headings: `Table`, `Layer NAME from TABLE`, `Facet wrap` and `Facet grid`.

```text
Plot "P01 and the cohort"
    Analysis = "Oral study"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    CSV = "profile.csv"
    Column hour   = number
    Column p10    = number
    Column median = number
    Column p90    = number
    Column P01    = number

Layer range from visits
    Geometry = ribbon
    X = hour
    Ymin = p10
    Ymax = p90
    Role = distribution
    Name = "10th to 90th percentile"
    Opacity = 0.23
    Interval = "Central 80% of observed concentrations by visit"
    Source = "Empirical percentiles"
    Level = 0.8
    Scale = natural
    Qualification = not stated

Layer center from visits
    Geometry = line
    X = hour
    Y = median
    Role = observed statistic
    Name = "Visit median"

Layer individual from visits
    Geometry = point
    X = hour
    Y = P01
    Role = observed
    Name = "P01"
```

```sh
mantra dsl check cohort.mantra
mantra dsl build cohort.mantra --output cohort.json
mantra plot render cohort.json --theme light --format svg --output cohort.svg
```

The first layer is drawn first, so a layer covers those above it in the text. `Geometry` says what the mark is,
`Role` what the quantity is, and the theme how that role looks. `Name` is the text of the legend and no column.

The built figure holds every value it shows and is drawn without the CSV file. A build that fails leaves the file
at `--output` as it was. The theme and the size belong to `mantra plot render`. `mantra dsl fit`, and the flags of
`dsl build` that are for a model, are refused for a figure by name.

### Tables

A table has its values in the document or in one CSV file, found from the document.

- A `Column` of a CSV file is matched to the header by its exact name, in any order. A header that is absent or
  there twice is an error. Columns no row declares are left out.
- A cell that cannot be read is an error with its file, row and column. Nothing becomes zero and no row is
  dropped. What stands for a missing value is said: `Missing = ".", ""`, or `missing` among values in the document.
- Names keep their case and punctuation, and one with a space or a hyphen stands in quotes: `X = "Time (h)"`.
- The file's digest is in the figure's provenance.

### Intervals

A ribbon and an error bar need `Interval`, `Source`, `Scale` and `Qualification`. `Level` is the level the interval
was made for; changing it moves no mark. Nothing is taken from what a column is called: `p10` and `p90` are two
columns until the document says what they bound. `Qualification` is `qualified`, `not stated`, or
`unqualified(reason = "...")`, which is drawn dashed.

A mapping that is missing is reported at its layer:

<!-- of the figure above, replace:     Ymax = p90\n |  -->
```text
cohort.mantra:14:1: error [missing_field]
    Layer range from visits
    ^^^^^^^^^^^^^^^^^^^^^^^
    a ribbon needs X, Ymin and Ymax; Ymax is missing. The number columns of `visits`: hour, p10, median, p90, P01
```

### Groups and panels

```text
Plot "Two profiles"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table profiles
    Column "Subject ID" = text("A", "B", "A", "B")
    Column hour         = number(1, 1, 2, 2)
    Column DV           = number(2.7, 2.5, 2.9, 3.1)

Layer paths from profiles
    Geometry = line
    X = hour
    Y = DV
    Group = "Subject ID"
    Role = observed
    Name = "Individual profiles"
```

`Group` says which points one line joins, in the order of the rows. Without it this line would go back and forth
between A and B. A facet says which rows share a panel:

<!-- after the figure above -->
```text
Facet wrap
    Column = "Subject ID"
    Label = "Subject"
    Levels = "A", "B"
    Columns = 2
    Scales = fixed
```

A table without the facet's column, such as one of visit medians, is drawn in every panel. `Facet grid` takes
`Rows` and `Columns`, each a column's name.

All sixteen geometries of the figure format can be written.
[`model-text-reference.md`](model-text-reference.md) has a whole document for each, with the columns it needs.

### A figure that reads a fit

```text
Plot "Shrinkage by random effect"
    Input run = fit bundle
    X axis = discrete(label = "Random effect", levels = from table)
    Y axis = continuous(label = "SD shrinkage", unit = "%")

Table effects
    Rows = diagnostics(run).eta_shrinkage
    Column name                 = text
    Column sd_shrinkage_percent = number

Layer estimates from effects
    Geometry = point
    X = name
    Y = sd_shrinkage_percent
    Role = estimate
    Name = "SD shrinkage"
```

```sh
mantra dsl build shrinkage.mantra --input run=runs/final --output shrinkage.json
```

`Input run` declares a fit and `--input run=BUNDLE` gives it, for `check` and `build` alike. The bundle is verified
before it is read. `Rows` names one table of a closed list, which the reference gives with its columns. Values are
the report's own: a negative shrinkage stays negative, and a report the run does not have is an error, never
computed here. The figure's notes say how many rows have no value, and that a fit did not converge.

`levels = from table` writes the names into the figure in the order they are met.

Nothing in the language computes a statistic, writes a theme or defines a plotset. A percentile comes from the
table, a theme from [`plotting.md`](plotting.md) section 4, a plotset from its section 6.

## Builds: one model, several analyses

A document may say more than its model: what to hold, which prior to use, and which command should add
something to the model. None of that is part of a package, so each stands in a section of its own, and a
`Build` says which of them go together.

| Section | What it is |
| --- | --- |
| `Held parameters` | What a fit holds at the value the model declares. |
| `Population prior` | The factors of a prior ([`population-priors.md`](population-priors.md)). |
| `Add lumped occasion variability`, `Create network`, `Expand model`, `Construct FREM` | Recipes: each is run by the command that would do it on a file, on the model this document says. |
| `Data` | The events a fit reads. |
| `Fit settings` | How a fit is run ([Fitting a document](#fitting-a-document)). |
| `Build` | One analysis: the model with the requests, recipes and settings it names. |

These follow the allometry example:

<!-- with examples/models/allometry-maturation/model.json -->
```text
Held parameters theory
    Parameter = WT_REF
    Parameter = HILL

Held parameters reference
    Parameter = WT_REF

Population prior hill
    Parameter = HILL
    Measure = natural
    Distribution = normal
    Mean = 3.4
    SD = 0.5
    Support = truncate to parameter domain

Build standard
    Held parameters = theory

Build regularized
    Held parameters = reference
    Population prior = hill
```

Everything is named by the id it has in the model. The variance of `ETA_CL` is held with `Variance = ETA_CL`, a
covariance with `Covariance = ETA_CL, ETA_V1`, and a whole block with `Block = IIV`. A prior on a parameter says
the scale it is on with `Measure`: `natural` is the parameter's own value, and `chart` the coordinate it is fitted
on. Neither is assumed. A normal prior on the value of a positive parameter also needs the `Support` row above,
since a normal law reaches below zero.

A section holds as many factors as it needs. A new one begins at `Parameter`, `Parameters`, `Effects`,
`Concentration`, `Network`, or the first of a run of `Group` rows. Six laws have rows of their own, and no
`Measure`, because their coordinates have only one:

| Law | Rows |
| --- | --- |
| `Dirichlet`, on a mixture's class weights | `Concentration = fast 2, slow 3` |
| `ordered normal`, on the thresholds of an ordinal covariate | `Parameters = T1, T2`, `Mean = -1, 1`, `SD = 1, 1` |
| `latent loadings`, of ordinal covariates | `Effects = L_PAIN`, `SD = 1` |
| `network roughness` | `Network = NET`, `Output = h`, a `Line` for each line, `Tau = 0.5`, optional `Weight SD = 2` |
| `regularized horseshoe` | `Group` rows, `Global`, `Local`, `Slab`, optional `Units` |
| `Bayesian group LASSO` | `Group` rows, `Rate` or `Rate squared`, optional `Units` |

<!-- with examples/models/voriconazole-autoinhibition/model.json -->
```text
Population prior shrinkage
    Group clearance = B_CL_IM, B_CL_PM
    Group inhibition = B_RCLF_IM, B_RCLF_PM
    Distribution = regularized horseshoe
    Units = B_CL_PM 2
    Global = half Cauchy, scale 0.1
    Local = half Student t, degrees of freedom 3, scale 1
    Slab = Student t, degrees of freedom 4, scale 2

Build shrunk
    Population prior = shrinkage
```

`Group clearance weight = 1.5` gives a group of the LASSO its weight. `Rate` is a law of the LASSO's rate and
`Rate squared = gamma, shape 1, rate 0.001` one of its square, which are two priors. The two shrinkage laws are
read by a posterior sampler only (`Optimizer = nuts` or `metropolis gibbs`). A line of a roughness prior is
`Line = WT from 40 to 120, 21 points, at AGE 30`, an input not named staying at its center.

`mantra dsl builds MODEL.mantra` lists what there is and runs nothing:

| BUILD | MODEL | ACCESSORIES | BUILD INPUTS |
| --- | --- | --- | --- |
| `base *` | the model | — | — |
| `standard` | the model | held (WT_REF, HILL) | — |
| `regularized` | the model | held (WT_REF), prior (hill) | — |

### Which build is made

1. The one `--build NAME` names. `base` is the model as written.
2. Otherwise the one the document names. `Default build = standard` stands above the first heading.
3. Otherwise `base`.

A document with no model of its own (see `Expand model` below) has no `base`. Its one build is made, and with
several `--build` must name one.

The order of the sections in the file decides nothing, and a build that cannot be made is an error. No other build
takes its place. Every build starts at the model as written and never at another build. The recipes of one build
run in the order of its rows, each on the model the one before it gave.

### Requests without a name

A request with no name belongs to the model and goes with every build, `base` included. A `Build` changes that
only in so many words:

| Row | Means |
| --- | --- |
| `Held parameters = none` | without the unnamed request |
| `Held parameters = theory instead of base` | `theory`, and not the unnamed one |
| `Held parameters = theory and generated` | `theory`, together with what a `Construct FREM` recipe holds |

`base` and `none` are therefore no names for a section. Where an unnamed request exists and a build names another
without `instead of base`, the check says so and gives the row to write.

A prior on a parameter the same build holds is an error, reported with the build, the prior and the hold. The
other builds can still be made.

### Recipes

A recipe is run only by `mantra dsl build`, and only in a build that names it. `check`, `builds`, `fmt` and `export`
run none; a check says in a note which builds it has not seen whole.

<!-- with examples/models/one-compartment-oral/model.json -->
```text
Add lumped occasion variability clearance
    Parameter = CL_i
    Block = IIV
    Variance = 0.05
    Max occasions = 2
    Occasion effects = first_visit, second_visit
    Starts at = each dose
    Before first = reject
    Sharing = independent

Create network size
    Input WT = center 70, scale 15 [kg]
    Hidden = dense 3 tanh
    Output FOLD = positive, scale 1 [1]
    Bias = yes
    Initialize = glorot uniform, seed 17
    Replace CL_i = CL * network(size, [covariate(WT)], FOLD) * exp(ETA_CL)

Construct FREM demographics
    Covariate WT = log, reference 70 [kg], effect weight, mean mean_weight
    Covariate AGE = identity, reference 40
    Targets = ETA_CL, ETA_V

Build occasions
    Add lumped occasion variability = clearance

Build learned
    Create network = size

Build covariates
    Construct FREM = demographics
```

What a recipe makes takes the names you write: `Occasion effects`, or `effect` and `mean` on a FREM covariate. Without
them it names its own, and the build prints each new name with what it is for, such as `occasion 2 of CL_i` or
`weight of layer 1, unit 2, on input WT`. A network's weights are always listed that way. To hold one, or to put
a prior on it, use the listed name.

- `Add lumped occasion variability` and `Create network` are the operations of `mantra model add-iov-lumped` and
  `add-network`. `Replace` gives the individual parameter that calls the network its new expression, and a network
  nothing calls is an error.
- `Construct FREM` is `mantra frem construct` ([`frem.md`](frem.md)). It reads the data: the file of its own
  `Events = "PATH"` row, or else the one `Data` names. Where the document names neither, the build needs
  `--events EVENTS.json`.
- `Expand model` runs a model source ([`model-macros.md`](model-macros.md)), with `Source = "FILE"` relative to the
  document. A source pins the package it expands. If the document also says a model, it must be that package, and
  the build is refused otherwise. A document may leave the model out and have only the recipe and its builds.
  `Create network` cannot follow it there, because a `Replace` row can only name what the document declares.

`Expand model` has a second form, which calls package macros on the document's own model with no source file:

<!-- with examples/models/two-compartment-iv/model.json -->
```text
Expand model distribution
    Base = two-compartment-iv

    Call peripheral as P2
        Changes   = PK
        clearance = 0.9 [L/h]
        volume    = 20 [L]

Build three_compartments
    Expand model = distribution
```

`Base` is the id of the document's model. A `Call` names a module that the project's `mantra.lua` lists under
`model_macros`, and the namespace every name it adds begins with. `Changes` lists the existing declarations it
may edit. The other rows are the module's own arguments: a number with its unit, a whole number, `true` or
`false`, or a name. The build needs `--trust-project`, because the module is the project's code
([`model-text-extensions.md`](model-text-extensions.md)). The calls run as `mantra model expand` would run them
and give the same package and report. The model as written may be one that compiles only when it is expanded: a
check says so in a note, and only the builds that expand it can be made.

### What a build writes

```sh
mantra dsl build MODEL.mantra --build regularized --out-dir run
```

writes `model.json`, `held.json` and `prior.json` where the build has them, `report-1.json` and on for what a recipe
reports, `expanded.mantra` for a document written with extensions, and `manifest.json`. Where recipes ran,
`before-1.model.json` is the model as written and `before-2.model.json` on are what each recipe was given. The manifest names the build and why it was the one, the digests of the document and
of every file, what each file is, which argument of `mantra fit` takes it, what the recipes read, and what they
added. The command then prints the fit to run:

```sh
mantra fit run/model.json EVENTS.json --held-request run/held.json --population-prior run/prior.json
```

The directory appears whole or not at all. `--overwrite` replaces one only if this command wrote everything in it.

`-o MODEL.json`, or no destination, gives the package alone. If the build also has held parameters or a prior, a
warning says that a fit of that file would not have them.

## Fitting a document

`mantra dsl fit MODEL.mantra` makes a build and fits it. It writes the build's directory, as `dsl build --out-dir`
does, and then runs the `mantra fit` command the build prints. A run's bundle therefore records an ordinary
`mantra fit`, which repeats the fit without the document.

<!-- with examples/models/allometry-maturation/model.json -->
```text
Data
    Events = "data/study.json"

Fit settings
    Optimizer = rtr
    Max iterations = 100

Fit settings quick
    Max iterations = 5
    Uncertainty = none

Fit settings careful
    Max iterations = 400
    ODE relative tolerance = 1e-10

Held parameters theory
    Parameter = HILL

Build final
    Held parameters = theory
    Fit settings = careful

Build draft
```

```sh
mantra dsl fit MODEL.mantra --build final --bundle final-run
mantra dsl fit MODEL.mantra --build final --settings quick --max-iterations 8
mantra dsl fit MODEL.mantra --dry-run
```

`Data` names a file relative to the document. Events written after the document on the command line are fitted
instead. They never change what a recipe is constructed from where the document says it, and the command says
which file each step read.

### Which settings hold

One named set holds over the common section, which has no name:

1. The set `--settings NAME` names.
2. Otherwise the one the build's `Fit settings` row names.
3. Otherwise the one `Default settings = NAME` names, above the first heading.
4. Otherwise the common section alone. `default` names that wherever a set can be named.

A flag of `mantra fit` typed on the command line holds over all of them. Two named sets are never combined, and a
setting nothing gives has MANTRA's default. The command prints every value with where it came from and what it
replaced, and `manifest.json` keeps the same table.

The values that hold are checked together before anything is built. `Uncertainty = none` beside an
`Uncertainty request` is an error, as is a `Stage request` beside another optimizer setting, whichever sections they
stand in. `mantra dsl check` checks each named set over the common one.

Settings are no part of the model. The same build under two sets has the same package and hash. What is about one
run alone is no setting: where it writes, whether it may replace files, how it is shown, and which checkpoint it
goes on from. `mantra dsl reference` lists every setting with its flag, and each flag that is none with the reason.
`--held-request`, `--population-prior` and `--model-source` are refused, since a section of the document says them.

### Where the build goes

`--out-dir DIR`, or `builds/NAME` beside the document. A later fit of the same build of the same document replaces
that directory. Any other content there is left alone and the command is refused.

### Figures after a fit

A `Build` may say which figures accompany its fit:

<!-- with examples/models/one-compartment-oral/model.json -->
```text
Held parameters fixedVolume
    Parameter = V

Build volume
    Held parameters = fixedVolume
    After fit plot agreement = builder("goodness-of-fit", source = this fit,
        against = ipred)

Build report
    After fit plot effects = file("plots/shrinkage.mantra", run = this fit)
    After fit plotset diagnostics = project("review", bind = {candidate = this fit})
    After fit plot pair = project("review", plot = "agreement",
        bind = {candidate = this fit})
```

| The figure is | What it is |
| --- | --- |
| `builder("NAME", ...)` | `mantra plot NAME` with these arguments, each named as its flag or its positional argument and checked against that command. A flag without a value is `yes` or `no`, and a flag given several times takes `[A, B]`. |
| `file("PATH", INPUT = this fit)` | A figure's document, found from this one, with each fit it reads. |
| `project("PLOTSET", bind = {SOURCE = this fit})` | The plots of a recorded plotset, by id or ref, in the project `--project` names. Only the bound sources read this fit. With `plot = "NAME"` it is one of them. |

`this fit` is the run this command makes, and never the latest one. `model of this fit` and `events of this fit`
are the two files in it that some builders read.

```sh
mantra dsl fit oral.mantra events.json --build volume --bundle runs/volume
mantra dsl fit oral.mantra events.json --build report --project trial
mantra dsl figures oral.mantra --build report --bundle runs/report-1 --project trial
```

1. Before the fit, names, arguments, documents and the plotset are checked, and an error stops the command. The
   plan is printed; `dsl builds` lists the figures too, and `--dry-run` shows the plan and writes nothing. Two things
   are known only after the fit: what the run has, and a word that a builder takes as any text, such as `against`.
2. The fit is the one it would be without these rows, to the byte, and so is what it prints. Where a figure reads
   it and no `--bundle` is given, the run goes to `runs/BUILD-N` beside the document.
3. The figures go to `RUN-figures` beside the run, or to `--figures-dir`. The run itself is sealed and does not
   change. Each is a `NAME.json` and a `NAME.svg`; a plotset has a directory `NAME`. A project records the run as an
   attempt once.
4. `post-fit-figures.json` there (`mantra.post-fit-figures/v1alpha1`) records the document, the build, the run or
   attempt, and for each figure its source with its digest, its files with theirs, and whether it was `written`,
   `unchanged`, `failed` or `skipped`, with the reason.

A figure that fails stops no other, and the command then ends with a failure although the run is there. Where the
fit fails, the figures that read it are skipped and the others are drawn; where the run of an earlier fit is still at
that place, its figures are left as they are. A fit that did not converge is drawn, and
each of its figures says so. That a figure was drawn says nothing about the fit.

`mantra dsl figures` draws them again from a run on disk and fits nothing. It refuses the run of another build. What
is the same as before is left as it is.

Only `dsl fit` and `dsl figures` draw. The rows are no part of the package, of a build's directory or of the run.

## From a run back to a document

An export writes a new document of what was fitted. A restore gives back the document someone wrote. Neither runs
a recipe, a module or a fit.

| What you have | What you can get back |
| --- | --- |
| A package | The model with its starting values. Nothing says what was held, or that a recipe made it. |
| A package and the files it was fitted with | The model with those sections beside it. |
| The bundle of a fit | The model the fit started from, what it held, its prior, its events and its settings. |
| A bundle with a build record | Also which build of which document it was, and what the run was given otherwise. |
| A bundle that keeps the document | The document itself: its comments, its other builds and its recipes. |

```mermaid
flowchart TD
    D["study.mantra"] -->|"dsl build"| B["Package, requests, settings and build record"]
    B -->|"mantra fit --bundle"| R["Run bundle"]
    D -. "--keep-source" .-> R
    R -->|"dsl export --bundle"| E["A new document of the run"]
    R -->|"dsl restore"| O["study.mantra, byte for byte"]
    R -->|"project record-attempt"| P["Revisions, analysis and attempt"]
```

### Exporting

```sh
mantra dsl export MODEL.json -o MODEL.mantra
mantra dsl export MODEL.json --held-request held.json --population-prior prior.json -o MODEL.mantra
mantra dsl export --bundle run -o again.mantra
```

An export is read back before it is returned, and must give the package's exact canonical digest. Otherwise it is
refused with the path that differs. A FREM, an occasion rule or a network's weights are written as the package has
them; no recipe is guessed.

`--bundle` verifies the bundle, then writes the events and every file a setting names to `again.inputs/` beside the
document. It gives the document only if its fit would be the run's: the same resolved configuration and runtime
policy, compared before anything is put in place. The settings are those the run was given, so a limit typed over
the document's is the one written, and `ODE solver = per_fit` stays `per_fit` whatever solver was chosen. The starts
are the run's starts and never its estimates; taking estimates over is a transfer of its own
([`project-contract.md`](project-contract.md)).

What the bundle does not have is named and the export is refused: an older bundle without its stage request, a seed
or a checkpoint of another run, a flag this version does not have. `--model-only` gives the model alone and says
what it leaves out.

### The build a run is of

`mantra dsl fit --bundle run` keeps the build's `manifest.json` in the bundle, under `authoring/`, with
`model-text-association.json`, which lists each setting of the run that is not the build's, with both values. For a
build made earlier, give the record to the fit:

```sh
mantra fit run/model.json EVENTS.json --held-request run/held.json \
    --build-record run/manifest.json --bundle fitted
```

It is refused unless the model, the held parameters and the prior are the files that build wrote.

`--keep-source` keeps the document as well, with the models and Lua modules it is written with. **The whole document
goes in, with its comments and the builds that were not made.** What it reads from outside its own directory is
listed in the association and left out, and so are the events, which the bundle has as the run's own input.

```sh
mantra dsl fit MODEL.mantra --build final --keep-source --bundle run
mantra dsl restore --bundle run -o original.mantra --with-dependencies
```

`restore` gives the text byte for byte. Where the bundle keeps no document it says so and points to `export`.

### In a project

`mantra project record-attempt --bundle run` records the run of such a bundle with the history of its model, and
`mantra project add-build DIR` does the same for a build that was not fitted.

```mermaid
flowchart TD
    S["study.mantra"] --> B["Revision: the model as written"]
    B -->|"Construct FREM"| F["Revision: with the covariates"]
    B -->|"Add lumped occasion variability"| I["Revision: with the occasions"]
    V["Events the recipe read"] -->|construction data| F
    B --> A1["Analysis: base"]
    F --> A2["Analysis: 15 iterations"]
    F --> A3["Analysis: 250 iterations"]
    A3 --> T1["Attempt"]
    A3 --> T2["Attempt with other threads"]
```

- The model as written is a revision, and so is the model each recipe made, `transformed_from` the one before it with
  its operations or its report. A composition is `composed_from` its models. The document's other builds are not
  recorded.
- Holds, a prior, settings and events belong to the analysis. Two builds that differ in those alone are two analyses
  of one revision. The same build fitted again, or under another name, is another attempt of the same analysis.
  Another number of threads leaves its fingerprint as it is.
- A name is no identity. Renaming a build or a recipe, or changing a comment, gives the revision the project has.
- An edited model is a new root unless you say what it is an edit of, with `add-build --revises REVISION`.
- The events a recipe read are recorded apart from the events a fit read. After a correction
  (`mantra project add-data --corrects`), `mantra project stale` lists the analyses to fit again under `analyses` and
  the models made from the earlier events under `builds`. Nothing is rebuilt by itself.

## Sections a command writes

A few sections hold rows that must agree with each other or come from the data. A command writes them, and the
text form is for reading, reviewing and small changes. `mantra dsl export` shows what a command made, and a document
built back with `mantra dsl build` gives the same model.

| Section | Written by |
| --- | --- |
| `FREM` | `mantra frem construct`; `mantra model add-trajectory` for a covariate followed over time |
| `Lumped occasion variability` | `mantra model add-iov-lumped` |
| `Network`, with its weights | `mantra model add-network`, or `apply-network` for stated weights |
| `Processed value` and its `Regimen` | `mantra compose`, or an `Exposure` of a `Composition` document |

The other sections are short enough to write by hand, and `mantra model` has a command for most of them too.

## Checking

`analyze(text, version)` is the one entry point, for a command and a live editor alike. It always
returns, with the tree, the names declared, the diagnostics and, for a document with no errors, the
package and what the compiler says. The caller's `version` comes back with the answer, so a late
answer can be told from a current one.

- Each diagnostic has a stable `code`, a severity, a byte range, related places and suggestions. A
  suggestion is offered and never applied. The reference lists the codes.
- A row that cannot be read is reported once and still declares its name. The rest of the document
  is checked as usual, and the compiler is not run until there are no errors.
- A row its section does not read is an error, wherever it stands. No row is ever dropped in silence.
- What the compiler refuses is placed at the declaration `mantra-authoring`'s draft status names. If
  it names none, it is placed at the `Model` heading. No place is guessed from the wording.
- A unit the compiler could not verify is a note, and a declaration nothing reads is a warning.
- What is wrong in a request, a recipe or a `Build` is reported with the rest and does not stop the model: the
  outcome says that the model compiles and that something beside it has an error.

`mantra dsl check` is this for a file, with exit code 1 where anything is an error. `--format json` gives one
object with stable codes and each place in bytes, lines and columns, and `--watch` reports each new text of the
file until it is interrupted. `-` reads standard input.

A document that compiles is a model the runtime can execute. Whether it is the model you meant is
another question, and `mantra model review` on the built package restates it for that purpose.

## Formatting

The formatter works on the source and never goes through the package. Only space moves, and
formatting twice changes nothing. A row that is unfinished, or has a comment between its lines, is
left as written and reported. `mantra dsl fmt` prints the new text; `--write` changes the file, `--diff` shows
the lines that would change, and `--check` only answers by its exit code.

## What a package carries beside its model

What a package carries beside its model, its `extensions`, is written last under `Package metadata`, each
entry a name and a JSON value, and an export keeps it:

<!-- from validation/run-bundle/golden_bundle/model/package.json -->
```text
Package metadata
    validation_role = "simple-population-initial"
```

It is part of the package's digest and no part of the model's semantic hash. A data binding inside a
package has no place in a document, and such a package is refused by path.

## What holds this

| Claim | Held by |
| --- | --- |
| Every package of the example library, and every v1alpha5 package in `fixtures/` and under `validation/` that the grammar loads, exports, formats, reads back and compiles to the same digest and semantic hash, in the readable form and in the systematic one. What a package carries beside its model is kept. New examples are picked up by themselves. | `tests/round_trip.rs` |
| Every readable row reads and writes as itself, and means something the schema has. | `src/spellings.rs` |
| Every document, quoted section and message on this page is what the reader takes and says. The reference page is what the table gives. | `tests/guide.rs` |
| Documents written by hand give the committed package. Broken drafts report what is wrong and where. The plausible wrong implementations fail: sorted parameters, a lost factor, a zero covariance taken for a fixed one, a missing name taken for a covariate, a copied unit, redrawn weights. A document damaged anywhere is still read. | `tests/documents.rs` |
| A build takes what it names and nothing else. The default is declared and never the first or the only build. A recipe gives the package its command gives. A hold or a prior that cannot be used is reported at its row, and stops only the builds that select it. | `tests/builds.rs`, and `crates/mantra-cli/tests/dsl_cli.rs` through the binary |
| Every committed composition is said whole as a document and makes the package and record `mantra compose` makes. A changed child, a port that is not there, and units that disagree are reported at their row. | `tests/compositions.rs`, and `crates/mantra-cli/tests/dsl_cli.rs` through the binary |
| A document written with an extension builds to the package written without it, and so do its core rows. A module runs only on trust and only as locked, writes only what it registered, and a finding in a generated row is at the cell it came from. Calls in a document give what `mantra model expand` gives. | `crates/mantra-cli/tests/dsl_extensions.rs` through the binary |
| The document of a run fits to the run's configuration, policy, estimates and subject results, byte for byte. The three golden bundles export. A bundle that lacks something, is altered or is of another command is refused by what it is. A restored document is the one that was written, and gives the same build. | `crates/mantra-cli/tests/dsl_bundle.rs` |
| A project records the revisions on the way to a build and no others. Labels, threads and places change no identity; another model history with the same bytes is not taken for this one. | `crates/mantra-cli/tests/dsl_project.rs` |
| A figure's document gives the figure it says: its values, layers and intervals, one worked document for each geometry. What is wrong is reported at its row with the columns there are. | `tests/plots.rs`, and `crates/mantra-cli/tests/dsl_plots.rs` through the binary |
| A fit is the same with figures after it and without. Only the fitted build's are drawn. One of a project is bound to this run and its other sources stay. What fails is reported and stops no other. | `crates/mantra-cli/tests/dsl_after_fit.rs` |
| Every flag of `mantra fit` is a setting or is listed as none, with the parser's own words and defaults. A fit of a document gives the bytes of the fit its build prints, and its bundle records that command. | `crates/mantra-cli/src/dsl_fit.rs`, `crates/mantra-cli/tests/dsl_cli.rs` |

The files are in `crates/mantra-model-text/`, whose crate documentation follows a row from the file to the
package. [`validation/model_text`](../validation/model_text/README.md) does the round trip over the example
library through the `mantra` binary on every validation run, with four faulty translators it must catch. It also
builds every committed composition, and fits three builds under three sets of settings there and back.

These hold the translation. Whether the notation is easy to use is not established by any of them.
