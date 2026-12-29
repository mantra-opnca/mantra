# Models as text: `.mantra` documents

Issue #503. A `.mantra` document says one model in a form a person can read, write and review. It
translates to and from an ordinary `mantra.model-package/v1alpha5` package.

The document is a source and never a second model object. The package built from it is the same typed
graph every other command reads, compiled by the same compiler. Nothing in a package says it came
from text, and its semantic hash is the hand-written package's.

What exists today is the language core, the library crate `mantra-model-text`. The `mantra dsl`
command, `Composition` documents, Lua extensions with `expand`, and a live `--watch` are still open
on #503. Until the command exists, a small example program runs the library:

```sh
cargo run -p mantra-model-text --example dsl -- export examples/models/tmdd-full/model.json > tmdd.mantra
cargo run -p mantra-model-text --example dsl -- check tmdd.mantra
cargo run -p mantra-model-text --example dsl -- fmt tmdd.mantra --write
cargo run -p mantra-model-text --example dsl -- build tmdd.mantra > model.json
```

## A complete document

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

## Lines

- A **heading** opens a section; every row belongs to the heading above it. Indentation, tabs and
  blank lines mean nothing.
- A **row** is `name = value`. Two rows have no `=`: `State A, B [mg]` and `Dose into A`.
- Headings, field names and the grammar's words are read in any case. Identifiers and units keep
  their exact case.
- `#` begins a comment, except inside quotes or a unit's brackets.
- A row continues on the next line while a bracket is open or the line ends with an operator, a
  comma or `=`. A heading always ends it, and so does a line that begins a row of its own, so an
  unfinished formula never swallows what follows.
- A name is letters, digits, `_` and `.`, not beginning with a digit. Any other name is written in
  double quotes. A model's own id may hold hyphens without quotes.
- `[...]` at the end of an expression is its unit, a UCUM code.
- Order in the document is order in the package. A heading may be given again, which is how
  parameters of two roles stay interleaved.

## Sections

| Heading | Rows |
| --- | --- |
| `Model ID` | optional `Language = 1`; optional `Requires = a, b` |
| `Structural parameters`, `Residual parameters`, `Covariate mean parameters`, `Covariate level shift parameters`, `Covariate cell logit parameters`, `Covariate threshold parameters` | `CL = 5 [L/h] positive` |
| `Subject variability ID` | the block's structure and values, below |
| `Variability ID` | the same, and `Level = ...` for any other level |
| `Individual parameters` | `CL_i = CL * exp(ETA_CL) [L/h]` |
| `Covariates` | `CRCL imputation = step forward` |
| `Inputs` | `CP_IN = covariate(CP) [mg/L]` |
| `Component ID` | `Type = ...`, then the kind's fields |
| `Differential equations ID` | `State`, `Dose into` (or `Dosing = ...`), `Initial A, B = value`, `d(A)/dt = ...`, and the kind's other fields |
| `Outputs` | `CP = A / V_i [mg/L]`, the unit optional |
| `Observe DV from PK` | `Prediction`, `Unit`, `Likelihood`, then the likelihood's fields |
| `Parameter relation`, `Bounded variability`, `Random effect transform`, `Lumped occasion variability`, `Residual effect`, `Network`, `Hidden Markov chain`, `Processed value`, `Model event register`, `Model event`, `Spatial field`, `Population mixture`, `Gauss-Hermite cohort` (each with an id), `Dose values`, `FREM`, `Unit definitions` | the declaration's own fields |

A domain is `positive`, `nonnegative`, `real`, `between 0 and 1`, `greater than 0` or `less than 1`.

`Requires` lists the package's capability requirements. Without it they are derived from the model,
as `mantra model` derives them; an export writes the row only where a package lists others.

### Variability

A block of two or more effects must say how they vary together:

- `Structure = dense`: every covariance is estimated, one that starts at zero included.
- `Structure = blocks (A, B), (C)`: a covariance between two groups is fixed at zero.

Every free covariance needs a starting value, `covariance A, B = 0.01`. `Other covariances = 0`
starts each one not listed at zero, still free. Leaving either out is an error, never a default.

`sd X = 0.3` and `correlation A, B = 0.5` are accepted. The package stores the variance and the
covariance, and the check reports the value given and the value stored. An export always writes
variances and covariances. `factor X = l1, l2, ...` is a row of a declared Cholesky factor, kept to
the bit.

### Fields and words

No list of kinds or fields is kept here: they are read from the grammar's schema. `Dose compartment`
is `dose_compartment` and `proportional normal` is `proportional_normal`, with spaces, hyphens and
underscores alike. A residual scale keeps its symbol (`sigma_prop`). `mantra model kinds` and
`mantra model explain` describe every one.

A nested record is written as `mantra model` writes it (`docs/model-authoring.md`):
`tag(field = value)`, `{field = value}` and `[...]`. A list of records may be given one item to a
row, under the same field name. A variant that holds one id takes it alone: `output(CP)`.

### Names

An expression reads bare names, looked up in what the document declares: parameters, random effects,
individual parameters, declared covariates and states. **A name nothing declares is an error. It
never becomes a covariate.** Read an undeclared covariate as `covariate(WT)`. Where two classes share
a name, say which: `fixed(CL)`, `individual(CL)`.

## Checking

`analyze(text, version)` is the one entry point, for a command and a live editor alike. It always
returns, with the tree, the names declared, the diagnostics and, for a document with no errors, the
package and what the compiler says. The caller's `version` comes back with the answer, so a late
answer can be told from a current one.

```text
draft.mantra:22:17: error [wrong_class]
        Clearance = CL
                    ^^
    `Clearance` reads an individual parameter; `CL` is a population parameter (line 4)
    `CL` is declared here (line 4)
    could be: CL_i
```

- Each diagnostic has a stable `code`, a severity, a byte range, related places and suggestions. A
  suggestion is offered and never applied.
- A row that cannot be read is reported once and still declares its name. The rest of the document
  is checked as usual, and the compiler is not run until there are no errors.
- What the compiler refuses is placed at the declaration `mantra-authoring`'s draft status names. If
  it names none, it is placed at the `Model` heading. No place is guessed from the wording.
- A unit the compiler could not verify is a note, and a declaration nothing reads is a warning.

## Formatting

The formatter works on the source and never goes through the package. Only space moves, and
formatting twice changes nothing. A row that is unfinished, or has a comment between its lines, is
left as written and reported.

## Export

An export is read back before it is returned, and must give the package's exact canonical digest.
Otherwise it is refused with the path that differs. `extensions` and `data_bindings` have no place in
a document, so a package holding either is refused by path.

## What holds this

`crates/mantra-model-text/tests/round_trip.rs` exports every package of the example library and every
v1alpha5 package in `fixtures/` and `validation/model_composition/fixtures/`. It formats each, reads
it back and compares digest and semantic hash. New examples are picked up by themselves.
`tests/documents.rs` holds documents written by hand, broken drafts, the plausible wrong
implementations (sorted parameters, a lost factor, a zero covariance taken for a fixed one, a missing
name taken for a covariate, a copied unit, redrawn weights) and a sweep of damaged documents.

These are tests of translation. Whether the notation is easy to use is not established by them.
