# Model composition (issue #34)

> **Status: in progress.** This page is written as each stage lands. A section marked
> *(planned)* describes a decided design that is not executable yet. Until its stage lands,
> the behaviour it describes is rejected by name, never approximated.

Model composition combines portable model packages:
- **in sequence**: solve one model and feed what it produces to the next, for example a population PK
  fit whose exposure drives a PD model;
- **simultaneously**: solve them as one coupled system.

Neither child package is rewritten. Only declared interfaces connect them.

Composition is **compile-time graph construction**, not one model executor calling another at run
time. The pieces are:
- a composition document, `mantra.model-composition/v1alpha1`, which names child packages by
  semantic hash, namespaces them and links a declared output port to a declared input port;
- `mantra compose`, which flattens the document into an ordinary self-contained
  `mantra.model-package/v1alpha5` package with one `generic_ode` component, plus a provenance record,
  `mantra.composition-record/v1alpha1`.

Every existing algorithm then runs on the flattened package unchanged: simulation, `LaplaceContinuous`
and its exact derivatives, information, every fitter, geometry and the adapters. The package
compiler's own rejection of several structural components stays.

Sequential use is an **analysis artifact**, `mantra.composition-stage/v1alpha1`, never a change to
either child model.

## What connects two models *(planned, stage S2/S4)*

## What processing is allowed *(planned, stage S5)*

## How the solver's step size sees an analytical PK child *(planned, stages S3/S6)*

## How derivatives and the likelihood see the coupling *(planned, stage S4)*

## Feedback, transitivity and longer chains *(planned, stage S5)*

## A frozen or simulation-only child: sequential modes *(planned, stage S7)*

## Random effects of composed children: block-diagonal Omega

Each child brings its own random effects and their covariance. MANTRA executes one subject-level
block, and before issue #34 a fit estimated every covariance of that block. Merging two children's
blocks would therefore have estimated covariances between, say, a PK clearance effect and a PD
potency effect, which neither child declared. A fit of the composite would then mean something
different from fitting the children one after the other.

A block declares `structure: {"kind": "block_diagonal", "blocks": [...]}`
([`model-ir.md`](model-ir.md)). Its cross-group covariances are structural zeros. They are not
coordinates of the chart, the metric or the trust region, a fit writes them back as exactly `0.0`,
and an uncertainty report lists them as `fixed_zero` without a standard error. `mantra compose`
gives the flattened package one group per child's block. A composition that wants PK-PD correlation
declares a joint block, which merges those children's groups.

The evidence is section 1 of [`validation/model_composition/`](../validation/model_composition/):
- **The optimum.** Two disconnected subsystems fitted as one model with a block-diagonal Omega
  reach the optimum of the two separate fits under every production optimizer.
- **The control.** The same model without the structure estimates correlations the data do not
  have.

## Evidence

See [`validation/model_composition/`](../validation/model_composition/).
