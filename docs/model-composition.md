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

## Random effects of composed children: block-diagonal Omega *(planned, stage S1)*

## Evidence

See [`validation/model_composition/`](../validation/model_composition/).
