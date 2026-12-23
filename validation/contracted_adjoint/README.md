# A contracted adjoint for the `LaplaceContinuous` gradient of a neural ODE

**Question (issue #455).** The gradient of the Laplace log-determinant needs third derivatives of the
ODE solution, but only contracted with weights that are fixed at the conditional mode. Does one
forward solve carrying the contracted sensitivities and one backward solve beat the existing routes
where there are many structural parameters and few random effects, which is a neural ODE?

**Protocol.** [`protocol.json`](protocol.json) was committed before any of the code or any
measurement. It fixes the covered models, the accuracy criteria, the workload, how time and memory
are measured, and the go rule: at least twice as fast as the fastest existing route in every cell
with 100 or more weights and two or more random effects, the same gradient, and no more memory.
Anything else is a no-go.

## Decision

<!-- decision:start -->
<!-- decision:end -->

## Cost by weights and random effects

![One population gradient's time against the number of network weights, by route](assets/contracted-adjoint.svg)

The workload is `fixtures/neural_hybrid_ode.model.json` with its network replaced by one of 41, 125 or
394 weights, eight subjects, and one, two or four correlated random effects. Every route starts from
the same converged conditional modes, as a fit's gradient call does.

- **time ratio**: the faster contracted stepper over the fastest existing route, formed within each
  round of alternating calls; the median decides.
- **processor-time ratio** and **ratio from cold modes** decide nothing. The first counts processor
  seconds, which another program taking the machine changes less. The second includes the mode
  searches, which are the same code on every route.
- **ratio, no compiled programs** is the algorithms alone. The `mantra` binary compiles the existing
  routes' right-hand side to machine code, and the decision is taken against that. The contracted
  pass has no compiled form.
- **memory ratio**: peak resident sets of processes that run one route each. It includes what
  compiling the existing routes' programs takes; the column beside it leaves that out.

<!-- times:start -->
<!-- times:end -->

`--joint-pass factored` refuses a plan whose dynamics hold a network, so it is no comparator here. The
direct route is run at 41 weights only, because its carrier grows with the square of the weights.

## What each route integrates

An entry is one number per compartment. A walk is one evaluation of the right-hand side's tape on
those entries. The contracted route takes the same accepted steps as network-forward on the same
stepper, because both decide steps on the state's value alone.

<!-- counts:start -->
<!-- counts:end -->

## Agreement as the solver's tolerance tightens

The contracted gradient differentiates the steps of its own stepper. Against `network_forward` on the
same stepper it is the same gradient to rounding (criterion A1). Against `rodas4_jet`, another
discretization, the difference must vanish with the solver's tolerance. Each entry is the largest
difference over the gradient's largest entry, at 41 weights and two random effects.

<!-- accuracy:start -->
<!-- accuracy:end -->

The other accuracy criteria are tests in
`crates/mantra-information/tests/contracted_adjoint_gradient.rs`: a closed-form oracle whose modes are
solved again from the prior mean at every difference (A3), the direct, log-determinant and
mode-correction terms each against the existing route's (A4), and equal bytes at 1, 2 and 8 threads
(A5).

## Limits

- The preprint that proposed the method (doi 10.64898/2026.12.17.774778) could not be fetched and was
  not read. The identities were derived here.
- One model family, two compartments and eight subjects. Nothing is claimed for stiff systems, where
  the two explicit steppers this route needs are a poor choice.
- Curvature is not covered: a trust region still reads the forward closure.

## Reproduce

```sh
just on-demand contracted-adjoint
```
