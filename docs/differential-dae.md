# Index-one algebraic variables in a `generic_ode` (issue #22, slice 1)

A `generic_ode` component may declare **algebraic variables**: a semi-explicit DAE of index one,

$$x' = f(x, z, p), \qquad 0 = g(x, z, p), \qquad g_z \text{ nonsingular}.$$

The states $x$ are the component's compartments. The algebraic variables $z$ are listed under
`algebraic`, each with one constraint $0 = g_i$. The slice runs the system by **nested
elimination**: wherever the right-hand side is evaluated, $z$ is solved from the constraints, and
the integrator sees only the reduced ODE $x' = f(x, z(x, p), p)$. Every integrator and every
derivative order then runs unchanged. The owner chose this route in the spike's decision gate
(`validation/differential_classes/notes/dae.md`). diffsol's mass-matrix route is not kept: it
refuses `tsit45`, fails consistent initialization on TMDD, and assumes a mass that does not
depend on the parameters.

## Grammar

```json
{
  "kind": "generic_ode", "id": "PK", "compartments": ["A"],
  "derivatives": [{"op": "multiply", "args": [
      {"op": "negate", "arg": {"op": "individual", "id": "K_i"}},
      {"op": "state", "id": "C"}]}],
  "algebraic": [{
    "id": "C", "unit": {"symbol": "mg"}, "guess": 0.0,
    "constraint": {"op": "subtract",
      "left": {"op": "multiply", "args": [{"op": "constant", "value": 4.0}, {"op": "state", "id": "C"}]},
      "right": {"op": "state", "id": "A"}}
  }],
  "dosing": {"mode": "direct", "dose_compartment": "A"}
}
```

- `id`: a name no compartment or other declaration holds; one a compartment or a parameter
  holds is refused by name before the unit check. It is read by `state` leaves in the
  derivatives, in the constraints, in definitions and in interface outputs. An endpoint reads an
  algebraic variable through an output; `prediction.compartment` names compartments only.
- `unit`: optional. Where it is given, the unit check infers each constraint's unit.
- `constraint`: an expression whose root is the variable. It may read the states, every
  algebraic variable, individual parameters and definitions. It may not read the event time:
  not by `time` or a clock operation (`time_since`, `phase` and the rest), and not through an
  individual parameter that reads one.
- `guess`: optional (default 0). It is where the consistent start's Newton begins, and nothing
  else. It is not a declared initial value: the start is the constraints' root.

The list is optional and is omitted when empty, so every package without it serializes as
before.

## Compilation

- **Structural index one.** The compiler matches each constraint to one variable it reads
  (Kuhn's augmenting paths over the structural pattern of $g_z$; reads through definitions
  count). A system with no complete matching is structurally singular, or of index higher than
  one, and is refused by name. The matching is reported by `inspect-model` (`algebraic`).
- **The tape.** The right-hand-side tape gains one output per constraint after the
  derivatives. The elimination evaluates the constraints on the same tape as the derivatives.
- **Refused at compile, by name**: transit dosing, processed values, model-triggered events and
  their registers, hidden Markov chains, random effects at a level other than the subject
  (occasions, groups, `iov_lumped`), dose inputs, a state start by `equilibrate`, a constraint
  that reads `time`, and a composition child that declares algebraic variables. A plan with
  algebraic variables is never proved affine. It has no affine split, and `--generic-ode-backend
  affine_split` is refused by name.

## Execution

**Value.** On values, $z$ is Newton's root of $g(x, \cdot, p)$, with $g_z$ factored by MANTRA's
own LU with partial pivoting.

**Derivatives.** $z$'s derivatives on the caller's carrier (`ForwardValue`, `SecondOrderDual`,
the higher-order duals) come from `CHORD_STEPS` (5) chord iterations
$z \leftarrow z - g_z^{-1} g(x, z, p)$, with the root's own inverse, as `equilibrium_forward`
does. Each iteration doubles the number of correct derivative orders, so five iterations are
exact through order 4. The second-order integrators keep their coupled Newton matrices: the
spike found that a block-diagonal Newton matrix fails on Robertson.

**Consistent start.** At a solve's first evaluation the states are held. Damped Newton
(backtracking on the residual over each row's scale at the guess) starts from the declared
guesses. A start with no root is refused by name ("the algebraic variables' consistent start was
refused") for the whole solve.

**Branch continuity (the fold rule).** After the start, each root is tracked from a predictor:

- under a driver that reports the steps it accepts (`DomainRollback`, which every diffsol drive
  uses), the root at the **last accepted solution**;
- otherwise, the last root found.

The root is followed along the straight path from the predictor's inputs (states, parameters,
random effects) to the new ones, in pieces halved as needed (at most 512, none finer than
$2^{-20}$ of the path). On each piece Newton must **contract**: every step is at most half the
one before it, until rounding. The root may move from the piece's predictor by at most twice
Newton's first step. A failure returns a non-finite rate. The stepper then **rejects the step**
and shrinks it: a solve with algebraic variables checks every accepted solution from its start
(`DomainRollback` in verified mode) and restarts a refused one from the last accepted solution
with 0.3 times the step. A stepper failure that follows an elimination failure (a rejected trial
whose non-finite rates or Jacobian the stepper could not recover from) is handled the same way.
The retry starts from the last accepted solution with the step shrunk by 0.3 each time, and the
stepper's Jacobian is rebuilt there as at a checkpoint. Only when the step cannot shrink further
is the solve refused, by name, with the last reason the elimination gave.

A root on another branch is never reported. Past the fold of $z^3 - 3z + x$, every integrator
refuses rather than continue on the lower branch (tests below). Most refuse at the fold
($t \approx 3.9$). `esdirk34` refuses earlier, at $t = 3.28$, when it is asked for an output past
the fold. That run tracks the branch correctly up to $t = 3.899$. The early refusal comes after a
trial step lands past the fold: diffsol's SDIRK then never takes another accepted step, even with
the Jacobian rebuilt. It is a refusal by name, never a wrong answer.

**Pivot floor (declared runtime policy).** At every root, each pivot of $g_z$'s LU is measured
against the largest entry of its row of $[g_x\ g_z]$. The measure is free of the constraint's own
unit, as `mantra_model::cholesky` tests each pivot against its own diagonal. Below
`GenericOdeTolerances::algebraic_pivot_floor` (CLI `--algebraic-pivot-floor`, default
$10^{-6}$, recorded with the run's policy, serialized only when it differs from the default):

- at the consistent start the solve is refused by name;
- at a trial point the step is rejected, and the solve is refused by name only at the step
  floor.

The spike's case $e = 10^{-8}$ has a relative pivot of $1.25 \times 10^{-8}$, at which the
gradient was 90% wrong with no error. The default floor refuses it.

## What runs, and what is refused by name

| path | status |
| --- | --- |
| `bdf`, `tsit45`, `esdirk34`, `rodas4`, `auto` at value, first and second order | runs |
| `tsit45_jet`, `vern7_jet`, `rodas4_jet` (value, first, second) | runs |
| `rodas4_static_bdf` (issue #483) | refused by name |
| third and fourth order (`simulate_subject_with_joint_higher_order_sensitivities`) | runs |
| directional (matrix-free) sensitivities | runs |
| population evaluation, thread counts 1/2/8 | runs, same bits |
| checkpointed adjoint (`--ode-gradient adjoint`) | refused by name |
| `--generic-ode-backend affine_split`; matrix exponential (never proved affine) | refused by name |
| slice, fixed-width and kernel-program walks; lane walks; recorded tapes (`mantra-kernel-jit`) | refused by name, or they fall back to the map walk |
| `equilibrate` state start; model events; processed values; transit dosing; HMM; occasions and groups; dose inputs | refused at compile |
| a composition child with algebraic variables | refused by name |

## SBML

An SBML `algebraicRule` is read as a constraint. Each non-constant species or parameter that no
reaction, rate rule or assignment rule sets, and that an algebraic rule reads, is an algebraic
variable. Its declared initial value is only the Newton guess. A model whose rules do not
determine exactly as many symbols as there are rules is refused by name, and so is one whose
system is not of index one. The certificate records each rule as an `EquivalentRewrite`. Affine
conservation laws, 104 of the SBML test suite's 125 algebraic-rule cases
(`validation/differential_classes/reports/dae_sbml_algebraic.json`), are the class this slice
targets; `validation/sbml_exchange/` is the suite study. SBML export writes each algebraic
variable back as a non-constant parameter with an `algebraicRule` (`docs/exchange.md`).

The consistent start's Newton stops on a step measured against the iterate, not the guess: from a
guess of zero the guess's weight is the absolute scale `1e-10`, and suite cases 00534 and 00570
were refused at a root already found to rounding, which no further step could improve.

## Evidence

`crates/mantra-engine/tests/dae_index1.rs` compares against the spike's independent oracles in
`mantra-reference::dae`:

- the linear closed form, with exact gradient and Hessian;
- Robertson and quasi-equilibrium TMDD, against the Radau IIA reference differentiated by central
  differences on its own mesh.

The test also covers:

- the fold: branch kept up to $t = 3.899$, refusal past $t = 3.9$ under six integrators;
- the pivot floor: refusal at $e = 10^{-8}$, at every order;
- an inconsistent start with no root;
- the higher orders and the directional derivatives;
- thread invariance.

`crates/mantra-exchange/tests/sbml_import.rs` imports an affine conservation law and checks it
against its closed form, in amount and in concentration.
