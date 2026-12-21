# Spike E1: index-1 semi-explicit DAEs (#22)

Research spike. It changes no production code. The question is whether MANTRA can run and
differentiate

$$x' = f(x, z, p), \qquad 0 = g(x, z, p), \qquad g_z \text{ nonsingular},$$

and by which of two routes:

- **(a) nested elimination.** Newton on the values gives $z(x, p)$. `CHORD_STEPS` (5) chord passes
  with the root's own $g_z^{-1}$ then carry it on MANTRA's carrier (`ForwardValue`,
  `SecondOrderDual`), as `equilibrium_forward` does. The integrator sees only the ODE
  $x' = f(x, z(x, p), p)$, and any diffsol method can step it.
- **(b) diffsol mass matrix.** The integrator sees $M y' = F(y)$ with
  $M = \mathrm{diag}(I_{n_x}, 0_{n_z})$, under BDF or ESDIRK34, plus diffsol's own consistent
  initialization and its forward sensitivities.

The evidence is in three places:

- `crates/mantra-engine/examples/differential_dae_spike.rs` (release build, 1 min 54 s for the full
  run);
- the oracle `crates/mantra-reference/src/dae.rs`;
- the report `validation/differential_classes/reports/dae.json` (schema
  `mantra.differential-class-spike/v1alpha1`, 396 runs).

The SBML classification is `validation/differential_classes/reports/dae_sbml_algebraic.json`, written
by `validation/differential_classes/scripts/classify_sbml_algebraic.py`.

## Problems and references

| problem | system | reference |
| --- | --- | --- |
| `linear` | $x' = -a x + b z$, $0 = e z - c x - d$ | closed form with exact gradient and Hessian (`dae::linear_closed_form`, forward jets of second order, checked against a hand-written gradient) |
| `robertson` | log-rate Robertson, $x = (y_1, y_2)$, $z = y_3 = 1 - y_1 - y_2$, to $t = 4 \times 10^5$ | Radau IIA order 5 on a graded mesh with Richardson mesh halving (estimated error $4.2 \times 10^{-13}$); derivatives by central differences of that solver at $h$ and $2h$ |
| `tmdd_quasi_equilibrium` | quasi-equilibrium TMDD: $x = (C_{tot}, R_{tot})$, $z = C$ from $0 = C^2 + (R_{tot} + K_D - C_{tot}) C - K_D C_{tot}$ | the same oracle (estimated error $2.1 \times 10^{-12}$) |
| `near_singular` | `linear` with $e \in \{1, 10^{-2}, \dots, 10^{-12}, 0\}$ | closed form |
| `fold` | $x' = 1$, $0 = z^3 - 3z + x$, $x_0 = -1.9$, upper branch; $g_z = 3z^2 - 3$ vanishes at $t = 3.9$ | closed form of the upper branch |

The oracle has its own algorithms: Radau IIA, Gaussian elimination, Newton with difference
Jacobians and its own jets. It shares no code with either route. Its unit tests pass:
`cargo test -p mantra-reference --lib dae`.

The resolution of each reference sets a floor under the error that can be measured, so read it
alongside the errors below. The largest change between the central differences at $h$ and $2h$
is:

- gradients: $1.9 \times 10^{-9}$ (Robertson), $1.2 \times 10^{-8}$ (TMDD);
- Hessians: $1.4 \times 10^{-6}$ (Robertson), $2.7 \times 10^{-6}$ (TMDD).

**Error measures.** A value error is $|y - y_{ref}| / (|y_{ref}| + \text{scale})$, which is the
solver's own measure, since $\text{atol} = \text{rtol} \cdot \text{scale}$. A derivative error is
the largest deviation divided by the largest reference entry of that state.

## Measurements

### Accuracy at rtol $10^{-8}$, consistent start, sensitivities in the error test

The orders are o0 (values), o1 (forward sensitivities) and o2 (augmented second-order jets with a
central-difference Newton matrix). Steps are diffsol's step count (`solver_statistics.steps` in the
report, not its `steps` field). Wall time is the minimum of the repeats, for the build, the solve
and the elimination at the outputs.

| problem | route | method | order | value err | grad err | Hessian err | steps | Newton/step | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | a | bdf | o1 | 4.0e-9 | 2.7e-8 | | 187 | 6.4 | 2.2 ms |
| linear | b | bdf | o1 | 2.5e-9 | 1.5e-8 | | 227 | 6.8 | 0.7 ms |
| linear | a | tsit45 | o1 | 4.2e-10 | 2.2e-9 | | 53 | 0 | 3.4 ms |
| linear | b | tsit45 | | refused at setup | | | | | |
| linear | a | bdf | o2 | 4.7e-9 | 2.1e-8 | 5.7e-8 | 223 | 1.1 | 1.2 ms |
| linear | b | bdf | o2 | 2.8e-9 | 2.0e-8 | 6.3e-8 | 228 | 1.2 | 0.9 ms |
| robertson | a | bdf | o1 | 2.7e-8 | 2.3e-8 | | 1987 | 6.2 | 21.8 ms |
| robertson | b | bdf | o1 | 6.2e-8 | 6.0e-8 | | 1945 | 6.3 | 6.6 ms |
| robertson | a | esdirk34 | o0, o1 | failed: nonlinear-solver failures at $t \approx 1.7$ to $3.2$ | | | | | |
| robertson | b | esdirk34 | o1 | 3.0e-9 | 1.7e-9 | | 45306 | 20.5 | 403 ms |
| robertson | a | tsit45 | o0, o1 | failed: 200000-step budget spent at $t \approx 179$ (stiff) | | | | | |
| robertson | a | bdf | o2 | 3.3e-8 | 2.5e-8 | 4.9e-7 | 1043 | 1.9 | 6.6 ms |
| robertson | b | bdf | o2 | 6.9e-8 | 7.1e-8 | 5.0e-7 | 1022 | 2.0 | 3.5 ms |
| tmdd | a | bdf | o1 | 8.1e-8 | 1.4e-8 | | 575 | 4.3 | 5.0 ms |
| tmdd | b | bdf | o1 | 3.3e-8 | 1.7e-8 | | 1077 | 6.2 | 3.8 ms |
| tmdd | a | tsit45 | o1 | 1.8e-9 | 4.1e-9 | | 201 | 0 | 9.8 ms |
| tmdd | a | bdf | o2 | 8.3e-8 | 4.7e-9 | 9.1e-7 | 617 | 1.1 | 2.9 ms |
| tmdd | b | bdf | o2 | 1.8e-8 | 3.4e-9 | 9.1e-7 | 829 | 1.6 | 2.7 ms |

The second-order Hessian errors on Robertson and TMDD lie below the references' own Hessian
resolution ($1.4 \times 10^{-6}$ and $2.7 \times 10^{-6}$), so they show agreement only to that
resolution. On the linear closed form, where the reference is exact, the Hessian error falls with
the tolerance: route (a) BDF gives $8.6 \times 10^{-5}$, $1.5 \times 10^{-6}$, $5.0 \times 10^{-8}$
and $1.8 \times 10^{-9}$ at rtol $10^{-4}$ to $10^{-10}$. At rtol $10^{-10}$ the gradient errors are:

| problem | route (a) BDF | route (b) BDF |
| --- | --- | --- |
| linear | 2.2e-10 | 4.9e-10 |
| Robertson | 1.3e-9 | 1.3e-9 |
| TMDD | 4.1e-9 | 3.9e-9 |

All of these sit at or below the reference's gradient resolution.

### How often each route solved

The counts below are solved runs out of all tolerances, orders and sensitivity controls. Route (b)
under tsit45 is left out because it is refused at setup by design. Route (b) is shown from the
inconsistent guess, then from the consistent start.

| problem | route (a) bdf | route (a) esdirk34 | route (a) tsit45 | route (b) bdf | route (b) esdirk34 |
| --- | --- | --- | --- | --- | --- |
| linear | 20/20 | 12/12 | 12/12 | 24/24, 24/24 | 16/16, 16/16 |
| Robertson | 16/20 | 0/12 | 0/12 | 20/24, 20/24 | 7/16, 7/16 |
| TMDD | 20/20 | 12/12 | 12/12 | 7/24, 18/24 | 8/16, 14/16 |

The four failures of BDF on Robertson, for both routes, are second-order runs with a
**block-diagonal** Newton matrix. This is the Newton matrix that ignores the coupling of the
second-order blocks. Every one of them failed with "maximum number of nonlinear solver failures" at
$t \approx 6$ to $17$. A Newton matrix built from central differences of the whole augmented
right-hand side solved every tolerance.

The ESDIRK34 failures on Robertson under route (a) are not elimination errors. There $g$ is affine
with $g_z = 1$, so $z$ is exact, and the stiff reduced ODE is what defeats diffsol's ESDIRK34.

On TMDD, route (b) fails in three ways:

- From the inconsistent guess $C = 0$, diffsol's initial-condition Newton does not converge at
  rtol $\le 10^{-8}$ ("Initial condition solver did not converge"). From the exact consistent start
  it proceeds.
- With every sensitivity in the error test, BDF stops with "Step size is too small" at
  $t \approx 16.4$ (rtol $10^{-6}$), from either start.
- Its second order with the block-diagonal matrix fails at every tolerance.

### Sensitivity error control: three settings

| setting | meaning |
| --- | --- |
| `included` | every sensitivity is in the step-size test. This is MANTRA's default `SensitivityErrorControl::Included`. |
| `excluded` | no sensitivity is in the test (`Excluded`). |
| `differential_only` | route (b) only: the algebraic sensitivities are given $\text{atol} = 10^{10}$. This is IDA's `suppressalg` applied to sensitivities. MANTRA has no such setting. |

Under route (a), `excluded` costs accuracy in the derivatives. On TMDD the gradient error rises
from $4 \times 10^{-9}$ to $2.4 \times 10^{-6}$ at rtol $10^{-10}$, so `included` stays the right
default. Under route (b), `differential_only` never lost a run that `included` solved. It rescued five that
`included` lost:

- TMDD BDF at $10^{-6}$, from both starts;
- TMDD ESDIRK34 at $10^{-10}$;
- near-singular $e = 10^{-4}$;
- the fold up to $t = 3.899999$ (both below).

### Cost

Route (a) at o0 costs about $1 + $ one Newton iteration per right-hand side:

- Newton iterations per root: 1.04 on Robertson, 2.9 on TMDD (most at most 5 to 7).
- Evaluations of $g$ per right-hand side: 3 to 5.

At o1 its wall time is 1.3 to 3.3 times route (b)'s. In this harness the sensitivity closure reruns
the chord passes on a carrier for every Jacobian-vector product. This gives 43 $g$ evaluations per
right-hand side on Robertson. A production elimination would factor $g_z$ once per state and reuse
it for $J$, $f_p$ and the products. That cost belongs to the harness, not to the route.

Route (b) at o1 pays in other ways:

- in Newton iterations per step: 17 to 25 for ESDIRK34, against 6 to 7 for BDF;
- in step counts when the algebraic sensitivities are in the error test (Robertson ESDIRK34:
  45306 steps).

### Near-singular $g_z$

This is `linear` with $e \to 0$, at rtol $10^{-8}$ under BDF with sensitivities. The relative
$g_z$ pivot is $1 / (\lVert g_z^{-1} \rVert_1 \lVert [g_x\ g_z] \rVert_1)$: about $1.25 e$ here.

| $e$ | route (a) included | route (a) excluded | route (b) included | route (b) differential_only |
| --- | --- | --- | --- | --- |
| 1 | grad 2.7e-8 | 2.2e-5 | 1.5e-8 | 4.0e-8 |
| 1e-2 | 2.6e-8 | 5.7e-8 | 2.6e-10 | 7.0e-9 |
| 1e-4 | 9.9e-9 | 2.8e-7 | step too small at $t = 0$ | 9.7e-10 |
| 1e-6 | 2.0e-5 | 6.9e-4 | step too small at $t = 0$ | step too small at $t = 0$ |
| 1e-8 | step too small at $t = 0$ | 0.90 (values to 2.6e-7) | step too small at $t = 0$ | step too small at $t = 0$ |
| 0 | nonlinear-solver failures at $t = 0$ | same | LU failed at setup | |

Both routes degrade together as the pivot falls. Route (a) keeps first-order accuracy one to two
decades further than route (b) with every sensitivity in the error test.

At pivot $10^{-8}$ with `excluded`, route (a) returned values accurate to $2.6 \times 10^{-7}$ but
a gradient that was 90% wrong. That gradient came back without any error. A production slice
therefore needs a pivot floor that refuses by name, rather than relying on the integrator to fail.

### Fold: the silent branch jump

This is BDF at rtol $10^{-8}$. The upper branch exists until $t = 3.9$.

| t | exact $z$ | route (a) $z$ | route (a) $dz/dr$ | relative pivot | largest root jump | route (b) BDF, consistent start, differential_only |
| --- | --- | --- | --- | --- | --- | --- |
| 3.8 | 1.17740 | 1.17740 | -3.3 | 1.0 | 0.08 | 1.17740 |
| 3.899 | 1.01820 | 1.01820 | -35 | 0.11 | 0.12 | 1.01820 |
| 3.899999 | 1.000577 | 1.000577 (error 1.4e-13) | -1100 | 3.5e-3 | 0.13 | 1.000577 (error 1.6e-7) |
| 3.95 | none on the upper branch | **-2.0055, reported solved** | -0.44 | 1.0 | **1.44** | refused: nonlinear-solver failures at $t = 3.8999999991$ |

Up to the fold, route (a) is as accurate as its tolerance. Past it, route (a) under BDF silently
moves to the lower branch and reports `solved`. tsit45 under route (a) fails with "g is not finite".
Route (b) refuses at the fold when it reaches it. With every sensitivity in the error test, it
refuses early, at $t \approx 3.1$ to $3.4$.

Neither cheap counter catches the jump reliably:

- The smallest pivot over the run past the fold is 1.0, because no evaluation landed near the fold.
- The root's jump (1.44) does not separate it either. The near-singular run at $e = 10^{-8}$
  reaches 2.13, and the TMDD runs under ESDIRK34 reach 1.28, all reported solved.

A production slice therefore needs a **branch-continuity test**. A root is accepted only when
Newton from the predictor $z_{prev} + \frac{dz}{dx}(x - x_{prev})$ contracts from its first
iteration (for example, the second step is at most half the first). Otherwise the stepper rejects
the step, and a step shrinking toward a singular $g_z$ is refused by name.

## diffsol 0.16.2 API evidence

Paths are under `diffsol-0.16.2/src/`.

- **A mass matrix is accepted by BDF and SDIRK/ESDIRK and refused by explicit Runge-Kutta.**
  - `ode_solver/runge_kutta.rs:231-239`: `check_explicit_rk` returns `MassMatrixNotSupported` when
    `problem.eqn.mass().is_some()`. diffsol's own test `explicit_rk_rejects_mass_matrices` is at
    line 1398. The message is in `error.rs:47-48`.
  - `ode_solver/problem.rs:1193-1200`: `tsit45` goes through that check. The spike observed it at
    setup: "Mass matrix not supported for this solver".
  - `ode_solver/problem.rs:649-655` (`bdf`) and `1052-1059` (the `esdirk34` entries of the SDIRK
    macro) build their states through `bdf_state` and `rk_state_and_consistent`
    (`problem.rs:597-611`, `326`, `852`).
  - `ode_solver/sdirk.rs:474-478`: the mass enters the SDIRK error norm.
  - `ode_solver/builder.rs:608`: `OdeBuilder::mass`, with the closure computing
    $y = M v + \beta y$.
- **Consistent initialization.**
  - `ode_solver/state.rs:84-162`: `set_consistent`. It takes the algebraic indices from the zero
    diagonal of the mass at $t_0$ (`partition_indices_by_zero_diagonal`), solves $g = 0$ for them
    by Newton, and sets their $y'$ to zero.
  - `state.rs:167-238`: `set_consistent_augmented`, the same for the sensitivities.
  - `state.rs:969-995`: `new_and_consistent`.
  - `state.rs:1032` onward: `new_with_sensitivities_and_consistent`.
  - `problem.rs:15-41`: the Newton is bounded at 10 iterations, 10 line-search iterations and 4
    linear-solver setups. That bound is why it fails on TMDD from $C = 0$ at tight tolerances.
- **Forward sensitivities only for $M_p = 0$.**
  - `ode_equations/sens_equations.rs:74`: "Right-hand side of the sensitivity equations is (we
    assume M_p = 0)", that is, $M \dot s = J s + f_p$.
  - `sens_equations.rs:194`: the same assumption for the adjoint equations, and again at lines 397,
    440 and 489.
  - A constant 0/1 mass meets this assumption. A parameter-dependent mass would not.
- **Sensitivity error control.**
  - `ode_solver/builder.rs:1466`: `sens_atol`, which takes a vector per state. The spike's
    `differential_only` setting relies on this.
  - `builder.rs:1501`: `turn_off_sensitivities_error_control`.
- diffsol's own DAE test model: `ode_equations/test_models/exponential_decay_with_algebraic.rs`.

## SBML algebraicRule cases (SBML test suite 3.5.0)

The classes are defined in `dae_sbml_algebraic.json` under `definitions`.

| subset | conservation law | index-1 semi-explicit (nonlinear) | higher index | other |
| --- | --- | --- | --- | --- |
| all 125 cases with an `algebraicRule` | 104 | 0 | 0 | 21 |
| the 97 the suite tags "algebraic rule" | 83 | 0 | 0 | 14 |
| the 86 with no other blocking tag | 74 | 0 | 0 | 12 |

- **Conservation law (104).** Every rule matches a distinct variable and is affine with constant
  coefficients, so $g_z$ is constant. Of these, 76 link a variable to a state and 28 fix a variable
  to constants. The cases are 00039-00040, 00182, 00184, 00531-00538, 00543, 00546, 00549-00576,
  00613-00615, 00628-00630, 00658-00666, 00673-00675, 00687, 00695-00696, 00705, 00760-00762,
  00777-00780, 00844, 00876, 00983, 00993, 01044, 01054, 01083-01086, 01108, 01292, 01479, 01484,
  01499-01503, 01567, 01575-01579, 01589, 01787-01790 and 01792-01794.
- **Other (21):**
  - a compartment or stoichiometry as the algebraic variable (11): 00539-00542, 00544-00545,
    00547-00548, 01785-01786, 01791;
  - the comp package (7): 01142, 01174, 01350, 01359, 01368, 01377, 01386;
  - `rateOf` (2): 01482-01483;
  - a rule with no math (1): 01244.
- $g_z$ at the declared values is nonsingular in all 115 cases where it applies.
- The suite holds **no** nonlinear index-1 rule and **no** higher-index rule. All of SBML's
  algebraic rules that can be read are affine conservation laws, and route (a) solves them in one
  Newton iteration.

## Verdict: go, by route (a) nested elimination, with named refusals

Route (a) is the recommended route.

- It solved every problem under BDF at every tolerance and at orders 0, 1 and 2. The exceptions are
  second order with a block-diagonal Newton matrix on Robertson, which fails under both routes.
- It is the only route that runs under the explicit methods (tsit45), and under every method
  MANTRA's `generic_ode` already drives.
- It reuses the carrier machinery of `equilibrium_forward` unchanged. It solves down to a $g_z$
  pivot of $10^{-6}$ (gradient error $2 \times 10^{-5}$ there, $10^{-8}$ at a pivot of
  $10^{-4}$).
- It needs no consistent initialization by the integrator: its start is a Newton root on values.

Route (b) is not recommended as the production path.

- tsit45 refuses it.
- diffsol's consistent initialization fails from an inconsistent guess at tight tolerances (TMDD).
- It needs an algebraic-sensitivity error setting that MANTRA does not have, and fails earlier as
  the pivot falls.
- Its one advantage is real: at a fold it **refuses** where route (a) silently changes branch. That
  advantage has to be designed into route (a) (the branch-continuity test above) before route (a)
  ships.

### Derivative orders

| route | o0 | o1 | o2 |
| --- | --- | --- | --- |
| (a) | yes | yes: forward sensitivities of the reduced ODE, with $z_p$ by chord passes | yes: augmented jets. Robertson needs the coupled Newton matrix; a block-diagonal one fails under both routes. |
| (b) | yes | yes, with $M_p = 0$ only | yes on BDF, with the same Newton-matrix caveat; not from an inconsistent start on TMDD |

### Typed refusals a production slice needs

- **Higher index.** A structural matching (as the SBML classifier does) leaves a constraint without
  an algebraic variable. The compiler refuses this by name.
- **Structurally singular $g_z$.** The sparsity pattern of $g_z$ has no perfect matching. Refused at
  compile time.
- **Numerically singular $g_z$.** The relative pivot falls below a declared floor. Refused at run
  time, by name, with the state and time. It is never left to the integrator, because of the
  near-singular row above where the gradient came back 90% wrong.
- **Inconsistent start.** The model's declared $z_0$ is not a root. The masked entry solves for it;
  a start where Newton fails is refused by name, never projected silently.
- **Branch change.** The root is not reached by contraction from the predictor. The step is
  rejected; repeated rejection toward a vanishing pivot is refused as a fold.
- **Paths this slice does not reach, refused by name until shown:**
  - the checkpointed adjoint (`--ode-gradient`);
  - kernel programs and lanes;
  - closed-form and matrix-exponential backends (no algebraic part);
  - occasions and resets of $x$ that would need a fresh consistent $z$;
  - model-triggered events whose condition reads $z$.

### Memory and runtime bounds

- **Route (a) per right-hand side:**
  - one Newton solve on $n_z$ unknowns (dense LU, $O(n_z^3)$);
  - `CHORD_STEPS` = 5 chord passes on a carrier of width $d$ ($O(5 \cdot n_z (n_z + d))$);
  - storage of a warm start of $n_z$ and one $n_z \times n_z$ factor.
- **Integrator state:** the integrator carries only $n_x$ states (and $n_x \cdot n_p$
  sensitivities). Route (b) carries $n_x + n_z$ and $(n_x + n_z) n_p$.
- **Second order:** the augmented state is $n_x (1 + n_p + n_p (n_p + 1) / 2)$.
- **Measured:** every run of the spike takes under 1 s except the stiff budget exhaustions (tsit45
  on Robertson, 9.1 s at o1) and route (b) ESDIRK34 at $10^{-10}$. The full sweep of 396 runs takes
  1 min 54 s in release.

### Proposed production slice

1. **Grammar.** `generic_ode.algebraic`: a list of algebraic variables, each with a constraint
   expression $0 = g_i(x, z, p, t)$ and an optional declared guess. It is typed like the existing
   ODE expressions, never as text.
2. **Compile.**
   - a structural matching of constraints to algebraic variables;
   - refusal of higher-index or structurally singular systems by name;
   - a notice that names the reduced ODE the backend will step.
3. **Engine.** Route (a) inside the `generic_ode` right-hand side:
   - Newton on values from the warm start;
   - the chord passes reusing `mantra_model::equilibrium` (`CHORD_STEPS`);
   - $g_z$ factored once per state and reused for $J$, $f_p$ and the products;
   - the pivot floor and the branch-continuity test as typed failures that stay in the
     denominators.
4. **Consistent start.** A masked entry in `crates/mantra-model/src/equilibrium.rs`. It solves the
   algebraic components alone at $t_0$, with the differential ones held, and certifies the root as
   the existing equilibration does.
5. **SBML.** `algebraicRule` maps to `generic_ode.algebraic` in place of the refusal at
   `crates/mantra-exchange/src/sbml.rs:641`. This covers the 104 conservation-law cases; the 21
   others keep refusals by name.

### Decisions for the owner

1. The form of the branch-continuity test: contraction from the predictor, a bounded root jump, or
   both. It also needs a step-rejection versus refusal policy at a fold.
2. Second order on stiff DAEs needs the coupled Newton matrix of the augmented system, because the
   block-diagonal one fails on Robertson under both routes. The same may hold for stiff ODEs under
   the production second-order path, which this spike did not test.
3. Whether to keep route (b) as a declared alternative, which would need an algebraic-sensitivity
   error setting, or drop it.
4. The default pivot floor, and whether it is a declared runtime policy.
