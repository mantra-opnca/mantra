# Differential-equation classes beyond the ODE (#22)

Four research spikes asked whether MANTRA can run, differentiate and score four classes of model
that its `generic_ode` component cannot express today:

- index-1 semi-explicit DAEs;
- a 1D reaction-diffusion PDE;
- delay differential equations with constant lags;
- Ito SDEs with affine drift and constant diffusion.

Each spike checks its method against an independent oracle in `mantra-reference`. That oracle
shares contracts with the method, never the algorithm. No production code was changed by the
spikes. The capability matrix that carries their conclusions into production is
[`docs/differential-equation-classes.md`](../../docs/differential-equation-classes.md). It records
what each class supports, what is refused, and the owner's rulings of 2026-12-21. Every track went
to a first production slice. NONMEM comparators were not run, by owner decision.

<!-- headline:start -->
| track | method under test | headline |
|---|---|---|
| DAE (index 1) | route (a), nested elimination | route (a) BDF solved 56 of 60 runs; 104 of 125 SBML algebraic-rule cases are affine conservation laws |
| PDE (1D reaction-diffusion) | cell-centred finite volumes lowered to `generic_ode` | aligned average converges at order 2.00; mass drift at most 4.4e-16 under BDF |
| DDE (constant lags) | method of steps over diffsol, quintic history | 1.4e-11 against the closed form at tolerance 1e-10; first order with the jump correction 3.0e-12 to 1.1e-8 at 1e-10 |
| SDE (affine, constant diffusion) | Euler-Maruyama on a keyed Brownian tree; exact Kalman law | strong order 1.01 on OU; Kalman against the joint Gaussian within 1.1e-12 |
<!-- headline:end -->

**Run.** `just on-demand differential-classes-spike` (class `record`). The recipe does four things
in order:

1. It runs the four examples in release (`crates/mantra-engine/examples/differential_{dae,pde,dde,sde}_spike.rs`).
   Together they take about 5 minutes; the PDE's cost section is most of it.
2. It classifies the SBML Test Suite's algebraic rules
   (`scripts/classify_sbml_algebraic.py`). This step fetches the pinned 3.5.0 archive over the
   network, checks its sha256 and keeps nothing.
3. It renders the tables on this page (`validation/scripts/render_differential_classes.py`).
4. It asserts every number the prose states (`validation/scripts/verify_differential_classes.py`).

The reports under `reports/` were written by the spike runs before the recipe existed. They have
no entry in `validation/provenance.json` until the recipe is next run through `just on-demand`,
which records the revision that computed them.

Each track's long notes, with the derivations, the diffsol 0.16.2 source citations and the
proposed slice, are under [`notes/`](notes/).

## DAE: index-1 semi-explicit systems

**Question.** Can MANTRA run and differentiate $x' = f(x, z, p)$, $0 = g(x, z, p)$ with $g_z$
nonsingular? If so, which of two routes should it use?

**Methods under test** (`differential_dae_spike.rs`):

- **Route (a), nested elimination.** Newton on the values solves $0 = g$ for $z$ inside the
  right-hand side. Chord passes then carry the root on MANTRA's derivative carriers, as
  `equilibrium_forward` does. The integrator steps an ordinary ODE in $x$ alone.
- **Route (b), diffsol's mass matrix.** The integrator sees $M y' = F(y)$ with a 0/1 mass. It uses
  diffsol's consistent initialization and its forward sensitivities.

**Oracle** (`crates/mantra-reference/src/dae.rs`):

- the `linear` problem has a closed form, with exact gradient and Hessian;
- Robertson and quasi-equilibrium TMDD are checked against Radau IIA order 5, with Richardson mesh
  halving. Their derivatives come from central differences of that solver.

The oracle shares the problem definitions and the error measures. It shares no integrator, Newton
or derivative carrier with either route. Each reference's own resolution sets a floor under the
error it can measure. That floor is the "reference gradient resolution" column below.

### Accuracy at rtol 1e-8

![DAE: value error against tolerance by route and integrator](assets/dae_accuracy.svg)

Every tolerance of the run, not only 1e-8: route (a) on each integrator and route (b) on BDF against the
independent oracles, and each run that did not solve as a cross in the band above the data.

The table shows each route at rtol 1e-8 from a consistent start, with the sensitivities in the
step-size test. Second-order rows use the central-difference Newton matrix.

<!-- dae-accuracy:start -->
| problem | route | method | order | value error | gradient error | Hessian error | steps | Newton iterations per step | wall |
|---|---|---|---|---|---|---|---|---|---|
| linear | a | bdf | o1 | 4.0e-9 | 2.7e-8 |  | 187 | 6.4 | 2.2 ms |
| linear | a | esdirk34 | o1 | 1.9e-8 | 1.2e-7 |  | 248 | 23.8 | 9.76 ms |
| linear | a | tsit45 | o1 | 4.2e-10 | 2.2e-9 |  | 53 | 0.0 | 3.3 ms |
| linear | a | bdf | o2 | 4.7e-9 | 2.1e-8 | 5.7e-8 | 223 | 1.1 | 1.16 ms |
| linear | b | bdf | o1 | 2.5e-9 | 1.5e-8 |  | 227 | 6.8 | 0.721 ms |
| linear | b | esdirk34 | o1 | 1.8e-8 | 1.4e-7 |  | 275 | 25.3 | 2.87 ms |
| linear | b | tsit45 | any | failed: Mass matrix not supported for this solver |  |  |  |  |  |
| linear | b | bdf | o2 | 2.8e-9 | 2.0e-8 | 6.3e-8 | 228 | 1.2 | 0.9 ms |
| Robertson | a | bdf | o1 | 2.7e-8 | 2.3e-8 |  | 1987 | 6.2 | 22.4 ms |
| Robertson | a | esdirk34 | o1 | failed: nonlinear-solver failures at t = 3.25 |  |  |  |  |  |
| Robertson | a | tsit45 | o1 | failed: step budget of 200000 spent at t = 177 |  |  |  |  |  |
| Robertson | a | bdf | o2 | 3.3e-8 | 2.5e-8 | 4.9e-7 | 1043 | 1.9 | 11.8 ms |
| Robertson | b | bdf | o1 | 6.2e-8 | 6.0e-8 |  | 1945 | 6.3 | 6.5 ms |
| Robertson | b | esdirk34 | o1 | 3.0e-9 | 1.7e-9 |  | 45306 | 20.5 | 427 ms |
| Robertson | b | tsit45 | any | failed: Mass matrix not supported for this solver |  |  |  |  |  |
| Robertson | b | bdf | o2 | 6.9e-8 | 7.1e-8 | 5.0e-7 | 1022 | 2.0 | 6.36 ms |
| TMDD | a | bdf | o1 | 8.1e-8 | 1.4e-8 |  | 575 | 4.3 | 5.65 ms |
| TMDD | a | esdirk34 | o1 | 3.5e-7 | 3.9e-8 |  | 1021 | 23.9 | 44.2 ms |
| TMDD | a | tsit45 | o1 | 1.8e-9 | 4.1e-9 |  | 201 | 0.0 | 9.88 ms |
| TMDD | a | bdf | o2 | 8.3e-8 | 4.7e-9 | 9.1e-7 | 617 | 1.1 | 2.85 ms |
| TMDD | b | bdf | o1 | 3.3e-8 | 1.7e-8 |  | 1077 | 6.2 | 3.89 ms |
| TMDD | b | esdirk34 | o1 | 1.4e-9 | 3.9e-9 |  | 99093 | 16.7 | 890 ms |
| TMDD | b | tsit45 | any | failed: Mass matrix not supported for this solver |  |  |  |  |  |
| TMDD | b | bdf | o2 | 1.8e-8 | 3.4e-9 | 9.1e-7 | 829 | 1.6 | 2.57 ms |
<!-- dae-accuracy:end -->

The Hessian errors on Robertson and TMDD lie below the reference Hessian resolution (1.4e-6 and
2.7e-6), so they show agreement only to that resolution. On the linear closed form the reference
is exact, and the Hessian error falls with the tolerance under both routes:

<!-- dae-hessian:start -->
| rtol | route (a) BDF, Hessian error | route (b) BDF, Hessian error |
|---|---|---|
| 0.0001 | 8.8e-5 | 1.3e-4 |
| 1e-06 | 1.7e-6 | 9.6e-7 |
| 1e-08 | 5.7e-8 | 6.3e-8 |
| 1e-10 | 1.8e-9 | 6.5e-10 |
<!-- dae-hessian:end -->

At rtol 1e-10 the gradient errors reach the references' resolution. Taking the sensitivities out
of the step-size test costs accuracy on the linear and TMDD problems. That is why route (a) keeps
MANTRA's default, which leaves them in.

<!-- dae-tight:start -->
| problem | route (a) BDF, sensitivities in the test | route (b) BDF, sensitivities in the test | route (a) BDF, sensitivities excluded | reference gradient resolution |
|---|---|---|---|---|
| linear | 2.2e-10 | 4.9e-10 | 2.2e-6 | exact (closed form) |
| Robertson | 1.3e-9 | 1.3e-9 | 5.1e-9 | 1.9e-9 |
| TMDD | 4.1e-9 | 3.9e-9 | 2.4e-6 | 1.2e-8 |
<!-- dae-tight:end -->

### How often each route solved

The counts are solved runs out of all tolerances, orders and sensitivity settings. For route (b)
each cell gives two counts: first from an inconsistent guess, then from the consistent start.

<!-- dae-solved:start -->
| problem | route (a) bdf | route (a) esdirk34 | route (a) tsit45 | route (b) bdf | route (b) esdirk34 | route (b) tsit45 |
|---|---|---|---|---|---|---|
| linear | 20/20 | 12/12 | 12/12 | 24/24, 24/24 | 16/16, 16/16 | 0/4, 0/4 |
| Robertson | 16/20 | 0/12 | 0/12 | 20/24, 20/24 | 7/16, 7/16 | 0/4, 0/4 |
| TMDD | 20/20 | 12/12 | 12/12 | 7/24, 18/24 | 8/16, 14/16 | 0/4, 0/4 |
<!-- dae-solved:end -->

- **Robertson under BDF.** Every failure, under both routes, is a second-order run with the
  block-diagonal Newton matrix, which ignores the coupling of the second-order blocks. The coupled
  (central-difference) matrix solved every tolerance.
- **ESDIRK34.** It loses Robertson under route (a) because the reduced ODE is stiff, not because of
  the elimination: $g$ is affine there.
- **tsit45.** It refuses a mass matrix at setup, so route (b) never runs under it.
- **TMDD under route (b).** From the guess $C = 0$, diffsol's consistent initialization does not
  converge at tight tolerances.

### Near-singular $g_z$ and the fold

The `linear` problem with $0 = e z - c x - d$ is run as $e$ falls. All runs use BDF at rtol 1e-8.
The relative pivot is $1 / (\lVert g_z^{-1} \rVert_1 \lVert [g_x\ g_z] \rVert_1)$, about $1.25 e$
here.

<!-- dae-near-singular:start -->
| e | relative g_z pivot | route (a), sensitivities in the test | route (a), sensitivities excluded | route (b), sensitivities in the test | route (b), differential_only |
|---|---|---|---|---|---|
| 1 | 1 | gradient 2.7e-8, value 4.0e-9 | gradient 2.2e-5, value 1.5e-8 | gradient 1.5e-8, value 2.5e-9 | gradient 4.0e-8, value 5.1e-9 |
| 0.01 | 0.013 | gradient 2.6e-8, value 9.4e-11 | gradient 5.7e-8, value 3.4e-9 | gradient 2.6e-10, value 6.0e-14 | gradient 7.0e-9, value 2.9e-12 |
| 0.0001 | 0.00013 | gradient 9.9e-9, value 2.5e-12 | gradient 2.8e-7, value 5.6e-13 | step too small at t = 0 | gradient 9.7e-10, value 1.1e-13 |
| 1e-06 | 1.3e-06 | gradient 2.0e-5, value 4.6e-11 | gradient 6.9e-4, value 3.8e-11 | step too small at t = 0 | step too small at t = 0 |
| 1e-08 | 1.2e-08 | step too small at t = 0 | gradient 9.0e-1, value 2.6e-7 | step too small at t = 0 | step too small at t = 0 |
| 1e-12 | 1.2e-12 | step too small at t = 0 | step too small at t = 2.89e-17 | step too small at t = 0 | step too small at t = 0 |
| 0 |  | nonlinear-solver failures at t = 0 | nonlinear-solver failures at t = 0 |  |  |
<!-- dae-near-singular:end -->

Route (a) keeps its accuracy to a pivot near 1e-6. That is one to two decades further than route (b)
with every sensitivity in the error test. At a pivot of 1e-8 with the sensitivities excluded,
route (a) returned values to 2.6e-7 and a gradient 90% wrong, and it raised no error. That run is
why a production pivot floor must refuse by name instead of leaving the failure to the integrator.

The fold problem is $x' = 1$, $0 = z^3 - 3z + x$ from $x_0 = -1.9$ on the upper branch. The
branch ends where $g_z$ vanishes, at $t = 3.9$.

<!-- dae-fold:start -->
| t | exact z (upper branch) | route (a) BDF z | route (a) dz/dr | smallest relative pivot | largest root jump | route (a) tsit45 | route (b) BDF, differential_only | route (b) BDF, sensitivities in the test |
|---|---|---|---|---|---|---|---|---|
| 3.8 | 1.177404 | 1.177404 (error 2.2e-16) | -3.279 | 1 | 0.08 | 1.177404 (error 1.6e-15) | 1.177404 (error 9.6e-9) | refused: step too small at t = 3.14 |
| 3.89 | 1.057192 | 1.057192 (error 2.2e-15) | -11.02 | 0.35 | 0.10 | 1.057192 (error 3.6e-15) | 1.057193 (error 1.7e-7) | refused: step too small at t = 3.14 |
| 3.899 | 1.018202 | 1.018202 (error 5.1e-15) | -35.38 | 0.11 | 0.12 | 1.018202 (error 1.6e-14) | 1.018202 (error 1.4e-10) | refused: step too small at t = 3.14 |
| 3.8999 | 1.005768 | 1.005768 (error 4.0e-15) | -112.4 | 0.035 | 0.12 | 1.005768 (error 5.8e-14) | 1.005768 (error 7.1e-8) | refused: step too small at t = 3.14 |
| 3.899999 | 1.000577 | 1.000577 (error 1.4e-13) | -1126 | 0.0035 | 0.13 | 1.000577 (error 5.5e-13) | 1.000577 (error 1.6e-7) | refused: step too small at t = 3.14 |
| 3.95 | none on the upper branch | **-2.005535, reported solved** | -0.4357 | 1 | 1.44 | refused: g is not finite at the trial point | refused: nonlinear-solver failures at t = 3.9 | refused: step too small at t = 3.14 |
<!-- dae-fold:end -->

**The defect.** Past the fold, route (a) under BDF moves silently to the lower branch and reports
`solved`. Up to the fold it is as accurate as its tolerance. Route (b) refuses at the fold, or
earlier when the algebraic sensitivities are in the error test.

Neither cheap counter separates the jump:

- The smallest pivot over the run past the fold is 1, because no evaluation landed near the fold.
- The largest root jump past the fold is 1.44. Runs that did not cross a fold reach 2.13 (the
  near-singular run at $e = 10^{-8}$) and 1.28 (TMDD).

The production route therefore carries a branch-continuity test that rejects the step, below.

### SBML algebraic rules

`scripts/classify_sbml_algebraic.py` matches each algebraic rule of the pinned SBML Test Suite to
an algebraic variable and classifies the system. The case list is
`validation/sbml_exchange/reports/test_suite.json`. The class definitions are in
`reports/dae_sbml_algebraic.json`.

<!-- dae-sbml:start -->
| subset | cases | conservation law | index-1 semi-explicit (nonlinear) | higher index | other |
|---|---|---|---|---|---|
| every case with an algebraicRule | 125 | 104 | 0 | 0 | 21 |
| the cases the suite study refuses for the algebraic rule | 3 | 0 | 0 | 0 | 3 |
| the cases with no other blocking tag | 86 | 74 | 0 | 0 | 12 |

Of the 104 conservation laws, 76 link an algebraic variable to a determined symbol and 28 fix it to constants (or constants and time). $g_z$ at the declared values is nonsingular in 115 of the 115 cases where it applies. SBML Test Suite 3.5.0 (archive sha256 `523bed258b38`).

| other, by kind | cases | case ids |
|---|---|---|
| a compartment as the algebraic variable | 11 | 00539, 00540, 00541, 00542, 00544, 00545, 00547, 00548, 01785, 01786, 01791 |
| the comp package | 7 | 01142, 01174, 01350, 01359, 01368, 01377, 01386 |
| rateOf | 2 | 01482, 01483 |
| a rule with no math | 1 | 01244 |

The suite study's outcome of each case (`validation/sbml_exchange`, as last committed):

| class | passed | refused |
|---|---|---|
| conservation_law | 58 | 16 |
| conservation_law (another blocking tag) | 0 | 30 |
| other | 0 | 12 |
| other (another blocking tag) | 0 | 9 |
<!-- dae-sbml:end -->

The suite holds no nonlinear index-1 rule and no higher-index rule. Every algebraic rule it holds
that can be read is an affine conservation law, which route (a) solves in one Newton iteration.

**Verdict: go, by route (a).**

- Under BDF it solved every problem at every tolerance and at orders 0, 1 and 2, except the
  block-diagonal second-order runs on Robertson, which fail under both routes.
- It is the only route that runs under tsit45.
- It needs no consistent initialization from the integrator.

Route (b) is dropped. tsit45 refuses it, diffsol's consistent initialization fails on TMDD, and
diffsol's sensitivities assume the mass does not depend on the parameters
(`sens_equations.rs:74`). Limits that remain:

- the fold;
- the near-singular pivot;
- second order on stiff systems needs the coupled Newton matrix.

Notes: [`notes/dae.md`](notes/dae.md).

## PDE: 1D reaction-diffusion lowered to `generic_ode`

**Question.** Can $u_t = D u_{xx} + R(u, p)$ on $[0, L]$ run and be differentiated in MANTRA when
it is lowered offline to a `generic_ode` package of cell-centred finite volumes? What does the
expected Fisher information of the records say about sensor placement?

**Method under test.** The `lowering` module of `differential_pde_spike.rs` writes a package with
one state per cell. Its face fluxes cover zero-flux, Dirichlet and Robin boundaries. Point and
average observations are declared outputs, linear in the states. The ordinary engine compiles,
solves and differentiates the package with no code change: the matrix exponential where the
reaction is linear, the integrator otherwise.

**Oracle** (`crates/mantra-reference/src/pde.rs`):

- the cosine and sine series for zero flux and Dirichlet, with their exact $D$ derivatives;
- a manufactured solution with its source;
- the Robin steady state.

The oracle does no time stepping and no spatial discretization. It shares only the problem
definitions.

### Spatial convergence

![PDE: spatial convergence and the cost of the Jacobian's linear solve](assets/pde_convergence_cost.svg)

Left, each case's error at a point and over a region as the mesh doubles, beside a slope-2 line; right, the
BDF solve's median time with the dense and the sparse LU (the table under "Cost and memory as N grows").

The table shows zero flux with linear decay, solved by the matrix exponential (exact in time).
Each error is the largest over the record times 0.5 to 8 h.

<!-- pde-zero-flux:start -->
| N | point 0.30 | point 0.02 | avg 0.25-0.50 | avg 0.13-0.71 | avg 0-L |
|---|---|---|---|---|---|
| 8 | 2.36e-3 | 7.11e-3 | 5.82e-4 | 2.12e-3 | 4.55e-15 |
| 16 | 9.71e-4 | 1.26e-3 | 1.46e-4 | 4.85e-4 | 1.01e-13 |
| 32 | 1.32e-4 | 2.68e-4 | 3.64e-5 | 8.25e-5 | 2.63e-14 |
| 64 | 6.32e-5 | 8.88e-5 | 9.09e-6 | 2.10e-5 | 7.25e-13 |
| 128 | 8.51e-6 | 9.95e-6 | 2.27e-6 | 1.60e-6 | 1.47e-12 |
| 256 | 3.91e-6 | 7.25e-6 | 5.68e-7 | 6.95e-7 | 1.07e-11 |
| mean order, 8 to 256 | 1.85 | 1.99 | 2.00 | 2.32 | exact (rounding) |
<!-- pde-zero-flux:end -->

Mean order from 8 to 256 cells, every case:

<!-- pde-orders:start -->
| case | solve | point 0.30 | point 0.02 | avg 0.25-0.50 | avg 0.13-0.71 | avg 0-L |
|---|---|---|---|---|---|---|
| zero flux, linear decay (cosine series) | matrix exponential | 1.85 | 1.99 | 2.00 | 2.32 | exact (rounding) |
| Dirichlet, linear decay (sine series) | matrix exponential | 1.79 | 1.66 | 2.00 | 1.74 | 2.00 |
| manufactured, Michaelis-Menten (BDF rtol 1e-12) | bdf rtol1e-12 atol1e-14 | 1.86 | 1.99 | 2.00 | 2.32 | 2.00 |
| Robin left, zero flux right, steady state | matrix exponential | 1.74 | 1.97 | 2.00 | 2.91 | 2.00 |
<!-- pde-orders:end -->

The scheme is second order: the aligned average shows order 2.0 at every doubling. BDF at rtol
1e-12 gives the exponential's errors up to 128 cells. Point observations do not converge
monotonically, because the point's position within its cell cycles as N doubles:

<!-- pde-points:start -->
Order of the point at 0.30 at each doubling: 1.3, 2.9, 1.1, 2.9, 1.1. Over two doublings: 8 to 32: 17.9x (order 2.08); 16 to 64: 15.4x (order 1.97); 32 to 128: 15.5x (order 1.98); 64 to 256: 16.1x (order 2.01). Under Robin an error grew under refinement (point 0.02 from 7.1e-6 at 64 cells to 2.2e-5 at 128; avg 0.13-0.71 from 4.0e-6 at 64 cells to 6.3e-6 at 128) before falling at 256; the single-doubling orders of the two points there range from -1.7 to 4.7.
<!-- pde-points:end -->

So a refinement check that compares N with 2N at a point can report any order. The production
check uses three meshes.

### Time tolerance against the spatial error

<!-- pde-time:start -->
| rtol | atol | linear: time error against the same 64-cell exponential | Michaelis-Menten with source: time error against rtol 1e-13 |
|---|---|---|---|
| 0.0001 | 1e-6 | 6.6e-5 | 9.0e-7 |
| 1e-06 | 1e-8 | 1.5e-6 | 2.6e-7 |
| 1e-08 | 1e-10 | 5.2e-8 | 1.8e-8 |
| 1e-10 | 1e-12 | 1.2e-9 | 6.6e-10 |
| 1e-12 | 1e-14 | 2.7e-11 | 2.0e-11 |
| spatial error at this mesh |  | 8.9e-5 | 1.2e-4 |
<!-- pde-time:end -->

At the default tolerance (rtol 1e-8) the time error is more than a thousand times below the
spatial error at 64 cells. The mesh, not the solver tolerance, sets how far the predictions are
from the PDE. That is why the mesh is part of the model.

### Conservation

The model is zero flux with no reaction. Each cell is the largest relative drift of the
whole-domain amount over 0.1 to 64 h.

<!-- pde-conservation:start -->
| N | matrix exponential | bdf rtol1e-4 atol1e-6 | bdf default rtol1e-8 atol1e-10 | bdf rtol1e-12 atol1e-14 | bdf default sparse | initial discrete mean minus exact |
|---|---|---|---|---|---|---|
| 16 | 3.2e-13 | 1.5e-16 | 1.5e-16 | 1.5e-16 | 1.5e-16 | 0 |
| 64 | 1.5e-11 | 3.0e-16 | 3.0e-16 | 3.0e-16 | 3.0e-16 | 0 |
| 128 | 6.5e-11 | 3.0e-16 | 4.4e-16 | 3.0e-16 | 1.5e-16 | 0 |
<!-- pde-conservation:end -->

BDF, a linear multistep method, conserves the linear invariant to rounding at every tolerance
measured. The exponential's drift is rounding in its Padé approximant, and it grows with N.

### Sensitivities

The engine's forward derivatives in the declared chart are compared with central differences at
32 cells:

<!-- pde-fd:start -->
| case (solver) | N | difference step in the chart | largest difference from central differences, relative to the largest derivative |
|---|---|---|---|
| zero_flux_linear (matrix exponential) | 32 | 1e-05 | log D 5.9e-8, log K 9.0e-9 |
| zero_flux_linear (bdf rtol 1e-12) | 32 | 0.0001 | log D 2.1e-9, log K 1.9e-9 |
| zero_flux_michaelis_menten (bdf rtol 1e-12) | 32 | 0.0001 | log D 2.0e-9, log VMAX 2.7e-9, log KM 6.9e-10 |
| robin_dirichlet_michaelis_menten (bdf 1e-12) | 32 | 0.0001 | log D 2.2e-9, log VMAX 1.3e-9, log KM 1.9e-9, log H 1.4e-9 |
| robin_dirichlet_michaelis_menten (sparse) | 32 | 0.0001 | log D 2.2e-9, log VMAX 1.3e-9, log KM 1.9e-9, log H 1.4e-9 |
| random effect on D, Michaelis-Menten (bdf 1e-12) | 32 |  | first order in eta 2.0e-9, second order in eta 3.4e-8 |
<!-- pde-fd:end -->

Compared with the PDE's closed-form derivatives (zero flux, linear decay), the difference is the
mesh's own error, and it falls at second order. The whole-domain average carries no information
on D: its exact derivative is zero.

<!-- pde-closed-form:start -->
| N | d/d log D, largest absolute difference | d/d log K, largest absolute difference | whole-domain average, d/d log D (exact zero) |
|---|---|---|---|
| 16 | 7.2e-4 | 1.4e-4 | 1.3e-15 |
| 32 | 1.6e-4 | 2.8e-5 | 1.1e-13 |
| 64 | 4.9e-5 | 1.0e-5 | 4.5e-13 |
| 128 | 7.9e-6 | 1.4e-6 | 1.1e-13 |
<!-- pde-closed-form:end -->

### Expected information and sensor placement

The law is additive normal with SD 0.05 mg/L. The quantity is the expected Fisher information of
the records, $J^\top S^{-1} J$, in the plan's log chart, with no random effect declared. The
candidate designs are 21 sensor positions, each read at 0.5, 1, 2, 4 and 8 h.

<!-- pde-single:start -->
128 cells, one sensor read at every scheduled time:

| x (cm) | log det | condition number | corr(D, VMAX) | corr(D, KM) | corr(VMAX, KM) |
|---|---|---|---|---|---|
| 0 | 7.44 | 1.2e3 | +0.77 | +0.72 | 0.995 |
| 0.25 | 6.77 | 1.3e3 | +0.81 | +0.77 | 0.995 |
| 0.45 | 3.97 | 6.8e3 | +0.85 | +0.81 | 0.995 |
| 0.5 | -0.48 | 5.8e5 | +0.15 | +0.39 | 0.961 |
| 0.55 | 3.55 | 1.3e4 | -0.91 | -0.87 | 0.995 |
| 0.75 | 6.90 | 1.7e3 | -0.91 | -0.88 | 0.995 |
| 1 | 7.71 | 1.5e3 | -0.92 | -0.89 | 0.994 |
<!-- pde-single:end -->

<!-- pde-full:start -->
| model | N | design | eigenvalues | condition number | correlation of D with the others | corr(VMAX, KM) |
|---|---|---|---|---|---|---|
| zero flux michaelis menten | 128 | every position at every time | 1.03e4, 242, 30.5 | 339 | -0.30, -0.30 | 0.991 |
| zero flux michaelis menten | 128 | one sensor at L/2 | 492, 1.48, 8.53e-4 | 5.77e5 | +0.15, +0.39 | 0.961 |
| zero flux michaelis menten | 128 | all positions at one time, 0.5 h, 1 h, 2 h, 4 h, 8 h |  | 1.03e6, 5.78e6, 1.23e8, 1.92e10, 4.19e12 |  |  |
| zero flux linear decay | 128 | every position at every time | 6.46e3, 178 | 36.3 | -0.07 |  |
| zero flux linear decay | 128 | one sensor at L/2 | 306, 1.01e-25 | 3.02e27 |  |  |
| zero flux linear decay | 128 | all positions at one time, 0.5 h, 1 h, 2 h, 4 h, 8 h |  | 5.17, 8.17, 21.3, 151, 7.80e3 |  |  |
<!-- pde-full:end -->

What the information shows:

- **One sensor confounds D with the reaction.** The sign of the correlation flips across the
  midpoint.
- **The full design separates D, but not the two reaction parameters.** VMAX against KM sets its
  condition number, because the field never saturates the kinetics.
- **One time point is not enough.** All positions at a single time give a nearly singular
  information: spatial spread separates D, and temporal spread separates the reaction.
- **The midpoint is an exact structural null for the linear model.** The initial field holds only
  odd cosine modes, and they vanish at $L/2$. The information operator must report that null, not
  ridge it (#106).

The ranking of designs does not depend on the mesh from 16 cells up:

<!-- pde-ranking:start -->
| model | meshes | Spearman, single sensors | Spearman, sensor pairs | top 3 single | top 3 pairs | largest change in a single sensor's log det |
|---|---|---|---|---|---|---|
| zero flux michaelis menten | 16 / 32 | 0.9987 | 0.99998 | identical | identical | 2.2e-2 |
| zero flux michaelis menten | 32 / 64 | 1.0000 | 0.99999 | identical | identical | 5.4e-3 |
| zero flux michaelis menten | 64 / 128 | 1.0000 | 1.00000 | identical | identical | 1.3e-3 |
| zero flux michaelis menten | 32 / 128 | 1.0000 | 0.99999 | identical | identical | 6.7e-3 |
| zero flux linear decay | 16 / 32 | 1.0000 | 0.99991 | identical | identical | 1.4e-2 |
| zero flux linear decay | 32 / 64 | 1.0000 | 0.99997 | identical | identical | 3.2e-3 |
| zero flux linear decay | 64 / 128 | 1.0000 | 0.99999 | identical | identical | 8.0e-4 |
| zero flux linear decay | 32 / 128 | 1.0000 | 0.99998 | identical | identical | 4.0e-3 |
<!-- pde-ranking:end -->

### Cost and memory as N grows

Every row was run in its own child process.

<!-- pde-cost:start -->
zero-flux Michaelis-Menten (the exponential rows: the same mesh with linear decay, proved affine); 2 outputs x 5 times; rtol 1e-8, atol 1e-10; first order = 4 chart coordinates, D, L, VMAX, KM (3 for the exponential rows, D, L, K). Median wall time per solve:

| solve | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 | N = 512 |
|---|---|---|---|---|---|---|
| BDF dense, value | 0.671 ms | 1.62 ms | 4.75 ms | 15.5 ms | 68 ms | 336 ms |
| BDF sparse, value | 0.633 ms | 1.32 ms | 3.11 ms | 7.84 ms | 22.2 ms | 68.7 ms |
| BDF dense, first order | 2.38 ms | 5.85 ms | 20 ms | 72.9 ms | 349 ms | 1.51 s |
| BDF sparse, first order | 2.58 ms | 5.96 ms | 19.5 ms | 65.6 ms | 246 ms | 1.13 s |
| Rodas4 dense, first order | 48.3 ms | 203 ms | 953 ms | 4.7 s | not run | not run |
| Rodas4 sparse, first order | 80 ms | 297 ms | 1.19 s | 4.5 s | not run | not run |
| Tsit45, value | 2.07 ms | 15.9 ms | 128 ms | fails: StepBudgetExceeded | not run | not run |
| Tsit45, first order | 8.12 ms | 67.4 ms | 710 ms | fails: StepBudgetExceeded | not run | not run |
| matrix exponential (linear decay), value | 0.0542 ms | 0.386 ms | 3.16 ms | 29 ms | 245 ms | not run |
| matrix exponential (linear decay), first order | 1.04 ms | 8.47 ms | 69.2 ms | 620 ms | 5.18 s | not run |
<!-- pde-cost:end -->

<!-- pde-memory:start -->
Peak resident set of the whole child process, in MB (/usr/bin/time -l (macOS), peak resident set of the whole child: load, compile and solves):

| solve | N = 64 | N = 128 | N = 256 | N = 512 |
|---|---|---|---|---|
| BDF dense, value | 18 | 27 | 46 | 91 |
| BDF sparse, value | 19 | 26 | 42 | 73 |
| BDF dense, first order | 19 | 30 | 59 | 142 |
| BDF sparse, first order | 19 | 30 | 55 | 124 |
| Rodas4 dense, first order | 27 | 39 | not run | not run |
| Rodas4 sparse, first order | 47 | 448 | not run | not run |
| Tsit45, value | 17 | 24 | not run | not run |
| Tsit45, first order | 18 | 28 | not run | not run |
| matrix exponential (linear decay), value | 18 | 29 | 61 | not run |
| matrix exponential (linear decay), first order | 21 | 49 | 103 | not run |
<!-- pde-memory:end -->

**The defect, fixed in this batch.** The spike's first run found the sparse linear solver keeping
$N^3$ doubles per solve and never faster than dense. diffsol finds a sparsity pattern by probing
the Jacobian with a NaN in one state at a time, and MANTRA's tape refuses a non-finite result, so
every probe failed and the pattern came back full: $N$ products per Jacobian and a dense factor.
The engine now answers such a probe from the compiled structural pattern
(`docs/execution-contract.md`). Repeated value solves in one process now keep nothing:

<!-- pde-retention:start -->
| solve | N | peak MB by number of solves in one process | kept per additional solve |
|---|---|---|---|
| BDF dense, value | 128 | 25 after 1, 25 after 11 | 0.0 MB (0.00 x N^3 doubles) |
| BDF dense, value | 256 | 42 after 1, 42 after 5, 47 after 20 | 0.3 MB (0.00 x N^3 doubles) |
| BDF dense, value | 512 | 80 after 1 |  |
| BDF sparse, value | 128 | 26 after 1, 26 after 11 | 0.0 MB (0.00 x N^3 doubles) |
| BDF sparse, value | 256 | 41 after 1, 41 after 5, 42 after 20 | 0.0 MB (0.00 x N^3 doubles) |
| BDF sparse, value | 512 | 72 after 1 |  |
<!-- pde-retention:end -->

With the fix, sparse BDF is faster than dense at value at every size (at least 2.5x at 256 cells
and 4x at 512)
and at first order from 128 cells (about even at 64). Rodas4's sparse path, MANTRA's own stepper, still builds a large
factor (447 MB at 128 cells); it was not part of the fix. The explicit stepper exceeds its step
budget at 128 cells, because the stiffness grows as $N^2$.

**Verdict: go, for a bounded slice.** The mesh is declared in the package. Sensors are one
endpoint with a sensor table. The lowering emits typed constants, not a parameter `L`. Limits that
remain:

- one spatial dimension, uniform and fixed;
- Rodas4's sparse factor;
- third and fourth order and the adjoint were not run on a field.

Notes: [`notes/pde.md`](notes/pde.md).

## DDE: constant lags by the method of steps

**Question.** Can MANTRA integrate and differentiate
$x'(t) = f(x(t), x(t - \tau_1), \dots, x(t - \tau_m), p)$ with constant lags, literal or
parameter, and an explicit history? Can it do so by the method of steps over the diffsol 0.16.2
driver it already has?

**Method under test.** `differential_dde_spike.rs` drives diffsol through `rhs_implicit` closures
that read the spike's own history store. It stops and restarts at propagated breakpoints. The
first-order sensitivities are a forward augmented system with lag tangents and a jump correction.

**Oracles** (`crates/mantra-reference/src/dde.rs`):

- the exact method-of-steps closed form of $y' = b y(t) + a y(t - \tau)$, with boluses added by
  superposition;
- a fixed-step RK4 over a grid holding every propagated breakpoint, halved until its Richardson
  estimate is at most 1e-11.

Derivative references are Richardson-extrapolated central differences of those oracles. They share
no stepper, history store or breakpoint logic with the method.

### Convergence to the closed form

![DDE: error against tolerance by breakpoint policy, and the error after a bolus](assets/dde_breakpoints.svg)

Left, the closed-form problem on the production (quintic) history store by integrator and breakpoint policy,
the cubic store faint; right, the bolus problem's error at each output under the four breakpoint variants
(the table under "Restarts and a bolus's breakpoints").

The fixture is $y' = -y(t - 1)$, $\phi = 1$, on $[0, 10]$. Each cell gives the largest error over
19 outputs, with the step count in brackets. Column headers are the tolerance (rtol = atol).

<!-- dde-convergence:start -->
| history | stepper | breakpoints | 0.0001 | 1e-06 | 1e-08 | 1e-10 | 1e-12 |
|---|---|---|---|---|---|---|---|
| cubic | tsit45 | none | 2.6e-3 (59) | 2.8e-5 (51) | 5.7e-5 (56) | 1.7e-6 (115) | 5.7e-5 (37) |
| cubic | tsit45 | stop | 7.8e-5 (27) | 7.8e-5 (28) | 5.7e-5 (51) | 5.7e-5 (36) | 5.7e-5 (37) |
| cubic | tsit45 | stop and restart | 2.5e-5 (64) | 2.9e-5 (78) | 3.6e-6 (94) | 5.8e-6 (108) | 1.8e-6 (209) |
| cubic | bdf | none | 4.7e-4 (205) | 1.0e-5 (248) | 2.1e-7 (402) | 1.2e-8 (578) | 7.3e-9 (891) |
| cubic | bdf | stop | 5.3e-4 (193) | 6.1e-6 (236) | 6.6e-8 (370) | 1.0e-8 (578) | 1.4e-8 (894) |
| cubic | bdf | stop and restart | 4.1e-6 (329) | 2.1e-6 (327) | 9.9e-8 (432) | 1.1e-8 (584) | 5.8e-9 (1032) |
| quintic | tsit45 | none | 2.6e-3 (59) | 1.0e-5 (45) | 2.8e-7 (75) | 6.6e-10 (108) | 1.8e-13 (200) |
| quintic | tsit45 | stop | 3.8e-7 (27) | 1.3e-7 (51) | 2.7e-9 (70) | 1.7e-11 (92) | 1.8e-13 (200) |
| quintic | tsit45 | stop and restart | 1.3e-7 (64) | 1.8e-7 (90) | 2.6e-9 (98) | 1.4e-11 (124) | 1.7e-13 (229) |
| quintic | bdf | none | 4.5e-4 (228) | 6.0e-6 (234) | 1.2e-7 (342) | 4.2e-9 (491) | 8.3e-11 (773) |
| quintic | bdf | stop | 5.0e-4 (208) | 6.2e-6 (296) | 7.7e-8 (341) | 3.8e-9 (506) | 6.3e-11 (802) |
| quintic | bdf | stop and restart | 2.2e-5 (248) | 2.4e-7 (389) | 1.0e-7 (485) | 3.9e-9 (589) | 4.9e-11 (901) |
<!-- dde-convergence:end -->

**The defect.** With a cubic Hermite history of $(t, y, y')$ at accepted steps, tsit45 stalls near
5.7e-5 whatever the tolerance. The cubic is an order below the stepper, and the error estimator
cannot see it. A quintic history, which adds the stepper's dense-output midpoint, follows the
tolerance to 1.7e-13.

### History interpolation

<!-- dde-history:start -->
| history | stepper | node y' | tolerance | node error | interpolation error | interpolated y' error | interpolation / node | steps |
|---|---|---|---|---|---|---|---|---|
| cubic | tsit45 | f re-evaluated | 1e-06 | 7.5e-5 | 1.6e-4 | 8.7e-4 | 2.1 | 59 |
| cubic | tsit45 | f re-evaluated | 1e-08 | 1.3e-5 | 5.4e-5 | 4.4e-4 | 4.2 | 70 |
| cubic | tsit45 | f re-evaluated | 1e-10 | 1.8e-5 | 6.7e-5 | 5.2e-4 | 3.7 | 104 |
| cubic | tsit45 | solver dy | 1e-06 | 7.5e-5 | 1.6e-4 | 8.7e-4 | 2.1 | 59 |
| cubic | tsit45 | solver dy | 1e-08 | 1.3e-5 | 5.4e-5 | 4.4e-4 | 4.2 | 70 |
| cubic | tsit45 | solver dy | 1e-10 | 1.8e-5 | 6.7e-5 | 5.2e-4 | 3.7 | 104 |
| cubic | bdf | f re-evaluated | 1e-06 | 8.3e-6 | 8.3e-6 | 4.4e-4 | 1.0 | 255 |
| cubic | bdf | f re-evaluated | 1e-08 | 3.5e-7 | 5.4e-7 | 1.6e-5 | 1.6 | 317 |
| cubic | bdf | f re-evaluated | 1e-10 | 5.8e-8 | 2.2e-7 | 7.1e-6 | 3.8 | 527 |
| cubic | bdf | solver dy | 1e-06 | 2.0e-4 | 2.5e-3 | 1.0e-1 | 12.2 | 339 |
| cubic | bdf | solver dy | 1e-08 | 1.7e-4 | 2.2e-3 | 9.4e-2 | 12.9 | 934 |
| cubic | bdf | solver dy | 1e-10 | 8.6e-5 | 1.4e-3 | 7.5e-2 | 16.1 | 3760 |
| quintic | tsit45 | f re-evaluated | 1e-06 | 2.6e-7 | 8.4e-7 | 3.3e-6 | 3.2 | 56 |
| quintic | tsit45 | f re-evaluated | 1e-08 | 2.7e-9 | 7.1e-9 | 8.1e-8 | 2.7 | 72 |
| quintic | tsit45 | f re-evaluated | 1e-10 | 2.0e-11 | 6.7e-11 | 2.0e-9 | 3.4 | 111 |
| quintic | bdf | f re-evaluated | 1e-06 | 6.7e-6 | 7.9e-6 | 9.4e-4 | 1.2 | 256 |
| quintic | bdf | f re-evaluated | 1e-08 | 1.8e-7 | 1.8e-7 | 2.0e-5 | 1.0 | 368 |
| quintic | bdf | f re-evaluated | 1e-10 | 4.4e-9 | 4.5e-9 | 2.6e-7 | 1.0 | 490 |
| quintic | bdf | solver dy | 1e-06 | 4.6e-5 | 1.0e-3 | 1.0e-1 | 23.0 | 328 |
| quintic | bdf | solver dy | 1e-08 | 3.3e-5 | 9.2e-4 | 9.1e-2 | 27.5 | 909 |
| quintic | bdf | solver dy | 1e-10 | 1.7e-5 | 5.9e-4 | 7.5e-2 | 34.3 | 3296 |
<!-- dde-history:end -->

- **Quintic history.** With $f$ re-evaluated at the node, its interpolation error is within a
  factor of 3.5 of the node error.
- **BDF's `state().dy`.** It is a backward difference (`bdf.rs:1476-1477`), not $f(t, y)$. As a
  node's derivative it puts errors near 1e-1 into the interpolated derivative.

### Restarts and a bolus's breakpoints

<!-- dde-restart:start -->
| stepper | tolerance | first step after a restart | restart at every stop | max error | steps | restarts | wall (us) |
|---|---|---|---|---|---|---|---|
| tsit45 | 1e-08 | diffsol estimate | no | 2.6e-9 | 96 | 4 | 87 |
| tsit45 | 1e-08 | diffsol estimate | yes | 1.6e-9 | 147 | 23 | 140 |
| tsit45 | 1e-08 | carried | no | 2.7e-9 | 62 | 4 | 58 |
| tsit45 | 1e-08 | carried | yes | 2.7e-9 | 52 | 23 | 61 |
| tsit45 | 1e-08 | floored (default) | no | 2.6e-9 | 98 | 4 | 90 |
| tsit45 | 1e-08 | floored (default) | yes | 1.6e-9 | 147 | 23 | 140 |
| tsit45 | 1e-12 | diffsol estimate | no | 1.7e-13 | 261 | 4 | 227 |
| tsit45 | 1e-12 | diffsol estimate | yes | 1.6e-13 | 331 | 23 | 303 |
| tsit45 | 1e-12 | carried | no | 1.7e-13 | 207 | 4 | 182 |
| tsit45 | 1e-12 | carried | yes | 1.9e-13 | 192 | 23 | 182 |
| tsit45 | 1e-12 | floored (default) | no | 1.7e-13 | 229 | 4 | 201 |
| tsit45 | 1e-12 | floored (default) | yes | 1.6e-13 | 294 | 23 | 319 |
| bdf | 1e-08 | diffsol estimate | no | 8.5e-8 | 454 | 4 | 232 |
| bdf | 1e-08 | diffsol estimate | yes | 6.2e-8 | 1130 | 23 | 574 |
| bdf | 1e-08 | carried | no | 1.3e-7 | 420 | 4 | 235 |
| bdf | 1e-08 | carried | yes | 1.2e-7 | 779 | 23 | 515 |
| bdf | 1e-08 | floored (default) | no | 1.0e-7 | 485 | 4 | 218 |
| bdf | 1e-08 | floored (default) | yes | 8.1e-8 | 1026 | 23 | 481 |
| bdf | 1e-12 | diffsol estimate | no | fails: step too small at t = 1 |  |  |  |
| bdf | 1e-12 | diffsol estimate | yes | fails: step too small at t = 1 |  |  |  |
| bdf | 1e-12 | carried | no | 8.4e-11 | 830 | 4 | 410 |
| bdf | 1e-12 | carried | yes | 3.8e-11 | 1660 | 23 | 924 |
| bdf | 1e-12 | floored (default) | no | 4.9e-11 | 901 | 4 | 427 |
| bdf | 1e-12 | floored (default) | yes | 3.9e-11 | 1707 | 23 | 853 |

Constructing a solver from the built problem: tsit45 419 ns, bdf 520 ns.
<!-- dde-restart:end -->

Restarts are cheap to construct; their cost is the warm-up. Forcing 19 extra restarts costs
tsit45 2 to 3 steps per restart and BDF 25 to 40. Where the solution crosses zero, diffsol's own
first-step estimate is near 1e-18, and BDF fails at 1e-12 because of it. Raising that estimate to
1e-3 of the last full step (the default here) solves every case.

The next fixture is $y' = -0.5 y(t) - 0.4 y(t - 1)$, $\phi = 1$, with a bolus of 2 at
$t_d = 0.7$. The bolus's jump propagates a jump in $y'$ to $t_d + \tau = 1.7$, a jump in $y''$ to
2.7, and so on.

<!-- dde-dose:start -->
| stepper | variant | tolerance | max error before t_d + tau | max error after t_d + tau | steps | restarts |
|---|---|---|---|---|---|---|
| tsit45 | no_propagated_breakpoints | 1e-06 | 1.2e-4 | 1.5e-4 | 42 | 1 |
| tsit45 | no_propagated_breakpoints | 1e-08 | 3.8e-7 | 1.1e-6 | 88 | 1 |
| tsit45 | no_propagated_breakpoints | 1e-10 | 1.6e-9 | 1.4e-8 | 139 | 1 |
| tsit45 | no_propagated_breakpoints | 1e-12 | 4.1e-12 | 7.2e-11 | 271 | 1 |
| tsit45 | without_bolus_propagation | 1e-06 | 6.0e-10 | 4.6e-5 | 58 | 5 |
| tsit45 | without_bolus_propagation | 1e-08 | 4.2e-10 | 2.3e-7 | 104 | 5 |
| tsit45 | without_bolus_propagation | 1e-10 | 7.1e-12 | 9.1e-9 | 142 | 5 |
| tsit45 | without_bolus_propagation | 1e-12 | 8.2e-14 | 8.1e-11 | 272 | 5 |
| tsit45 | stop_only | 1e-06 | 3.0e-10 | 1.1e-4 | 58 | 1 |
| tsit45 | stop_only | 1e-08 | 7.0e-10 | 1.1e-6 | 70 | 1 |
| tsit45 | stop_only | 1e-10 | 7.7e-12 | 1.0e-8 | 121 | 1 |
| tsit45 | stop_only | 1e-12 | 8.3e-14 | 1.1e-10 | 238 | 1 |
| tsit45 | stop_and_restart | 1e-06 | 6.0e-10 | 1.2e-9 | 63 | 10 |
| tsit45 | stop_and_restart | 1e-08 | 4.2e-10 | 5.5e-10 | 82 | 10 |
| tsit45 | stop_and_restart | 1e-10 | 7.1e-12 | 9.1e-12 | 122 | 10 |
| tsit45 | stop_and_restart | 1e-12 | 8.2e-14 | 1.1e-13 | 237 | 10 |
| bdf | no_propagated_breakpoints | 1e-06 | 4.1e-6 | 2.0e-5 | 223 | 1 |
| bdf | no_propagated_breakpoints | 1e-08 | 5.9e-8 | 7.3e-8 | 396 | 1 |
| bdf | no_propagated_breakpoints | 1e-10 | 3.6e-10 | 8.3e-10 | 638 | 1 |
| bdf | no_propagated_breakpoints | 1e-12 | 1.8e-11 | 3.4e-11 | 857 | 1 |
| bdf | without_bolus_propagation | 1e-06 | 3.9e-8 | 9.1e-6 | 357 | 5 |
| bdf | without_bolus_propagation | 1e-08 | 2.0e-9 | 7.7e-8 | 532 | 5 |
| bdf | without_bolus_propagation | 1e-10 | 5.2e-10 | 1.9e-9 | 743 | 5 |
| bdf | without_bolus_propagation | 1e-12 | 1.5e-11 | 3.5e-11 | 1037 | 5 |
| bdf | stop_only | 1e-06 | 4.0e-6 | 1.9e-5 | 290 | 1 |
| bdf | stop_only | 1e-08 | 2.4e-8 | 1.8e-7 | 445 | 1 |
| bdf | stop_only | 1e-10 | 1.9e-10 | 1.8e-9 | 567 | 1 |
| bdf | stop_only | 1e-12 | 9.0e-12 | 4.6e-11 | 933 | 1 |
| bdf | stop_and_restart | 1e-06 | 3.9e-8 | 4.3e-8 | 416 | 10 |
| bdf | stop_and_restart | 1e-08 | 2.0e-9 | 6.1e-9 | 611 | 10 |
| bdf | stop_and_restart | 1e-10 | 5.2e-10 | 6.4e-10 | 738 | 10 |
| bdf | stop_and_restart | 1e-12 | 1.5e-11 | 1.6e-11 | 1050 | 10 |
<!-- dde-dose:end -->

Restarting at the bolus's propagated breakpoints cuts the error after $t_d + \tau$ at tolerance
1e-6, from 4.6e-5 to 1.2e-9 under tsit45 and from 9.1e-6 to 4.3e-8 under BDF. Stopping there
without a restart is no better than ignoring the breakpoint. tsit45's first-same-as-last stage
carries the left-hand $f$ across the stop, and BDF's difference array carries the history across
it.

### First-order sensitivities

The linear problem, with $a = -0.4$, $b = -0.5$ and the lag $\tau = 1$ as a parameter, is checked
against the exact closed form:

<!-- dde-linear:start -->
| fixture | stepper | jump correction | tolerance | value | d/da | d/db | d/dtau |
|---|---|---|---|---|---|---|---|
| no order-0 source | tsit45 | yes | 1e-08 | 1.3e-10 | 3.5e-10 | 1.1e-9 | 2.4e-10 |
| no order-0 source | tsit45 | yes | 1e-10 | 1.4e-12 | 3.8e-12 | 1.2e-11 | 3.0e-12 |
| no order-0 source | tsit45 | no | 1e-08 | 1.3e-10 | 3.5e-10 | 1.1e-9 | 2.4e-10 |
| no order-0 source | tsit45 | no | 1e-10 | 1.4e-12 | 3.8e-12 | 1.2e-11 | 3.0e-12 |
| no order-0 source | bdf | yes | 1e-08 | 9.4e-9 | 5.7e-8 | 4.0e-8 | 5.0e-8 |
| no order-0 source | bdf | yes | 1e-10 | 2.7e-10 | 1.7e-9 | 1.0e-9 | 6.3e-10 |
| no order-0 source | bdf | no | 1e-08 | 9.4e-9 | 5.7e-8 | 4.0e-8 | 5.0e-8 |
| no order-0 source | bdf | no | 1e-10 | 2.7e-10 | 1.7e-9 | 1.0e-9 | 6.3e-10 |
| x(0) = 2, history 0 | tsit45 | yes | 1e-08 | 1.8e-10 | 4.8e-10 | 1.5e-9 | 3.2e-10 |
| x(0) = 2, history 0 | tsit45 | yes | 1e-10 | 2.2e-12 | 4.7e-12 | 1.8e-11 | 3.1e-12 |
| x(0) = 2, history 0 | tsit45 | no | 1e-08 | 1.8e-10 | 4.8e-10 | 1.5e-9 | 7.2e-1 |
| x(0) = 2, history 0 | tsit45 | no | 1e-10 | 2.2e-12 | 5.1e-12 | 1.8e-11 | 7.2e-1 |
| x(0) = 2, history 0 | bdf | yes | 1e-08 | 8.4e-9 | 1.8e-8 | 2.9e-8 | 7.6e-9 |
| x(0) = 2, history 0 | bdf | yes | 1e-10 | 2.6e-10 | 1.8e-9 | 1.3e-9 | 1.2e-9 |
| x(0) = 2, history 0 | bdf | no | 1e-08 | 8.4e-9 | 1.8e-8 | 2.9e-8 | 7.2e-1 |
| x(0) = 2, history 0 | bdf | no | 1e-10 | 3.2e-10 | 9.3e-10 | 1.4e-9 | 7.2e-1 |
| bolus at 0.7 | tsit45 | yes | 1e-08 | 1.8e-10 | 4.1e-10 | 1.5e-9 | 5.7e-8 |
| bolus at 0.7 | tsit45 | yes | 1e-10 | 2.1e-12 | 4.7e-12 | 1.9e-11 | 1.4e-10 |
| bolus at 0.7 | tsit45 | no | 1e-08 | 1.7e-10 | 4.0e-10 | 1.5e-9 | 7.4e-1 |
| bolus at 0.7 | tsit45 | no | 1e-10 | 2.1e-12 | 4.7e-12 | 1.9e-11 | 7.4e-1 |
| bolus at 0.7 | bdf | yes | 1e-08 | 4.2e-9 | 2.8e-8 | 7.6e-9 | 1.5e-8 |
| bolus at 0.7 | bdf | yes | 1e-10 | 3.8e-10 | 1.0e-9 | 1.3e-9 | 4.4e-10 |
| bolus at 0.7 | bdf | no | 1e-08 | 3.6e-9 | 2.4e-8 | 7.6e-9 | 7.4e-1 |
| bolus at 0.7 | bdf | no | 1e-10 | 4.0e-10 | 1.1e-9 | 1.2e-9 | 7.4e-1 |
<!-- dde-linear:end -->

**The defect.** Wherever an order-0 jump of $x$ at $t_j$ propagates through a parameter lag, the
sensitivity itself jumps at $t_j + \tau$ by $(f^- - f^+)\,\partial\tau/\partial p$. Order-0 jumps
include a bolus and a start that differs from the history. Without that jump correction,
$\partial y / \partial \tau$ is wrong by 0.72 to 0.74 here. The ordinary PK case of a zero history
with a dose at $t_0$ is one of these fixtures.

<!-- dde-kink:start -->
At an observation on the moving breakpoint ($t_{obs} = t_d + \tau = 1.7$) the closed form's one-sided derivatives in $\tau$ are -0.178 (forward) and 0.622 (backward). They differ by 0.799999, the predicted sensitivity jump 0.8: the record is continuous in $\tau$ with no derivative there.
<!-- dde-kink:end -->

The nonlinear delayed feedback model is $x' = -k x + r / (1 + (x(t - \tau)/K)^4)$, with a bolus
at 5, checked against the RK4 oracle:

<!-- dde-feedback:start -->
Oracle: fixed-step RK4, Richardson estimate 8.7e-12, 3843 steps; finite-difference reference estimate 3.3e-10.

| stepper | jump correction | tolerance | value | k | r | K | tau | steps | wall (us) |
|---|---|---|---|---|---|---|---|---|---|
| tsit45 | yes | 1e-06 | 5.3e-8 | 3.9e-7 | 8.2e-8 | 2.2e-7 | 7.7e-7 | 138 | 408 |
| tsit45 | yes | 1e-08 | 8.1e-10 | 6.1e-9 | 1.5e-9 | 1.3e-9 | 5.8e-9 | 265 | 719 |
| tsit45 | yes | 1e-10 | 1.8e-11 | 8.6e-11 | 4.1e-11 | 3.8e-11 | 6.9e-10 | 601 | 1620 |
| tsit45 | no | 1e-06 | 5.9e-8 | 4.2e-7 | 8.2e-8 | 2.8e-7 | 1.0e0 | 137 | 383 |
| tsit45 | no | 1e-08 | 9.4e-10 | 6.2e-9 | 1.5e-9 | 1.3e-9 | 1.0e0 | 267 | 706 |
| tsit45 | no | 1e-10 | 2.1e-11 | 8.9e-11 | 4.1e-11 | 3.8e-11 | 1.0e0 | 585 | 1483 |
| bdf | yes | 1e-06 | 1.7e-6 | 1.5e-5 | 3.9e-6 | 7.6e-6 | 2.4e-5 | 880 | 1170 |
| bdf | yes | 1e-08 | 2.4e-8 | 3.1e-7 | 6.6e-8 | 6.5e-8 | 3.6e-7 | 1464 | 1932 |
| bdf | yes | 1e-10 | 7.5e-10 | 1.1e-8 | 1.5e-9 | 2.4e-9 | 9.1e-9 | 2556 | 3363 |
| bdf | no | 1e-06 | 1.5e-6 | 1.2e-5 | 4.5e-6 | 7.2e-6 | 1.0e0 | 790 | 1023 |
| bdf | no | 1e-08 | 2.4e-8 | 4.2e-7 | 6.6e-8 | 1.9e-7 | 1.0e0 | 1453 | 1903 |
| bdf | no | 1e-10 | 8.7e-10 | 1.1e-8 | 1.7e-9 | 4.1e-9 | 1.0e0 | 2506 | 3276 |
<!-- dde-feedback:end -->

The two-lag problem is $x' = -0.2x - 0.6\,x(t-1) - 0.3\,x(t-1.7)$, with both lags as parameters:

<!-- dde-two-lags:start -->
Oracle estimate 3.2e-12, finite-difference reference 8.3e-11.

| stepper | tolerance | value | a1 | tau1 | tau2 | steps |
|---|---|---|---|---|---|---|
| tsit45 | 1e-08 | 3.6e-10 | 2.6e-9 | 3.0e-9 | 1.4e-9 | 129 |
| tsit45 | 1e-10 | 8.0e-12 | 4.9e-11 | 1.4e-10 | 1.0e-10 | 202 |
| bdf | 1e-08 | 9.4e-9 | 8.4e-8 | 6.2e-8 | 3.9e-8 | 838 |
| bdf | 1e-10 | 4.2e-10 | 3.8e-9 | 1.7e-9 | 1.3e-9 | 1142 |
<!-- dde-two-lags:end -->

### Memory

The quintic store costs $8(1 + 4w)$ bytes per node and the cubic store $8(1 + 2w)$, where $w$ is
the stored width. The store needs only the lookback window: $\tau_{\max}$ for values and
$2\tau_{\max}$ with a parameter lag.

<!-- dde-memory:start -->
| model | history | stepper | sensitivities | stored width | bytes per node | nodes per unit time | nodes in the lookback window | bytes trimmed | bytes untrimmed |
|---|---|---|---|---|---|---|---|---|---|
| L0 | cubic | tsit45 | no | 1 | 24 | 7.5 | 15 | 360 | 1800 |
| L0 | cubic | tsit45 | yes | 4 | 72 | 7.4 | 21 | 1512 | 5328 |
| L0 | quintic | tsit45 | no | 1 | 40 | 7.7 | 15 | 600 | 3080 |
| L0 | quintic | tsit45 | yes | 4 | 136 | 7.3 | 20 | 2720 | 9928 |
| feedback | quintic | tsit45 | yes | 5 | 168 | 9.1 | 49 | 8232 | 45864 |
| L0 | cubic | bdf | no | 1 | 24 | 32.2 | 73 | 1752 | 7728 |
| L0 | cubic | bdf | yes | 4 | 72 | 41.7 | 110 | 7920 | 30024 |
| L0 | quintic | bdf | no | 1 | 40 | 37.3 | 73 | 2920 | 14920 |
| L0 | quintic | bdf | yes | 4 | 136 | 40.3 | 110 | 14960 | 54808 |
| feedback | quintic | bdf | yes | 5 | 168 | 45.9 | 268 | 45024 | 231504 |
<!-- dde-memory:end -->

### diffsol 0.16.2 facts the driver rests on

<!-- dde-api:start -->
Paths under `diffsol-0.16.2/src/`:

| where | finding |
|---|---|
| `ode_solver/checkpointing.rs:16-23` | HermiteInterpolator<V> holds private ys, ydots, ts vectors |
| `ode_solver/checkpointing.rs:52-54` | HermiteInterpolator::new(ys, ydots, ts) is public: a whole trajectory in one call |
| `ode_solver/checkpointing.rs:91-120` | the only other filler is reset(solver, state0, state1): it clears and re-solves between two checkpoints; there is no push of one accepted step |
| `ode_solver/checkpointing.rs:132-143` | interpolate returns None outside [ts[0], ts[last]] and locates the step by a linear position() scan, and has no left/right choice at a repeated time |
| `lib.rs:419-421` | Checkpointing, CheckpointingPath and HermiteInterpolator are re-exported publicly |
| `ode_solver/method.rs:106-125` | OdeSolverMethod::interpolate / interpolate_dy cover the current step only |
| `ode_solver/bdf.rs:1093-1103` | BDF interpolation refuses a time outside the current step (InterpolationTimeOutsideCurrentStep, InterpolationTimeAfterCurrentTime); the explicit RK steppers do the same (runge_kutta.rs:1094, 1103) |
| `ode_solver/bdf.rs:1476-1477` | BDF's state.dy is diff[:,1] / h, a backward-difference estimate of y', not f(t, y) |
| `ode_solver/problem.rs:98-130` | OdeSolverOptions has no maximum step size: the step bound tau_min must come from stop times |
| `ode_solver/problem.rs:172` | OdeSolverProblem::t0 is a public field: a restart moves t0 and constructs a solver from the same problem, the init closure reading the restart state |
| `ode_solver/bdf.rs:694-731, 1591-1599` | set_stop_time shortens the step to land on the stop within 100 eps (abs(t) + abs(h)) and returns TstopReached; the solver continues after it without a restart |
| `ode_solver/state.rs:801-863` | a constructed solver's first step is min(100 h0, h1) with h0 = 0.01 abs(y)/abs(y') in the error norm (1e-6 when either norm is below 1e-5): a restart where y crosses zero under a tight atol gets a step near 1e-18 |
| `ode_solver/bdf.rs:558-562` | BDF fails with StepSizeTooSmall below minimum_timestep (default 1e-13, problem.rs:139) |
| `ode_solver/builder.rs:192-199` | rhs_implicit takes Fn(&V, &V, T, &mut V) closures with no 'static or Send bound: a closure can read a shared Rc<RefCell<History>> |
<!-- dde-api:end -->

**Verdict: go, with first order.** With the quintic history, restarts at propagated breakpoints
and the jump correction, both tsit45 and BDF converge to the closed form. They give first-order
derivatives with respect to rates and parameter lags that agree with the oracles to between 1e-12
and 2e-8 at tolerance 1e-10, on the linear, feedback and two-lag problems. The spike estimated that second order needs about three times the stored
state, a $3\tau_{\max}$ lookback and a second family of jump corrections. (Slice 2 built second order and above
differently, from time jets of the dynamics with no stored second-order history; `docs/differential-dde.md`.) Limits that remain:

- the cubic store with a step cap was not measured;
- esdirk34, rodas4, the jet steppers, kernel programs and the adjoint were not run with a lag.

Notes: [`notes/dde.md`](notes/dde.md).

## SDE: affine drift with constant diffusion

**Question.** Take $dX = f(X, p)\,dt + G(p)\,dW$, observed as $y = H X + e$. Can MANTRA simulate
it reproducibly? Can it score the linear, constant-diffusion case exactly, with exact derivatives
and Fisher information?

**Methods under test** (`differential_sde_spike.rs`):

- **Simulation.** Euler-Maruyama on a virtual Brownian tree. Each base-grid cell is a `KeyedRng`
  stream keyed by (seed, replicate, subject, driver, cell), so $W(t)$ depends only on $t$.
- **Scoring.** A Kalman innovation likelihood generic over `DualNumber`. Its transition comes from
  `expm_generic`, and its process covariance from a sub-stepped Van Loan exponential with
  doublings.

**Oracle** (`crates/mantra-reference/src/sde.rs`). It builds the records' joint Gaussian from the
mean and covariance functions. Its exponential is a Taylor series with scaling and squaring; its
process covariance is a vectorized Lyapunov flow; its derivatives use its own `Jet3`. It shares no
recursion, exponential or carrier with the filter. Simulation orders are checked against the exact
OU transition and the exact GBM path.

### Simulation

![SDE: strong and weak orders, and the correlation of the two noises as the sampling gap grows](assets/sde_orders_identifiability.svg)

Left and middle, Euler-Maruyama's strong and weak errors against the step beside slope lines; right, the
correlation of the process and measurement noise scales from the exact Kalman information as the records
spread out (the table under "Process against measurement noise").

The test processes are OU ($\theta = 2$) and GBM, with base grid $h = 0.25$. Levels 0 to 8 halve
the step, all on the same tree.

<!-- sde-orders:start -->
2000 replicates on one tree per replicate; base grid h = 0.25.

| level | h | OU strong error | GBM strong error | OU weak error, E[X] | OU weak error, E[X^2] | GBM weak error, E[X] |
|---|---|---|---|---|---|---|
| 0 | 0.25 | 0.0868 | 2.64 | 0.0728 | 0.0561 | 2.33 |
| 1 | 0.125 | 0.0409 | 1.77 | 0.0352 | 0.03 | 1.43 |
| 2 | 0.0625 | 0.0196 | 1.16 | 0.0173 | 0.0153 | 0.806 |
| 3 | 0.0312 | 0.0097 | 0.817 | 0.00855 | 0.00773 | 0.43 |
| 4 | 0.0156 | 0.00483 | 0.555 | 0.00425 | 0.00388 | 0.223 |
| 5 | 0.00781 | 0.00237 | 0.384 | 0.00212 | 0.00194 | 0.113 |
| 6 | 0.00391 | 0.00119 | 0.267 | 0.00106 | 0.000972 | 0.0572 |
| 7 | 0.00195 | 0.00059 | 0.187 | 0.000529 | 0.000486 | 0.0287 |
| 8 | 0.000977 | 0.000289 | 0.134 | 0.000264 | 0.000243 | 0.0144 |
| **fitted slope, levels 2 to 8** |  | **1.012** | **0.524** | **1.004** | **0.997** | **0.971** |

20000 Monte Carlo replicates at levels 0 to 5: the z-score of E[X^2] against Euler-Maruyama's own law lies between -0.44 and -0.39; against the exact law it runs from -19.2 at level 0 to -1.09 at level 5.
<!-- sde-orders:end -->

With additive noise, Euler-Maruyama coincides with Milstein and has strong order 1, as the OU
column shows. Order 1/2 appears only with state-dependent diffusion (GBM). The Monte Carlo
replicates confirm that the simulator draws Euler-Maruyama's own law. They separate that law from
the exact one where the bias exceeds the Monte Carlo error.

Inserting an observation must not change any other point. The test uses the
`two_compartment_iv_bolus` drift with two named drivers. Records are inserted at 3.1234, at
1.70001 (in the same solver cell as the existing 1.7) and at 0.515625 (an exact node).

<!-- sde-insertion:start -->
200 replicates, base grid h = 0.25, solver level 2; inserted records at 3.1234, 1.70001, 0.515625.

| compared | values | differing |
|---|---|---|
| tree: solver-grid states | 51400 | **0** |
| tree: original observation states | 1800 | **0** |
| tree: level-grid value against point query, every node | 104000 | **0** |
| naive (one stream per driver, observations as step boundaries): grid states | 51400 | 49600 |
| naive: observation states | 1800 | 1400 |

The tree's law at off-node times over 20000 replicates: E[W(t)^2] = t at 0.3, 1.7, 1.70001, 3.1234, 5.55, 1.75 with largest absolute z 1.12; the increment from 1.7 to 1.70001 has mean square 1.0088e-5 against 1.0e-5 (z = 0.88).
<!-- sde-insertion:end -->

The strong-order replicates were run at 1, 2 and 8 threads through
`mantra_exec::map_outer(Axis::Replicate)`:

<!-- sde-threads:start -->
| replicates | differing, 1 against 2 threads | differing, 1 against 8 threads |
|---|---|---|
| 2000 | 0 | 0 |
<!-- sde-threads:end -->

With zero diffusion, Euler-Maruyama equals deterministic Euler on the same grid, bit for bit:

<!-- sde-zero:start -->
| h | states differing from deterministic Euler | max relative distance to exact | to simulate_subject, integrator |
|---|---|---|---|
| 0.25 | 0 | 0.0715 | 0.0715 |
| 0.125 | 0 | 0.0348 | 0.0348 |
| 0.0625 | 0 | 0.0171 | 0.0171 |
| 0.03125 | 0 | 0.00851 | 0.00851 |
| 0.015625 | 0 | 0.00424 | 0.00424 |
| 0.0078125 | 0 | 0.00212 | 0.00212 |
| 0.00390625 | 0 | 0.00106 | 0.00106 |

Slope 1.012. `simulate_subject` with the integrator backend is 1.27e-7 from the exact solution; the auto backend (matrix exponential) 4.2e-15.
<!-- sde-zero:end -->

So an SDE simulation at zero diffusion is a first-order Euler path, still 1e-3 from MANTRA's ODE
solution at $h = 1/256$. It must never stand in for the ODE trajectory.

### The exact likelihood

**The defect.** Van Loan's block holds $e^{-A\,dt}$, which grows as $e^{|\lambda_{\max}| dt}$. The
spike tested a single block exponential over the whole gap against the sub-step form. The model is
oral one-compartment with $k = 0.15$:

<!-- sde-van-loan:start -->
same drift, Q = diag(4, 4); reference: mantra_reference::sde covariance function at one time.

| ka | dt | ka dt | single block: central variance relative error | sub-step and doublings: relative error (doublings) |
|---|---|---|---|---|
| 1.5 | 24 | 36 | 2.7e-3 | 7.8e-15 (7) |
| 10 | 12 | 120 | 3.2e33 (variance -8.3e34) | 3.2e-14 (8) |
| 10 | 24 | 240 | 9.4e84 (variance -2.5e86) | 3.5e-14 (9) |
| 10 | 48 | 480 | 2.1e187 (variance -5.6e188) | 3.5e-14 (10) |
| 10 | 70 | 700 | 2.5e282 | 4.6e-14 (11) |
| 10 | 72 | 720 | not finite | 4.4e-14 (11) |
| 10 | 96 | 960 | not finite | 3.5e-14 (11) |

With noise on the central compartment only, the single block's largest relative error up to ka dt = 960 is 2.9e-13; the sub-step form's is 3.2e-14.
<!-- sde-van-loan:end -->

The defect hides in a central-only test, because the fast mode is never driven there. The Kalman
law uses the sub-step form: Van Loan on $\tau = dt / 2^s$ with $\lVert A \rVert_\infty \tau \le
1/2$, then $s$ doublings.

The Kalman law is compared with the oracle on records drawn from the exact law. Each difference is
scaled as $|a - b| / (1 + |b|)$.

<!-- sde-kalman:start -->
| design | records | value against the oracle | gradient against the oracle score | gradient against differences | Hessian against the oracle observed information | Hessian against differences of the gradient | third derivatives against differences of the Hessian | gradient pass | Hessian pass | third-order pass |
|---|---|---|---|---|---|---|---|---|---|---|
| OU, gap 0.25 | 24 | 4.8e-16 | 1.6e-14 | 1.2e-10 | 1.9e-14 | 1.9e-10 | 5.8e-10 (20) | 0.557 ms | 0.422 ms | 3.26 ms |
| OU, gap 2 | 24 | 1.3e-15 | 1.5e-14 | 4.2e-10 | 5.1e-15 | 7.4e-11 | 2.4e-10 (20) | 0.167 ms | 0.398 ms | 2.15 ms |
| PK, rich, 11 records | 11 | 7.3e-13 | 1.1e-12 | 4.6e-9 | 5.9e-13 | 2.0e-9 | 2.3e-9 (20) | 0.271 ms | 0.706 ms | 3.94 ms |
| PK, sparse to 48 h | 4 | 1.4e-13 | 1.2e-13 | 1.1e-9 | 1.7e-13 | 1.3e-9 | 2.6e-10 (20) | 0.111 ms | 0.255 ms | 1.66 ms |

The third-order pass reproduces the first- and second-order passes' gradient and Hessian to 1.6e-15. With the diffusion at zero (pk rich 11 records, sigma_w = exp(-800) = 0) the Kalman law and the independent `additive_normal` records agree to 2.3e-14 relative.
<!-- sde-kalman:end -->

The Monte Carlo mean of the Hessian, over record sets drawn from the exact law, matches the
oracle's exact Fisher information:

<!-- sde-fisher:start -->
| design | record sets | largest absolute z over data-dependent entries | largest deviation over sqrt(I_ii I_jj) |
|---|---|---|---|
| OU, gap 0.25 | 4000 | 1.06 | 0.008 |
| PK, rich, 11 records | 4000 | 2.16 | 0.017 |
<!-- sde-fisher:end -->

That match is a Monte Carlo check, not an exact expected-information operator. The production
slice builds the operator itself, as the sensitivity filter.

### Process against measurement noise

Every quantity in this section is the exact Fisher information of one subject's records, with no
random effect. It comes from the oracle.

<!-- sde-ou:start -->
Coordinates (ln_theta, mu, ln_sigma_w, ln_sigma_e); truth theta 1, mu 1, sigma_w 0.5, sigma_e 0.3, X0 3; 24 records at gap * (1..24), gap in units of 1/theta.

| gap x theta | eigenvalues | condition number | corr(ln sigma_w, ln sigma_e), all estimated | same, theta and mu known | SE ln theta | SE ln sigma_w | SE ln sigma_e | smallest eigenvector |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 39.7, 5.88, 2.53, 0.0188 | 2.11e3 | -0.317 | -0.274 | 3.79 | 0.777 | 0.168 | (0.52, 0.85, 0.06, -0.00) |
| 0.05 | 35.5, 10.9, 3.75, 0.254 | 140 | -0.384 | -0.357 | 1.23 | 0.575 | 0.183 | (0.61, 0.78, 0.14, -0.02) |
| 0.1 | 31.4, 15, 4.94, 1.19 | 26.4 | -0.464 | -0.439 | 0.676 | 0.496 | 0.206 | (0.71, 0.64, 0.29, -0.05) |
| 0.2 | 27.4, 20.9, 6.77, 2.61 | 10.5 | -0.574 | -0.545 | 0.49 | 0.462 | 0.25 | (0.70, 0.34, 0.59, -0.19) |
| 0.5 | 40.2, 25.3, 7.81, 2.1 | 19.1 | -0.762 | -0.728 | 0.459 | 0.52 | 0.397 | (0.51, 0.08, 0.72, -0.46) |
| 1 | 66.1, 27.1, 5.33, 0.828 | 79.8 | -0.896 | -0.885 | 0.537 | 0.765 | 0.747 | (0.35, 0.03, 0.68, -0.64) |
| 2 | 94.1, 28.5, 1.91, 0.119 | 791 | -0.973 | -0.983 | 0.857 | 1.86 | 2.18 | (-0.19, -0.01, -0.64, 0.75) |
| 4 | 109, 28.7, 0.126, 0.00233 | 4.69e4 | -0.994 | -1.000 | 3.23 | 12.7 | 16.3 | (-0.09, -0.00, -0.61, 0.79) |
| 8 | 112, 28.7, 1.63e-4, 8.09e-7 | 1.38e8 | -0.998 | -1.000 | 88.2 | 666 | 890 | (-0.05, -0.00, -0.60, 0.80) |
<!-- sde-ou:end -->

Dense sampling separates the two noises. Sparse sampling informs only their sum. The correlation
passes -0.9 between gaps of $1/\theta$ and $2/\theta$ and reaches -0.998 at $8/\theta$, where
$\theta$ is lost with them. The same holds for oral one-compartment PK with process noise on the
central compartment:

<!-- sde-pk:start -->
Coordinates (ln_ka, ln_k, ln_sigma_w, ln_sigma_e).

| design | records | eigenvalues | condition number | corr(ln sigma_w, ln sigma_e) | largest SE of ln ka, ln k | SE ln sigma_w | SE ln sigma_e |
|---|---|---|---|---|---|---|---|
| every 0.25 h to 24 h | 96 | 434, 162, 128, 19.7 | 22 | -0.40 | 0.08 | 0.22 | 0.10 |
| rich, 11 samples | 11 | 357, 144, 11, 3.01 | 118 | -0.57 | 0.08 | 0.46 | 0.46 |
| sparse: 1, 4, 12, 24 h | 4 | 133, 105, 4.41, 0.338 | 392 | -0.80 | 0.10 | 0.87 | 1.56 |
| sparse: 2, 12, 24, 48 h | 4 | 79.9, 6.3, 4.74, 0.083 | 963 | -0.93 | 0.40 | 1.30 | 3.25 |
<!-- sde-pk:end -->

The kinetic block stays informed in every design. The weak direction is the split of the noise.
Information adds across subjects, but the per-subject correlation does not improve, so every SDE
fit reports the pair by name.

### pharmsol, read only

<!-- sde-pharmsol:start -->
| repository | version | commit | license | executed | files read |
|---|---|---|---|---|---|
| https://github.com/LAPKB/pharmsol | 0.31.0 | `1b57114b4578` | GPL-3.0 | no | `src/simulator/equation/sde/mod.rs`, `src/simulator/equation/sde/em.rs`, `src/simulator/equation/sde/native.rs`, `src/simulator/equation/sde/tests.rs` |

Not executed: building the clone was refused by the session's permission policy; every finding is from reading the source.
<!-- sde-pharmsol:end -->

Read from the source alone: pharmsol estimates an SDE likelihood with a bootstrap particle filter
over an adaptive Euler-Maruyama scheme. It has no exact linear case, no derivatives and no
invariance under observation insertion. Its license rules out reuse, and no code was copied.

**Verdict: go, for the affine, constant-diffusion class**, with three amendments the plan did not
state:

- the sub-stepped Van Loan covariance;
- a subject-level law whose innovations are its record terms;
- a named report of the process and measurement noise confounding.

Limits that remain:

- exact transition sampling is deferred;
- state-dependent diffusion, EKF and particle filters are out of scope;
- the fourth order was not measured.

Notes: [`notes/sde.md`](notes/sde.md).
