# Spike E2 (issue #22): a bounded 1D reaction-diffusion PDE as a lowered `generic_ode`

**Question.** Can $u_t = D\,u_{xx} + R(u, p)$ on a fixed domain $[0, L]$ run and be differentiated in
MANTRA when it is lowered, offline, to an ordinary `generic_ode` package of cell-centred finite
volumes? What does the conditional expected Fisher information say about the design?

**Verdict: go, for a bounded production slice**, under the conditions in "Proposed production
slice" below. The lowered package compiles, simulates and differentiates through the engine with no
code change. Every observation operator converges at second order in space against independent
closed forms. The time error separates from the space error and follows the integrator's
tolerance. The amount is conserved to rounding. Forward sensitivities agree with central
differences to about $2\times10^{-9}$. The design ranking is identical from 16 cells up. Three
things this spike found must be decided or fixed before a production slice:

- the sparse LU path keeps $N^3$ doubles of memory per solve and is slower than dense on this
  problem;
- endpoints must own disjoint residual parameters, so K sensor positions need K endpoints;
- the grammar has no literal with a unit, so the mesh width cannot be written as a constant.

Artifacts:

- Generator (the offline lowering): module `lowering` in
  `crates/mantra-engine/examples/differential_pde_spike.rs`.
- Oracle: `crates/mantra-reference/src/pde.rs`. It holds the Fourier series for zero flux and for
  Dirichlet with their exact $D$ derivatives, a manufactured solution with its source, and the
  Robin steady state. It does no time stepping and no spatial discretization.
- Report: `validation/differential_classes/reports/pde.json`. Every number below is in it.
- Generated packages (16 cells) and an events document:
  `validation/differential_classes/fixtures/pde/`. The released `mantra` binary runs
  `inspect-model` and `simulate` on them, through the events' unit boundary.
- Run: `cargo run --release -p mantra-engine --example differential_pde_spike`. It takes 135 s
  on this machine, 126 s of which is the cost section.

## The lowering

The cell averages $u_i$ on a uniform mesh, with $dx = L/N$ and centres $x_i = (i + 1/2)\,dx$, are
the `generic_ode` states. Each derivative is the flux balance

$$\frac{du_i}{dt} = \frac{F_{i-1/2} - F_{i+1/2}}{dx} + R(u_i) + S_i(t).$$

The face fluxes are written as follows:

| Face | Flux written |
|---|---|
| Interior face | $-D\,(u_{i+1} - u_i)/dx$ |
| Zero-flux boundary | none |
| Dirichlet boundary | $-D\,(g - u)/(dx/2)$, across the half cell |
| Robin boundary (inward flux $h\,(u_{ext} - u_b)$) | $(u_{ext} - u)/(1/h + dx/(2D))$, with $u_b$ eliminated |

The reaction is $-K u$ or $-V_{max} u/(K_M + u)$. The initial field is the exact cell average of
the declared profile, written as literal `initial_state` values.

Observations are declared outputs, linear in the states:

- **Point.** A point linearly interpolates between centres. Inside the first or last half cell it
  interpolates towards the boundary value the condition implies: the cell itself under zero flux,
  $g$ under Dirichlet, and $(h u_{ext} + (2D/dx)\,u)/(h + 2D/dx)$ under Robin. The Robin case is
  the only one whose weights read parameters.
- **Average.** An average integrates the piecewise-constant cell values.

Compilation proves the linear-reaction packages affine and runs them on the matrix exponential
(`proved_affine_matrix_exponential_backend`, 46 nonzero rates at 16 cells). Michaelis-Menten
packages, and the manufactured source, which reads `time`, run on the integrator.

Package size is linear in $N$: about 1.07 kB per cell, 1.1 MB at 1024 cells. So is compile time:
about 0.7 ms per cell, 0.75 s at 1024 cells.

## Measurements

The settings were $L = 1$ cm, $D = 0.05$ cm²/h, $K = 0.2$ /h, $V_{max} = 0.5$ mg/L/h and
$K_M = 1$ mg/L. Robin used $h = 0.3$ cm/h with $u_{ext} = 2$. The record times were 0.5, 1, 2, 4
and 8 h. Each error is the maximum over the record times of $|\text{prediction} - \text{closed
form}|$.

The five observations are:

- the interior point $x = 0.30$;
- the near-boundary point $x = 0.02$, inside the first half cell for $N \le 16$;
- an aligned average over $[0.25, 0.50]$;
- an unaligned average over $[0.13, 0.71]$;
- the whole-domain average.

### Spatial convergence (matrix exponential, exact in time)

**Zero flux with linear decay** against the cosine series, from a smoothstep initial field:

| N | P 0.30 | P 0.02 | avg [0.25, 0.50] | avg [0.13, 0.71] | avg [0, L] |
|---|---|---|---|---|---|
| 8 | 2.36e-3 | 7.11e-3 | 5.82e-4 | 2.12e-3 | 4.6e-15 |
| 16 | 9.71e-4 | 1.26e-3 | 1.46e-4 | 4.85e-4 | 1.0e-13 |
| 32 | 1.32e-4 | 2.68e-4 | 3.64e-5 | 8.25e-5 | 2.6e-14 |
| 64 | 6.32e-5 | 8.88e-5 | 9.09e-6 | 2.10e-5 | 7.3e-13 |
| 128 | 8.51e-6 | 9.95e-6 | 2.27e-6 | 1.60e-6 | 1.5e-12 |
| 256 | 3.91e-6 | 7.25e-6 | 5.68e-7 | 6.95e-7 | 1.1e-11 |
| mean order, 8 to 256 | 1.85 | 1.99 | **2.00** | 2.32 | exact |

**Mean order from 8 to 256 cells on the other cases:**

| Case | P 0.30 | P 0.02 | avg [0.25, 0.50] | avg [0.13, 0.71] | avg [0, L] |
|---|---|---|---|---|---|
| Dirichlet, linear decay, against the sine series | 1.79 | 1.66 | 2.00 | 1.74 | 2.00 |
| Manufactured solution with Michaelis-Menten (BDF, `rtol` 1e-12) | 1.86 | 1.99 | 2.00 | 2.32 | 2.00 |
| Robin left, zero-flux right, linear decay, steady state at 400 h | 1.74 | 1.97 | 2.00 | 2.91 | 2.00 |

With BDF at `rtol 1e-12` / `atol 1e-14`, the integrator gives the same errors as the exponential
to every printed digit, up to 128 cells.

The scheme is second order. Aligned averages show exactly 2.0 at every doubling.

**Point observations do not converge monotonically under doubling.** At $x = 0.30$ the order
alternates 1.3, 2.9, 1.1, 2.9, 1.1. Linear interpolation's error is about
$\tfrac12\,\theta(1-\theta)\,dx^2\,u_{xx}$, where $\theta$ is the point's fractional position
between centres. As $N$ doubles, $\theta$ cycles through 0.3, 0.1, 0.7, 0.9, 0.3. Over two
doublings the order is 2.0 (16 to 64: 15.4x; 32 to 128: 15.5x). Under Robin, errors of opposite
sign cancel at single meshes, and a point error even grew from 64 to 128 cells
($7.1\times10^{-6}$ to $2.3\times10^{-5}$) before falling at 256. A mesh-refinement check that
compares N with 2N at a point can therefore report any order from negative (-1.7) to 5. See "Mesh in the
package" below.

### Time tolerance at a fixed mesh (N = 64, BDF)

| `rtol` (`atol` = `rtol`/100) | Linear: error vs the same mesh's exponential | Michaelis-Menten with source: error vs `rtol` 1e-13 |
|---|---|---|
| 1e-4 | 6.6e-5 | 9.0e-7 |
| 1e-6 | 1.5e-6 | 2.6e-7 |
| 1e-8 (default) | 5.2e-8 | 1.8e-8 |
| 1e-10 | 1.2e-9 | 6.6e-10 |
| 1e-12 | 2.7e-11 | 2.0e-11 |

The spatial error on this mesh is $8.9\times10^{-5}$ (linear) and $1.2\times10^{-4}$
(manufactured). At the default tolerance the time error is about 1700 times below the spatial
error. At `rtol 1e-4` it is the same size. The two errors are measured apart: the time error
against the semi-discrete system's own exact solution, the space error with the time error
removed.

### Conservation (zero flux, no reaction)

The maximum relative drift of the whole-domain average over 0.1 to 64 h was:

- **BDF:** at most $4.4\times10^{-16}$ at each tolerance measured (`rtol` 1e-4, 1e-8 and 1e-12,
  dense; 1e-8, sparse), at 16, 64 and 128 cells. A linear multistep method conserves linear
  invariants exactly, so the tolerance does not matter.
- **Matrix exponential:** $3\times10^{-13}$, $1.5\times10^{-11}$ and $6.5\times10^{-11}$ at 16,
  64 and 128 cells. This is rounding in the Padé exponential, growing with N.

The initial projection is exact, so the discrete mass equals the exact mass. The engine's
whole-domain average has $|\partial/\partial\log D| \le 4.5\times10^{-13}$, against an exact
derivative of zero.

### Sensitivities

The engine's forward first-order derivatives, in the declared chart (log of every positive
parameter), at 32 cells, were compared with central differences in the same coordinate.

| Case | Solver | Coordinate | max \|engine - FD\| / max \|engine\| |
|---|---|---|---|
| zero flux, linear | exponential (FD step 1e-5) | log D, log K | 5.9e-8, 9.0e-9 (FD truncation) |
| zero flux, linear | BDF 1e-12 | log D, log K | 2.1e-9, 1.9e-9 |
| zero flux, Michaelis-Menten | BDF 1e-12 | log D, log VMAX, log KM | 2.0e-9, 2.7e-9, 6.9e-10 |
| Robin left, Dirichlet right, Michaelis-Menten | BDF 1e-12, dense | log D, log VMAX, log KM, log H | 2.2e-9, 1.3e-9, 1.9e-9, 1.4e-9 |
| same | BDF 1e-12, sparse | same | identical to the printed digits |

**Against the closed-form derivatives** $\partial u/\partial\log D$ and $\partial u/\partial\log K$
(zero flux, linear), the engine's derivative differs by the mesh's own error. The largest absolute
difference was:

| N | log D | log K |
|---|---|---|
| 16 | 7.2e-4 | 1.4e-4 |
| 32 | 1.6e-4 | 2.8e-5 |
| 64 | 4.9e-5 | 1.0e-5 |
| 128 | 7.9e-6 | 1.4e-6 |

That is second order. The derivative of the semi-discrete model converges to the derivative of the
PDE.

**Random effect on D** ($D_i = D\,e^{\eta}$, Michaelis-Menten, 32 cells, BDF 1e-12): the
first-order $\partial/\partial\eta$ agrees with central differences to $2.0\times10^{-9}$. The
second-order $\partial^2/\partial\eta^2$ (`simulate_subject_with_second_order_sensitivities`,
forward-over-forward) agrees with central differences of the first-order derivative to
$3.4\times10^{-8}$.

### Conditional expected Fisher information and the design

**Law and target.** The law is additive normal with SD 0.05 mg/L, held. For a constant-variance
Gaussian the residual block is orthogonal to the mean block, so holding it is exact for the
structural block. The quantity is the **expected Fisher information of the records**,
$J^\top S^{-1} J$ with $S = \mathrm{SD}^2 I$. $J$ is the derivative of the predicted means in the
plan's fixed chart: (log D, log VMAX, log KM), or (log D, log K). No random effect is declared,
so the conditional and marginal informations coincide; with one declared, this is the information
at fixed $\eta$. $L$ is held: it is mesh geometry (see "Refusals").

**Design space.** The candidates are 21 sensor positions $x = 0, 0.05, \dots, 1$. Each sensor is
read at 0.5, 1, 2, 4 and 8 h. The criterion is the log determinant.

**Zero flux with Michaelis-Menten, 128 cells, one sensor over the schedule:**

| x | log det | condition | corr(D, VMAX) | corr(D, KM) | corr(VMAX, KM) |
|---|---|---|---|---|---|
| 0 | 7.44 | 1.2e3 | +0.77 | +0.72 | 0.995 |
| 0.25 | 6.77 | 1.3e3 | +0.81 | +0.77 | 0.995 |
| 0.45 | 3.97 | 6.8e3 | +0.85 | +0.81 | 0.995 |
| **0.50** | **-0.48** | **5.8e5** | +0.15 | +0.39 | 0.961 |
| 0.55 | 3.55 | 1.3e4 | -0.91 | -0.87 | 0.995 |
| 0.75 | 6.90 | 1.7e3 | -0.92 | -0.88 | 0.995 |
| 1.0 | 7.71 | 1.5e3 | -0.92 | -0.89 | 0.994 |

The correlations are those of the inverse information.

- **D against the reaction.** One sensor confounds D with the reaction ($|r| = 0.72$ to $0.92$).
  The sign flips across the midpoint, where the field changes the direction it moves.
- **Both ends.** The full design, every position at every time, brings $\mathrm{corr}(D,
  \cdot)$ down to $-0.30$. Its eigenvalues are $1.03\times10^4$, 242 and 30.5, a condition number
  of 339.
- **What sets the condition number.** It is $V_{max}$ against $K_M$, with correlation $0.991$
  over the full design. The field stays near $K_M$, so the kinetics never saturate. D is
  separable; the two reaction parameters are not.
- **One snapshot.** All 21 positions at a single time give a nearly singular information
  (condition $10^6$ at 0.5 h, $4\times10^{12}$ at 8 h). Spatial spread separates D; temporal
  spread is what separates the reaction parameters.
- **An exact structural null.** For the linear model the information at $x = L/2$ has rank one
  (condition $3\times10^{27}$, smallest eigenvalue $10^{-25}$). The smoothstep initial field holds
  only odd cosine modes, all of which vanish at $L/2$, so $u(L/2, t) = \bar u\,e^{-Kt}$ whatever
  D is. Under Michaelis-Menten the nonlinearity breaks the symmetry only weakly (condition
  $5.8\times10^5$). The same holds for the whole-domain average under zero flux and linear
  decay: it carries no information on D at all. The engine's derivative there is below
  $5\times10^{-13}$. The information operator must report such a null, never ridge it (#106).

**Design ranking against the mesh.** Both models; "pairs" are the 210 two-sensor designs.

| Meshes compared | Spearman, single sensors | Spearman, pairs | Top 3 single | Best pair | max \|change in log det\|, single |
|---|---|---|---|---|---|
| 16 / 32 (Michaelis-Menten) | 0.9987 | 0.99998 | identical (x = 1, 0.95, 0.9) | (0, L), identical | 2.2e-2 |
| 32 / 64 | 1.0000 | 0.99999 | identical | identical | 5.4e-3 |
| 64 / 128 | 1.0000 | 1.00000 | identical | identical | 1.3e-3 |
| 16 / 32 (linear) | 1.0000 | 0.99991 | identical (x = 1, 0, 0.95) | (0, L), identical | 1.4e-2 |
| 64 / 128 (linear) | 1.0000 | 0.99999 | identical | identical | 8.0e-4 |

The ranking is stable from 16 cells up. The information itself converges at second order: the
change in log det falls fourfold per doubling.

### Cost as N grows

Every row is one child process under `/usr/bin/time -l`. The model is zero flux with
Michaelis-Menten, two outputs at five times, `rtol 1e-8`. The first-order solves carry four chart
coordinates (D, L, VMAX, KM). Times are medians.

| Solve | N = 16 | 64 | 128 | 256 | 512 | Growth, 128 to 512 |
|---|---|---|---|---|---|---|
| BDF dense, value | 0.64 ms | 4.6 ms | 15 ms | 64 ms | 320 ms | about $N^{2.2}$ |
| BDF sparse, value | 0.82 ms | 7.8 ms | 24 ms | 117 ms | 673 ms | about $N^{2.4}$ |
| BDF dense, first order | 2.3 ms | 19 ms | 69 ms | 327 ms | 1.44 s | about $N^{2.2}$ |
| BDF sparse, first order | 2.7 ms | 25 ms | 79 ms | 355 ms | 2.15 s | |
| Rodas4 dense / sparse, first order | 46 / 75 ms | 0.91 / 1.08 s | 4.5 / 4.5 s | not run | not run | |
| Tsit45 (explicit), value | 2.0 ms | 127 ms | **fails** | | | `StepBudgetExceeded` |
| Matrix exponential (linear decay), value | 0.05 ms | 3.2 ms | 29 ms | 241 ms | not run | about $N^{3.1}$ (128 to 256) |
| Matrix exponential, first order | 1.1 ms | 71 ms | 0.60 s | 5.1 s | not run | about $N^{3.1}$ (128 to 256) |

Peak resident memory, in MB:

| Solve | N = 128 | 256 | 512 |
|---|---|---|---|
| BDF dense, first order | 29 | 56 | 146 |
| BDF sparse, value | 213 | 722 | 5494 |
| BDF sparse, first order | 116 | 741 | 5545 |
| Exponential, first order | 48 | 104 | not run |

- **Dense against sparse.** Sparse LU never beats dense under BDF at any N up to 512. It is 1.1
  to 2.1 times slower. BDF refactors rarely, so the cost is not in the factorization.
- **Sparse memory grows per solve.** Under BDF value solves at 256 cells, dense peaks at 42 MB
  after 1 solve, 45 MB after 5 and 46 MB after 20. Sparse peaks at 321 MB after 1 solve, 854 MB
  after 5 and 2.87 GB after 20. That is 134 MB kept per solve, exactly $256^3$ doubles. At 128
  cells (63 MB after 1 solve, 233 MB after 11) it is 16.9 MB per solve, $128^3$ doubles. One
  sparse solve at 512 cells peaks at 2.25 GB against dense's 86 MB. The engine holds no cache that explains it (its thread-locals are flags and a
  small workspace). The retention is below the engine, in diffsol 0.16.2's faer sparse path or in
  how it is called. I could not locate it in this spike, and it needs an issue. `auto` would
  choose sparse for this model at 40 cells or more: the tridiagonal pattern fills $(3N-2)/N^2$,
  under 15% at $N = 40$. So `auto` would meet the leak and the slowdown.
- **Explicit steppers.** The lowered system's stiffness is $4D/dx^2$, which grows as $N^2$:
  3277 /h at 128 cells. Tsit45 exceeds the 5000-step budget at 128 cells, and its cost grows as
  $N^3$ before that.
- **Matrix exponential.** Exact in time, but its Padé exponential of the $(N+1)$-square generator
  costs $N^3$ per interval, and its first-order jets cost 5.3 s at 256 cells. Above about 64
  cells, BDF dense on the nonlinear model is already cheaper than the exponential on the linear
  one. At 128 cells: 15 ms against 29 ms for values, 69 ms against 0.60 s for first order. The
  two models differ only in the reaction term.

## Derivative orders

Measured:

- value;
- forward first order in every fixed coordinate and in $\eta$;
- second order in $\eta$ (the Laplace path's need).

Each was checked against central differences, and first order also against closed-form
derivatives that converge at second order. Third and fourth order, and the checkpointed adjoint,
were not run here. They are the ordinary `generic_ode` paths, and a production slice must test
them on a field. The second-order state is $N\,(1 + P + P(P+1)/2)$ wide, so a production slice
also needs a cell-count bound for the Laplace path.

## Observation law and information target

The records' law is the endpoint's ordinary likelihood, here additive normal, on a declared
linear observation operator of the states: a point or a region average. The information is
$J^\top S^{-1} J$ of the records at fixed random effects in the declared chart. It is computed
from the same forward sensitivities the fit uses, so `mantra-design`'s existing population
information applies with no new information code.

Two facts the target must carry:

- An exact null can come from the design (the midpoint) or from the operator (the whole-domain
  average under zero flux with linear decay). The spectrum has to be reported, as #106 requires.
- The spatial error enters $J$ as a bias of $O(dx^2)$ (1.3e-3 in log det at 64 against 128
  cells). The mesh is therefore part of the model the information is about.

## Refusals a production slice needs

- **Geometry.** Refuse more than one spatial dimension, a non-uniform or moving mesh, a domain
  length that is not a held constant, and fewer than 2 cells. Above a declared bound, about 512
  for the integrator and 128 for the exponential first-order path, refuse or name it.
- **Operators.** Refuse advection or any first-derivative term (a Péclet-dependent scheme is
  another capability), a diffusivity that reads the state, time or position (nonlinear or
  heterogeneous diffusion), and a reaction that reads another field or a non-local integral.
- **Boundaries.** Refuse a boundary whose value reads the state or other cells, and a time-varying
  Dirichlet or Robin exterior until its derivative contract is written.
- **Initial field.** `initial_state` takes non-negative amounts only. A field that may be negative,
  such as a deviation from baseline, is refused by the existing rule and must be refused by name
  at the field level.
- **Dosing.** Refuse a dose into a field unless it declares the region it enters. A dose into one
  cell is a cell-width-dependent point source whose limit is not the PDE's.
- **Observations.** Refuse a point outside $[0, L]$, an average with $b \le a$ or outside the
  domain, and a field read by anything other than a declared operator.
- **Solvers.** Under a field, refuse an explicit stepper (`tsit45`, `tsit45_jet`, `vern7_jet`) or
  warn, since its step bound grows as $N^2$. Pin the sparse linear solver off, or refuse it,
  until its per-solve retention is fixed.
- **Units.** Declare the length unit. D must be length²/time, h length/time and the reaction
  rate per time, checked by the existing unit engine. The lowering must therefore emit dimensioned
  coefficients itself (see the first finding below).

## Findings that change the current plan

1. **No literal carries a unit.** The unit check correctly refuses $D \cdot (1/dx^2)$ next to
   $K u$ when $1/dx^2$ is a dimensionless constant ("sum mixes L^-1·T and L^-2·T"). The spike
   writes every mesh coefficient through a declared parameter `L` (cm), as $D N^2 / L^2$. That
   makes `L` a chart coordinate whose column every analysis has to drop. A compile-time lowering
   should produce typed constants in the plan, never a parameter. Alternatively, the plan should
   declare that a held geometry constant is not a coordinate.
2. **Endpoints own disjoint residual parameters.** A shared `SD` across point endpoints is
   refused ("endpoints must own disjoint residual parameters"). K sensor positions are therefore
   K endpoints with K residual parameters. The plan's `field_point` operator, with its position
   declared in the package, puts a design variable, the sensor position, into the model, and every
   candidate design is then a different package. That is how this spike ranked designs, by
   rewriting the package. **Owner decision:** either positions are package-declared (fixed sensors,
   one endpoint and residual per position), or one `field_point` endpoint reads its position from
   the record (a declared `record_value`, #329), which keeps one residual law and lets
   `mantra-design` search positions. The second needs an evaluator whose interpolation weights
   depend on a record value, and a derivative contract that holds the position fixed.
3. **The sparse linear solver** is slower than dense here and keeps $N^3$ doubles per solve.
   That is a production defect independent of #22, so a production slice cannot rely on `auto`
   until it is fixed.
4. **A point refinement check cannot compare N with 2N** (see "Mesh in the package").

## Mesh in the package

**The measurements support declaring the mesh in the package.**

- The spatial error is a property of the model that is fitted. It moves predictions by
  $10^{-4}$ at 64 cells, well above the default time tolerance's $5\times10^{-8}$. It moves the
  information by $O(dx^2)$, and it gives a different semantic hash per N.
- It is not a solver accuracy that runtime policy may trade. A plan compiled from the package alone
  must know its states.
- The design ranking did not change from 16 cells up, so a modest declared mesh carries the
  science for smooth problems.

The refinement check should be an analysis request, never a compile-time default:

- Recompile at $2N$ and $4N$. Three meshes, because point observations alternate with their
  position in the cell, and Robin errors of opposite sign cancel at single meshes.
- At every record, estimate the spatial error by Richardson from the $N$/$4N$ pair:
  $e_N \approx (u_N - u_{4N}) \cdot 16/15$.
- Pass only where $|e_N|$ is below a declared fraction of the record's residual SD, for example
  0.1. Report the largest ratio and the record.
- Report the change in the objective and in log det of the information between $N$ and $4N$.
- Hold the time tolerance at least two decades below the estimated spatial error. At the default
  `rtol 1e-8` this held by more than three decades at every N measured.
- Refuse the check where $4N$ exceeds the cell bound, and name which meshes ran.

## Proposed production slice

A `scientific_model.spatial_fields` entry, lowered at compilation into `generic_ode` states of the
component it names, as this spike's generator does. It declares:

- the domain $[0, L]$ with a length unit;
- the cell count, a uniform cell-centred geometry and a cell bound;
- the diffusivity, a parameter expression free of state, time and position;
- a local reaction expression in the field's own value;
- the initial field, as the exact cell average of a declared profile, or a literal per cell;
- boundaries at each end: zero flux, Dirichlet (value expression) or Robin (transfer and exterior
  expressions).

`field_point` and `field_average` operators give declared outputs, with the cell-local weights
above. The plan carries the lowering's provenance (cell count, geometry, per-state cell index) for
`inspect-model` and the model map. It reports which backend ran: the exponential where the
reaction is linear, the integrator otherwise.

Evidence the slice should carry:

- this spike's oracle and convergence table as a test, at 16 to 128 cells;
- conservation under zero flux;
- forward derivatives against central differences at every order the slice claims, the adjoint
  included;
- the midpoint null as a negative test of the information report;
- a fit recovery under `FixedEffectsLikelihood`, and one with a random effect on D under
  `LaplaceContinuous` (not run here).

Before it ships, decide the three items in "Findings" 1 to 3.
