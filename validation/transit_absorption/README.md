# `transit_absorption_linear` fixtures and validation

Issue #62 adds the closed-form `transit_absorption_linear` executor: a linear mammillary PK component
(central compartment plus 0–3 peripheral compartments) receiving drug via transit absorption
(either fixed Erlang integer $N$ or continuous-shape Savic transit).

## Mathematical Formulation

Transit absorption models delayed drug entry as passage through a cascade of $N$ transit compartments
with transition rate constant $k_{\mathrm{tr}}$. The rate of drug arrival into the central compartment
following a dose $D$ administered extravascularly with bioavailability $F$ is governed by the Gamma/Erlang density:

$$R_{\mathrm{in}}(t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} t^{N-1} e^{-k_{\mathrm{tr}} t}$$

The central compartment disposition for a linear mammillary system decomposes spectrally via Sylvester's
projector formula into $p$ decoupled scalar exponential modes:

$$h_1(t) = \sum_{j=1}^p c_j e^{-\mu_j t}$$

where $-\mu_j$ are the strictly negative eigenvalues of the mammillary rate matrix and $c_j = [P_j]_{0,0}$
are the central Sylvester projector weights. The central compartment amount $A_c(t)$ is the convolution:

$$A_c(t) = \sum_{j=1}^p c_j \cdot (R_{\mathrm{in}} * e^{-\mu_j \cdot})(t) = D \cdot F \sum_{j=1}^p c_j \mathcal{I}(t; \mu_j)$$

where the scalar mode convolution is:

$$\mathcal{I}(t; \mu_j) = \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \int_0^t \tau^{N-1} e^{-k_{\mathrm{tr}} \tau} e^{-\mu_j (t - \tau)} d\tau = e^{-\mu_j t} \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \int_0^t \tau^{N-1} e^{-(k_{\mathrm{tr}} - \mu_j) \tau} d\tau$$

## Guaranteed Positive-Term Series and Asymptotic Closure

Let $\delta_j = k_{\mathrm{tr}} - \mu_j$. The convolution evaluates without catastrophic cancellation across all parameter regimes:

1. **Complete Absorption Asymptotic Regime ($\delta_j \Delta t \ge 40.0 + 2.0 N$):**
   When $k_{\mathrm{tr}} > \mu_j$ and elapsed time $\Delta t$ is sufficiently large, transit absorption has
   completely finished. The regularized lower incomplete gamma function $P(N, \delta_j \Delta t) = 1.0$ to machine
   precision ($< 10^{-16}$). In this regime, the convolution reduces to the exact closed-form residue:

   $$\mathcal{I}(\Delta t; \mu_j) = e^{-\mu_j \Delta t} \left( \frac{k_{\mathrm{tr}}}{k_{\mathrm{tr}} - \mu_j} \right)^N$$

   evaluated on log-scale in a single arithmetic step:
   `log_result = n * ln(ktr / (ktr - mu_j)) - mu_j * dt; exp(log_result)`.

2. **Branch 1 ($\delta_j \ge 0$, $\delta_j \Delta t < 40.0 + 2.0 N$):**
   Expanding the lower incomplete gamma integral yields a series of strictly positive terms on combined log-scale:

   $$\mathcal{I}(\Delta t; \mu_j) = \exp\left(N \ln(k_{\mathrm{tr}} \Delta t) - \ln\Gamma(N+1) - k_{\mathrm{tr}} \Delta t\right) \sum_{m=0}^\infty \frac{((k_{\mathrm{tr}} - \mu_j) \Delta t)^m}{(N+1)_m}$$

   where $(N+1)_m$ is the Pochhammer rising factorial. Every term is strictly positive; zero subtraction occurs.

3. **Branch 2 ($\delta_j < 0$, i.e. $\mu_j > k_{\mathrm{tr}}$, flip-flop kinetics):**
   Let $\beta_j = \mu_j - k_{\mathrm{tr}} > 0$. Expanding $e^{\beta_j \tau}$ yields:

   $$\mathcal{I}(\Delta t; \mu_j) = \exp\left(N \ln(k_{\mathrm{tr}} \Delta t) - \ln\Gamma(N+1) - \mu_j \Delta t\right) \sum_{m=0}^\infty \frac{(\beta_j \Delta t)^m}{m! (1 + m/N)}$$

   where every term is again strictly positive.

## Dual Model Schema

MANTRA supports both fixed Erlang transit and continuous Savic transit through a unified compiler and runtime:

- **Fixed Erlang $N$ (`TransitShape::Fixed(f64)`):** declared directly as a numeric literal in the model definition
  (`"absorption": {"model": "transit", "rate": "KTR_i", "n": 3.0}`). Evaluated through the continuous-shape
  machinery with $N$ held constant as a non-differentiated scalar. $N$ does **not** appear as a fixed parameter in
  theta coordinates, does not accept random effects (no IIV/IOV), and does not enter the Fisher Information Matrix.
- **Continuous Savic $N$ (`TransitShape::Parameter(SemanticId)`):** declared as a semantic ID referencing an individual
  parameter expression (`"absorption": {"model": "transit", "rate": "KTR_i", "n": "NN_i"}`). Estimated via MLE with
  full forward-mode AD sensitivities through 4th order.

## Multi-Dose Rule-Based Pruning

To handle clinical datasets with hundreds of repeated dosing records while preventing $O(N_{\mathrm{obs}} \cdot N_{\mathrm{doses}})$
computational explosion:

A dose of age $a$ feeds central through the convolution of its Gamma input with the disposition. Splitting the
input at $a/2$, the part absorbed before $a/2$ has decayed by $e^{-\mu_{\min} a/2}$ (the slowest disposition rate
$\mu_{\min} = \min_j(\mu_j)$; central's residues are at most 1) and the part absorbed after $a/2$ is at most the
fraction still unabsorbed at $a/2$, $Q(N, k_{\mathrm{tr}} a/2)$, bounded by its Chernoff bound
$e^{-(x - N - N\ln(x/N))}$. The cutoff is the age at which both are below $10^{-15}$ of the dose:
$\Delta t_{\mathrm{cutoff}} = \max\big(2 \cdot 34.54 / \mu_{\min},\; 2 x_c / k_{\mathrm{tr}}\big)$ with $x_c$ the smallest
$x > N$ whose exponent reaches 34.54. It therefore also covers a transit rate far below the elimination rate
("flip-flop", issue #196: the earlier $32.23 / \mu_{\min}$ rule left part of the dose in central at the cutoff when
$k_{\mathrm{tr}}$ is far below $\mu_{\min}$; see History). There is **no cap on the number of doses**: the earlier
$K_{\max} = 50$ cap silently dropped mass that was still active. Pinned by
`transit_absorption::tests::pruned_doses_contribute_less_than_the_tolerance_including_flip_flop` and
`state_dependent_dosing_absorption::both_transit_paths_are_exact_where_ktr_is_far_below_the_elimination_rate`.

## Trajectory Visualizations

![Transit Absorption Dynamics: Continuous Savic vs. Fixed Erlang Trajectories](assets/transit-absorption-trajectories.png)

- **Single-Dose Dynamics (Left Panel):** As $N$ varies continuously from $0.5$ through $5.0$, the absorption
  phase smoothly shifts its onset lag and $T_{\max}$ without discrete jumps. Fractional values of $N$ (Savic continuous
  absorption) smoothly interpolate between the discrete integer Erlang cascade profiles ($N=1, 2, 3, 5$) while
  rigorously preserving total absorbed bioavailable mass (identical AUC).
- **Multi-Dose 60-Dose Kinetics (Right Panel):** 60 repeated doses administered every 12 hours over 744 hours
  demonstrate rapid convergence to steady state for both single-compartment fixed Erlang ($N=3.0$) and two-compartment
  continuous Savic ($N=2.5$) systems. Independent oracle quadrature and matrix exponential solutions (white dots and
  squares) overlay the production closed-form trajectories; the agreement is tabulated under Validation Reports.

## Independent Oracles and Validation Results

`mantra-reference::transit_absorption` provides two algorithmically independent clean-room oracles sharing zero
code with the production engine:

1. **Matrix Exponential Oracle (for integer $N$):** Constructs the full $(N + 1 + p)$-compartment coupled ODE matrix
   and integrates via deterministic scaling and squaring matrix exponential.
2. **Adaptive Simpson Quadrature Oracle (for continuous $N$):** Evaluates the continuous convolution integral directly
   via recursive adaptive Simpson quadrature over the effective support of the transit kernel.

### Validation Reports

Run via `cargo run --release -p mantra-engine --example transit_absorption_independent_oracle_validation`
(wired into `just validation`):

<!-- closed-form-oracles:start -->
| Fixture | Structure | Doses / Span | Oracles | Max Abs Error | Max Rel Error |
|---|---|---|---|---:|---:|
| `one_compartment_transit_fixed_n` | 1-comp, fixed $N=3.0$ | 60 doses / 744 h | Matrix Expm + Adaptive Simpson | $6.30 \times 10^{-12}$ | $1.84 \times 10^{-12}$ |
| `two_compartment_transit_savic` | 2-comp, Savic $N=2.5$ | 60 doses / 744 h | Adaptive Simpson | $8.21 \times 10^{-12}$ | $1.42 \times 10^{-12}$ |
<!-- closed-form-oracles:end -->

<!-- closed-form-reading:start -->
Both fixtures agree with their oracles to within 8.2e-12 (absolute) at every observation, including late steady state.
<!-- closed-form-reading:end -->

## Transit Absorption Feeding a `generic_ode` Component (Issue #93)

`transit_absorption_linear`'s closed form (above) is fused: the Gamma/Erlang transit density is
convolved directly against the *linear* mammillary disposition's own spectral response, because
that convolution is what makes a closed form possible at all. Feeding transit absorption into an
arbitrary (possibly nonlinear) `generic_ode` disposition instead needs no convolution: the transit
**input rate** is a plain, directly-evaluable function of elapsed time since each dose,

$$R_{\mathrm{in}}(\Delta t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \Delta t^{N-1} e^{-k_{\mathrm{tr}} \Delta t},$$

evaluated on log scale for numerical stability (`crate::transit_absorption::transit_input_rate`,
generic over `DualNumber` so every derivative order reuses the identical formula). A `generic_ode`
component declares this via `dosing: {"mode": "transit", "target_compartment": ..., "rate": ...,
"n": ..., "bioavailability": ...}` (`GenericOdeDosing::Transit`): `ExtravascularDose`/`BolusDose`
events resolve into a dose history exactly like `transit_absorption_linear`'s own
absorption-history kernel, and $R_{\mathrm{in}}(t)$ — summed over that pruned history — is added
as a **state-independent** forcing term to `target_compartment`'s derivative, at the same
injection point `infusion_rate` already uses. Because the forcing never depends on state, it
never touches any solve order's state-Jacobian (`jac`/`rhs_adjoint`) — only each order's own
value/parameter-sensitivity computation needs it (`rhs`/`sens` per order, `rhs_sens_adjoint` for
the checkpointed adjoint) — which is what makes supporting all four `generic_ode` solve orders
(value, first-order forward, second-/third-/fourth-order forward-over-forward, and the
checkpointed adjoint, issue #129) tractable in one landing. The dose-history pruning bound is a
simplified, transit-only special case of `dose_pruning_cutoff` above (no disposition decay rate to
bound the other branch with, since the receiving system is now arbitrary); doses, resets, and
event-kind restrictions (no `dose_values`, no continuous infusion) all mirror
`transit_absorption_linear`'s own absorption-history contract exactly — see `docs/model-ir.md`'s
`generic_ode` section for the full grammar.

### Independent Oracles and Validation Results

`mantra-reference::generic_ode_transit` adds a third algorithmically independent oracle, alongside
the two above, reusing only `independent_lgamma`: a from-scratch classical RK4 integrator carrying
whatever right-hand side the caller supplies (linear or nonlinear), with the independently
re-derived $R_{\mathrm{in}}(t)$ folded in as an ordinary forcing term — shares no code with
`mantra-engine::ode` or `mantra-engine::transit_absorption`, and no code with the matrix-exponential/
quadrature oracles above.

Run via `cargo run --release -p mantra-engine --example generic_ode_transit_independent_oracle_validation`
(wired into `just validation`):

<!-- generic-ode-oracles:start -->
| Fixture | Structure | Doses / Span | Oracle | Max Abs Error | Max Rel Error |
|---|---|---|---|---:|---:|
| `generic_ode_transit_fixed_n` | `generic_ode`, linear 1-comp elimination, fixed $N=3.0$ | 60 doses / 744 h | `transit_absorption_linear`'s own matrix-expm + quadrature oracles | $1.35 \times 10^{-7}$ | $2.25 \times 10^{-7}$ |
| `generic_ode_transit_savic_nonlinear` | `generic_ode`, **nonlinear** Michaelis-Menten elimination, Savic $N=2.5$ | 3 doses / 30 h | Independent RK4 | $1.98 \times 10^{-7}$ | $5.21 \times 10^{-7}$ |
<!-- generic-ode-oracles:end -->

`generic_ode_transit_fixed_n` reproduces `transit_absorption_linear`'s own closed-form prediction
(converted from concentration to `generic_ode`'s raw-amount endpoint by `* V`) for a physically
identical linear system — a cross-kernel check, not just an oracle check. Error is larger than the
closed-form kernel's error in the table above because `generic_ode` integrates
numerically (diffsol adaptive BDF, `rtol=1e-8`) rather than in exact closed form; still far below any
scientifically meaningful threshold. `generic_ode_transit_savic_nonlinear`
is the capability `transit_absorption_linear` cannot express *at all* — a genuinely nonlinear
receiving disposition, which is the actual point of landing transit dosing in `generic_ode` rather
than only in the closed-form kernel — validated against the independent RK4 oracle to the same
precision tier.

**Value and first-/second-/higher-order sensitivity** cross-validation against
`transit_absorption_linear` (value, `[fixed_log; eta]` gradient, and eta-Hessian, all scaled for
the amount/concentration convention difference) lives in `crates/mantra-engine/src/ode.rs`'s own
test suite (`ode::tests::generic_ode_transit_dosing_*_matches_transit_absorption_linear`), run by
`just check`, not as a separate report — the two kernels must agree at every derivative order for
the identical linear system, and every order does.

**The checkpointed adjoint** (`ode::tests::generic_ode_transit_dosing_adjoint_matches_dense_gradient`)
matches the dense forward gradient (`conditional_nll_joint_gradient_hessian`) to within double-precision
solver noise ($< 10^{-6}$) for every coordinate except `ktr` and `n` themselves, which agree to
within 1%. That looser bound is a genuine, understood numerical-resolution characteristic, not a
bug: the forcing's own *derivative* in `ktr`/`n` is far more sharply peaked in time than the state
trajectory it feeds (the state is a smoothed integral of the forcing), so diffsol's forward
step-size control — driven by the state's error estimate — can under-resolve the checkpointed
replay's `ktr`/`n` sensitivity specifically. `simulate_subject_ode_forward_adjoint_chunk` tightens
`rtol`/`atol` by two orders (to `1e-13`/`1e-15`) for `Transit`-dosed models specifically to keep
this bound tight without paying that cost for `Direct`-dosed models, which keep the original
tolerance. An independent finite-difference check of `conditional_nll` itself (the already
cross-validated value-only path, no sensitivities at all) confirms the *dense* gradient — not the
adjoint — is the trustworthy reference these bounds are measured against.

### Population Fit Recovery (Issue #93)

Value/sensitivity cross-validation against `transit_absorption_linear` (above) proves the forcing
term's math is correct; it does not prove the default `Rtr` optimizer can actually *fit* `KTR`/`N`
from noisy, sparsely-sampled multi-subject data. `generate_transit_population.py` generates such a
cohort and `verify_transit_population_recovery.py` fits it from a displaced starting point and
checks recovery, including a naive-model control. Issue #224 moved this real 150-iteration
population fit/uncertainty/control-fit sequence to the on-demand `just
transit-absorption-recovery-full` rather than `just validation`'s inline path — the
per-commit kernel-level coverage above (`transit_absorption_independent_oracle_validation`,
`generic_ode_transit_independent_oracle_validation`) is unaffected, and a reduced-iteration or
reduced-subject-count version of this specific check wouldn't converge tightly enough to satisfy
its own recovery tolerances, so there is no cheaper inline substitute:

<!-- fit-recovery:start -->
30 subjects, each receiving three 100 mg extravascular doses (t = 0, 12, 24 h) absorbed via continuous Savic transit (population `KTR`/`N`, no IIV on either -- pooling every subject's absorption-phase data onto one estimate), disposed by a one-compartment `generic_ode` elimination with IIV on the elimination rate `K`; concentrations simulated from an independent adaptive-quadrature convolution (`scipy.integrate.quad`, sharing no code with either mantra-engine's diffsol solve or its own closed-form series kernel) with combined residual noise. The fit starts from displaced values, converged in 37 iterations (2 of 30 subjects short of their own inner-loop budget), and lands within 3 standard errors of truth:

| Parameter | Truth | Estimate | SE | z = (est − truth)/SE | Relative error |
|---|---:|---:|---:|---:|---:|
| K | 0.2 | 0.2069 | 0.01004 | +0.68 | +3.4% |
| KTR | 1 | 0.9868 | 0.02275 | -0.58 | -1.3% |
| N | 2.2 | 2.17 | 0.03285 | -0.93 | -1.4% |
| SIGMA_ADD | 0.05 | 0.05172 | 0.0171 | +0.10 | +3.4% |
| SIGMA_PROP | 0.08 | 0.07874 | 0.00314 | -0.40 | -1.6% |

Omega diagonal (truth → estimate): ETA_K 0.09 → 0.0703. Thirty subjects identify a covariance only loosely, so the check is a factor of 2, not a calibration claim.

Control: a naive model with `N` fixed at 1 (plain first-order absorption, ignoring the true Savic-shaped delay) fit to the same cohort reaches objective 1179.4 against 818.2 (361 worse), so recovering `KTR`/`N` is a property of the transit capability actually fitting the data's absorption shape, not something a shape-blind model also achieves.

Standard errors are the default delta-method natural-scale SE from `mantra uncertainty` (dense observed Hessian, no draws). This is a single-cohort regression fixture, not an estimator-calibration study.
<!-- fit-recovery:end -->

### Capability Boundaries

- The matrix-free directional/JVP path (issue #128) and occasion-aware execution stay
  `Direct`-only for this landing — an explicit `Unsupported` error, not a silent gap.
- `GenericOdeSolverMethod::Rodas4`'s augmented-state RHS never threads diffsol's own integration
  time through at all (a pre-existing gap for `Smooth`-imputed covariates too), so it cannot
  evaluate the time-varying transit forcing; `Transit` dosing is rejected there explicitly, with
  `Bdf`/`Esdirk34`/`Tsit45` unaffected (all three share the same `rhs`/`sens` closures).
- A transit-dosed `generic_ode` does not resolve doses against model-sourced `dose_values` in this
  landing (unlike `transit_absorption_linear`'s own amount/lag allowance) — an explicit, narrower
  rejection, tracked as a future, additive extension.

## History

- 2026-09-20 (3343940e, issue #196): the dose-history cutoff was $32.23 / \mu_{\min}$ and capped at 50 doses. It left about 2% of a dose in central at the cutoff for $k_{\mathrm{tr}} = 0.1\,\mu_{\min}$ (a 7%-24% prediction error), and the Savic fixture's late-steady-state error was $3.3 \times 10^{-8}$ from the cap; superseded by the Chernoff-bounded cutoff with no cap described above and the tables under Validation Reports; see git history at 3343940e.
