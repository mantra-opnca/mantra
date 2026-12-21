# SDE slice 1 (#22): handoff

The first production slice of the SDE track: `dX = f dt + G dW` on a `generic_ode`, simulated by
Euler-Maruyama on keyed virtual Brownian trees, and scored exactly by the continuous-discrete
Kalman innovation law where the plan is linear with constant diffusion. The spike that measured it
is `validation/differential_classes/notes/sde.md`.

This file holds what the slice could not write itself: drafted paragraphs for files the slice was
told not to edit, method credits, the new flags, the invariance commands, the decisions made
without the owner, and what stays refused.

## What was built

| Where | What |
| --- | --- |
| `crates/mantra-model/src/process_noise.rs` | grammar (`ProcessNoise`, `StochasticInterpretation`), compilation and refusals, the exact-scoring decision (`KalmanScoring`, `KalmanRefusal` codes), the endpoint sentinel, `SdeGrid`, `KalmanInformationRoute` |
| `crates/mantra-model/src/affine_state.rs` | `linear_readout`: an endpoint read-out proved linear in the states |
| `crates/mantra-model/src/lib.rs` | `GenericOde.process_noise`, `LikelihoodFamily::KalmanInnovation` (`kalman_innovation`), `RuntimePolicy::sde_grid`, `RuntimePolicy::sde_information_route` |
| `crates/mantra-engine/src/sde_kalman.rs` | the Kalman innovation law generic over `DualNumber` (value, gradient, Hessian, third and fourth orders), Van Loan by sub-step and doubling, innovations as record terms, both expected-information routes, the confounding report |
| `crates/mantra-engine/src/sde_simulation.rs` | Euler-Maruyama on keyed virtual Brownian trees, its provenance, the zero-diffusion route |
| `crates/mantra-engine/src/lib.rs` | dispatch of every conditional pass to the law; named refusals of the passes not taught it |
| `crates/mantra-fit/src/finalize.rs`, `result.rs` | `FitResult::process_noise_confounding` (or `_unavailable`) on every single-level fit of such a plan |
| `crates/mantra-fit/src/first_order/fit.rs` | the first-order laws refuse the plan by name |
| `crates/mantra-cli/src/lib.rs` | `simulate --sde-step/--sde-refinement`; `--sde-information-route` on the runtime-policy flags |
| `crates/mantra-engine/tests/sde_kalman.rs` | 18 tests: law against the joint-Gaussian oracle, orders, refusals, simulation |
| `crates/mantra-fit/tests/sde_kalman_fit.rs` | a population fit through the law with its confounding report; first-order refusals |
| `crates/mantra-model/tests/process_noise.rs` | grammar round trip, compile refusals, scoring refusal codes, policy fields |
| `crates/mantra-model/src/lib.rs`, `process_noise.rs` | `ExpectedInformationSupport::ExactSubjectLaw` (decision 9), declared by the sentinel where the law exists; `require_expected_information` refuses it by name |
| `crates/mantra-engine/src/sde_kalman.rs` | `records_law`: the records' means and joint covariance with first derivatives, shared with the joint-covariance route |
| `crates/mantra-information/src/kalman_information.rs` | the fit metric's conditional fixed block and the linearized marginal blocks (fixed, residual, Omega) |
| `crates/mantra-fit/src/metric_blocks.rs`, `geometric_uncertainty.rs` | the fit metric's three blocks and the `ExpectedBlockProductInformation` operator read the law's information for a plan with process noise |
| `crates/mantra-fit/src/tests/sde_metric.rs` | the metric `rtr` assembles against the oracle's Fisher information, with and without a random effect; thread invariance |

## What the tests show

- **Exact law.** On an Ornstein-Uhlenbeck subject the law's value, gradient and Hessian in
  `[fixed; residual; eta]` match `mantra_reference::sde::joint_gaussian` (the records' joint
  Gaussian, built independently from mean and covariance functions) to a worst relative distance
  of `5.6e-15`; on the oral one-compartment with a dose and noise on the central amount, `1.8e-13`.
  The plausible wrong implementation (dropping the process noise, the deterministic law) is more
  than 5% off the oracle.
- **Both information routes** agree with each other and with the oracle's exact Fisher
  information at the same tolerance (`check_against_oracle`).
- **Orders three and four** agree with central differences of the Hessian and third order.
- **Zero diffusion** equals independent `additive_normal` records to `1e-13` at three values of
  eta.
- **Innovation terms** sum bitwise to the subject's law; standardized innovations are `v / sqrt(S)`.
- **Van Loan.** Sub-step and doubling holds the closed-form OU process variance to `1e-12` at
  `k dt` in `{0.1, 3, 36, 720}`, and the oracle at `Q = diag(4, 4)`, `(ka, dt) = (1.5, 24), (10,
  72)`, where the single block exponential fails (error, non-finite or above `1e-4`).
- **Euler-Maruyama strong order** on additive-noise OU: `1.067` (expected 1; levels 1..6 against
  level 10 on the same tree).
- **Exact linear law in distribution**, 800 replicates with a dose: means within 2 standard errors
  of the oracle at t = 1, 4, 12 (e.g. `18.64` vs `18.89`, se `0.19`), variances within sampling
  (`29.05` vs `29.18`).
- **Insertion invariance**: inserting observation-only records leaves the other 15 records'
  paths bitwise unchanged.
- **Thread invariance**: serialized records bitwise identical at 1, 2 and 8 threads.
- **Population fit** (`sde_kalman_fit.rs`): 40 subjects with an oral dose, 8 records each,
  simulated by Euler-Maruyama at `h = 0.5, L = 6`, fitted with `lbfgs` and `LaplaceContinuous`
  from `(KA, K, SW, SE, omega) = (0.9, 0.2, 1.5, 3.0, 0.2)`: converged at KA `1.188` (truth 1.2), K
  `0.142` (0.15), SW `3.09` (3.0), SE `1.85` (2.0). The confounding report names SW as the
  process-noise parameter and SE as the measurement noise, correlation `-0.62`, condition number
  `156`. A fit without process noise carries no report; FO and FOCE refuse the plan by name.
- **The exact Kalman metric** (decision 9; `src/tests/sde_metric.rs`). This uses three oral
  subjects at the truth, with the oracle's law at each subject's mode built from its `ln K`
  column. The metric `rtr` assembles matches the oracle at a worst relative distance of:
  - `4.1e-15` for the fixed block (the conditional Fisher information at eta = 0);
  - `3.4e-15` for the Omega block (`4.19962` both);
  - `2.5e-15` for the residual block (`7.15512` both; independent records' `V = R + J Omega J'`
    would give `42.0`).

  Without a random effect, the fixed and residual blocks match at `4.1e-15` and `4.9e-16`. The
  uncertainty operator's fixed block matches the marginal law's at `3.3e-15`, and it informs K at
  `28.9` against `197.2` conditionally, so it carries the random effect's variance. The joint
  route gives the same fixed block, and the metric is bitwise identical on one and four threads
  with no Monte Carlo assembly.
- **`rtr` against `lbfgs`** on the population fit's data and start (`sde_kalman_fit.rs`):

  | | iterations | objective | KA | K | SW | SE | omega |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `lbfgs` | 22 | `943.6845306900` | `1.1883340` | `0.1418871` | `3.0925280` | `1.8508969` | `0.1018992` |
  | `rtr` | 13 | `943.6845308610` | `1.1883341` | `0.1418872` | `3.0925275` | `1.8508968` | `0.1018992` |

  Both converge. The objectives differ by `1.7e-7` and the estimates agree to `2e-7` relative
  (the test holds `1e-8` relative on the objective and `1e-4` on each estimate). `rtr` is bitwise
  identical on one and four threads (12 of the subjects, four iterations).
- **Uncertainty after the `rtr` fit** (`ExpectedBlockProductInformation`): the metric is the
  Kalman law's linearized marginal blocks at the fitted point.
  - It factors with no ridge, five positive eigenvalues (`58.6`, `78.9`, `262.4`, `372.2`,
    `6814.1`), condition number `116.4`, and the report is qualified.
  - Standard deviations: KA `0.0144`, K `0.0077`, SW `0.185`, SE `0.208`, omega `0.0266`.
- **Refusals.** A state-dependent diffusion is refused by name (`state_dependent_diffusion`)
  under `rtr` and `lbfgs`. `expected_fim_eta_zero` on an exact plan refuses by name: it needs a
  per-record weight, and the records are one Kalman innovation law.
- **Literal grading.** The law's seeds are dense, so every pass runs with dense literals
  (`with_graded_literals(Dense)`); the Laplace closure sets graded literals on its thread and the
  two had clashed (a panic on mismatched grading) before that.

## Drafted paragraphs for files this slice did not edit

### `docs/model-ir.md`, a new section "Process noise (issue #22)"

> A `generic_ode` component may declare `process_noise`: named independent standard Wiener
> `drivers`, a `diffusion` map from state to driver to expression (the matrix `G`, entries absent
> are zero), and an `interpretation`, `ito` (the default) or `stratonovich`. The drift is the
> component's own `derivatives`. Stratonovich is accepted only where the compiler proves `G` free
> of the state, directly or through a definition that reads it; there the two processes are the
> same, and a state-dependent Stratonovich declaration is refused by name. A diffusion entry may
> not read an `omega` or `sigma` leaf. Process noise is refused beside processed values and on a
> composition child.
>
> Every endpoint of such a plan compiles to the `kalman_innovation` family (a subject-level law,
> like `hidden_markov_likelihood`): no path scores its records one by one. The plan is scored by
> the exact continuous-discrete Kalman innovation law where the drift is proved affine in the
> state, `G` reads neither the state nor the time, each endpoint is a read-out proved linear in the
> state with `additive_normal`, and none of model events, hidden chains, population mixtures,
> clock switches, transit inputs, residual effects or a state kept on the integrator is declared.
> Otherwise the plan compiles, is simulated by Euler-Maruyama, and every scoring path refuses it
> with the codes `drift_not_affine`, `state_dependent_diffusion`, `time_dependent_diffusion`,
> `kept_on_integrator`, `transit_input`, `clock_switch`, `model_events`, `hidden_chain`,
> `population_mixture`, `endpoint_readout`, `residual_effect`, `endpoint_likelihood`.
>
> Derivative contract: the law is generic over `DualNumber`, so `LaplaceContinuous` reads its
> value, gradient, Hessian and third and fourth orders in `[fixed; residual; eta]`. The process
> covariance over a gap is Van Loan's block exponential on a sub-step `dt / 2^s` with
> `|A|_inf dt / 2^s <= 1/2`, doubled `s` times; a single block over the gap is not used.

### `docs/agent-context/capabilities.md`, a new paragraph

> **Stochastic differential equations (#22, slice 1, `docs/differential-sde.md`).** A
> `generic_ode` may declare `process_noise`. Simulation is Euler-Maruyama on a grid declared in
> runtime policy (`RuntimePolicy::sde_grid`, `mantra simulate --sde-step H [--sde-refinement L]`)
> over per-driver virtual Brownian trees keyed `(seed, replicate, subject, driver, cell)`;
> inserting an observation-only record leaves the path unchanged; a subject whose diffusion is
> zero is given the deterministic prediction and named in the provenance (`zero_diffusion`).
> Scoring is the exact Kalman innovation law (`kalman_innovation`) for linear plans with constant
> diffusion; everything else is refused by name (no EKF, no particle filter). Each record's
> objective-decomposition term is its one-step-ahead innovation density
> (`sde_kalman::innovations`) and its residual the standardized innovation; readers that need
> records independent given eta (`compute_population_diagnostics`, the first-order laws, the
> factored joint pass, first-order lanes, the expected-curvature closure) refuse by name. Exact
> expected information has two routes, the sensitivity filter (default) and the joint covariance
> (declared, `--sde-information-route joint-covariance`); tests hold them equal. The endpoints
> declare `ExactSubjectLaw` support: the fitters' metric (`rtr` included) and the
> expected-information uncertainty operator read that law's information, conditional for the
> fit's fixed block and linearized marginal (`V = S + J Omega J'`) for the rest, with no
> simulation (`mantra_information::kalman_information`). Every
> single-level fit of such a plan reports `process_noise_confounding`: the correlations between
> process-noise and measurement-noise parameters from the exact information of the records at the
> fitted modes, and that information's spectrum and condition number.

### `docs/agent-context/grammar-boundary.md`, a new bullet

> - **Process noise** (#22, `docs/differential-sde.md`): `generic_ode.process_noise` with named
>   Wiener drivers, a diffusion matrix of expressions and `ito` | `stratonovich` (the latter only
>   at a diffusion free of the state). Endpoints compile to the subject-level `kalman_innovation`
>   family; exact scoring only for affine drift, constant diffusion and linear `additive_normal`
>   read-outs, every other plan compiles, simulates, and refuses scoring by a recorded code.
>   Refused beside processed values and on a composition child.

### `CLAUDE.md`, one line under "Analysis requests and research capabilities"

> - **Stochastic differential equations** (#22, `docs/differential-sde.md`): `process_noise` on a
>   `generic_ode`; Euler-Maruyama on keyed Brownian trees (`--sde-step`); the exact Kalman law for
>   linear plans, every other scoring refused; confounding reported on every fit.

## Method credits (all `pending`: no source was read in this slice)

`methods.json` entries, shaped like the existing ones:

```json
{
  "method": "kalman-innovation",
  "name": "KalmanInnovation",
  "title": "Exact continuous-discrete Kalman innovation likelihood of a linear SDE",
  "surfaces": [{"command": "fit"}, {"command": "evaluate-population"}],
  "doc": "docs/differential-sde.md",
  "variant": "The prediction-error decomposition of the records' Gaussian law under a linear SDE with constant diffusion and additive normal measurement error; the filter runs on the correction to the deterministic mean; the process covariance by Van Loan's block exponential on a sub-step with doubling.",
  "credits": [
    {"key": "kalman1960", "role": "origin", "claim": "The discrete Kalman filter.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"},
    {"key": "jazwinski1970", "role": "continuous-discrete form", "claim": "The continuous-discrete filter and its innovation likelihood.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"},
    {"key": "vanloan1978", "role": "process covariance", "claim": "Integrals of matrix exponentials by one block exponential.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"},
    {"key": "overgaard2005", "role": "pharmacometric use", "claim": "SDEs in population PK/PD with an (extended) Kalman likelihood.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice; MANTRA does not implement the extended filter"}
  ]
},
{
  "method": "kalman-information",
  "name": "KalmanInformationRoute",
  "title": "Exact expected information of the Kalman innovation law",
  "surfaces": [{"command": "fit", "flag": "--sde-information-route", "value": "sensitivity-filter"}, {"command": "fit", "flag": "--sde-information-route", "value": "joint-covariance"}],
  "doc": "docs/differential-sde.md",
  "variant": "Sensitivity filter: the innovations' derivatives as augmented random states, mean and covariance propagated exactly, I = sum E[dv dv']/S + 1/2 dS dS'/S^2. Joint covariance: J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS) of the records' joint Gaussian.",
  "credits": [
    {"key": "harvey1989", "role": "sensitivity filter", "claim": "The information matrix of a state-space model by the derivatives of the innovations.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"}
  ]
},
{
  "method": "euler-maruyama",
  "name": "SdeSimulation",
  "title": "Euler-Maruyama on keyed virtual Brownian trees",
  "surfaces": [{"command": "simulate", "flag": "--sde-step"}, {"command": "simulate", "flag": "--sde-refinement"}],
  "doc": "docs/differential-sde.md",
  "variant": "Each driver a virtual Brownian tree: a cell's increment and twelve bridge levels from its own keyed stream, deeper nodes and off-node times from their own keyed draws, so refining the grid or inserting a record reuses the same path.",
  "credits": [
    {"key": "kloeden1992", "role": "scheme", "claim": "Euler-Maruyama and its strong order.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"},
    {"key": "higham2001", "role": "scheme", "claim": "An algorithmic introduction to SDE simulation, strong order checks.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"},
    {"key": "gaines1997", "role": "Brownian tree", "claim": "Variable step size control and Brownian bridges for SDEs.", "locator": "pending", "status": "pending", "pending_reason": "not read in this slice"}
  ]
}
```

`bibliography.json` entries to add, each `"verification": {"status": "pending"}` until read:
`kalman1960` (Kalman, A New Approach to Linear Filtering and Prediction Problems, J. Basic Eng.,
1960), `jazwinski1970` (Jazwinski, Stochastic Processes and Filtering Theory, 1970), `vanloan1978`
(Van Loan, Computing Integrals Involving the Matrix Exponential, IEEE TAC, 1978), `harvey1989`
(Harvey, Forecasting, Structural Time Series Models and the Kalman Filter, 1989), `kloeden1992`
(Kloeden and Platen, Numerical Solution of Stochastic Differential Equations, 1992), `higham2001`
(Higham, An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations,
SIAM Review, 2001), `gaines1997` (Gaines and Lyons, Variable Step Size Control in the Numerical
Solution of Stochastic Differential Equations, SIAM J. Appl. Math., 1997), `overgaard2005`
(Overgaard, Jonsson, Tornoe and Madsen, Non-linear mixed-effects models with stochastic
differential equations, J. Pharmacokinet. Pharmacodyn., 2005). Metadata is from memory: confirm
each against a catalogue. `tests/attribution.rs` will fail on the new flags until they are mapped.

## New CLI flags (reach R through `just check-r`; not run here)

| Command | Flag | Meaning |
| --- | --- | --- |
| `simulate` | `--sde-step H` | the Euler-Maruyama grid's base step; required to simulate a plan with process noise, refused for any other plan, written into the run's policy |
| `simulate` | `--sde-refinement L` | the refinement (default 0, at most 12); steps `H / 2^L` on the same Brownian paths; requires `--sde-step` |
| every command with the runtime-policy flags (`fit`, `screen-models`, ...) | `--sde-information-route sensitivity-filter\|joint-covariance` | how the Kalman law's exact expected information is computed (the fit's confounding report and the fixed block of its metric) |

`R/commands.R` must be regenerated and `simulate` needs an SDE parity case in
`validation/r_cli_parity/`. Schemas drift: `RuntimePolicy` (two optional fields), the model
package (`process_noise`), `SimulationProvenance.process_noise`, `FitResult` has no schema but
gains two optional fields. `just schemas` must be run by the owner; until then
`mantra-cli`'s `schema_writes_exactly_the_committed_contract_schemas_byte_for_byte` fails on
that drift, by design.

Not reached in this slice: the authoring tail (`mantra model` operations, review sections, the
rename classifier, `explain` notes, grammar text and the model map do not yet show or edit
`process_noise`; they compile because they read the component with `..`), `inspect-model`'s
display of process noise, a CLI integration test of `simulate --sde-step`, and an SDE parity case
for R.

## Stochastic invariance

```sh
cargo test -p mantra-engine --test sde_kalman simulation_is_bitwise_thread_invariant
cargo test -p mantra-engine --test sde_kalman inserting_an_observation_leaves_the_other_records_unchanged
cargo test -p mantra-engine --test sde_kalman euler_maruyama_has_strong_order_one_on_additive_noise
```

`just stochastic-invariance-smoke` does not yet include the SDE simulator; adding a case there is
a justfile change this slice was told not to make.

## Decisions made without the owner

1. **Zero diffusion** (at the subject's parameters) is given the deterministic prediction, never
   an Euler-Maruyama path, and the `(replicate, subject)` is named in
   `SdeSimulationProvenance::zero_diffusion`. Under scoring, zero diffusion is simply the law with
   `Q = 0` (equal to independent records, tested).
2. **Measurement draws** are keyed per record on
   `sde-measurement/v0/endpoint={id}/time={bits}/occurrence={k}`, so inserting a record moves no
   other record's measurement noise. The random effects use the stochastic simulator's own
   `random_effects` stream, so a subject has the same eta under both simulators.
3. **Path nodes** are the grid and the dose-action times; a record between nodes is read by a
   branch step from the last node that never feeds back into the path.
4. **The grid lives in `RuntimePolicy::sde_grid`**; a policy without one is refused by name, never
   given a default step. `SdeGrid` and `KalmanInformationRoute` moved into `mantra-model` for that
   (the engine re-exports both).
5. **The information route is runtime policy** (`RuntimePolicy::sde_information_route`), like a
   gradient backend: the two routes compute the same matrix. The eta-block information used
   inside the engine (`subject_data_fisher_information`) always uses the sensitivity filter,
   because that function is called with the solver policy only; the declared route reaches the
   fit's confounding report and `sde_kalman::expected_information`.
6. **The confounding report** is computed on the single-level fit's finalize path from the exact
   information over `[fixed; residual]` at each subject's conditional mode, summed; process-noise
   parameters are the fixed effects the diffusion's first derivative moves with. It is a
   statement about that operator, not the fit's metric. Where it cannot be computed the fit keeps
   `process_noise_confounding_unavailable` with the error; the fit is never lost to it.
7. **Refused beside process noise**: processed values (solved on the deterministic flow), a
   composition child, an `omega`/`sigma` leaf in a diffusion entry.
8. **The simulator refuses** occasion/group/FREM plans, mixtures, model events, dose values that
   read state, clocks and time-reading dynamics or diffusion, observed lags, residual-effect
   bindings, transit inputs, equilibration, resets, records before the state start and series
   covariates. Each is named in its message.
9. **The fitters' metric** (the owner's ruling: exact Kalman metric). `kalman_innovation` first
   declared `MonteCarloScore`, so `rtr` assembled its metric by simulating replicate populations,
   and the simulator refuses the plan: `rtr` failed. It now declares a new support,
   `ExpectedInformationSupport::ExactSubjectLaw`, where the law exists, and `Unsupported` where
   scoring is refused. `uses_monte_carlo_information()` is false for it, and
   `require_expected_information` refuses it by name for every per-record reader. The fitters'
   metric and the `ExpectedBlockProductInformation` uncertainty operator read the law's own
   information (`mantra_information::kalman_information`), with no simulation:
   - **The fit's fixed block** is the law's exact conditional Fisher information
     (`J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS)`), at eta = 0 or at the modes as `FixedEffectMetric`
     says, through `--sde-information-route`.
   - **The Omega and residual blocks** are the linearized marginal law's at each subject's mode,
     `V = S + J Omega J'`.
   - **The uncertainty operator's fixed block** is that marginal law's
     `dm' V^-1 dm + 1/2 tr(V^-1 dS V^-1 dS)`, so it carries the random effects' variance (#330).

   Decided without the owner:
   - **No new support for refused plans.** A plan whose scoring is refused declares `Unsupported`,
     not `ExactSubjectLaw`, since it has no law to be exact about.
   - **`S` comes from the joint-covariance construction.** The marginal blocks build `S` that way
     whatever the route, because they need `S` whole. The route selects only how the conditional
     fixed block is computed.
   - **The fixed block counts `dS`.** It includes the fixed effects' reach into `S` (the
     `1/2 tr` term) and leaves out their reach through `J Omega J'`. Without that term a
     diffusion parameter, which moves `S` and not the mean, would have no information at all.
   - **No cross blocks.** As for every law the information is block-diagonal, so the
     uncertainty's standard errors do not carry the process and measurement noise's correlation.
     The confounding report states that correlation.

## What stays refused

- Scoring any plan outside the exact class: no extended or unscented Kalman filter, no particle
  filter, no state-dependent or time-dependent diffusion, no nonlinear drift.
- Censored, aggregate and zero-variance records under the law (refused by name; #312 for zero
  variance).
- Record-level readers: population diagnostics (`compute_population_diagnostics`), the first-order
  laws (FO, FOCE, prior-moment), the factored joint pass, first-order lanes, the
  expected-curvature closure, and the EM M-step's per-record families.
- Simulation on a sample grid (`--sample-grid`), with supplied draws, segmentation requests,
  posterior samples, parameter-uncertainty reports or support distributions.
- Exact transition sampling for linear plans (deferred by the lead).
- Jumps (Poisson, Levy) and Stratonovich at a state-dependent diffusion.
