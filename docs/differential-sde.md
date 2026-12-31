# Stochastic differential equations (#22, slice 1)

A `generic_ode` component may declare `process_noise`, turning its flow into the Ito (or, at a
diffusion free of the state, Stratonovich) stochastic differential equation

```text
dX = f(X, t) dt + G dW,    y_k = h' X(t_k) + e_k,    e_k ~ N(0, sigma_add^2)
```

with `f` the component's own `derivatives`, `W` a vector of named independent standard Wiener
drivers and `G` a diffusion matrix of expressions. The spike that measured this slice is
`validation/differential_classes/notes/sde.md`; the slice's handoff, with what it decided and what
it left to the owner, is `validation/differential_classes/slices/sde_handoff.md`.

## Grammar

```json
"process_noise": {
  "drivers": ["w"],
  "diffusion": {"Central": {"w": {"op": "individual", "id": "SW_i"}}},
  "interpretation": "ito"
}
```

- `drivers`: at least one, each named once, each driving some state.
- `diffusion`: state to driver to expression; an absent entry is zero. An entry may not read an
  `omega` or `sigma` leaf.
- `interpretation`: `ito` (default) or `stratonovich`. Stratonovich is accepted only where the
  compiler proves `G` free of the state (directly or through a definition that reads it): there
  the two are the same process. Otherwise it is refused by name.
- Refused beside processed values and on a composition child.

The typed operations `add_process_noise` (the whole declaration; one already declared is refused)
and `remove_process_noise` write it (`mantra model apply --op`). Removing it leaves the drift as an
ordinary `generic_ode`.

Every endpoint of such a plan compiles to the subject-level `kalman_innovation` family: no path
scores its records one by one.

## Scoring: the exact Kalman innovation law

Where the drift is proved affine in the state, `G` reads neither the state nor the time, every
endpoint observes a read-out proved linear in the state with `additive_normal`, and nothing the
filter has no form for is declared, the subject's records are scored by their exact joint Gaussian
law, computed by the continuous-discrete Kalman filter on the correction to the deterministic
mean:

```text
between records:  delta <- Phi delta,  P <- Phi P Phi' + Q_d     (Phi = exp(A dt), Q = G G')
at a record:      v = y - (y_hat + h' delta),  S = h' P h + r,  K = P h / S
                  nll += 1/2 (ln 2 pi + ln S + v^2 / S)
```

`P` starts at zero at the state start. `Q_d` is Van Loan's block exponential on a sub-step
`dt / 2^s` with `|A|_inf dt / 2^s <= 1/2`, doubled `s` times; a single block over a long gap loses
the covariance (measured in the spike, held by a unit test).

The law is generic over `DualNumber`, so `LaplaceContinuous` reads its value and derivatives in
`[fixed; residual; eta]` at every order. Every other plan compiles and simulates, and every scoring
path refuses it with recorded codes (`drift_not_affine`, `state_dependent_diffusion`,
`time_dependent_diffusion`, `kept_on_integrator`, `transit_input`, `clock_switch`,
`model_events`, `hidden_chain`, `population_mixture`, `endpoint_readout`, `residual_effect`,
`endpoint_likelihood`). There is no extended Kalman filter and no particle filter.

**Records.** Each record's objective-decomposition term is its one-step-ahead innovation density
and its residual the standardized innovation `v / sqrt(S)` (`sde_kalman::innovations`), which
`mantra diagnostics` reports as `innovations` (issue #512): PRED, IWRES, CWRES and NPDE are of
records independent given the random effects, so the report names them as unavailable. Readers that
need such records refuse by name: the conditional and prior-moment first-order laws, the factored
joint pass, first-order lanes and the expected-curvature closure. Censored, aggregate and
zero-variance records are refused under the law.

**Expected information** is exact by two routes that compute the same matrix
(`RuntimePolicy::sde_information_route`, `--sde-information-route`):

- `sensitivity-filter` (default): the innovations' derivatives carried as augmented random
  states, their mean and covariance propagated exactly, `I = sum_k E[dv dv'] / S + 1/2 dS dS' / S^2`.
- `joint-covariance` (declared): `J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS)` of the records' joint
  Gaussian.

**The fitters' metric.** Every endpoint of a plan the law scores declares
`ExpectedInformationSupport::ExactSubjectLaw`: no record has a Fisher weight of its own, and the
law's expected information is exact and needs no simulation. A plan whose scoring is refused
declares `Unsupported`. A reader that needs a per-record weight (`expected_fim_eta_zero`, the
identifiability operator, the information kinds) refuses `ExactSubjectLaw` by name. The fitters'
metric (`rtr`, `rbfgs`, `natural-gradient`, `fisher`, the saddle audit's information metric) and
the expected-information uncertainty operator read the law's information
(`mantra_information::kalman_information`), in the same blocks and at the same points as for
independent records, with the records' joint covariance `S` in place of the working variance `R`:

- **Fixed-effect block of the fit's metric** (`FixedEffectMetric`): the law's exact conditional
  Fisher information over the free fixed effects on their declared charts, at eta = 0 (the
  default, as `expected_fim_eta_zero`) or at each subject's conditional mode (the conditional
  Gauss-Newton block, and `auto` where the eta = 0 block is degenerate), summed over subjects. It
  is conditional on the random effects. It counts a fixed effect's reach into `S`, so a diffusion
  parameter, which moves `S` and not the mean, is informed. `--sde-information-route` selects how
  it is computed.
- **Omega and residual blocks of the fit's metric**: the linearized marginal law at each subject's
  conditional mode, `V = S(eta_hat) + J Omega J'` with `J = dm/deta`, and `1/2 tr(V^-1 dV V^-1 dV)`
  with `dV = J dOmega J'` for an Omega log-Cholesky coordinate and `dV = dS` for a residual
  coordinate on its declared chart. The random effects are marginalized by that linearization.
  The blocks then pass through the same degeneracy repair and uninformed-coordinate rule as for
  any other law.
- **The expected-information uncertainty operator** (`ExpectedBlockProductInformation`): the same
  Omega and residual blocks, and a fixed block of the same linearized marginal law,
  `dm' V^-1 dm + 1/2 tr(V^-1 dS V^-1 dS)`, read through the same factor of `V`. That fixed block
  carries the random effects' variance (#330). It is the reduced (block-diagonal) information: no
  cross block, and no fixed effect's reach into `V` through `J`. It therefore does not carry the
  process and measurement noise's correlation; the confounding report below does.

`S` is always the joint covariance the joint-covariance route builds, whatever the route, because
the marginal law needs it whole.

`FirstOrderGaussianContinuous` (#494, `docs/first-order-recovery.md`) is the same marginal law with `S`
and `J` at `eta = 0` in place of the mode, with its exact score and its full information, fitted by
`full-fisher-rao-trust-region`.

**Confounding.** With sparse records the process and measurement noise are nearly
indistinguishable. Every single-level fit of such a plan reports `process_noise_confounding`: the
correlation of each process-noise parameter (a fixed effect the diffusion moves with) with each
measurement-noise parameter, from the inverse of the exact information of the records over the
fixed and residual coordinates at the fitted conditional modes, and that information's spectrum
and condition number. Where it cannot be computed the fit keeps
`process_noise_confounding_unavailable`.

## Simulation: Euler-Maruyama on keyed Brownian trees

`mantra simulate --sde-step H [--sde-refinement L]` (`RuntimePolicy::sde_grid`) steps `H / 2^L`.
A policy without a grid is refused; no step is chosen for it. Each driver is a virtual Brownian
tree keyed `(seed, replicate, subject, driver, cell)`: a cell's increment and twelve bridge levels
come from its own stream, deeper nodes and off-node times from their own keyed draws. Refining `L`
under the same `H` reuses the same path, and inserting an observation-only record leaves every
other record unchanged. Path nodes are the grid and the dose-action times; a record between nodes
is read by a branch step that never feeds back into the path. Measurement noise is drawn per record
on its own keyed stream; random effects on the stochastic simulator's own stream. A subject whose
diffusion is zero at its parameters is given the deterministic prediction and named in the
provenance (`zero_diffusion`), never an Euler-Maruyama path. The scheme, the tree family
(`virtual_brownian_tree/v0`), the grid and the solver step are recorded in
`SimulationProvenance::process_noise`.

The simulator refuses occasion, group and FREM plans, mixtures, model events, clocks, time-reading
dynamics or diffusion, observed lags, residual-effect bindings, transit inputs, equilibration,
resets, records before the state start and series covariates, each by name.

## Evidence

`crates/mantra-engine/tests/sde_kalman.rs` holds the law against the independent joint-Gaussian
oracle (`mantra_reference::sde`) to `6e-15` (Ornstein-Uhlenbeck) and `2e-13` (oral PK with a dose),
both information routes against each other and the oracle, orders three and four against
differences, Euler-Maruyama's strong order (`1.07` on additive noise), the exact linear law in
distribution, insertion and thread invariance. `crates/mantra-fit/tests/sde_kalman_fit.rs` fits a
simulated population through the law, checks its confounding report, shows that `rtr` on the
exact metric reaches the optimum `lbfgs` reaches and is bitwise thread invariant, reads the
uncertainty operator's spectrum after the fit, and refuses an out-of-class plan by name.
`crates/mantra-fit/src/tests/sde_metric.rs` holds the metric `rtr` assembles, and the uncertainty
operator's fixed block, against the oracle's Fisher information, with and without a random
effect.
