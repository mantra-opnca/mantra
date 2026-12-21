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
and its residual the standardized innovation `v / sqrt(S)` (`sde_kalman::innovations`). Readers
that need records independent given the random effects refuse by name: population diagnostics,
the first-order laws, the factored joint pass, first-order lanes and the expected-curvature
closure. Censored, aggregate and zero-variance records are refused under the law.

**Expected information** is exact by two routes that compute the same matrix
(`RuntimePolicy::sde_information_route`, `--sde-information-route`):

- `sensitivity-filter` (default): the innovations' derivatives carried as augmented random
  states, their mean and covariance propagated exactly, `I = sum_k E[dv dv'] / S + 1/2 dS dS' / S^2`.
- `joint-covariance` (declared): `J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS)` of the records' joint
  Gaussian.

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
simulated population through the law and checks its confounding report.
