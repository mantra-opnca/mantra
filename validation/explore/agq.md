# Surface exploration of the adaptive Gauss-Hermite objective (issue #252)

`mantra explore` scores the objective its request declares. A request with `marginal_approximation = {kind: adaptive_gauss_hermite_continuous, nodes_per_dimension: n}` pairs with the `adaptive_gauss_hermite_observed_nll` evaluand and the `observed_adaptive_gauss_hermite_hessian` metric; the Laplace-named evaluand and metric under an adaptive declaration (and the reverse) are errors naming both. `gradient_activity` uses the adaptive objective's own exact chart gradient, and a structured (occasion/group) plan rejects the adaptive request by name.

Model: one-eta IV bolus, KE with exp(eta), omega 0.6, 5 sparse subjects. Oracle: unwindowed composite Simpson over [-9, 9] sigma of the prior, 4000 vs 8000 panels. Regenerate with `just explore-agq` (builds `agq_surface_evidence`, then this script).

![explored adaptive surface against the true integral](assets/agq_explore.png)

## Slice: `run_exploration` against the true marginal integral

| surface | max abs error over the slice (nats) |
|---|---|
| Laplace (1 node) | 1.674e-01 |
| adaptive n = 3 | 1.029e-01 |
| adaptive n = 5 | 4.804e-02 |
| adaptive n = 9 | 2.116e-02 |

The slice has 21 points over log KE in [-2.21, -1.01] (held-at-anchor).

## Gradient: `gradient_activity` against central differences of the true integral

| gradient | max abs error over the Sobol' points |
|---|---|
| Laplace (adjoint) | 8.726e-02 |
| adaptive n = 5 | 5.794e-02 |

## Curvature: Fisher-radial observed Hessian against second differences of the true integral

True second difference at the anchor: 7.8120.

| metric | Hessian | abs error |
|---|---|---|
| Laplace | 7.8685 | 5.652e-02 |
| adaptive n = 3 | 7.8606 | 4.864e-02 |
| adaptive n = 5 | 7.8484 | 3.644e-02 |
| adaptive n = 9 | 7.8336 | 2.161e-02 |

| check | result |
|---|---|
| the slice error against the true integral falls at every added node count | pass |
| the adaptive n = 5 gradient is closer to the true gradient than the Laplace adjoint at every point | pass |
| the adaptive Hessian error falls with the node count and ends below the Laplace error | pass |

Limits. One-eta model and one fixed small dataset: the table says how close each explored surface is to the true integral on this posterior, not how much the adaptive surface helps in general (`validation/agq/README.md` has the calibration). The curvature rows are the surface's own second derivative at the anchor; the audit's `q` ratios are in [`radial.md`](radial.md) for the Laplace metric. Resuming from a point table does not check the objective: a checkpoint must come from the same request file (the objective is part of the request and of its hash).
