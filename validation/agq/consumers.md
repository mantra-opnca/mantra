# `mantra geometry` and `mantra identifiability` on the adaptive objective (issue #252)

`mantra geometry` with `information_kind = population_agq_nll_observed_hessian` scores its weak-direction probes by the adaptive objective that operator differentiates (provenance names it); `mantra identifiability` has an `adaptive_gauss_hermite_observed_hessian` operator whose request declares `marginal_approximation`, and its post-fit directional probes slice that objective. Curvature/geodesics of an observed Hessian stay rejected by name (away from a stationary point it is not a metric tensor), as does the Laplace STOP-gradient EBE diagnostic, the Laplace `score_outer_product` operator and a Laplace-named operator under an adaptive declaration.

Model: one-eta IV bolus, KE with exp(eta), omega 0.6, 5 sparse subjects. Oracle: unwindowed composite Simpson over [-9, 9] sigma of the prior, 4000 vs 8000 panels; Hessian by second differences, step 5e-3. Coordinates: log_KE, log_SIGMA, omega_log_cholesky_0_0. Regenerate with `just agq-consumers`.

![geometry and identifiability on the adaptive objective](assets/agq_consumers.png)

## Operator spectrum against the true-integral Hessian

True-integral spectrum: 8.4737, 2.2185, 0.4692.

| objective | geometry spectrum | max abs error | identifiability spectrum | max abs error |
|---|---|---|---|---|
| Laplace (1 node) | 8.5418, 1.9426, 0.7896 | 3.204e-01 | 8.5418, 1.9426, 0.7896 | 3.204e-01 |
| adaptive n = 3 | 8.5420, 2.0142, 0.6883 | 2.191e-01 | 8.5420, 2.0142, 0.6883 | 2.191e-01 |
| adaptive n = 5 | 8.5368, 2.1105, 0.6156 | 1.464e-01 | 8.5368, 2.1105, 0.6156 | 1.464e-01 |
| adaptive n = 9 | 8.5223, 2.1845, 0.5267 | 5.753e-02 | 8.5223, 2.1845, 0.5267 | 5.753e-02 |

## Probes against the true-integral objective changes

| objective | geometry probe max abs error | identifiability probe max abs error |
|---|---|---|
| Laplace (1 node) | 1.385e-01 | 1.383e-02 |
| adaptive n = 3 | 8.455e-02 | 1.132e-02 |
| adaptive n = 5 | 4.605e-02 | 8.446e-03 |
| adaptive n = 9 | 1.602e-02 | 4.724e-03 |

| check | result |
|---|---|
| geometry's operator spectrum error falls at every added node count | pass |
| geometry's probe objective-change error falls at every added node count | pass |
| identifiability's directional-probe error falls at every added node count | pass |
| the two consumers report the same operator spectrum at every node count | pass |
| every adaptive provenance names the adaptive objective | pass |
| no adaptive observed Hessian is declared positive semidefinite by construction | pass |

Limits. One-eta model, one fixed small dataset, three coordinates: the table says how close each consumer's operator and probes are to the true integral on this posterior, not how much the adaptive objective helps in general ([`README.md`](README.md) has the calibration). The identifiability section classifies directions with a deliberately loose weak threshold (relative 0.999) so the probe has directions to slice; its `null`/`weak` classes are not a finding about this model. `mantra uncertainty` and `mantra sir` consume the fit's declared objective directly ([`README.md`](README.md)).
