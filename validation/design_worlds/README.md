# Design criteria over worlds: Bayesian, robust, compound (issue #49)

A local design is optimal at one parameter point. A design request can instead name a set of
**worlds** (finite weighted scenarios, a tensor Gauss-Hermite rule on a declared normal prior over chart
coordinates, or a versioned draw set such as a #24 uncertainty report's), and an aggregation rule:

* **Bayesian expected utility** `sum_s w_s Phi_s(xi)`, or, named as a different formulation, the
  **criterion of the expected information** `Phi(sum_s w_s G_s(xi))`;
* **robust minimax efficiency** `min_s Eff_s(xi)`, each world's efficiency against its own reference
  optimum (computed by the same search and stored with its design, or declared with its source);
* **robust CVaR**, the weighted mean of the worst `alpha` share of the worlds' criterion (a fractional
  weight at the tail's boundary, never a count of worlds);
* a **compound** criterion `sum_k lambda_k ln Eff_k`, every component's value, reference and efficiency
  kept.

The weights must sum to one and are never renormalized; a world that cannot be evaluated makes the
aggregate not evaluable (it stays in the denominator). Minimax and CVaR are not smooth where the worst
world changes, so the search climbs a smooth surrogate (a soft minimum, at most `tau ln S` below the
minimum; a softplus-smoothed tail, at most `tau ln 2 / alpha` below the CVaR) while the reported
criterion is the exact rule, and the report names the surrogate and its bound.

## Independent oracle

`validation/scripts/design_worlds_oracle.py`: the oral combined-error model's first-order Fisher-Rao
information (the sympy oracle of `design_information`) at each world, `N = 24` subjects, four samples
in `(0, 24)` h, the D-criterion. The quadrature worlds are numpy's `hermegauss` nodes on `log CL`
(sd 0.3) and `log Ka` (sd 0.5), three each; the minimax scenarios are Ka at half, once and twice its
value, with equal weights. Smooth rules are optimized by BFGS over softmax-ordered times; minimax and
CVaR by SLSQP in epigraph form over the plain times (the CVaR through its Rockafellar-Uryasev
representation, not a sort); the compound is D and c on `log CL` (the Schur complement over the
nuisance coordinates), each against its own optimum.

<!-- rules:start -->
| rule | criterion | worlds | baseline value: abs. difference | baseline gradient: max abs. difference | selected times (h) | oracle optimum | oracle - mantra | surrogate bound | times: max abs. difference |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `local` | D at the local point | 1 | 1.4e-14 | 4.9e-15 | 0.2240, 2.7563, 7.3907, 17.0936 | 44.745942 | -7.1e-15 |  | 2.3e-8 |
| `bayesian_expected_utility` | mean of D over 9 Gauss-Hermite worlds | 9 | 1.4e-14 | 8.3e-15 | 0.1723, 2.6068, 7.0323, 16.5321 | 42.830184 | 1.4e-14 |  | 1.4e-8 |
| `bayesian_criterion_of_expected_information` | D of the mean information over the same 9 worlds (evaluated as one) | 1 | 0 | 5.8e-15 | 0.1667, 2.1938, 4.8373, 15.2793 | 44.862225 | 7.1e-15 |  | 1.4e-9 |
| `robust_minimax_efficiency` | worst D-efficiency over 3 Ka scenarios | 3 | 3.3e-16 | 1.8e-15 | 0.2755, 3.0776, 8.3561, 17.7455 | 0.929779 | 1.3e-4 | 1.1e-3 | 2.1e-3 |
| `robust_cvar` | CVaR of D, worst 25% of the 9 worlds | 9 | 3.6e-14 | 2.4e-14 | 0.1498, 2.7455, 6.4640, 15.3243 | 39.505751 | 1.4e-4 | 2.8e-3 | 1.7e-3 |
| `compound` | 0.5 ln Eff_D + 0.5 ln Eff_c(log CL) | 1 | 7.6e-16 | 2.5e-16 | 0.2389, 3.0045, 7.9055, 17.1240 | -0.011446 | 6.1e-16 |  | 2.4e-9 |
<!-- rules:end -->

![optima under each rule](assets/world_optima.png)

For minimax and CVaR the baseline gradient column is the search surrogate's (the value the search
climbs), against the oracle's own surrogate: scipy's `logsumexp` for the soft minimum, and Brent's
method for the smoothed tail's maximizing `eta` with the envelope-theorem gradient. Their optima are
compared within their surrogates' bounds: mantra's design maximizes the
surrogate, whose optimum's exact value may fall short of the oracle's exact optimum by at most the
bound. The references the minimax and compound criteria are relative to are optima themselves, found
by mantra's search and compared with the oracle's:

<!-- references:start -->
| rule | reference | mantra | oracle |
|---|---|---:|---:|
| `robust_minimax_efficiency` | `ka_0.5` | 42.954821143 | 42.954821143 |
| `robust_minimax_efficiency` | `ka_1.0` | 44.745941607 | 44.745941607 |
| `robust_minimax_efficiency` | `ka_2.0` | 45.191829918 | 45.191829918 |
| `compound` | `d` | 44.745941607 | 44.745941607 |
| `compound` | `c_log_cl` | -0.004014402 | -0.004014402 |
<!-- references:end -->

## Denominators and declared semantics

`crates/mantra-design/tests/sampling_criteria.rs` (every commit): a world whose information is
singular (absorption over before the first sample) makes the aggregate not evaluable and is named,
while the other world's value is still reported; weights that do not sum to one are refused, never
renormalized; the expected utility is the weighted mean of the worlds' criteria, the criterion of the
expected information exceeds it (Jensen, `log det` concave); CVaR at `alpha = 1` is the mean, at or
below the smallest weight it is the worst world, and in between takes a fractional boundary weight.
`worlds.rs`'s unit tests hold the Gauss-Hermite moments and the surrogates' bounds.

## Reproduce

```sh
just design-worlds     # oracle, release CLI runs, figure; README via render_design_worlds.py
cargo test -p mantra-design --test sampling_criteria
cargo test -p mantra-design --lib worlds
```
