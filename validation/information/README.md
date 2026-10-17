# Information Metric Operators & Closure

This validation package fulfills Roadmap G0 Exit Criteria §4 and §8 (`AGENTS.md`) and Spec §6.2, §7.2:
- Independent clean-room likelihood reference evaluator (`mantra-reference::likelihood`)
- Monte Carlo expected Fisher Information Matrix provider (`mantra-information::monte_carlo`)
- Matrix-free information operators and directional Hessian-vector products (`mantra-information::matrix_free`)
- Multi-metric information comparison and decomposition across all five core information operators

---

## 1. Information Metric Formulations

Per `AGENTS.md` Invariant 1: **"Never call a quantity simply 'the FIM' when its expectation, chart, random-effect treatment, or approximation is not declared."**

MANTRA explicitly separates and distinguishes five information operators at the same model parameter point:

| Metric | Code | Expectation | Random-Effect Treatment | Asymptotic Target |
|---|---|---|---|---|
| **Expected FIM at $\eta=0$** | `IndividualExpectedFimAtEtaZero` | Continuous observation model at $\eta=0$ | Fixed point $\eta_i=0$; no marginalization | Individual design FIM |
| **Conditional Gauss-Newton** | `ConditionalGaussNewton` | Continuous observation model at $\hat{\eta}_i$ | Fixed point $\hat{\eta}_i$ (MAP); ignores $d\hat{\eta}/d\theta$ and logdet term | FOCE-style Gauss-Newton |
| **Population Observed Hessian** | `PopulationObservedHessian` | None (observed sample curvature) | Marginalized via Laplace; exact implicit-function-theorem $d\hat{\eta}/d\theta$ and logdet term | True Laplace observed information |
| **Subject Score Outer Product** | `SubjectScoreOuterProduct` | None (empirical sandwich/OPG) | Marginalized via Laplace; exact score $\sum_i s_i s_i^T$ | Empirical sandwich/OPG |
| **Monte Carlo Expected FIM** | `MonteCarloExpectedFim` | Population expectation $\mathbb{E}_{Y \sim p(Y\mid\theta)} [s(Y) s(Y)^T]$ | Marginalized via Laplace per replicate; exact implicit-function score | True marginal population expected FIM |

---

## 2. Multi-Metric Comparison on Canonical Fixture

Evaluated on `fixtures/one_compartment_oral.model.json` with `fixtures/one_compartment_oral.events.json` at the initial parameter point ($\text{CL}=1.0$, $V=20.0$, $K_a=1.2$):

```text
Parameter vector: [log_CL, log_V, log_Ka]
```

### Diagonal Elements & Condition

The table below is the output of `mantra information` for each operator on that fixture, written by
`validation/scripts/information_metrics.py` to `reports/information_metrics.json` and rendered by
`validation/scripts/render_information.py`. The Monte Carlo operator runs with the CLI's defaults, 50
replicates and seed 20260904.

<!-- metrics:start -->
<!-- metrics:end -->

### Key Scientific Observations

<!-- observation-1:start -->
<!-- observation-1:end -->
<!-- observation-2:start -->
<!-- observation-2:end -->
<!-- observation-3:start -->
<!-- observation-3:end -->

---

## 3. Matrix-Free Information Operators

For large parameter dimensions $p$ or inner loops of Krylov / trust-region optimizers, explicit $p \times p$ accumulation is bypassed via `mantra_information::matrix_free`:

### Weighted Jacobian: $O(N_{\text{records}} \cdot p)$ Complexity
For `IndividualExpectedFimAtEtaZero` and `ConditionalGaussNewton`:
$$\mathcal{I} v = \sum_{r} w_r J_r (J_r^T v)$$
- Evaluates $J_r^T v$ as a scalar inner product ($p$ operations).
- Scales $w_r (J_r^T v)$ as a scalar.
- Accumulates into output vector ($p$ operations).
- **Time**: $2 \cdot N_{\text{records}} \cdot p$ operations (vs. $N_{\text{records}} \cdot p^2 / 2$ to build matrix).
- **Memory**: $O(p)$ vector (vs. $O(p^2)$ dense matrix).

### Numerical Verification
Machine-precision tests in `crates/mantra-cli/tests/information_closure.rs` confirm:
$$\max_{i,j} | \mathcal{A}(e_j)_i - A_{i,j} | < 10^{-12}$$
Directional Laplace Hessian-vector products $\frac{\nabla \ell(\theta + h v) - \nabla \ell(\theta - h v)}{2h}$ match exact Hessian products to $< 10^{-4}$ relative error across arbitrary perturbation directions.

---

## 4. Reproducibility & Provenance
Monte Carlo expected information uses bitwise reproducible keyed RNG streams (`mantra_engine::rng::KeyedRng`), keying replicate streams by `(seed, replicate_index)`. Re-running with identical seed produces bit-identical information matrices and standard error estimates.
