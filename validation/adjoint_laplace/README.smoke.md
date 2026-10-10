# Exact implicit-adjoint Laplace gradient: benchmark

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just adjoint-laplace-benchmark-full`; a smoke run never writes it.

<!-- benchmark:start -->
![Four-panel evidence: runtime, numerical equivalence, unrolled-Newton convergence, and the information-geometric STOP diagnostic](assets/adjoint-laplace-evidence-smoke.png)

Timings are the mean of 2 release-mode population evaluations (`smoke` tier).

| Quantity | Full IFT gradient + Hessian | Implicit-adjoint gradient | Comparison |
|---|---:|---:|---:|
| Mean population evaluation | 0.715 ms | 0.182 ms | 3.9x faster |
| Highest required order | 4 | 3 | fourth-order tensor avoided |
| Canonical highest-order scalars at joint dimension 8 | 120 third + 330 fourth | 120 third | 3.75x ratio |
| Maximum absolute gradient difference | — | — | `1.33e-15` |
| Maximum adjoint-solve relative residual | — | `1.81e-16` | near machine precision |
<!-- benchmark:end -->

<!-- evidence-tier: smoke -->
