<!-- evidence-tier: smoke -->
> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just first-order-recovery-pilot`; a smoke run never writes it.

# First-order recovery before `LaplaceContinuous`: smoke (issue #305)

The linear mixed model of the development set, its ordinary start and one adverse start, every arm
of the preregistered ablation (`PROTOCOL.md`). It checks that every arm runs and every planned run
is counted; it decides nothing. The `conditional_moment` arm (#307) is not run and is counted as
such.

![recovery](assets/recovery-smoke.png)

<!-- summary:start -->
| arm | starts | planned | recovered | 95% interval (Wilson) | failed | not run |
|---|---|---:|---:|---:|---:|---:|
| `direct_laplace` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `direct_laplace` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_chart_quasi_newton` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_chart_quasi_newton` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_fisher_line_search` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_fisher_line_search` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_fisher_trust_region` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_fisher_trust_region` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `laplace_trust_region_control` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `laplace_trust_region_control` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `its_laplace` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `its_laplace` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_its_laplace` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `fo_its_laplace` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `multistart_laplace` | ordinary | 1 | 1 | 0.21-1.00 | 0 | 0 |
| `multistart_laplace` | adverse | 1 | 1 | 0.21-1.00 | 0 | 0 |
<!-- summary:end -->

<!-- per-fixture:start -->
| fixture | `direct_laplace` | `fo_chart_quasi_newton` | `fo_fisher_line_search` | `fo_fisher_trust_region` | `laplace_trust_region_control` | `its_laplace` | `fo_its_laplace` | `multistart_laplace` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lmm` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
<!-- per-fixture:end -->

<!-- references:start -->
| fixture | reference objective | reference converged |
|---|---:|---|
| `lmm` | 126.9939 | true |
<!-- references:end -->

Generated eigenvector starts that are no model (a parameter not finite, or a covariance that does not
factor) are not starts: they are named here and never run.

<!-- skipped:start -->
None: every generated start is a model.
<!-- skipped:end -->
