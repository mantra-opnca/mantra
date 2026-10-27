<!-- evidence-tier: full -->
# First-order recovery before `LaplaceContinuous` (issue #305)

Does a bounded first-order recovery stage (`docs/first-order-recovery.md`) before
`LaplaceContinuous / rtr` raise the proportion of poor starts whose final Laplace fit is valid,
converged and in the reference basin? `PROTOCOL.md` states the question, the seven arms, the
fixtures, the starts, the outcome and the decision rule. `protocol.json` is its machine-readable
form.

**This page is the pilot, on the development fixtures only.** The protocol is a draft: every
acceptance threshold is `null` until the owner freezes them from this pilot, and the held-out phase
(`just first-order-recovery-held-out`) refuses to run before then. Nothing on this page is a
recovery claim. It is what the thresholds are set from.

The recovered fraction below uses the pilot's provisional reference-basin tolerance
(`pilot_reference_basin_nats`, stated beside the tables). Every planned run is in the denominator.
A failed initializer, a failed or not-run final stage, and a failed run all count as not
recovered. Wall seconds are single-threaded runs of the whole arm on one machine, seven at a time.

![recovery](assets/recovery.png)

<!-- summary:start -->
| arm | starts | planned | recovered | 95% interval (Wilson) | failed | not run | median wall s | p90 wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `direct_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.19 | 0.30 |
| `direct_laplace` | adverse | 40 | 20 | 0.35-0.65 | 4 | 0 | 0.68 | 1.17 |
| `direct_laplace` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 0.23 | 0.39 |
| `fo_chart_quasi_newton` | ordinary | 5 | 3 | 0.23-0.88 | 0 | 0 | 0.35 | 1.10 |
| `fo_chart_quasi_newton` | adverse | 40 | 9 | 0.12-0.38 | 10 | 0 | 0.19 | 1.38 |
| `fo_chart_quasi_newton` | eigen | 18 | 13 | 0.49-0.88 | 1 | 0 | 0.36 | 1.10 |
| `fo_fisher_line_search` | ordinary | 5 | 4 | 0.38-0.96 | 0 | 0 | 0.28 | 1.05 |
| `fo_fisher_line_search` | adverse | 40 | 15 | 0.24-0.53 | 10 | 0 | 0.35 | 1.39 |
| `fo_fisher_line_search` | eigen | 18 | 12 | 0.44-0.84 | 0 | 0 | 0.28 | 1.01 |
| `fo_fisher_trust_region` | ordinary | 5 | 4 | 0.38-0.96 | 0 | 0 | 0.30 | 1.01 |
| `fo_fisher_trust_region` | adverse | 40 | 23 | 0.42-0.71 | 0 | 0 | 0.30 | 1.05 |
| `fo_fisher_trust_region` | eigen | 18 | 13 | 0.49-0.88 | 0 | 0 | 0.28 | 1.01 |
| `laplace_trust_region_control` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.23 | 0.37 |
| `laplace_trust_region_control` | adverse | 40 | 22 | 0.40-0.69 | 5 | 0 | 0.74 | 1.43 |
| `laplace_trust_region_control` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 0.28 | 0.48 |
| `conditional_moment` | ordinary | 5 | 0 | -0.00-0.43 | 0 | 5 | - | - |
| `conditional_moment` | adverse | 40 | 0 | -0.00-0.09 | 0 | 40 | - | - |
| `conditional_moment` | eigen | 18 | 0 | 0.00-0.18 | 0 | 18 | - | - |
| `multistart_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 2.29 | 3.64 |
| `multistart_laplace` | adverse | 40 | 31 | 0.62-0.88 | 4 | 0 | 3.54 | 5.32 |
| `multistart_laplace` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 2.17 | 3.44 |
<!-- summary:end -->

Per fixture (recovered / planned):

<!-- per-fixture:start -->
| fixture | `direct_laplace` | `fo_chart_quasi_newton` | `fo_fisher_line_search` | `fo_fisher_trust_region` | `laplace_trust_region_control` | `conditional_moment` | `multistart_laplace` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lmm` | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 0/13 | 13/13 |
| `oral_high_iiv_proportional` | 8/13 | 0/13 | 0/13 | 0/13 | 8/13 | 0/13 | 9/13 |
| `oral_near_boundary_omega` | 3/11 | 3/11 | 4/11 | 7/11 | 5/11 | 0/11 | 9/11 |
| `oral_rich` | 10/13 | 6/13 | 9/13 | 11/13 | 10/13 | 0/13 | 13/13 |
| `oral_sparse` | 9/13 | 3/13 | 5/13 | 9/13 | 9/13 | 0/13 | 10/13 |
<!-- per-fixture:end -->

The reference of each fixture is an `rtr` fit from the truth with four times the final-stage
budget:

<!-- references:start -->
| fixture | reference objective | reference converged |
|---|---:|---|
| `lmm` | 126.9939 | true |
| `oral_high_iiv_proportional` | 159.4538 | true |
| `oral_near_boundary_omega` | 71.0390 | true |
| `oral_rich` | 146.1409 | true |
| `oral_sparse` | 55.5298 | true |
<!-- references:end -->

Generated eigenvector starts that are no model (a parameter not finite, or a covariance that does not
factor) are not starts: they are named here and never run.

<!-- skipped:start -->
| fixture | start | why it is no model |
|---|---|---|
| `oral_near_boundary_omega` | `eigen_weakest_d5_+` | not finite |
| `oral_near_boundary_omega` | `eigen_weakest_d5_-` | covariance does not factor |
<!-- skipped:end -->

## Reproduce

```sh
just first-order-recovery-pilot     # on demand: development fixtures, writes reports/pilot.json
just first-order-recovery-smoke     # every commit: the smoke slice, README.smoke.md
```
