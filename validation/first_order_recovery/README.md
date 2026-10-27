<!-- evidence-tier: full -->
# First-order recovery before `LaplaceContinuous` (issue #305)

Does a bounded first-order recovery stage (`docs/first-order-recovery.md`) before
`LaplaceContinuous / rtr` raise the proportion of poor starts whose final Laplace fit is valid,
converged and in the reference basin? `PROTOCOL.md` states the question, the seven arms, the
fixtures, the starts, the outcome and the decision rule. `protocol.json` is its machine-readable
form.

The protocol was frozen on 2026-10-27 from the development pilot below, before any held-out run.
The held-out decision comes first; the pilot it was frozen from follows it.

## The held-out decision

![held-out recovery](assets/recovery_held_out.png)

<!-- held-out:start -->
**Verdict: `not_recommended`** (frozen protocol, held-out fixtures, 832 runs).

| criterion | estimate | 95% interval (Newcombe, paired) | met |
|---|---:|---:|---|
| adverse-start recovery, FO trust region minus direct | +0.325 | +0.212 to +0.426 | true |
| ordinary and eigen starts, FO trust region minus direct | +0.083 | -0.051 to +0.252 | false |
| median wall-time ratio | 0.39 | - | true |
| p90 wall-time ratio | 4.80 | - | false |
| largest common-target objective difference (nats) | 1.1e-05 | - | true |

| arm | starts | planned | recovered | failed | not run |
|---|---|---:|---:|---:|---:|
| `direct_laplace` | ordinary | 5 | 5 | 0 | 0 |
| `direct_laplace` | adverse | 80 | 39 | 8 | 0 |
| `direct_laplace` | eigen | 19 | 16 | 0 | 0 |
| `fo_chart_quasi_newton` | ordinary | 5 | 4 | 0 | 0 |
| `fo_chart_quasi_newton` | adverse | 80 | 26 | 14 | 0 |
| `fo_chart_quasi_newton` | eigen | 19 | 16 | 1 | 0 |
| `fo_fisher_line_search` | ordinary | 5 | 4 | 0 | 0 |
| `fo_fisher_line_search` | adverse | 80 | 36 | 12 | 0 |
| `fo_fisher_line_search` | eigen | 19 | 14 | 1 | 0 |
| `fo_fisher_trust_region` | ordinary | 5 | 5 | 0 | 0 |
| `fo_fisher_trust_region` | adverse | 80 | 65 | 3 | 0 |
| `fo_fisher_trust_region` | eigen | 19 | 18 | 0 | 0 |
| `laplace_trust_region_control` | ordinary | 5 | 5 | 0 | 0 |
| `laplace_trust_region_control` | adverse | 80 | 40 | 8 | 0 |
| `laplace_trust_region_control` | eigen | 19 | 16 | 0 | 0 |
| `its_laplace` | ordinary | 5 | 5 | 0 | 0 |
| `its_laplace` | adverse | 80 | 57 | 9 | 0 |
| `its_laplace` | eigen | 19 | 18 | 0 | 0 |
| `fo_its_laplace` | ordinary | 5 | 5 | 0 | 0 |
| `fo_its_laplace` | adverse | 80 | 65 | 3 | 0 |
| `fo_its_laplace` | eigen | 19 | 18 | 0 | 0 |
| `multistart_laplace` | ordinary | 5 | 5 | 0 | 0 |
| `multistart_laplace` | adverse | 80 | 58 | 8 | 0 |
| `multistart_laplace` | eigen | 19 | 19 | 0 | 0 |

The iterative two-stage arms (amendment 1, issue #307), each against `direct_laplace` by the same frozen rule:

| arm | adverse recovery difference (95%) | ordinary and eigen difference (95%) | median cost ratio | p90 cost ratio | common-target difference (nats) | verdict |
|---|---:|---:|---:|---:|---:|---|
| `its_laplace` | +0.225 (+0.097 to +0.342) | +0.083 (-0.051 to +0.252) | 1.42 | 3.32 | 1.0e-05 | `not_recommended` |
| `fo_its_laplace` | +0.325 (+0.212 to +0.426) | +0.083 (-0.051 to +0.252) | 0.79 | 8.26 | 1.1e-05 | `not_recommended` |
<!-- held-out:end -->

Under the frozen rule the FO recovery preset is not recommended. It meets the improvement criterion
on adverse starts and the cost criterion at the median. It misses two others:

- **Non-inferiority on ordinary and eigen starts.** The point estimate favours FO, but the paired
  interval's lower bound sits just below the frozen -5 point margin.
- **The p90 cost ceiling.** The cost tail is long: a minority of starts where the first-order episode
  runs its whole budget before the final stage.

The verdict is about one thing only: whether the documentation recommends the FO-then-Laplace
preset for poor starts. It was never a question of a default. `FirstOrderGaussianContinuous` and
`full-fisher-rao-trust-region` are opt-in, and pipeable as a declared stage of `mantra fit-pipeline`
(`docs/fit-pipeline.md`, #180), whatever the verdict. On adverse starts, the step's recovery gain
over direct Laplace and over the same-target control (arm 5) is what this phase measured. The
decision rule is the preregistration's, and was not changed after the result.

The iterative two-stage arms (amendment 1, written before they ran) are judged by the same rule,
and neither is recommended. `its_laplace` recovers 57 of 80 adverse starts against direct Laplace's
39, an improvement whose interval excludes zero, at a median cost of 1.4 times direct's. It misses
on the p90 cost (3.3 against a ceiling of 3: the stage runs its whole 50-iteration budget on its
slowest starts) and on the ordinary-start bound, which every arm misses alike on these 24 starts
although the ITS arm recovers more of them than direct Laplace does. `fo_its_laplace` recovers
exactly what the FO stage alone does (65 of 80), at a longer cost tail: from the FO stage's point
the ITS stage adds nothing to recovery. As for FO, the verdict is about recommending a preset, not
about the stage's availability: `iterative-two-stage` is opt-in and pipeable whatever it is.

## The development pilot

The pilot ran on the development fixtures only, and its thresholds come from it. It is not a
recovery claim.

The recovered fraction below uses the pilot's provisional reference-basin tolerance
(`pilot_reference_basin_nats`, stated beside the tables). Every planned run is in the denominator.
A failed initializer, a failed or not-run final stage, and a failed run all count as not
recovered. Wall seconds are single-threaded runs of the whole arm on one machine, seven at a time.

![pilot recovery](assets/recovery_pilot.png)

<!-- summary:start -->
| arm | starts | planned | recovered | 95% interval (Wilson) | failed | not run | median wall s | p90 wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `direct_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.19 | 0.30 |
| `direct_laplace` | adverse | 40 | 20 | 0.35-0.65 | 4 | 0 | 0.69 | 1.17 |
| `direct_laplace` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 0.23 | 0.42 |
| `fo_chart_quasi_newton` | ordinary | 5 | 3 | 0.23-0.88 | 0 | 0 | 0.34 | 1.10 |
| `fo_chart_quasi_newton` | adverse | 40 | 9 | 0.12-0.38 | 10 | 0 | 0.19 | 1.36 |
| `fo_chart_quasi_newton` | eigen | 18 | 13 | 0.49-0.88 | 1 | 0 | 0.37 | 1.10 |
| `fo_fisher_line_search` | ordinary | 5 | 4 | 0.38-0.96 | 0 | 0 | 0.28 | 1.05 |
| `fo_fisher_line_search` | adverse | 40 | 15 | 0.24-0.53 | 10 | 0 | 0.35 | 1.39 |
| `fo_fisher_line_search` | eigen | 18 | 12 | 0.44-0.84 | 0 | 0 | 0.29 | 1.01 |
| `fo_fisher_trust_region` | ordinary | 5 | 4 | 0.38-0.96 | 0 | 0 | 0.30 | 1.01 |
| `fo_fisher_trust_region` | adverse | 40 | 23 | 0.42-0.71 | 0 | 0 | 0.31 | 1.05 |
| `fo_fisher_trust_region` | eigen | 18 | 13 | 0.49-0.88 | 0 | 0 | 0.28 | 1.01 |
| `laplace_trust_region_control` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.23 | 0.37 |
| `laplace_trust_region_control` | adverse | 40 | 22 | 0.40-0.69 | 5 | 0 | 0.75 | 1.44 |
| `laplace_trust_region_control` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 0.27 | 0.48 |
| `its_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.92 | 1.31 |
| `its_laplace` | adverse | 40 | 31 | 0.62-0.88 | 4 | 0 | 0.95 | 2.18 |
| `its_laplace` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 0.56 | 1.48 |
| `fo_its_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 0.48 | 1.34 |
| `fo_its_laplace` | adverse | 40 | 30 | 0.60-0.86 | 0 | 0 | 0.49 | 1.38 |
| `fo_its_laplace` | eigen | 18 | 16 | 0.67-0.97 | 0 | 0 | 0.59 | 1.34 |
| `multistart_laplace` | ordinary | 5 | 5 | 0.57-1.00 | 0 | 0 | 2.23 | 3.63 |
| `multistart_laplace` | adverse | 40 | 31 | 0.62-0.88 | 4 | 0 | 3.68 | 5.15 |
| `multistart_laplace` | eigen | 18 | 18 | 0.82-1.00 | 0 | 0 | 2.17 | 3.45 |
<!-- summary:end -->

Per fixture (recovered / planned):

<!-- per-fixture:start -->
| fixture | `direct_laplace` | `fo_chart_quasi_newton` | `fo_fisher_line_search` | `fo_fisher_trust_region` | `laplace_trust_region_control` | `its_laplace` | `fo_its_laplace` | `multistart_laplace` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lmm` | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 |
| `oral_high_iiv_proportional` | 8/13 | 0/13 | 0/13 | 0/13 | 8/13 | 9/13 | 13/13 | 9/13 |
| `oral_near_boundary_omega` | 3/11 | 3/11 | 4/11 | 7/11 | 5/11 | 8/11 | 7/11 | 9/11 |
| `oral_rich` | 10/13 | 6/13 | 9/13 | 11/13 | 10/13 | 12/13 | 11/13 | 13/13 |
| `oral_sparse` | 9/13 | 3/13 | 5/13 | 9/13 | 9/13 | 12/13 | 7/13 | 10/13 |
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
just first-order-recovery-held-out  # on demand, frozen protocol: writes reports/held_out.json
just first-order-recovery-pilot     # on demand: development fixtures, writes reports/pilot.json
just first-order-recovery-smoke     # every commit: the smoke slice, README.smoke.md
```
