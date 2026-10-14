# Model composition (issue #34)

Evidence that portable model packages can be combined, in sequence or simultaneously, without
rewriting either one. Each section below is one claim, with the report it is rendered from, the
figure drawn from that report and the program that wrote it. Tables between
`<!-- generated:... -->` markers are rendered by `validation/scripts/model_composition_evidence.py`,
and `just validation` fails if they no longer match the reports. The claims the prose makes are
asserted by `validation/scripts/verify_model_composition.py`.

The design is in [`docs/model-composition.md`](../../docs/model-composition.md). This page is
written stage by stage, and a section exists only once its evidence does.

| Section | Claim | Report | Tier |
| --- | --- | --- | --- |
| 1 | A block-diagonal Omega keeps two disconnected subsystems' random effects independent: one fit is the two separate fits | `reports/omega_structure.json` | on demand (`just model-composition-omega-structure-full`); smoke every commit |

## 1. Block-diagonal Omega: one fit of two independent subsystems is two fits

A composite model's random effects come from its children. Before issue #34 a subject-level block
was always estimated in full, so composing a PK model (`ETA_KA`, `ETA_KE`) with a biomarker model
(`ETA_KIN`, `ETA_KOUT`) and fitting the result would also estimate four PK-biomarker covariances
that neither child declared. A block can now declare `structure: block_diagonal`
([`docs/model-ir.md`](../../docs/model-ir.md)). The cross-group covariances are then structural
zeros on the chart, in the metric, in the trust region and in what the fit writes back.

**Model.** `fixtures/disconnected_pk_biomarker.model.json` is one `generic_ode` with three states.
An oral PK system is observed as its central amount, and a biomarker builds up from zero toward
`KIN / KOUT` without ever reading the drug. Omega is declared block-diagonal by subsystem. The two
subsystems' own packages (`fixtures/pk_oral_amount.model.json`, `fixtures/biomarker_buildup.model.json`)
are fitted on their own records. All three are hand-written, and the data are drawn from the closed
forms by `validation/scripts/model_composition_generate.py` (numpy, sharing nothing with the engine).
The **unstructured control** is the same package with `structure` removed: the same numbers, every
covariance estimated.

<!-- generated:omega-provenance:begin -->
Computed at `e7128b1f88` by `just model-composition-omega-structure-full` (40 subjects).
<!-- generated:omega-provenance:end -->

At the declared point the joint objective is the sum of the two separate objectives. The two
subsystems share no state, so they add up to the ODE solver's tolerance:

<!-- generated:omega-initial:begin -->
| objective at the declared point | value |
|---|---:|
| PK package on its own records | 950.205143496 |
| biomarker package on its own records | 118.317977783 |
| sum | 1068.523121279 |
| one package, both subsystems, block-diagonal Omega | 1068.523121884 |
| difference | 6.05e-07 |
<!-- generated:omega-initial:end -->

The structure removes the four cross-subsystem coordinates from Omega's log-Cholesky chart:

<!-- generated:omega-chart:begin -->
| Omega | covariance cells | chart coordinates |
|---|---:|---:|
| block-diagonal (declared `structure`) | 10 | 6 |
| unstructured control (same numbers) | 10 | 10 |
<!-- generated:omega-chart:end -->

**Every production optimizer reaches the separate fits' optimum from one fit.** Each cross-subsystem
covariance stays exactly `0.0`. The objective gap is of the order the joint ODE solve leaves against
two separate ones. Parameters agree to the optimizers' own stopping tolerances, and each optimizer
converges in the joint fit exactly where it converges in the separate ones. `Fisher` and
`NaturalGradient` stop at their iteration cap in both, because the joint path is the two separate
paths side by side. The unstructured control reaches a lower objective by estimating PK-biomarker
correlations that do not exist in the model the data were drawn from:

<!-- generated:omega-headline:begin -->
Over 8 optimizer configurations the largest objective gap is 1.37e-06 (1.29e-09 of the objective), every cross-subsystem covariance is exactly zero, and the largest Omega disagreement is 1.07e-04 correlation units. The unstructured control lands 2.23 below the separate fits' objective with a cross-subsystem correlation of up to 0.279.
<!-- generated:omega-headline:end -->

<!-- generated:omega-optimizers:begin -->
| optimizer | joint objective | separate objectives, summed | objective gap | largest parameter gap (relative) | largest Omega gap (correlation units) | largest cross-subsystem covariance | converged (joint / separate) | iterations (joint / separate) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Rtr | 1065.051576 | 1065.051576 | 1.15e-07 | 7.90e-08 | 3.73e-07 | 0 | yes / yes | 7 / 11 |
| Rbfgs | 1065.051577 | 1065.051576 | 1.37e-06 | 4.03e-05 | 1.07e-04 | 0 | yes / yes | 26 / 30 |
| Fisher | 1065.189327 | 1065.189327 | 5.63e-08 | 2.07e-08 | 5.46e-07 | 0 | no / no | 30 / 60 |
| NaturalGradient | 1065.189321 | 1065.189321 | 5.76e-08 | 2.07e-08 | 5.46e-07 | 0 | no / no | 30 / 60 |
| Bfgs | 1065.051576 | 1065.051576 | 1.04e-07 | 1.64e-06 | 5.67e-06 | 0 | yes / yes | 18 / 24 |
| Lbfgs | 1065.051576 | 1065.051576 | 2.19e-07 | 5.78e-06 | 8.27e-05 | 0 | yes / yes | 17 / 29 |
| JointSimultaneous | 1065.054197 | 1065.054196 | 2.65e-07 | 7.16e-07 | 9.64e-07 | 0 | yes / yes | 13 / 13 |
| JointSimultaneous (non-centered) | 1065.054197 | 1065.054196 | 2.98e-07 | 1.82e-07 | 2.00e-06 | 0 | yes / yes | 22 / 30 |
| Rtr, unstructured control | 1062.819169 | 1065.051576 | -2.23 | 3.62e-04 | 0.279 | 0.00978 | yes / yes |  |
<!-- generated:omega-optimizers:end -->

![Fitted Omega correlations under the separate fits, one block-diagonal fit, and the unstructured control](assets/omega_structure_heatmaps.png)

![Disagreement of each optimizer's one fit with the separate fits, against the unstructured control](assets/omega_structure_optimizers.png)

**An uncertainty report does not fabricate a standard error for a structural zero.** It lists the
cell as `fixed_zero` with no chart coordinate, where the unstructured control estimates it with an
error:

<!-- generated:omega-uncertainty:begin -->
| covariance | structured: derivation | estimate | standard error | unstructured: derivation | estimate | standard error |
|---|---|---:|---:|---|---:|---:|
| `omega_covariance[ETA_KE,ETA_KA]` | `independent` | 0.00940 | 0.00761 | `independent` | 0.00935 | 0.00761 |
| `omega_covariance[ETA_KIN,ETA_KA]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | -0.00733 | 0.00931 |
| `omega_covariance[ETA_KIN,ETA_KE]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | 0.00978 | 0.00606 |
| `omega_covariance[ETA_KOUT,ETA_KA]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | -0.00165 | 0.0106 |
| `omega_covariance[ETA_KOUT,ETA_KE]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | 3.16e-04 | 0.00672 |
| `omega_covariance[ETA_KOUT,ETA_KIN]` | `independent` | -0.0127 | 0.00839 | `independent` | -0.0126 | 0.00839 |
<!-- generated:omega-uncertainty:end -->

**Every commit.** `crates/mantra-fit/tests/omega_structure_fit.rs` fits a three-effect model with
a two-group structure under all eight optimizer configurations, and an unstructured control. It
fails if any of them writes back a nonzero structural cell, and if the control does not estimate
one. `crates/mantra-manifolds/tests/covariance_structure.rs` covers the grammar's refusals and the
chart round trip. The smoke tier of this section (`--mode smoke`: `Rtr` and both states of
`JointSimultaneous`) runs in `just validation`, and its claims are checked by the same verify
script.

**Scope.** `structure` is accepted on the subject-level block. The occasion-, group-,
group-occasion- and group-chain-aware fitters and information operators refuse it by name.
