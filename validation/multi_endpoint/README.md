# Multiple continuous endpoints on one structural component

Issue #46 lets one structural component carry several endpoints — a parent and its metabolite read
off two compartments of a `matrix_exponential`/`generic_ode` system, or two assays of one analyte
with different error models on an analytical kernel. The grammar and semantics are in
[`docs/model-ir.md`](../../docs/model-ir.md) (endpoints) and
[`docs/data-binding.md`](../../docs/data-binding.md) (`endpoint` on observation records, the
`DVID`-style CSV column). This directory records the evidence.

## Scientific stance

Endpoints are **conditionally independent given the random effects**. The conditional objective is
exactly

```
NLL(eta) = sum over records  nll_{endpoint(record)}( y, prediction_{endpoint(record)}(eta) )  +  prior(eta)
```

Every observation-class record (observed, censored, missing, excluded) names its endpoint, and its
state stays distinct — a missing metabolite row never becomes a missing parent row, and censoring is
scored on the record's own endpoint. Endpoints own **disjoint residual parameters**; the residual
coordinate block is laid out endpoint by endpoint. Cross-endpoint residual correlation is not
modelled (a different, jointly specified likelihood), and per-record combined likelihoods are #82,
not this issue.

## Evidence (Stage 1, every commit)

`cargo test -p mantra-engine --test multi_endpoint` and `cargo test -p mantra-cli --test
multi_endpoint_cli`, plus unit tests in `mantra-model` and `mantra-data`. Expected values are hand-derived
closed forms or an algorithmically independent kernel; no test compares a kernel to itself. The
parent is additive-normal and the metabolite proportional-normal, so a wrong-error-model mutant
changes the likelihood, not just a sigma value.

| Invariant | Oracle |
|---|---|
| Each record reads the compartment of *its own* endpoint (parent vs metabolite), on `matrix_exponential` and `generic_ode` | Hand-derived `A(t) = D e^{-a t}`, `M(t) = D k12/(a-km) (e^{-km t} - e^{-a t})` |
| The conditional objective equals the per-endpoint sum plus one eta prior, with observed, censored (`-ln Phi`), missing and excluded rows all present | Hand-written normal NLL and an independent `erfc` series/continued-fraction CDF (not the engine's Abramowitz-Stegun CDF) |
| Factorization: `NLL(multi) = NLL(parent-only model) + NLL(metabolite-only model) - prior` on endpoint-filtered data | Two single-endpoint plans built from the same parameters |
| Joint `[fixed_log; residual_log; eta]` gradient and Hessian, including each endpoint's own residual coordinate, and exactly zero cross-endpoint residual curvature | Central finite differences of the conditional objective |
| Eta gradient/Hessian | Central finite differences |
| `generic_ode` (diffsol BDF) agrees with `matrix_exponential` for value, eta first/second order, joint gradient and the full third-order tensor | Cross-kernel agreement (independent algorithms) |
| Directional derivative equals the joint gradient contracted with the direction | Joint-gradient path vs directional-sensitivity path |
| Several endpoints may read one analytical `central_concentration` (two assays, distinct sigmas); residual block is `[SIGMA_A, SIGMA_B]` in endpoint order | Hand-derived one-compartment closed form and normal NLL |
| Compile: ordered disjoint residual ranges, residual coordinate round trip moves only the intended endpoint | Structural asserts |
| `DVID`-style binding maps codes to endpoint ids, keeps dose rows endpoint-free and every record state distinct; unmapped/empty code and unbound `DVID` fail the whole binding | CSV fixtures in `mantra-data` tests |
| Simulation labels each record with its endpoint and draws per-endpoint noise; diagnostics report per-endpoint IWRES spread/shrinkage and label residual records | CLI test on the cohort below |

### Mutation sensitivity

Checked by hand against two plausible wrong implementations (each mutated in isolation, then
reverted):

- scoring every record with the first endpoint's error model (`primary_residual()` instead of
  `endpoint_residual(row.endpoint)` in `observation_nll_for_plan`) fails five tests — the
  hand-derived sum, the factorization, both derivative tests and the two-assay test;
- reading endpoint 0's compartment for every record (`amounts[endpoint_compartments[0]]` in the
  matrix-exponential kernel) fails four tests — the per-record readout, the hand-derived sum, the
  factorization and the joint derivatives.

The existing single-endpoint goldens (`absorption_history_golden`, `occasion_dose_paths_golden`) still
reproduce every recorded digest bit for bit once the new always-zero `Prediction.endpoint` Debug text
is ignored, so the refactor did not perturb any existing numerics.

### Rejections (explicit, never a silent first endpoint)

| Case | Result |
|---|---|
| Observation without `endpoint` against a multi-endpoint model | Validation error naming the count |
| Observation naming an undeclared endpoint (multi- *or* single-endpoint model) | Validation error naming the id |
| `endpoint` on a dose/reset/series record | Rejected when the document is read/validated |
| Two endpoints sharing a residual parameter | `Unsupported`: endpoints must own disjoint residual parameters |
| Multiple components | `Unsupported` (structural composition is a separate capability) |
| Information operators, every `mantra-fit` optimizer and uncertainty entry point, occasion-level/`iov_lumped` execution, checkpointed adjoint | `Unsupported`: "does not yet support multi-endpoint models (issue #46)" |

## Measured evidence

<!-- evidence:start -->
Regenerated by `just validation` (`multi_endpoint_evidence` example, then `validation/scripts/plot_multi_endpoint.py`, which rewrites this section and fails on regression). All values are at `eta = 0` on the 12-subject cohort.

**Exact factorization.** Across all subjects the multi-endpoint data term equals the sum of the two endpoint-filtered single-endpoint objectives to 8.0e-14 (worst absolute residual); the endpoint gradients sum to the multi-endpoint gradient to 1.4e-11.

![Multi-endpoint validation dashboard](assets/multi-endpoint-dashboard.png)

| Subject | Parent records | Metabolite records | Parent data NLL | Metabolite data NLL | Multi data NLL | Factorization residual |
|---|---:|---:|---:|---:|---:|---:|
| subject-01 | 10 | 8 | 7.884 | 3.713 | 11.6 | -4.8e-14 |
| subject-02 | 10 | 8 | 5.651 | -0.2893 | 5.361 | -3.5e-14 |
| subject-03 | 10 | 8 | 14.13 | -0.8997 | 13.23 | -8.0e-14 |
| subject-04 | 10 | 8 | 8.062 | 1.49 | 9.552 | 3.6e-15 |
| subject-05 | 10 | 8 | 6.06 | 1.886 | 7.946 | 5.3e-15 |
| subject-06 | 10 | 8 | 8.996 | -0.2205 | 8.776 | -2.3e-14 |
| subject-07 | 10 | 8 | 6.413 | -1.049 | 5.364 | 4.3e-14 |
| subject-08 | 10 | 8 | 9.131 | 1.94 | 11.07 | -2.7e-14 |
| subject-09 | 10 | 8 | 9.974 | 0.9399 | 10.91 | -4.4e-14 |
| subject-10 | 10 | 8 | 7.655 | 1.679 | 9.334 | 2.5e-14 |
| subject-11 | 10 | 8 | 3.986 | 3.589 | 7.575 | 1.3e-14 |
| subject-12 | 10 | 8 | 9.905 | 1.014 | 10.92 | 3.6e-15 |

| Coordinate | Parent gradient | Metabolite gradient | Multi gradient | Parent + metabolite - multi |
|---|---:|---:|---:|---:|
| log V_TISSUE | -6.162 | 11.68 | 5.514 | 7.4e-13 |
| log CL_RENAL | -16.56 | 6.873 | -9.688 | 8.6e-13 |
| ETA_CL_RENAL | -16.56 | 6.873 | -9.688 | 8.6e-13 |
| log K_GALLBLADDER | 23.04 | -10.47 | 12.57 | 1.0e-12 |
| log SIGMA_MET | 0 | 13.26 | 13.26 | -2.1e-13 |
| log K_EHC | 16.78 | -1.576 | 15.21 | 1.2e-12 |
| log SIGMA_ADD | -21.38 | 0 | -21.38 | -9.6e-14 |
| log Q_TISSUE | -25.54 | -13.7 | -39.23 | 2.0e-13 |
| log K_BILIARY | 57.81 | -146.7 | -88.89 | 1.6e-12 |
| log KA | -111.5 | -4.464 | -116 | -1.7e-12 |
| log K_MET | -44.73 | 189.6 | 144.9 | -6.1e-12 |
| log CL_MET | 0 | 159 | 159 | 1.4e-11 |
| log V_MET | 0 | -159 | -159 | -1.4e-11 |
| log CL_HEPATIC | -488.7 | -4.479 | -493.2 | -5.1e-12 |
| log V_PARENT | 537 | -0.3743 | 536.6 | 3.4e-12 |

Three things this table shows directly:

- **Endpoints inform disjoint parameters.** `log CL_MET`, `log V_MET` and `log SIGMA_MET` carry a parent gradient of exactly 0; `log SIGMA_ADD` carries a metabolite gradient of exactly 0 — each endpoint's residual coordinate moves only its own records.
- **Endpoints can pull a shared parameter in opposite directions.** `log K_BILIARY` has a parent gradient of 57.81 and a metabolite gradient of -146.7 at the starting point, so the combined gradient (-88.89) is dominated by the metabolite endpoint. This is the metric-scale question Stage 2 must settle before an optimizer is trusted on these models.
- **`CL_MET` and `V_MET` are not separately identifiable from amount data.** Their metabolite gradients (159 and -159) are equal and opposite because only `k_el_m = CL_MET / V_MET` enters an endpoint that reads a compartment amount. This is a property of the model/endpoint pairing, not of the multi-endpoint code.

| Step | Max scaled error, exact joint gradient vs central finite differences (subject-01, all 15 coordinates) |
|---:|---:|
| 0.01 | 1.21e-02 |
| 0.001 | 1.22e-04 |
| 0.0001 | 1.22e-06 |
| 1e-05 | 2.51e-08 |
| 1e-06 | 2.57e-07 |
| 1e-07 | 9.01e-07 |

Best agreement 2.5e-08: truncation error falls with the step until round-off takes over, the usual U-shape.
<!-- evidence:end -->

## Cohort fixture and CLI reports

`fixtures/parent_metabolite_two_endpoint.model.json` is the enterohepatic-recirculation network with a
metabolite compartment observed on `DV_Metabolite`, each endpoint with its own additive sigma.
`validation/scripts/generate_multi_endpoint_population.py` writes a 12-subject cohort from
`scipy.linalg.expm` of a rate matrix assembled in the script (no MANTRA code), with fixed-seed IIV and
per-endpoint noise, one censored parent row, one missing metabolite row and one excluded parent row.
`just validation` writes `reports/simulation.json`, `reports/laplace_objective.json` and
`reports/diagnostics.json`.

## Stage 2 (decision gate — not built yet)

Open scientific questions to settle with evidence before choosing defaults, tracked inside #46:

- **Information decomposition.** The expected/observed information and the Laplace metric need a
  per-endpoint decomposition. Does one endpoint dominate the eta Hessian (metric scale mismatch when
  endpoint scales differ by orders of magnitude), and does the fixed-effect metric need per-endpoint
  weighting before an optimizer is safe?
- **Identifiability.** A metabolite endpoint constrains different structural parameters than the parent;
  the geometry reports (spectra, rank, record contributions) should attribute weak directions to the
  endpoint that fails to inform them.
- **Fit.** Whether the optimizers work unchanged once the information operators are per-endpoint, and
  sim-est recovery of both endpoints' sigmas on this cohort.
- **Adjoint.** The checkpointed adjoint has one scalar output channel; a multi-endpoint form needs one
  channel per endpoint.
- **Occasion/IOV × multi-endpoint**, and PharmPy adapter translation of multi-endpoint models.
