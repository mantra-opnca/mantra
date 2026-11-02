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

Each endpoint's term of the objective at the joint mode, the shared prior and Laplace correction,
and their changes along a fit, are reported by every evaluation and fit and printed by `mantra
objective-decomposition` (issue #225); the evidence is
[`../multi_endpoint_likelihood_contributions/`](../multi_endpoint_likelihood_contributions/README.md).

## Evidence (Stage 1, every commit; Stage 2 below)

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
  `endpoint_residual(row.endpoint)` in `observation_nll_for_plan`) fails the
  hand-derived sum, the factorization, both derivative tests and the two-assay test;
- reading endpoint 0's compartment for every record (`amounts[endpoint_compartments[0]]` in the
  matrix-exponential kernel) fails the per-record readout, the hand-derived sum, the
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
| Cross-endpoint residual correlation, per-record combined likelihoods (#82) | Not modelled: endpoints are conditionally independent given the random effects |

## Measured evidence

<!-- evidence:start -->
Regenerated by `just validation` (`multi_endpoint_evidence` example, then `validation/scripts/plot_multi_endpoint.py`, which rewrites this section and fails on regression). All values are at `eta = 0` on the 12-subject cohort.

**Exact factorization.** Across all subjects the multi-endpoint data term equals the sum of the two endpoint-filtered single-endpoint objectives to 4.0e-13 (worst absolute residual); the endpoint gradients sum to the multi-endpoint gradient to 2.1e-10.

![Multi-endpoint validation dashboard](assets/multi-endpoint-dashboard.png)

| Subject | Parent records | Metabolite records | Parent data NLL | Metabolite data NLL | Multi data NLL | Factorization residual |
|---|---:|---:|---:|---:|---:|---:|
| subject-01 | 10 | 8 | 7.884 | 3.713 | 11.6 | -2.1e-14 |
| subject-02 | 10 | 8 | 5.651 | -0.2893 | 5.361 | -1.7e-13 |
| subject-03 | 10 | 8 | 14.13 | -0.8997 | 13.23 | -2.8e-13 |
| subject-04 | 10 | 8 | 8.062 | 1.49 | 9.552 | 2.8e-13 |
| subject-05 | 10 | 8 | 6.06 | 1.886 | 7.946 | -1.5e-13 |
| subject-06 | 10 | 8 | 8.996 | -0.2205 | 8.776 | 2.0e-13 |
| subject-07 | 10 | 8 | 6.413 | -1.049 | 5.364 | 4.0e-13 |
| subject-08 | 10 | 8 | 9.131 | 1.94 | 11.07 | -1.6e-13 |
| subject-09 | 10 | 8 | 9.974 | 0.9399 | 10.91 | -9.2e-14 |
| subject-10 | 10 | 8 | 7.655 | 1.679 | 9.334 | 2.3e-13 |
| subject-11 | 10 | 8 | 3.986 | 3.589 | 7.575 | -2.4e-13 |
| subject-12 | 10 | 8 | 9.905 | 1.014 | 10.92 | -2.9e-13 |

| Coordinate | Parent gradient | Metabolite gradient | Multi gradient | Parent + metabolite - multi |
|---|---:|---:|---:|---:|
| log V_TISSUE | -6.162 | 11.68 | 5.514 | -2.2e-12 |
| log CL_RENAL | -16.56 | 6.873 | -9.688 | -8.2e-12 |
| ETA_CL_RENAL | -16.56 | 6.873 | -9.688 | -8.2e-12 |
| log K_GALLBLADDER | 23.04 | -10.47 | 12.57 | 5.9e-11 |
| log SIGMA_MET | 0 | 13.26 | 13.26 | -1.3e-12 |
| log K_EHC | 16.78 | -1.576 | 15.21 | 4.4e-11 |
| log SIGMA_ADD | -21.38 | 0 | -21.38 | 6.7e-13 |
| log Q_TISSUE | -25.54 | -13.7 | -39.23 | -1.8e-11 |
| log K_BILIARY | 57.81 | -146.7 | -88.89 | -1.6e-10 |
| log KA | -111.5 | -4.464 | -116 | 7.6e-12 |
| log K_MET | -44.73 | 189.6 | 144.9 | 1.9e-10 |
| log CL_MET | 0 | 159 | 159 | -2.1e-10 |
| log V_MET | 0 | -159 | -159 | 2.1e-10 |
| log CL_HEPATIC | -488.7 | -4.479 | -493.2 | 4.5e-11 |
| log V_PARENT | 537 | -0.3743 | 536.6 | -1.7e-11 |

Three things this table shows directly:

- **Endpoints inform disjoint parameters.** `log CL_MET`, `log V_MET` and `log SIGMA_MET` carry a parent gradient of exactly 0; `log SIGMA_ADD` carries a metabolite gradient of exactly 0 — each endpoint's residual coordinate moves only its own records.
- **Endpoints can pull a shared parameter in opposite directions.** `log K_BILIARY` has a parent gradient of 57.81 and a metabolite gradient of -146.7 at the starting point, so the combined gradient (-88.89) is dominated by the metabolite endpoint. This is the metric-scale question Stage 2 must settle before an optimizer is trusted on these models.
- **`CL_MET` and `V_MET` are not separately identifiable from amount data.** Their metabolite gradients (159 and -159) are equal and opposite because only `k_el_m = CL_MET / V_MET` enters an endpoint that reads a compartment amount. This is a property of the model/endpoint pairing, not of the multi-endpoint code.

| Step | Max scaled error, exact joint gradient vs central finite differences (subject-01, all 15 coordinates) |
|---:|---:|
| 0.01 | 1.21e-02 |
| 0.001 | 1.22e-04 |
| 0.0001 | 1.22e-06 |
| 1e-05 | 8.67e-08 |
| 1e-06 | 5.54e-07 |
| 1e-07 | 3.63e-06 |

Best agreement 8.7e-08: truncation error falls with the step until round-off takes over, the usual U-shape.
<!-- evidence:end -->

## Cohort fixture and CLI reports

`fixtures/parent_metabolite_two_endpoint.model.json` is the enterohepatic-recirculation network with a
metabolite compartment observed on `DV_Metabolite`, each endpoint with its own additive sigma.
`validation/scripts/generate_multi_endpoint_population.py` writes a 12-subject cohort from
`scipy.linalg.expm` of a rate matrix assembled in the script (no MANTRA code), with fixed-seed IIV and
per-endpoint noise, one censored parent row, one missing metabolite row and one excluded parent row.
`just validation` writes `reports/simulation.json`, `reports/laplace_objective.json` and
`reports/diagnostics.json`, plus the Stage 2 reports (`geometry.json`, `information_residual.json`,
`fit.json`, `uncertainty.json`, `stage2_evidence.json`). `parent_metabolite_two_endpoint_initial.model.json`
is the same model with every parameter moved by a fixed factor away from the generating value; the fit
starts there.

## Stage 2: information, fit, geometry, occasion/IOV, adjoint, adapter

Every guard Stage 1 left in place is lifted; each site now selects a record's error model with
`plan.endpoint_residual(prediction.endpoint)` and indexes residual coordinates through the endpoint's own
`residual_range`. Nothing reads "the" error model of a multi-endpoint plan any more.

| Path | Evidence (each fails under the first-endpoint mutant it targets) |
|---|---|
| Expected / conditional Gauss-Newton / matrix-free information, residual-log information (`mantra-information`) | `cargo test -p mantra-information --test multi_endpoint`: hand-derived eta=0 FIM (`1/sigma^2` additive, `1/(sigma^2 f^2) + 2/f^2` proportional), factorization into endpoint-filtered single-endpoint FIMs to 1e-10, dense = matrix-free, residual block = a per-record count on the owning endpoint's coordinate. A mutant weighting every record by the first endpoint fails the tests of this row that target it. |
| Record attribution, geometry, CLI `information` / `geometry` | `endpoint` on every observation-class record's information and geometry contribution (missing and excluded rows included); `cargo test -p mantra-cli --test multi_endpoint_cli`. |
| All eight optimizers and the uncertainty report (`mantra-fit`) | `cargo test -p mantra-fit --test multi_endpoint`: each optimizer improves the objective and moves both endpoints' error scales toward their truth from a perturbed start; RTR recovers every parameter within 25%; the uncertainty report names the endpoint that owns each residual coordinate. |
| Occasion-level and `iov_lumped` execution, conditional objective, joint derivatives, directional third-order contraction | `cargo test -p mantra-engine --test multi_endpoint_occasion`: factorization block by block in the joint coordinate (zero cross-endpoint residual curvature), central finite differences on each endpoint's own residual coordinate, third-order contraction against a finite difference of the joint Hessian, and endpoint-declaration-order invariance of the joint Laplace, `block_elimination` and `linearized_kappa` objectives (the marginal objectives do not factorize by endpoint). |
| Checkpointed adjoint | `cargo test -p mantra-engine --test multi_endpoint` and `--test initial_state`: one output row per endpoint, parent and metabolite records sharing every sampling time, gradient equal to the forward joint gradient in every block, and across a partial reset in both directions (the terminal-state rows sit after the endpoint rows). |
| PharmPy adapter | `adapters/pharmpy` tests: one dependent variable and DVID per endpoint, exact reconstruction asserted directly (not through `export_envelope`, which falls back to the source package on a hash mismatch), a multi-DV model is never read as one endpoint, metadata that disagrees with the PharmPy statements is rejected, and per-DVID predictions match MANTRA and hand-derived closed forms. |

### Measured evidence

<!-- stage2:start -->
Regenerated by `just validation` (`validation/scripts/verify_multi_endpoint_stage2.py`, which fails on regression). These are measurements for the decision gate; nothing here changes an optimizer default or adds per-endpoint weighting.

**Metric scale.** Per-endpoint share of the fixed-effect expected FIM at the generating model (`eta = 0`), summed from the per-record decomposition (which recomposes the population matrix to 6.95e-16):

| Endpoint | Records (obs/cens/miss/excl) | Trace share | Rank | Condition (own rank) |
|---|---|---|---|---|
| `DV_Parent` | 118/1/0/1 | 31.1% | 8 | 2.74e+07 |
| `DV_Metabolite` | 95/0/1/0 | 68.9% | 8 | 5.31e+06 |
| combined | | 100% | 10 of 12 | 4.83e+06 |

The metabolite endpoint's largest information eigenvalue is 2.09x the parent's. Diagonal shares: `KA` 13% metabolite; `CL_RENAL` 82% metabolite; `V_PARENT` 6% metabolite; `Q_TISSUE` 65% metabolite; `V_TISSUE` 92% metabolite; `CL_HEPATIC` 12% metabolite; `K_BILIARY` 96% metabolite; `K_GALLBLADDER` 82% metabolite; `K_EHC` 80% metabolite; `K_MET` 99% metabolite; `CL_MET` 100% metabolite; `V_MET` 100% metabolite.

**Eta curvature.** The data part of the eta Hessian at `eta = 0`, summed over subjects, is 51 from `DV_Parent` and 310 from `DV_Metabolite` (86% metabolite); the *observed* parent curvature is negative for subject-04 (an observed, not expected, Hessian need not be positive for one endpoint alone).

**Identifiability.** Information each endpoint puts on the eigen-directions of the combined matrix (smallest eigenvalues; loadings are in the log chart):

| Direction | Eigenvalue | Dominant loadings | Information from parent | from metabolite | Parent share |
|---|---|---|---|---|---|
| null | 9.93e-12 | `Q_TISSUE` +0.45, `CL_RENAL` +0.45, `V_PARENT` +0.45 | 1.82e-11 | 3.35e-12 |  |
| null | 0 | `CL_MET` +0.71, `V_MET` +0.71, `KA` +0.00 | 0 | 1.62e-27 |  |
| weak #9 | 0.0707 | `CL_RENAL` +0.72, `V_TISSUE` -0.68, `Q_TISSUE` -0.14 | 0.0431 | 0.0276 | 61% |
| weak #8 | 0.499 | `Q_TISSUE` +0.67, `K_EHC` -0.48, `K_GALLBLADDER` +0.41 | 0.353 | 0.146 | 71% |
| weak #7 | 17.6 | `K_EHC` +0.62, `Q_TISSUE` +0.53, `K_GALLBLADDER` -0.44 | 10.6 | 6.98 | 60% |

The combined information has numerical rank 10 of 12: the 2 null directions are scale invariances of the *amount* readout (only rate constants such as `CL/V` enter), and both endpoints project numerically zero information on them (below 1e-8 of the largest eigenvalue), so no endpoint is the one that fails to inform them. The weakest informed directions, by contrast, are informed by both endpoints in comparable amounts (parent share column), so neither endpoint alone is what leaves them weak. One of them is `CL_MET` and `V_MET` scaled together (equal same-sign loadings in the log chart: only `CL_MET/V_MET` enters). The parent endpoint has exactly zero information on `CL_MET`, `V_MET`, which only the metabolite endpoint informs; it does inform `K_MET`, through the recirculation loop back to the gut.

**Residual scales.** The residual-log expected information has one coordinate per endpoint (`SIGMA_ADD` (DV_Parent), `SIGMA_MET` (DV_Metabolite)); its normalized off-diagonal is 0.00553 (nonzero only through the eta coupling of the marginal covariance).

**Fit recovery.** `riemannian_trust_region_product_manifold` from a perturbed start, 37 iterations, converged = True, objective 104.666. Error scales (each endpoint's own):

| Parameter | Endpoint | Truth | Start | Estimate | Estimate / truth | SD |
|---|---|---|---|---|---|---|
| `SIGMA_ADD` | `DV_Parent` | 0.5 | 0.711 | 0.531 | 1.06 | 0.0347 |
| `SIGMA_MET` | `DV_Metabolite` | 0.3 | 0.217 | 0.27 | 0.90 | 0.0196 |

Identifiable quantities (rate constants; the fit's individual clearances and volumes are not separately identified):

| Rate | Truth | Start | Estimate | Estimate / truth | Note |
|---|---|---|---|---|---|
| k_a (KA) | 2.5 | 3.04 | 2.52 | 1.01 |  |
| k_el_p (CL_RENAL/V_PARENT) | 0.04 | 0.0273 | 0.0933 | 2.33 | weakly informed (small eigenvalue) |
| k_dist_p (Q_TISSUE/V_PARENT) | 0.1 | 0.0716 | 0.00056 | 0.01 | flat ridge: equal-objective fits disagree (start sensitivity below) |
| k_redist_p (Q_TISSUE/V_TISSUE) | 0.05 | 0.0369 | 6.73e-09 | 0.00 | weakly informed (small eigenvalue) |
| k_hep (CL_HEPATIC/V_PARENT) | 1.5 | 1.07 | 1.55 | 1.04 |  |
| k_biliary (K_BILIARY) | 0.5 | 0.609 | 0.532 | 1.06 |  |
| k_gallbladder (K_GALLBLADDER) | 0.4 | 0.322 | 0.304 | 0.76 |  |
| k_ehc (K_EHC) | 0.6 | 0.709 | 0.849 | 1.41 |  |
| k_met (K_MET) | 0.3 | 0.254 | 0.293 | 0.98 |  |
| k_el_m (CL_MET/V_MET) | 0.2 | 0.259 | 0.193 | 0.96 |  |

Individual parameters (the null directions let a volume and its clearances drift together, and the weakly informed rates run to a bound): `KA` 1.01x, `CL_RENAL` 2.35x, `V_PARENT` 1.01x, `Q_TISSUE` 0.00565x, `V_TISSUE` 4.2e+04x, `CL_HEPATIC` 1.05x, `K_BILIARY` 1.06x, `K_GALLBLADDER` 0.761x, `K_EHC` 1.41x, `K_MET` 0.976x, `CL_MET` 0.989x, `V_MET` 1.03x. `OMEGA` 4.02e-13 vs truth 0.04.

**Start sensitivity.** The fit above is default `rtr` from the shipped start (offset exponent 0.75), and `rtr` does not converge from every start of this model. The model has a null direction and a nearly empty pathway (`CL_RENAL` beside `CL_HEPATIC`, `V_TISSUE` against `Q_TISSUE`), and an `rtr` trial step can carry the nonidentified `CL_RENAL` and the variance of its random effect to an extreme, where the conditional Hessian log-determinant is no longer positive definite and the trust region collapses (issues #249, #61). Each row refits from the generating-to-start offsets raised to the power in the first column (`1` the full offsets, `-1` their mirror image; the shipped start is marked); every outcome is kept. `joint-simultaneous` converges everywhere, but this model's flat ridge lets it stop at a different point of equal objective, so it is not used for the recovery table above.

| Start exponent | Optimizer | Converged | Iterations | Rejected steps | Objective | `k_dist_p` / truth | Omega |
|---|---|---|---|---|---|---|---|
| +0.25 | `rtr` | True | 16 | 1 | 104.6662 | 0.939 | 0.00181 |
| +0.25 | `joint-simultaneous` | True | 143 | 14 | 104.6664 | 0.0649 | 1.12e-06 |
| +0.50 | `rtr` | True | 26 | 5 | 104.6662 | 0.939 | 7.6e-15 |
| +0.50 | `joint-simultaneous` | True | 121 | 6 | 104.6665 | 0.0839 | 2.03e-06 |
| +0.75 (shipped) | `rtr` | True | 37 | 9 | 104.6662 | 0.0056 | 4.02e-13 |
| +0.75 (shipped) | `joint-simultaneous` | True | 141 | 10 | 104.6666 | 0.105 | 2.39e-06 |
| +1.00 | `rtr` | False | 100 | 15 | 116.6186 | 1.02e-09 | 4.34e+22 |
| +1.00 | `joint-simultaneous` | True | 144 | 9 | 104.6667 | 0.133 | 3.23e-06 |
| -1.00 | `rtr` | True | 45 | 17 | 104.6662 | 0.936 | 1.18e-11 |
| -1.00 | `joint-simultaneous` | True | 143 | 15 | 104.6663 | 0.0303 | 9.51e-07 |

All eight optimizers are exercised on a smaller identifiable two-endpoint model by `cargo test -p mantra-fit --test multi_endpoint` (each improves the objective and moves both endpoints' error scales toward their truth; RTR recovers every parameter within 25%).
<!-- stage2:end -->

### Decision gates (resolved)

- **Per-endpoint weighting: not needed.** The likelihood already weights every record by its own
  endpoint's estimated variance, which is the principled weighting; extra objective weights would stop the
  estimator being maximum likelihood, and a fitted weight is not identifiable against its sigma (only
  `w / sigma^2` enters). The metabolite dominating the information trace and the eta curvature (the shares
  are in the Stage 2 evidence above) is real information, not a defect. Fisher-type metrics (natural gradient, RTR) already account for
  it and are scale-invariant, and all eight optimizers converged or improved on the two-endpoint models
  without any weighting. Revisit only if an optimizer fails on a markedly more lopsided model; a metric
  scaling for the Euclidean optimizers would be an optimizer-only change that leaves the optimum alone.
- **Identifiability flagging: `mantra identifiability` (#61).** The exact null directions of an amount readout
  (`CL`/`V` scale invariances) are reported as null *combinations*, with per-endpoint attribution, pre-fit at the
  generating values and post-fit at this fit (null combinations, `Q_TISSUE`/`V_TISSUE` boundary runs flagged
  because they align with the deficient subspace); see
  [`../identifiability_design/README.md`](../identifiability_design/README.md).
