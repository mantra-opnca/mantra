# Draft model analysis report: Exposure of a synthetic oral drug after one dose

A draft evidence packet assembled by software for people to review. It is not a submission or an eCTD sequence, and it records no regulatory decision.

Request `synthetic-oral-exposure`, plan `synthetic-oral-exposure-plan` version 1, assessment `synthetic-oral-exposure-1` of 2026-12-27. Claims digest `763c823d281415fa97a7491392e8de38621bb81737ddc30922354d36d14b5bcc`.

## 1. Outcomes and open points

Of 13 prespecified criteria: 9 met, 1 not met, 2 indeterminate, 1 not run. There is no overall verdict: whether these outcomes are enough for the decision is for the reviewers.

| Criterion | Class | Outcome | Observed | Reason |
|---|---|---|---|---|
| closed-form | software_verification | met | 2.220446049250313e-16 (over 7) | the rule is satisfied |
| fit-converged | model_estimation | met | 1 | the rule is satisfied |
| fit-modes | model_estimation | met | 1 | the rule is satisfied |
| fit-curvature | model_estimation | met | 1 | the rule is satisfied |
| clearance-precision | model_estimation | met | 5.140488567170102 % | the rule is satisfied |
| absorption-shrinkage | model_estimation | not_met | 11.893978763830404 % | the rule is not satisfied |
| plausible-estimates | model_estimation | met | no value was read | the rule is satisfied (human assertion `estimates-read`) |
| clearance-recovery | parameter_recovery | met | 3.994627510684731 L/h | the rule is satisfied |
| simulation-complete | predictive_validation | met | 0 (over 4800) | the rule is satisfied |
| vpc-coverage | predictive_validation | met | 0 (over 21) | the rule is satisfied, with findings the plan accepted in advance: undefined_check_cells, provenance_not_recorded |
| clearance-sensitivity | sensitivity_uncertainty | indeterminate | 3.006856157946061 L/h | the rule is satisfied, but the plan did not accept in advance: fit_not_converged |
| external-prediction | external_validation | not_run | no value was read | the planned evidence was not supplied |
| literature-clearance | applicability | indeterminate | no value was read | the evidence cannot decide this criterion: reference_without_payload |

What the packet leaves open:

| About | Gap |
|---|---|
| criterion absorption-shrinkage | not_met: the rule is not satisfied |
| criterion clearance-sensitivity | indeterminate: the rule is satisfied, but the plan did not accept in advance: fit_not_converged |
| criterion external-prediction | not_run: the planned evidence was not supplied |
| criterion literature-clearance | indeterminate: the evidence cannot decide this criterion: reference_without_payload |
| context support, dose amount | outside: the declared context asks for 50 to 150 mg, and the data covers 100 to 100 mg |
| withheld evidence simulation | 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| letter of intent | not supplied; an operation of the holder and the regulatory team |
| DMF number | not supplied; an operation of the holder and the regulatory team |
| letter of authorization | not supplied; an operation of the holder and the regulatory team |
| confidentiality choices | not supplied; an operation of the holder and the regulatory team |
| eCTD module placement | not supplied; an operation of the holder and the regulatory team |
| submission file formats | not supplied; an operation of the holder and the regulatory team |
| eCTD assembly and validation | not supplied; an operation of the holder and the regulatory team |
| submission | not supplied; an operation of the holder and the regulatory team |
| sign-off | no person has signed these claims |

## 2. Question and context of use

| Field | As the holder states it |
|---|---|
| Holder | Example Holder (fictional) |
| Type | product model |
| Profile | population_pk_nlme |
| Question | What exposure does one oral dose of the synthetic drug give in adults? |
| Intended decision | Choose the dose of a further synthetic study. No person is dosed. |
| Scientific rationale | One compartment with first-order absorption and elimination describes the concentrations; between-subject variability enters clearance, volume and absorption. |
| Context of use `adult-single-dose` | Predict concentrations in adults after one oral dose of tablet A. |
| Model influence | medium: The model interpolates between a small number of doses that a study could also test. |
| Consequence of a wrong decision | low: A wrong choice wastes a synthetic study. |

| Dimension | Declared |
|---|---|
| population | adults |
| product | synthetic drug, tablet A |
| formulation | immediate-release tablet |
| route | extravascular |
| dose amount | 50 to 150 mg |
| endpoint | DV |

Assumptions:

- Clearance does not change with dose between 50 and 150 mg.
- One dose tells nothing of accumulation.

Limitations:

- Every subject received 100 mg, so the rest of the dose range rests on linearity.
- No covariate was recorded.

Exclusions:

- Children, other formulations, and repeated doses.

## 3. Models and data

| Model | Role | Scientific hash |
|---|---|---|
| final | assessed | `c914e3a72a49fff1f5b0a43c4eb3c2ba700df2fc2cce2df24c0b32ccb32bf99a` |
| fixed-absorption | sensitivity alternative | `6bd795d0cd6a72d8cf9863779eac58c808dd2d7fbf217f167fa6f35f67dee576` |
| truth | simulation truth | `0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285` |

Objective: LaplaceContinuous. Engine version: 0.1.0.

| Data | Role | Subjects | Records by state | Source | SHA-256 |
|---|---|---|---|---|---|
| study | development | 24 | censored 14, dose 24, observed 154 | Drawn from `truth` (seed 2361001): 24 subjects, 100 mg, seven samples. | `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` |
| redrawn | simulated | 24 | censored 20, dose 24, observed 148 | The study's design drawn again from `truth` (seed 328). | `5da8c77aba5959df24a479302005f08f93398c24e0f0ecb06e72ac34836a8932` |

The declared context against the development and external data:

| Dimension | Support | Detail |
|---|---|---|
| route | within | the data covers extravascular |
| dose amount | outside | the declared context asks for 50 to 150 mg, and the data covers 100 to 100 mg |
| endpoint | within | the data covers DV |

## 4. Evidence plan

Declared on 2026-12-27 by Example Holder (fictional), pinned as `343edb2a613393b2c51866997daaea46068997a79ef132c7c62b42c07f029c22`.

| Criterion | Statement | Rationale | Rule | Evidence |
|---|---|---|---|---|
| closed-form | Predictions agree with the closed form. | An engine that solves the model wrongly makes every other result wrong. | the reported value at `/max_relative_error` is at most 1e-9, over at least 7 units | engine |
| fit-converged | The fit converged. | Estimates of an unfinished search are not the model's. | the fit converged | fit |
| fit-modes | Every subject's mode search finished. | The Laplace approximation is taken at the mode. | every conditional-mode search converged | fit |
| fit-curvature | The conditional-Hessian audit names no subject. | A nearly singular block makes the approximation unreliable. | the conditional-Hessian audit names no block | fit |
| clearance-precision | Clearance has a relative standard error of at most 15%. | Exposure is dose over clearance. | the relative standard error of CL (%) is at most 15 | fit |
| absorption-shrinkage | Shrinkage of the absorption effect is at most 5%. | Individual absorption estimates are to be read. The limit is strict on purpose: this example has a criterion that fails. | the SD shrinkage of ETA_KA (%) is at most 5 | fit |
| plausible-estimates | The estimates are plausible for the drug. | No single number decides it. | a named person decides: Clearance, volume and absorption lie where the drug's class puts them. | fit |
| clearance-recovery | Clearance is recovered within 20% of the truth, 4 L/h. | The design and the estimator must be able to find a known answer. | the estimate of CL is between 3.2 and 4.8 | recovery |
| simulation-complete | No simulation task failed. | A failed replicate is not a missing one. | the fraction of simulation tasks that failed is at most 0, over at least 4800 units | simulation |
| vpc-coverage | At most 20% of the observed percentiles fall outside their intervals. | About 10% are expected outside a 90% interval; with 21 dependent percentiles the count varies. | the fraction of observed VPC quantiles outside their simulated interval is at most 0.2, over at least 15 units | vpc |
| clearance-sensitivity | Without variability in absorption, clearance stays between 3 and 5 L/h. | The answer should not rest on one random effect. | the estimate of CL is between 3 and 5 | sensitivity |
| external-prediction | The model predicts a second study. | Development data cannot show it. | a named person decides: The predictive check of the second study shows no trend. | external |
| literature-clearance | Clearance agrees with a published value. | A second source would support use outside the study. | a named person decides: The published value lies within the fit's uncertainty. | literature |

## 5. Evidence by class

Verification of the software is about MANTRA. It is not evidence that a model is fit for a use.

### software_verification

Evidence `engine`, supplied as a document: a JSON report, `mantra.validation.mmf-closed-form/v1`.

| Field | Recorded |
|---|---|
| SHA-256 | `7e83cb7b484461e04cf67f134d2955b9e969a6b867e4f3b6fd9ca3281bc33518` |
| status | not recorded |
| engine version | 0.1.0 |
| made at | 2026-12-27T08:33:05Z |
| model | not recorded |
| data | not recorded |

**closed-form: met.** Rule: the reported value at `/max_relative_error` is at most 1e-9, over at least 7 units. Observed: 2.220446049250313e-16 (over 7). Reason: the rule is satisfied.

### model_estimation

Evidence `fit`, supplied as a run bundle: run of `fit`.

| Field | Recorded |
|---|---|
| SHA-256 | `d462ca5a6178f15f619357489c174a59efae5d91f20160edde5013397d701ee7` |
| status | success |
| engine version | 0.1.0 |
| made at | 2026-12-27T08:33:05Z |
| model | final `c914e3a72a49fff1f5b0a43c4eb3c2ba700df2fc2cce2df24c0b32ccb32bf99a` |
| data | study `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` |
| objective | LaplaceContinuous |
| optimizer | riemannian_trust_region_product_manifold |
| numerical mode | strict |
| platform | macos aarch64, rustc 1.98.0 |
| failed subjects | 0 of 24 |
| conditional-mode searches stopped short | 0 of 24 |

| Parameter | Estimate | Unit | Relative standard error (%) |
|---|---|---|---|
| CL | 3.949573792512309 | L/h | 5.140488567170102 |
| V | 20.061885540336224 | L | 6.604202198324663 |
| Ka | 1.1371985118094448 | 1/h | 7.712297521078067 |
| SIGMA_ADD | 0.06141735941730157 | mg/L | 15.975100451418578 |
| SIGMA_PROP | 0.09301135253341808 | 1 | 9.24925038971705 |

**fit-converged: met.** Rule: the fit converged. Observed: 1. Reason: the rule is satisfied.

**fit-modes: met.** Rule: every conditional-mode search converged. Observed: 1. Reason: the rule is satisfied.

**fit-curvature: met.** Rule: the conditional-Hessian audit names no block. Observed: 1. Reason: the rule is satisfied.

**clearance-precision: met.** Rule: the relative standard error of CL (%) is at most 15. Observed: 5.140488567170102 %. Reason: the rule is satisfied.

**absorption-shrinkage: not_met.** Rule: the SD shrinkage of ETA_KA (%) is at most 5. Observed: 11.893978763830404 %. Reason: the rule is not satisfied.

**plausible-estimates: met.** Rule: a named person decides: Clearance, volume and absorption lie where the drug's class puts them.. Observed: no value was read. Reason: the rule is satisfied (human assertion `estimates-read`).

### parameter_recovery

Evidence `recovery`, supplied as a run bundle: run of `fit`.

| Field | Recorded |
|---|---|
| SHA-256 | `7cf78767c50a58cb581610b0c1cdc079c03e66517a9fc3506a028ad12721320b` |
| status | success |
| engine version | 0.1.0 |
| made at | 2026-12-27T08:33:06Z |
| model | final `c914e3a72a49fff1f5b0a43c4eb3c2ba700df2fc2cce2df24c0b32ccb32bf99a` |
| data | redrawn `5da8c77aba5959df24a479302005f08f93398c24e0f0ecb06e72ac34836a8932` |
| objective | LaplaceContinuous |
| optimizer | riemannian_trust_region_product_manifold |
| numerical mode | strict |
| platform | macos aarch64, rustc 1.98.0 |
| failed subjects | 0 of 24 |
| conditional-mode searches stopped short | 0 of 24 |

| Parameter | Estimate | Unit | Relative standard error (%) |
|---|---|---|---|
| CL | 3.994627510684731 | L/h | 6.115346352637708 |
| V | 19.68918651565067 | L | 5.935251029541677 |
| Ka | 1.2248317843614283 | 1/h | 9.318385836984552 |
| SIGMA_ADD | 0.04935815787139476 | mg/L | 35.7540263315976 |
| SIGMA_PROP | 0.0940160881208626 | 1 | 10.722268368638108 |

**clearance-recovery: met.** Rule: the estimate of CL is between 3.2 and 4.8. Observed: 3.994627510684731 L/h. Reason: the rule is satisfied.

### predictive_validation

Evidence `simulation`, supplied as a run bundle: run of `simulate`.

| Field | Recorded |
|---|---|
| SHA-256 | `5e872e3163483f39bb0da6e5e23912d78846f4c5edc5e1b2f1425b90166f4a48` |
| status | success |
| engine version | 0.1.0 |
| made at | 2026-12-27T08:33:06Z |
| model | final `c914e3a72a49fff1f5b0a43c4eb3c2ba700df2fc2cce2df24c0b32ccb32bf99a` |
| data | study `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` |
| objective | LaplaceContinuous |
| platform | macos aarch64, rustc 1.98.0 |
| made from | fit |
| failed simulation tasks | 0 of 4800 |

Evidence `vpc`, supplied as a document: a JSON report, `mantra.vpc-summary/v1alpha1`.

| Field | Recorded |
|---|---|
| SHA-256 | `b6589887c3a104ca1046c35c304bdad4b5f0aa38b39763e1cc147bb48f41c892` |
| status | not recorded |
| engine version | not recorded |
| made at | not recorded |
| model | final `c914e3a72a49fff1f5b0a43c4eb3c2ba700df2fc2cce2df24c0b32ccb32bf99a` |
| data | study `80cd97051e33719114f925dc8f848eadb165d3df540186df13026ec736f3bfb6` |
| objective | LaplaceContinuous |
| made from | fit, simulation |
| check cells without a value from every replicate | 4 of 21 |

Findings in the evidence:

- undefined_check_cells: 4 of 21 bin and quantile cells have no value from every replicate
- provenance_not_recorded: the document does not record both the engine version and the time that made it

**simulation-complete: met.** Rule: the fraction of simulation tasks that failed is at most 0, over at least 4800 units. Observed: 0 (over 4800). Reason: the rule is satisfied.

**vpc-coverage: met.** Rule: the fraction of observed VPC quantiles outside their simulated interval is at most 0.2, over at least 15 units. Observed: 0 (over 21). Reason: the rule is satisfied, with findings the plan accepted in advance: undefined_check_cells, provenance_not_recorded.

- undefined_check_cells: 4 of 21 bin and quantile cells have no value from every replicate (accepted in advance: At the late times the lowest percentile can fall below the limit of quantification, in the data or in a replicate.)
- provenance_not_recorded: the document does not record both the engine version and the time that made it (accepted in advance: A VPC summary records no engine version or time; the fit and the simulation it names do.)

### external_validation

Evidence `external`, not supplied: nothing supplied.

Findings in the evidence:

- evidence_not_supplied: the planned evidence was not supplied

**external-prediction: not_run.** Rule: a named person decides: The predictive check of the second study shows no trend.. Observed: no value was read. Reason: the planned evidence was not supplied.

- evidence_not_supplied: the planned evidence was not supplied (not accepted by the plan)

### sensitivity_uncertainty

Evidence `sensitivity`, supplied as a run bundle: run of `fit`.

| Field | Recorded |
|---|---|
| SHA-256 | `b36d35342ddd0bc12f694460f1eb523a7ac1f06a1441b3d8076673b334b2d8d8` |
| status | partial |
| engine version | 0.1.0 |
| made at | 2026-12-27T08:33:06Z |
| model | fixed-absorption `6bd795d0cd6a72d8cf9863779eac58c808dd2d7fbf217f167fa6f35f67dee576` |
| data | study `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` |
| objective | LaplaceContinuous |
| optimizer | riemannian_trust_region_product_manifold |
| numerical mode | strict |
| platform | macos aarch64, rustc 1.98.0 |
| failed subjects | 0 of 24 |
| conditional-mode searches stopped short | 0 of 24 |

| Parameter | Estimate | Unit | Relative standard error (%) |
|---|---|---|---|
| CL | 3.006856157946061 | L/h | 5.5656156114053195 |
| V | 25.517888591201675 | L | 6.542549612754864 |
| Ka | 0.8390706577511864 | 1/h | 3.645064268824502 |
| SIGMA_ADD | 0.05433067503371254 | mg/L | 10.327341889776442 |
| SIGMA_PROP | 0.11226554448723325 | 1 | 4.852672609920545 |

Findings in the evidence:

- fit_not_converged: the fit did not converge in 2 iterations
- uncertainty_unqualified: the parameter uncertainty report is not qualified

**clearance-sensitivity: indeterminate.** Rule: the estimate of CL is between 3 and 5. Observed: 3.006856157946061 L/h. Reason: the rule is satisfied, but the plan did not accept in advance: fit_not_converged.

- fit_not_converged: the fit did not converge in 2 iterations (not accepted by the plan)

### applicability

Evidence `literature`, cited by Example Holder (fictional): A published clearance the holder has not supplied (fictional): external reference.

Findings in the evidence:

- reference_without_payload: a citation with no payload in the packet; it is listed and decides nothing

**literature-clearance: indeterminate.** Rule: a named person decides: The published value lies within the fit's uncertainty.. Observed: no value was read. Reason: the evidence cannot decide this criterion: reference_without_payload.

- reference_without_payload: a citation with no payload in the packet; it is listed and decides nothing (not accepted by the plan)

## 6. Applicability to other uses

**adult-75-mg: within the declared context.** The same tablet at 75 mg. Finding: the declared context covers this use; what the packet offers it is the criteria's outcomes, and the context's assumptions still have to hold.

| Dimension | Fit | Detail |
|---|---|---|
| population | within | both state `adults` |
| product | within | both state `synthetic drug, tablet A` |
| formulation | within | the declared context covers immediate-release tablet |
| route | within | the declared context covers extravascular |
| dose amount | within | the candidate use asks for 75 to 75 mg, and the declared context covers 50 to 150 mg |
| endpoint | within | the declared context covers DV |

**child-infusion: unsupported: outside the declared context.** An infusion in children. Finding: no criterion of this packet speaks to this use; it needs its own context, plan and evidence.

| Dimension | Fit | Detail |
|---|---|---|
| population | outside | the candidate use states `children` and the declared context `adults` |
| product | outside | the candidate use states `synthetic drug, solution B` and the declared context `synthetic drug, tablet A` |
| formulation | outside | solution is not in the declared context, which covers immediate-release tablet |
| route | outside | iv is not in the declared context, which covers extravascular |
| dose amount | outside | the candidate use asks for 5 to 20 mg, and the declared context covers 50 to 150 mg |
| endpoint | within | the declared context covers DV |

## 7. Changes since the previous assessment

No previous assessment was supplied.

## 8. Statements by people

Everything in this section is a person's statement, recorded as supplied. MANTRA checks none of it.

| Assertion | By | Date | Criterion | Text |
|---|---|---|---|---|
| estimates-read | Example Reviewer (fictional) | 2026-12-27 | plausible-estimates | The estimates are close to the values the data were drawn from. |

Material the holder cites:

None.

Sign-offs:

None.

