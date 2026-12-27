# A Model Master File packet, end to end

Issue #328, [`docs/mmf.md`](../../docs/mmf.md). A synthetic oral drug: 24 subjects drawn from a known
model, one 100 mg dose, seven samples. The [request](fixtures/request.json) states the question and the
context of use, the [plan](fixtures/evidence-plan.json) declares 13 criteria, and the
[assessment](fixtures/assessment.json) says where the evidence is. The holder and the reviewer are
fictional, and nothing here concerns a real drug or a submission.

- [Draft model analysis report](packet/report/model-analysis-report.md)
- [Orientation file](packet/report/orientation.md)
- [Manifest](packet/manifest.json), with the checksum and status of every file

```sh
just on-demand mmf-example            # make the evidence, the packet and this page again
mantra mmf verify validation/mmf/packet      # check the committed packet
```

## Outcomes

Before any evidence every criterion was `not_run`. With it: 9 met, 1 not met,
2 indeterminate, 1 not run.

One clause of the plan was not declared before every result. `vpc-coverage` accepts
`undefined_check_cells` because a trial run of this example showed such cells; the plan is still
version 1 and does not record that. In real use it would be a second version of the plan, naming the
result that had been seen, and the criterion would carry `seen_before_revision`.

| Criterion | Class | Outcome | Observed | Findings |
|---|---|---|---|---|
| closed-form | `software_verification` | `met` | 2.22e-16 (over 7) | none |
| fit-converged | `model_estimation` | `met` | 1 | none |
| fit-modes | `model_estimation` | `met` | 1 | none |
| fit-curvature | `model_estimation` | `met` | 1 | none |
| clearance-precision | `model_estimation` | `met` | 5.14 % | none |
| absorption-shrinkage | `model_estimation` | `not_met` | 11.89 % | none |
| plausible-estimates | `model_estimation` | `met` | none | none |
| clearance-recovery | `parameter_recovery` | `met` | 3.995 L/h | none |
| simulation-complete | `predictive_validation` | `met` | 0 (over 4800) | none |
| vpc-coverage | `predictive_validation` | `met` | 0 (over 21) | `undefined_check_cells`, `provenance_not_recorded` |
| clearance-sensitivity | `sensitivity_uncertainty` | `indeterminate` | 3.007 L/h | `fit_not_converged` |
| external-prediction | `external_validation` | `not_run` | none | `evidence_not_supplied` |
| literature-clearance | `applicability` | `indeterminate` | none | `reference_without_payload` |

`absorption-shrinkage` has a limit chosen to fail. `clearance-sensitivity` is the inconclusive one: its
clearance is within the limits, but the fit stopped after two iterations, and the plan did not accept
that. No second study was supplied, and the published value is a citation with nothing behind it; neither
counts as met. The judgement of the estimates is a person's, and the packet says so.

## Estimates

| Run | CL | V | Ka | SIGMA_ADD | SIGMA_PROP |
|---|---|---|---|---|---|
| fit | 3.95 | 20.06 | 1.137 | 0.06142 | 0.09301 |
| recovery | 3.995 | 19.69 | 1.225 | 0.04936 | 0.09402 |
| sensitivity | 3.007 | 25.52 | 0.8391 | 0.05433 | 0.1123 |

The data were drawn with CL 4, V 20, Ka 1.2, SIGMA_ADD 0.05 and SIGMA_PROP 0.1.

## Other uses

| Use | Standing | Outside the context in |
|---|---|---|
| adult-75-mg | `within_declared_context` | none |
| child-infusion | `unsupported_outside_context` | population, product, formulation, route, dose amount |

The declared context against the data:

| Dimension | Support | Detail |
|---|---|---|
| route | `within` | the data covers extravascular |
| dose amount | `outside` | the declared context asks for 50 to 150 mg, and the data covers 100 to 100 mg |
| endpoint | `within` | the data covers DV |

Every subject received 100 mg, so the declared dose range is wider than the data. The packet shows that as
a gap.

## What a later change does

Each row assesses the same evidence again under one change, against the first assessment. A changed
request or criterion needs a second version of the plan, which says that every result had been seen.

| Change | Claims invalidated | Claims unchanged | Met / not met / indeterminate / not run |
|---|---|---|---|
| another id for the same model | 0 | 13 | 0 / 1 / 11 / 1 |
| criterion threshold | 1 | 12 | 0 / 0 / 12 / 1 |
| model revision | 12 | 1 | 0 / 0 / 12 / 1 |
| data cut | 10 | 3 | 0 / 0 / 12 / 1 |
| objective | 12 | 1 | 0 / 0 / 12 / 1 |
| engine version | 13 | 0 | 0 / 0 / 12 / 1 |

Another id for the same model invalidates nothing. The claim about the engine survives everything but
another engine version. No claim is met in any row: a criterion written after its result was seen carries
the finding `seen_before_revision`, and version 2 accepts it nowhere. So the looser limit does not turn the
failed criterion into a met one; it becomes indeterminate.

## What each packet holds

| Packet | Disclosure | Files included | Files withheld | Taken as recorded on verifying | Cannot be made again | Included files computed from withheld data |
|---|---|---|---|---|---|---|
| the committed packet: the simulation withheld | `restricted` | 41 | 6 | evidence simulation | evidence simulation, evidence literature | 0 |
| nothing withheld | `restricted` | 47 | 0 | nothing | evidence literature | 0 |
| the study's data withheld | `restricted` | 44 | 3 | data study | evidence fit, evidence simulation, evidence sensitivity, evidence literature | 14 |

All three carry the same claims. Even with nothing withheld the packet is restricted, because the
published value was never supplied.

## Damaged packets

| Damage | Verifies | First error |
|---|---|---|
| one byte changed | no | `evidence/fit/estimates.json` has sha256 96f1d8b0a8d22bb12a6088655a5371444a77cfa5307d78a500101893c17d8cf5 and 431243 bytes, not the ec0bda29ab232b950b8f8f4b92f9a64eb45907a69543407700921b76528c27c5 and 431243 listed |
| a file missing | no | missing file `evidence/fit/estimates.json`: No such file or directory (os error 2) |
| a file added | no | `note.txt` is in the packet and not in its manifest |
| an unsafe path in the manifest | no | unsafe path `../request.json`: it leaves the bundle (`..`) |
| a report value and its checksum changed | no | report/model-analysis-report.md is not what the packet's evidence gives |
