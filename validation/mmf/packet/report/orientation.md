# Orientation: Exposure of a synthetic oral drug after one dose

A draft evidence packet assembled by software for people to review. It is not a submission or an eCTD sequence, and it records no regulatory decision.

This is a restricted export. It does not hold everything its claims rest on: the files below marked withheld, and the items listed under "What cannot be made again", are not here.

## Where to start

- `report/model-analysis-report.md`: the draft report, with every outcome and gap.
- `assessment-result.json`: the same as data; `manifest.json` lists every file.
- `mantra mmf verify DIR`: checks every byte and computes the assessment and both reports again, offline.

## Software

| Evidence | MANTRA version | Platform | Numerical mode |
|---|---|---|---|
| engine | 0.1.0 | not recorded | not recorded |
| fit | 0.1.0 | macos aarch64, rustc 1.98.0 | strict |
| recovery | 0.1.0 | macos aarch64, rustc 1.98.0 | strict |
| simulation | 0.1.0 | macos aarch64, rustc 1.98.0 | not recorded |
| sensitivity | 0.1.0 | macos aarch64, rustc 1.98.0 | strict |
| this packet | 0.1.0 | not recorded | not recorded |

## Execution order

The plan's order. A recorded command is what the run itself says it was started with, and its paths are those of the machine it ran on; a planned command is what the plan states.

| Step | Evidence | Method | Reads | Command |
|---|---|---|---|---|
| 1 | engine | Compare the engine's predictions for one typical subject with the closed form of the one-compartment oral model, evaluated outside MANTRA. | the pinned inputs | planned: `python3 validation/scripts/mmf_example.py . --only oracle` |
| 2 | fit | Fit the model to the study from displaced starting values. | the pinned inputs | recorded: `mantra fit final.model.json study.events.json --threads 1 --bundle runs/fit` |
| 3 | recovery | Fit the same model to data drawn again from the truth. | the pinned inputs | recorded: `mantra fit final.model.json redrawn.events.json --threads 1 --bundle runs/recovery` |
| 4 | simulation | Simulate 200 replicates of the study from the fit. | fit | recorded: `mantra simulate final.model.json study.events.json --fit runs/fit --replicates 200 --seed 328 --threads 1 --bundle runs/simulation` |
| 5 | vpc | A visual predictive check: 5th, 50th and 95th percentiles at each sampling time against their 90% simulation intervals. | fit, simulation | planned: `mantra vpc final.model.json study.events.json --fit runs/fit --simulation runs/simulation --request vpc-request.json --output runs/vpc.json` |
| 6 | sensitivity | Fit the model without between-subject variability in absorption, on a budget of two iterations. | the pinned inputs | recorded: `mantra fit fixed_absorption.model.json study.events.json --max-iterations 2 --threads 1 --bundle runs/sensitivity` |
| 7 | external | Check the fitted model on a second study. | the pinned inputs | none |
| 8 | literature | Compare clearance with a published value. | the pinned inputs | none |

## Supporting files

| Id | Role | Description |
|---|---|---|
| truth-model | source data | The model the data were drawn from. |
| data-dictionary | data dictionary | The fields of the event documents. |
| vpc-request | script | The predictive check's own request. |

## Files

Every file but this one and `manifest.json`, which lists this one too.

| Path | Role | Bytes | SHA-256 | Status |
|---|---|---|---|---|
| `request.json` | request | 2929 | `129c6782cd95307a17cb5f0f107d9c663fa5c12d34bc3ee4858ed8884c126b1f` | included |
| `evidence-plan.json` | evidence plan | 8861 | `343edb2a613393b2c51866997daaea46068997a79ef132c7c62b42c07f029c22` | included |
| `assessment.json` | assessment as written | 3340 | `ee79c2a9850fcdc6e7e1c276104adfd8cf4aa74219d050c5a3efc5087afb0ac5` | included |
| `assessment-result.json` | assessment with its result (the ledger) | 35996 | `b2cedb136224557996b9cee66d3d1cd98734681013364fb3b8ce47d1070601af` | included |
| `evidence/engine/engine.json` | evidence | 305 | `7e83cb7b484461e04cf67f134d2955b9e969a6b867e4f3b6fd9ca3281bc33518` | included |
| `evidence/fit/configuration.json` | evidence | 215 | `f5eff1f0d56802b66a02071bc7a76c4c0bab8a0f53cd0010876902b14fc479d9` | included |
| `evidence/fit/diagnostics.json` | evidence | 124133 | `1a112993b3ed63c72acc776ea03ca823985815bf0a1fb10ea30d000a746d08bb` | included |
| `evidence/fit/estimates.json` | evidence | 431243 | `ec0bda29ab232b950b8f8f4b92f9a64eb45907a69543407700921b76528c27c5` | included |
| `evidence/fit/events.json` | evidence | 30463 | `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` | included |
| `evidence/fit/manifest.json` | evidence | 2597 | `d462ca5a6178f15f619357489c174a59efae5d91f20160edde5013397d701ee7` | included |
| `evidence/fit/model/package.json` | evidence | 3474 | `ce71bf34d065de05b5559cabf8b6a04d7282bff891a5aa191b1a467cadd65625` | included |
| `evidence/fit/parameter-uncertainty.json` | evidence | 58099 | `6dbc2f373f24dff42ddeafd418da67ab53e5adc9cf6ccac50080425c79263617` | included |
| `evidence/fit/runtime-policy.json` | evidence | 611 | `dbe486e7166c5bc360f6a0040d4618607e85f67d64367cd62c3cbf383c11a806` | included |
| `evidence/fit/subject-results.json` | evidence | 92802 | `ecc14a668d5d47e66a582ee928aa90a99b80db5486b6bb9d7682c60f7867e083` | included |
| `evidence/fit/uncertainty-request.json` | evidence | 372 | `ec741ebf9e2e926f859f36c1a67c58995fdaf7f92a2feb484bac5b4ff39efbfa` | included |
| `evidence/recovery/configuration.json` | evidence | 215 | `f5eff1f0d56802b66a02071bc7a76c4c0bab8a0f53cd0010876902b14fc479d9` | included |
| `evidence/recovery/diagnostics.json` | evidence | 123128 | `11d1bcf123026980c55678ebb2aa9583f14cbdb8eed235d9ccb0de4dde390975` | included |
| `evidence/recovery/estimates.json` | evidence | 429901 | `3cce5e8345ee2e5aafd9aeee72daf6756b0c9e9ae9827327f5f5fea838512594` | included |
| `evidence/recovery/events.json` | evidence | 30585 | `5da8c77aba5959df24a479302005f08f93398c24e0f0ecb06e72ac34836a8932` | included |
| `evidence/recovery/manifest.json` | evidence | 2604 | `7cf78767c50a58cb581610b0c1cdc079c03e66517a9fc3506a028ad12721320b` | included |
| `evidence/recovery/model/package.json` | evidence | 3474 | `ce71bf34d065de05b5559cabf8b6a04d7282bff891a5aa191b1a467cadd65625` | included |
| `evidence/recovery/parameter-uncertainty.json` | evidence | 57965 | `bbed0a2128d0de5aeb4d4d8a5df3ffa7669c7c613126c068aff03c8b4ff05f95` | included |
| `evidence/recovery/runtime-policy.json` | evidence | 611 | `dbe486e7166c5bc360f6a0040d4618607e85f67d64367cd62c3cbf383c11a806` | included |
| `evidence/recovery/subject-results.json` | evidence | 92793 | `231333e5a6664cc3d5fd8ef80c6d05fc98bf43e70b799f66637dd9f9686859f8` | included |
| `evidence/recovery/uncertainty-request.json` | evidence | 372 | `ec741ebf9e2e926f859f36c1a67c58995fdaf7f92a2feb484bac5b4ff39efbfa` | included |
| `evidence/sensitivity/configuration.json` | evidence | 214 | `20224e8fa9eb18fb9fe519ec6da8418116e57f9c8f724f14e78a16e08398a8fd` | included |
| `evidence/sensitivity/diagnostics.json` | evidence | 120030 | `fbcb45856d85500ce9c6ab526c18f93f62aefdb9286189a282adac153569f9ac` | included |
| `evidence/sensitivity/estimates.json` | evidence | 365513 | `b9bea76c1fc9314453b32cc7316d87754267a2b5686ced2c4b64eb3ac10a9558` | included |
| `evidence/sensitivity/events.json` | evidence | 30463 | `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` | included |
| `evidence/sensitivity/manifest.json` | evidence | 2670 | `b36d35342ddd0bc12f694460f1eb523a7ac1f06a1441b3d8076673b334b2d8d8` | included |
| `evidence/sensitivity/model/package.json` | evidence | 3100 | `887c39b737a82b001f9f466dcdf6a643b2e267e1846eb0e030e37a778f309ab2` | included |
| `evidence/sensitivity/parameter-uncertainty.json` | evidence | 37921 | `145fbf7b992b88ee0373661a554fdf395cb85fbdab56e2db4ca4765fe451fba6` | included |
| `evidence/sensitivity/runtime-policy.json` | evidence | 611 | `dbe486e7166c5bc360f6a0040d4618607e85f67d64367cd62c3cbf383c11a806` | included |
| `evidence/sensitivity/subject-results.json` | evidence | 91932 | `afc54b1c5ec3bb74de4b2e4d468d306140d3b6508d1678c123a25c84092c57a3` | included |
| `evidence/sensitivity/uncertainty-request.json` | evidence | 372 | `ec741ebf9e2e926f859f36c1a67c58995fdaf7f92a2feb484bac5b4ff39efbfa` | included |
| `evidence/simulation/configuration.json` | evidence | 366 | `8a3cbb55e0875196a7a818b675970f96c27e9124736b96361918c80f21912527` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/simulation/events.json` | evidence | 30463 | `ec0ce35bf26b535f2192a7157bfa1f9b57ddd81fcdcbeb394d4fc56ead73a0f7` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/simulation/manifest.json` | evidence | 1767 | `5e872e3163483f39bb0da6e5e23912d78846f4c5edc5e1b2f1425b90166f4a48` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/simulation/model/package.json` | evidence | 3474 | `ce71bf34d065de05b5559cabf8b6a04d7282bff891a5aa191b1a467cadd65625` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/simulation/runtime-policy.json` | evidence | 611 | `dbe486e7166c5bc360f6a0040d4618607e85f67d64367cd62c3cbf383c11a806` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/simulation/simulation.json` | evidence | 11429719 | `2062f3c79a8840c69ef790fb94c6a064035a4ab5796b10a9b7406ddd5946d86d` | withheld: 11 MB of simulated records, left out of the repository. The planned command makes them again. |
| `evidence/vpc/vpc.json` | evidence | 36887 | `b6589887c3a104ca1046c35c304bdad4b5f0aa38b39763e1cc147bb48f41c892` | included |
| `files/data-dictionary/data-dictionary.json` | supporting file | 410 | `43855efc7f6d4622420349bc56ed84152cdf0236809fe58e6ee00a5ba5f1e4ee` | included |
| `files/truth-model/truth.model.json` | supporting file | 3474 | `8ae8bc267c4a1aa48a108fa6d74dd1c20fecc09fc92be174f91c3fce7ca8fb1b` | included |
| `files/vpc-request/vpc-request.json` | supporting file | 473 | `f5f55428a93aafb88c8436a383caf16907f584223b627c0ea1c5f587e0e01c69` | included |
| `report/model-analysis-report.md` | draft model analysis report | 19976 | `bfa504454caf0f1fbe8997903e116ea73ef6fd8217232ef1a2e0953f89470e23` | included |

## What cannot be made again

- evidence simulation: 6 of its files are withheld
- evidence literature: an external reference; its payload was never supplied

## Steps that stay with the holder

The packet does none of these. The regulatory team maps its files to a submission.

| Step | As supplied |
|---|---|
| letter of intent | not supplied |
| DMF number | not supplied |
| letter of authorization | not supplied |
| confidentiality choices | not supplied |
| eCTD module placement | not supplied |
| submission file formats | not supplied |
| eCTD assembly and validation | not supplied |
| submission | not supplied |

