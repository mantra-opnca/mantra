# Model Master File evidence assembly

Issue #328, roadmap tier G4. `mantra mmf` takes a declared context of use, criteria pinned before
the results, and the exact runs that answer them. It writes a packet that people can review: a
ledger, a draft model analysis report, an orientation file and an inventory with checksums. The
packet verifies offline.

The packet records evidence and gaps. It says nothing about whether an agency would take it, and no
output has a field for that. There is no overall verdict either: a reader sees the count of each
outcome over all criteria.

```sh
mantra mmf check request.json evidence-plan.json                     # nothing supplied: all not_run
mantra mmf check request.json evidence-plan.json assessment.json --output result.json
mantra mmf build request.json evidence-plan.json assessment.json --output-dir packet
mantra mmf verify packet --expect-digest SHA256
```

`check` and `build` take `--project DIR` where the assessment names a project's attempts.
`check` exits 0 whatever the outcomes are, since an unmet criterion is a result. `verify` exits 1
where anything differs. The worked example is [`validation/mmf`](../validation/mmf/README.md).

## Scope

Built: the profile `population_pk_nlme`, for a product model, a reusable framework or a reusable
method. The assessed model must have at least one random effect.

Named and refused, because they are not built: `qsp_context_of_use` (the report moved here from
#329), `physiologically_based_pk`, `computational_fluid_dynamics` and `modeling_platform`.

## The four documents

| Document | Written by | Holds |
|---|---|---|
| `mantra.mmf-request/v1alpha1` | the holder | the question, the intended decision, the context of use, model influence and decision consequence with reasons, limitations, exclusions, and the pinned models, data, objective and engine version |
| `mantra.mmf-evidence-plan/v1alpha1` | the holder, before the results | the planned evidence in execution order, and each criterion with its class, rationale, rule and the findings it accepts in advance |
| `mantra.mmf-assessment/v1alpha1` | the holder, with a `result` that MANTRA writes | where the evidence is, people's assertions and sign-offs, other uses to test, what is withheld; and the ledger, outcomes, applicability and gaps |
| `mantra.mmf-export-manifest/v1alpha1` | `mantra mmf build` | every file of the packet with its role, SHA-256, size and whether it is included or withheld |

None of them is a field of a model package, a run bundle or a project manifest, and none of those
changed. Each document pins the one before it by the SHA-256 of its bytes: the plan pins the
request, and the assessment pins the plan. `mantra document check --file FILE` checks one document
alone. All reject unknown fields.

## Outcomes

| Outcome | Meaning |
|---|---|
| `met` | the value was read, it satisfies the rule, and no finding stands that the plan did not accept in advance |
| `not_met` | the value was read and does not satisfy the rule |
| `indeterminate` | evidence was supplied and does not decide |
| `not_run` | the planned evidence was not supplied |

A finding is something the evidence says against itself, read from its bytes: a fit that did not
converge, subjects with no evaluation, records the run excluded, conditional-mode searches that
stopped short, blocks the conditional-Hessian audit names, a boundary diagnostic, unqualified or
missing uncertainty, failed simulation tasks, check cells without a value from every replicate, a
run made before the plan. Each carries its count and denominator. A plan may accept one of these
for one criterion, with a reason, and the packet still shows it. Uncertainty findings bear only on
rules that read the uncertainty.

Some findings can never be accepted, because they mean the evidence is absent or is about something
else: another model, data cut, objective or engine version than the request pins, the wrong class,
an unreadable payload, a run that failed, a reference with no payload, an upstream fit that is not in
the ledger.

What is wrong with a fit is wrong with a simulation of it and with a predictive check of that
simulation. The chain is found by digest: a simulation report names the `estimates.json` it was made
from, and a VPC summary names that, its simulation bundle and its events.

### Rules

- `range`: a measure within a lower and an upper bound, over at least `minimum_denominator` units.
  Measures: a parameter's estimate or relative standard error, a random effect's shrinkage, the
  fractions of failed subjects, flagged blocks and failed simulation tasks, the fraction of observed
  VPC quantiles outside their simulated interval, and a number a report states at a JSON pointer.
- `state`: the fit converged, every subject was evaluated, every mode search converged, the audit
  names no block, or the uncertainty is qualified.
- `human_judgement`: a rule in words. One named person's assertion decides it and is shown as
  theirs. A person cannot decide any other criterion.

### Evidence classes

| Class | Evidence |
|---|---|
| `software_verification` | a report about the engine; never a run of a model on data |
| `model_estimation`, `predictive_validation` | the assessed model on development data |
| `external_validation` | the assessed model on data pinned as external validation |
| `parameter_recovery` | a pinned model on data pinned as simulated |
| `sensitivity_uncertainty` | a pinned model on development data; an alternative may have another objective |
| `applicability` | the assessed model on any pinned data |

The class is checked against the artifact, not against its label. A validation report of the software
names no pinned model and no pinned data, so it cannot meet a criterion about the model. One dataset
cannot be pinned under two roles.

## The plan comes first

A run made before the day the plan was declared gives the finding `made_before_plan`, unless a
revision names it as seen. A later plan version says which plan it supersedes, why, and which
results its author had seen; those carry `seen_before_revision` on every claim. The dates are
declared and the run's own: a digest shows what was pinned, and cannot show that a person had not
looked.

## What changes a claim

Each claim records what it rests on: digests of its criterion, its evidence, the pinned models and
data of its class and the context of use, with the objective and the engine version. Give an earlier
completed assessment as `previous`, and the result lists each earlier claim that no longer stands
and what moved: the criterion or threshold, the model revision, the data cut, the objective, the
engine version, the context of use or the evidence. A claim about the software rests on no model,
data or context.

An alias is no input. A project attempt is pinned by its id and a ref is refused; a pinned model
may be given another id in the request without touching a claim.

## Other uses

A `candidate_uses` entry is compared with the declared context on population, product, formulation,
route, dose amount, endpoint and covariate ranges. One dimension outside makes the use unsupported,
whatever the criteria say. A dimension one side does not state, or states in another unit, is
undetermined; units are never converted. The declared context is itself compared with what the
pinned data held. A use inside the context is not thereby validated for a new product: it has the
packet's outcomes, and the context's assumptions still have to hold.

## The packet

```text
manifest.json                      every other file: role, SHA-256, bytes, included or withheld
request.json  evidence-plan.json   the pinned documents
assessment.json                    as its author wrote it
assessment-result.json             the same with the ledger, outcomes, applicability and gaps
report/model-analysis-report.md    the draft report
report/orientation.md              where to start, software, execution order, files, what is missing
evidence/ID/...                    each run bundle or report, byte for byte
data/ID.events.json  files/ID/...  datasets and supporting files supplied beside the runs
history/...                        the superseded plan and the previous assessment, where supplied
```

It is written whole or not at all, into a new directory. No clock is read, so the same inputs give
the same bytes.

`verify` checks every listed file, refuses an unlisted file, an unsafe path and a link, and then
computes the assessment and both reports again from the packet's own files. A report edited together
with its checksum therefore fails. Nothing inside a packet can vouch for its manifest: hand the
manifest's digest over by another route and give it as `--expect-digest`. A packet assessed by
another MANTRA version is checked file by file, and its claims are reported as taken as recorded.

**Withholding.** A piece of evidence, a dataset or a supporting file can be withheld with a reason.
A dataset is withheld wherever its exact bytes appear. A withheld file keeps its path, size and
checksum in the manifest, the packet calls itself restricted, and `verify` names each claim it could
not compute again. Withholding a dataset does not redact what was computed from it: fit results and
simulations hold values per subject, and the manifest lists the included ones. Recorded command
lines keep the paths of the machine they ran on. Read a packet before giving it to anyone.

## What people do

- Declare the context, the ratings, the criteria and the accepted findings.
- Decide `human_judgement` criteria, by a dated assertion under a name.
- Sign off. A sign-off quotes the `claims_sha256` that `check` prints. It is reported as stale once
  any claim, the evidence, an assertion or a tested use changes.

MANTRA checks none of these statements, and does not establish who wrote them.

## The submission boundary

The FDA notice below discusses a Type V drug master file that ANDA applicants may be authorized to
reference. The packet is input to that work and no part of it. These steps stay with the holder and
the regulatory team, and the orientation file lists each as supplied or not: the letter of intent,
the DMF number, letters of authorization, confidentiality choices, eCTD module placement, file
formats, eCTD assembly and validation, and submission. MANTRA hard-codes no module. The inventory in
`manifest.json` and the orientation file is the handoff: the team maps each file to a place and a
format for its own case.

## Where the fields come from

The owner reviewed these sources on 2026-11-11 for issue #328. They were not read again when this
page was written, and they can change: check their status before relying on the mapping. The slides
are staff presentation material, not a binding layout.

| Source | What the issue took from it | Where it is |
|---|---|---|
| [90 FR 5892, docket FDA-2024-N-5975](https://www.federalregister.gov/d/2025-01182) (notice, 2025) | what a model master file is for the Type V DMF and ANDA discussion; product models, frameworks and methods; the route is voluntary, and the file supports an ANDA without replacing it | `mmf_type`, `holder_statements`, the submission boundary |
| [Model Master File: How to Develop and Submit One?](https://www.fda.gov/media/186969/download) (staff slides, March 2025) | title and type, context of use, rationale, a model analysis report against preselected criteria, model and data files, an orientation file | the request, the plan, `report/`, `evidence/` |
| [Population Pharmacokinetics](https://www.fda.gov/media/128793/download) (final guidance, 2022) | evaluation that depends on the intended use, prespecified questions, data quality, reporting | the criteria's rationale, evidence classes, records counted by state |
| [Model \| Data Format](https://www.fda.gov/about-fda/center-drug-evaluation-and-research-cder/model-data-format) (web page) | model code and output, datasets, a data dictionary, a reviewer guide with software, execution order and inputs | `supporting_files`, `report/orientation.md` |
| [ICH M15](https://www.fda.gov/media/184747/download) (as hosted by FDA) | question of interest, context of use, model influence, consequence of a wrong decision, technical criteria, verification, validation, applicability | the request, the plan's classes, the applicability result |

The guidance on population pharmacokinetics covers several application types. That does not extend
the notice's Type V DMF and ANDA discussion to them.

## Not built

- The other profiles, and the QSP context-of-use report.
- Any eCTD output, module map, or writer of letters and forms.
- Redaction of a file's contents: a file is included or withheld.
- Identity or authority of the people named, and signatures in the cryptographic sense.
- A risk level computed from influence and consequence: both are recorded as the holder states them.
- PDF or Word renderings. Figures travel as supporting files.
