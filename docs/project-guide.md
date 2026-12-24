# Working in a MANTRA project

A project keeps the models you considered, the data you used, the analyses you ran, what they
produced and why you chose what you chose. Nothing in it is overwritten. A model revision, a data
cut, a result and a decision are each an immutable record, and a name such as `base` is a pointer
you can move. This guide walks the work a project is for, with the commands that do it. The
contract behind them is [`project-contract.md`](project-contract.md). A complete run of every step
below, on a synthetic trial, is [`validation/project_example/`](../validation/project_example/README.md),
which `just validation` runs on every commit.

Every command prints a JSON document: the record it wrote, or a report. Every command has an R
function of the same name (`mantra project transform` is `mantra_project_transform()`), which runs
the same code in process and records the same things, with the R frontend as the agent.

## The words

- **Revision.** A complete model package with the record of how it came to be: created,
  transformed from another revision, composed from several, initialized from a fit, or imported
  with unknown history. Each record says whether MANTRA captured it, a person asserted it, or
  nobody knows (`capture`).
- **Data and view.** A data artifact is one immutable payload, stored once however many runs use
  it. A view is the cut an analysis reads: the whole document, or a declared selection of it.
- **Analysis, attempt, run.** An analysis is the exact inputs of one command, fingerprinted. An
  attempt is one occurrence of it, which may fail. A run record is what a completed attempt wrote.
- **Comparison and decision.** A comparison is a saved assessment of exact attempts, with every
  eligibility check recorded. A decision selects one of them, or none, with its reason. Neither
  removes anything.
- **Correction.** A record that one view supersedes another for new work, with the reason.

## 1. Start a project and register the data once

```sh
mantra project init trial-project --name synthetic-trial
mantra project add-data --project trial-project trial.events.json --name trial
mantra project add-model --project trial-project base.model.json --name base
```

`add-data` stores the event document once and records the view that is all of it. Pass
`--source CSV --binding PROFILE --report REPORT` to keep the bound source beside it, or
`--request REQUEST --report REPORT` for events that `mantra generate-events` made
([`virtual-population-events.md`](virtual-population-events.md)). `add-model`
without `--from` records a root, `created`, with no ancestor invented.

Other cuts of the same data are views, recorded without copying anything:

```sh
cat > cut.json <<'JSON'
[{"op": "drop_subjects", "subjects": ["S017"], "reason": "protocol deviation"},
 {"op": "exclude_records", "records": [{"subject": "S004", "source_row": 41,
                                        "reason": "sample mislabelled"}]}]
JSON
mantra project add-view --project trial-project --from trial --selection cut.json --name per-protocol
mantra project add-view --project trial-project --from per-protocol --bootstrap-seed 1 --name boot-1
```

A dropped subject leaves the analysis population with its reason. An excluded observation stays in
the data as `excluded_observation`, with its value and reason. Censored, missing and dose records
cannot be excluded, so they keep their states. A bootstrap view writes its draws into the view:
each drawn subject is a synthetic subject with all its records and covariates. A view stores no
data. Its dataset is derived from the registered document when a step runs on it, and checked
against the digest the view pins. Submit steps on a view with `new-step --view boot-1`.

## 2. Derive a revision with a recorded transformation

```sh
mantra project transform --project trial-project base \
  --op '{"kind": "add_peripheral",
         "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"},
         "volume": {"id": "VP", "value": 40.0, "unit": "L", "domain": "positive"}}' \
  --note "the late profiles fall slower than one compartment allows" --name two-compartment
```

An operation is one of:

| `kind` | What it does |
|---|---|
| `set_initial` | Sets a population parameter's declared value: `{"parameter", "value"}`. |
| `set_covariance` | Sets a covariance cell, both triangles: `{"row", "column", "value"}` by effect id. |
| `add_peripheral` | Adds a peripheral compartment with new `clearance` and `volume` parameters. A one-compartment model becomes the two-compartment model with the same central disposition and dosing. |
| `set_residual_error` | Replaces an endpoint's `likelihood` with one of the five built-in normal kinds, adding `new_parameters`; a residual parameter nothing reads is removed. |
| `add_covariate_effect` | Multiplies an individual parameter by a `power`, `linear` or `exponential` effect of a covariate around a `reference`, with a new `coefficient`. |
| `add_covariate_term` | Adds a covariate term with its own coefficients: a linear, fractional-polynomial or restricted-cubic-spline function of a numeric covariate on a declared chart, or treatment contrasts of a categorical one, entering the parameter multiplicatively or additively as declared (see `docs/model-authoring.md`). |
| `json_patch` | Any RFC 6902 patch of the package, recorded as a patch rather than a scientific operation. |

`--op` takes one operation, a JSON list applied in order, or `@FILE`. The result is compiled before
anything is written. A transformation that changes nothing, or whose result does not compile, is
refused and leaves the project as it was. The revision records the operations and a structural
diff, and opens on its own: nothing is replayed to read it.

You can also edit a model by hand and register it with `add-model --from base`. That revision is
`transformed_from` base with capture `asserted` and no operations. A step directory whose model you
edited records the edit with capture `unknown` when you submit it.

To get a model out, by name or id:

```sh
mantra project extract --project trial-project two-compartment --model-file two.model.json
```

## 3. Start an alternative and compose revisions

An unrelated model is another root. A composition joins child models through the ports their
packages declare (a PK model's concentration feeding a PD model's input; see
[`model-composition.md`](model-composition.md)):

```sh
mantra project add-model --project trial-project pk.model.json --name pk-alternative
mantra project add-model --project trial-project pd.model.json --name pd-emax
mantra project compose --project trial-project pkpd.composition.json \
  --child pk=pk-alternative --child pd=pd-emax --name pkpd
```

The flattened package is `composed_from` both revisions, each with its component and the map from
its own ids to the composite's. The composition document and the flattening record are kept. A
child that is not the model the document pins is refused. Taking one model's error structure and
another's compartments into one package is not a composition, and is not supported.

## 4. Run analyses, keep failures, warm-start another model

Work runs as steps: a small directory holding the model, the command and its flags, which you can
copy with another project manager and submit from anywhere.

```sh
mantra project new-step --project trial-project fit-base --revision base --view trial \
  --command fit -- --max-iterations 200
mantra project submit --step trial-project/steps/fit-base --wait
```

`--wait` prints the attempt when the command has ended. Without it, `submit` prints a receipt and
the job runs detached (`mantra job attach` reattaches). A failed attempt is recorded like any
other, with the command's own failure message in `failure`, and stays in every count.

A second start is a second revision (`transform` with `set_initial`). To start one model from
another's estimates:

```sh
mantra project transfer --project trial-project --from-attempt FIT_ATTEMPT --to two-compartment \
  --name two-compartment-warm
```

The new revision keeps the two-compartment structure, takes every estimate the fit has for its
parameter and covariance ids, and records what it took, what kept its declared value, what had no
place, and whether the source fit converged. `--map CL=CL_CENTRAL` renames, `--only` restricts,
`--unmatched refuse` refuses a target parameter the fit lacks, and an unconverged source is refused
unless you pass `--allow-unconverged`, which is recorded. A transfer is a start, not evidence that
the models are related, and not a prior.

Every attempt on one view reads the same stored events. Adding a run never copies the dataset.

## 5. Compare and decide

```sh
mantra project compare --project trial-project FIT_A FIT_B FIT_FAILED FIT_TWO --name compared
mantra project decide --project trial-project --comparison compared --select FIT_TWO \
  --rationale "fits the late profiles the one-compartment fits miss" \
  --criterion "lowest LaplaceContinuous objective among converged fits on one data cut" \
  --name selected
```

The comparison records every eligibility check as the values it compared. Runs on different data,
objectives, likelihood treatments or numerical modes are listed side by side but kept out of one
ranking, with the reason. A failed or indeterminate candidate stays listed and counted. A decision
freezes the candidates, exclusions, criteria and rationale, and removes nothing.
`mantra project runs` prints the run table.

## 6. Correct the data and see what needs recomputing

```sh
mantra project add-data --project trial-project trial_corrected.events.json \
  --corrects trial --reason "subject s07's dose was entered as 1000 mg; 100 mg was given" \
  --name trial-corrected
mantra project stale --project trial-project
```

The staleness report lists every analysis on a corrected view, the fingerprint the same analysis
has on the latest view, and whether it requires recomputation, is pending, or was recomputed. Rerun
what you need with a step on the corrected view; the report finds the rerun by its fingerprint.
Nothing on the earlier cut is changed or marked invalid: it is evidence on the data it used.

## 7. Reopen anywhere and extend

A project is its directory. A fresh CLI or R session opens it by path and resolves names:

```r
library(mantra)
decision <- mantra_project_show(project = "trial-project", id = "selected")$manifest
attempt <- mantra_project_show(project = "trial-project", id = decision$outcome$attempt_id)$manifest
analysis <- mantra_project_show(project = "trial-project", id = attempt$analysis_id)$manifest
mantra_project_extract(project = "trial-project", revision = analysis$model, model_file = "chosen.json")
mantra_project_transform(project = "trial-project", revision = analysis$model,
  operations = '{"kind": "set_residual_error", "endpoint": "DV",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}',
  name = "extended")
```

A run's artifacts are read by kind, without finding the payload's digest by hand:

```sh
mantra project artifact --project trial-project FIT_TWO --kind fit_estimates
mantra project artifact --project trial-project FIT_TWO --kind population_evaluation \
  --output evaluation.json
```

The run is named by its id, the attempt that recorded it, or a ref to either. The artifact's bytes
are checked against the digest the run records before they are written; a run that holds no
artifact of the kind lists the kinds it holds, and one whose artifact is withheld, external,
collected or altered is refused by that word.

`mantra project lineage --project trial-project base` lists what a revision came from and what
came from it, with each edge's capture, its analyses and attempts, corrected views, and the
comparisons and decisions that name them.

## 8. Hand work to someone else

```sh
mantra project materialize --project trial-project FIT_TWO --bundle selected.bundle
mantra verify-bundle selected.bundle
mantra project export --project trial-project --archive trial-archive
mantra project import --archive trial-archive --into elsewhere
```

A materialized run is a standalone bundle that verifies with no project. An archive holds every
manifest and every payload once and imports into an empty directory. `--withhold-data` leaves the
data out and names the operations that then cannot run; the imported project does not verify as
whole, and says which payloads are withheld.

An archive leaves your machine, so its copies hold back what identifies you or it (issue #430);
your project keeps everything as recorded. In each attempt and run, an absolute path on the
recorded command line or in a binding's recorded call becomes relative to the project when it lies
inside it and `<withheld>` when it does not. The exporter's user name is dropped from
`archive.json`. Job records, where a hostname is kept, are never part of an archive.
`withheld_fields` in `archive.json` names each field held back and the copies it changed. A record
whose id is a hash over its content cannot change without changing that id: the user name in a
revision, data record, comparison, decision or figure, and an analysis's recorded flags, ship as
recorded and are listed under `retained_fields`. Importing the archive back into the project it
came from keeps the project's own attempts and runs.

## 9. Bring in earlier work

```sh
mantra project add-model --project trial-project run5.model.json \
  --imported-from run5.ctl --adapter hand-translation --name legacy-run5
mantra project record-attempt --project trial-project --bundle old-run.bundle --name legacy-fit
```

The first records a model translated from an earlier tool's control stream as `imported_from` it,
capture `unknown`, and keeps the control stream. The second ingests a standalone bundle as a
completed attempt whose model is imported the same way. Transform either to start new work; the
lineage shows the new branch on top of the unknown history without inventing any.

## 10. Keep your own project manager: copy, edit, run

Another project manager, or a folder tree you copy by hand, can stay the place you organize
work. MANTRA's project is the store underneath, holding the data, the
history and the results. Each step the manager copies is a small directory that names the store
instead of containing it.

```text
study/
  shared-mantra/            the project: data, history, results (never copied)
  manager-steps/
    step-001/
      source/               the copy boundary: model.json, analysis.json, its request
                            documents, runtime-policy.json, step.json, run
      output/               receipts of the runs submitted from this step
```

Create the first step in the manager's folder:

```sh
mantra project new-step --project study/shared-mantra step-001 --revision base --view trial \
  --dir study/manager-steps --command fit -- --max-iterations 200
```

`step.json` names the project by id and finds it through a resolver. The default is the path from
`source/` to the project (`../../../shared-mantra` here), so a copy made beside the step still
finds it. `--resolver env:STUDY_PROJECT` names a variable instead, for a step that moves to
another machine or a staged worker. `analysis.json` holds the command and its flags. The runtime
policy beside it is derived from those flags, so change the flags, never the policy file.

Then work the way the manager works:

1. **Copy** the step with the manager's own action, or `cp -R step-001 step-002`. Only `source/`
   needs to travel. It holds no attempt id, token or result, so a copy cannot claim, overwrite or
   complete another step's work. A copied `output/` keeps its receipts, which name the attempts
   of the step it came from.
2. **Edit** `model.json` with any tool, or the flags in `analysis.json`.
3. **Run** `./run` in `source/`, or `mantra project submit --step step-002`, with `--wait` to wait
   for the result. The model bytes are hashed. Unchanged, the step's revision is reused; edited,
   a new revision is recorded as `transformed_from` it with capture `unknown`, because MANTRA did
   not see the edit happen. Every submission is a new attempt with a fresh id. Its receipt goes to
   `step-002/output/`, and `step.json` now points at the new revision, so a later copy starts
   from what you ran. A manager's launcher can pass its own ids with `--manager NAME
   --manager-project P --manager-step S --manager-job J`. They are kept, namespaced, on the
   receipt and the attempt, so each run can be found from either side. Pass the copy's own step
   id, not its source's.

Copies made before any run, copies of copies, several siblings submitted at once and a copy with
edits nobody submitted all work the same way. A copy is not an event: no copy time, recipe or
revision is recorded because a directory moved, only what was submitted. If a step cannot find its
project, `submit` says where it looked and names the three ways out. You can rebind with `submit
--project ROOT`, fetch the project to the place the resolver names, or materialize the inputs as a
one-off run. It never binds to a store because a directory has the right name.

The cost of a copy is the step itself: about 4 KB in six files, the same before any run and after
a hundred, and the same over a 2 KB trial as over a 1 GiB one. The 1 GiB dataset is stored once
however many runs and copies use it. A run adds its outputs and a few manifests, a few tens of
kilobytes; the dataset, which may be gigabytes, is never added again. Handing a single run to
someone without the project costs the dataset plus that run (`mantra project materialize`, section
8). The measurements are in
[`validation/project_storage/`](../validation/project_storage/README.md).

The manager's own history (its step names, folders and copy actions) and the project's scientific
history are kept apart. MANTRA records what each run read and produced; the manager records how you
organized the work. The copy boundary is tested with plain recursive copies
([`project-contract.md`](project-contract.md) section 16).

## 11. Reclaim space without losing the record

```sh
mantra project set-ref --project trial-project keep-fit FIT_ONE   # a name is a pin
mantra project gc --project trial-project                         # what would go, and why the rest stays
mantra project gc --project trial-project --apply
mantra project remove-ref --project trial-project keep-fit       # release what only it kept
```

`gc` prints a plan and removes nothing unless you pass `--apply`. It never removes a record (a
revision, data cut, analysis, attempt, run record, comparison or decision) or a model, data or
policy payload, so every step you copied anywhere still resolves. What it removes is the outputs of
runs nothing keeps: a run is kept when a name reaches it (an attempt or run name), when any
comparison or decision cites its attempt, when a revision was warm-started from it, when one of the
project's steps names it, or while its job has not ended and been registered. It also removes
objects nothing names, interrupted writes and the derived-data cache. `--evict-jobs` also removes
the job directories, logs included, of attempts already registered as ended; the attempt keeps its
state, times and failure message.

A collected output is reported as `collected` by `project verify`, with the time and the runs that
named it. Those runs' records and attempts stay, they still count in run tables and comparisons,
and `project materialize` refuses them with that word. A failed attempt keeps its record whatever
happens to its outputs. `gc --apply` refuses while another command is publishing, exporting or
materializing into the project, and those commands wait while a collection runs.
