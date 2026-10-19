# End-to-end synthetic project example (issue #274)

The acceptance test of the project abstraction: the nine user workflows of issue #274, run as one
project on a synthetic trial. The CLI drives workflows 1 to 6, 8 and 9. A fresh R process drives
workflow 7 against the project the CLI built, and the CLI then reopens what R recorded. Every claim
below is checked by `validation/scripts/project_example.py`, which fails on the first one that does
not hold. `just validation` runs it on every commit.

The trial is 24 subjects with one 100 mg oral dose and twelve samples each, simulated by
`mantra simulate` from a two-compartment truth (`inputs/truth.model.json`, a fixed seed). The cut
as first delivered carries one transcription error: subject `s07`'s dose was entered as 1000 mg.
The corrected cut has 100 mg. The project starts from a one-compartment model whose values are off
the truth on purpose. A legacy control stream and its hand translation, and the committed golden
run bundle, stand in for work done before the project existed.
`validation/scripts/project_example_inputs.py` writes every input.

## What the example needed that did not exist

Walking the workflows against the commands of Stage 2 left gaps. Each is now built, recorded in
`docs/project-contract.md` section 15 and held by `crates/mantra-project/tests/authoring.rs` and
`crates/mantra-cli/tests/project_stage3.rs`.

- **A concise transformation path.** `mantra project transform REV --op ...` applies typed
  operations (`set_initial`, `set_covariance`, `add_peripheral`, `set_residual_error`,
  `add_covariate_effect`) or an RFC 6902 `json_patch` recorded under its own name. The result is
  compiled before anything is written, a no-op is refused, and the revision keeps the operations
  and a structural diff. Issue #189's model authoring calls the same function.
- **Composition as a project record.** `mantra project compose` flattens a composition document
  over child revisions and records `composed_from` every child, with its component and the
  flattener's id map. The document and the flattening record are kept as objects. Composition
  joins children through declared ports. Taking one revision's error model and another's
  structure is not supported.
- **Warm start by parameter transfer.** `mantra project transfer` writes a fit attempt's estimates
  into a revision's structure by stable id and records `initialized_from` the attempt, with the
  target as its base. It records every value taken, what kept its declared value, what had no
  place, and the source's convergence and audit. An unconverged source is refused unless the
  request accepts one.
- **Corrected data and staleness.** `mantra project add-data --corrects VIEW --reason TEXT`
  records a correction as its own record. `mantra project stale` recomputes each affected
  analysis's fingerprint on the latest view and finds whether that analysis was run.
- **Reopen and legacy import.** `mantra project extract` writes a revision's exact bytes,
  `mantra project lineage` lists derivations both ways with their capture, and `add-model
  --imported-from SOURCE` records an import of unknown history that keeps its source.

Running the example turned up four defects, fixed with it:

- `simulate --bundle` refused any simulation without a parameter-uncertainty report, so no
  project step could simulate. A stochastic simulation now writes a bundle with its configuration
  and report.
- A failed attempt recorded that it failed but not why. The registrar now keeps the command's
  terminal failure message as the attempt's `failure`.
- A transform's new parameter took an optional unit that the grammar requires.
- A transfer rename (`--map CL=V`) let the source's own `V` overwrite the renamed value. The
  explicit rename now wins and the displaced source is named.

## The revisions

![The project's revisions and the edges each was derived along](assets/revision-graph.svg)

<!-- revisions:start -->
| Revision | Derivation | Capture | Derived from |
|---|---|---|---|
| base | created | recorded | none |
| base-start-2 | transformed_from | recorded | base (transformed from) |
| base-weight | transformed_from | recorded | base (transformed from) |
| legacy-branch | transformed_from | recorded | legacy-run5 (transformed from) |
| legacy-bundle-model | imported_from | unknown | none |
| legacy-run5 | imported_from | unknown | none |
| pd-emax | created | recorded | none |
| pk-alternative | created | recorded | none |
| pkpd | composed_from | recorded | pk-alternative (composed from), pd-emax (composed from) |
| r-extended | transformed_from | recorded | two-compartment-warm (transformed from) |
| two-compartment | transformed_from | recorded | base (transformed from) |
| two-compartment-warm | initialized_from | recorded | two-compartment (initialized from base), attempt:fit-base (initialized from attempt) |
<!-- revisions:end -->

## The claims

<!-- claims:start -->
| Workflow | Claim | Result |
|---:|---|---|
| 1 | the root is `created`, recorded, with no ancestor | holds |
| 1 | the trial events are one object in the store | holds |
| 2 | the revision is `transformed_from` the root with the operation and its diff, capture recorded | holds |
| 2 | both revisions open from their own digests and compile | holds |
| 3 | the alternative is its own root, sharing no history with `base` | holds |
| 3 | a composition whose children are not the ones the document pins is refused and writes nothing | holds |
| 3 | the composite is `composed_from` both revisions, each with its component and id map; no single parent | holds |
| 3 | the composite executes: a simulation of it completes | holds |
| 4 | the attempt the fitter refused is recorded as failed, with its reason, beside the others | holds |
| 4 | the warm start is `initialized_from` the fit attempt with the two-compartment structure as its base | holds |
| 4 | the two-compartment fit completes on the same data | holds |
| 4 | every result references the one canonical events payload, stored once | holds |
| 5 | the failed attempt stays listed and counted; the compatible fits enter one ranking | holds |
| 5 | the two-compartment fit has the lowest objective under one declared objective, by more than 100 | holds |
| 5 | the decision writes one manifest and changes or removes nothing | holds |
| 6 | exactly the four fit analyses on the earlier cut require recomputation | holds |
| 6 | the refit on the corrected cut is found by fingerprint; the other three still require recomputation | holds |
| 6 | the attempts, runs, comparison and decision on the earlier cut are unchanged | holds |
| 6 | the earlier fit and the refit differ in data cut, so they are kept out of one ranking | holds |
| 7 | R resolved the selected attempt's revision by its name and wrote its exact bytes | holds |
| 7 | the CLI reads the revision R recorded: `transformed_from` the selected one, by the R frontend | holds |
| 7 | the downstream simulation R submitted completed and is in the CLI's run table | holds |
| 8 | the archive holds every payload once and imports into an empty store that verifies | holds |
| 8 | the selected run materializes from the moved store as a bundle the standalone verifier accepts | holds |
| 8 | refitting the materialized model and events reproduces the objective and estimates bit for bit on this engine | holds |
| 8 | a restricted archive withholds the data, says what it cannot do, and does not verify as whole | holds |
| 9 | the hand translation is `imported_from` its control stream with unknown capture, and the control stream is kept | holds |
| 9 | the legacy bundle becomes an attempt whose model is imported with unknown history, nothing invented | holds |
| 9 | the branch is recorded on top of the unknown history, which the lineage shows as unknown | holds |
| whole | the project verifies | holds |
| whole | the root's lineage reaches every revision derived from it, and no assessment is an ancestry edge | holds |
<!-- claims:end -->

## The run table

Every attempt of the project, failed ones included. The two one-compartment starts reach the same
optimum. The two-compartment fit, warm-started from the first, is lower by more than a hundred
units of the same declared objective, and the decision selects it. Its refit on the corrected cut
is a different data cut, so the comparison keeps it out of a common ranking.

<!-- runs:start -->
| Attempt | Command | Revision | View | Execution | Objective | Converged |
|---|---|---|---|---|---:|---|
| attempt:fit-base | fit | base | trial | completed | 48.0037 (LaplaceContinuous) | yes |
| attempt:fit-base-start-2 | fit | base-start-2 | trial | completed | 48.0037 (LaplaceContinuous) | yes |
| attempt:fit-base-weight | fit | base-weight | trial | failed |  |  |
| attempt:fit-two-compartment | fit | two-compartment-warm | trial | completed | -67.5269 (LaplaceContinuous) | yes |
| attempt:fit-two-compartment-corrected | fit | two-compartment-warm | trial-corrected | completed | -102.0060 (LaplaceContinuous) | yes |
| attempt:legacy-fit | fit | legacy-bundle-model | <other> | completed | -32.9843 (LaplaceContinuous) | yes |
| attempt:r-simulate | simulate | r-extended | trial-corrected | completed |  |  |
| attempt:simulate-pkpd | simulate | pkpd | pkpd-design | completed |  |  |
<!-- runs:end -->

## The commands

The commands each workflow ran, with the project and scratch directories written as `$PROJECT`,
`$SCRATCH` and `$ELSEWHERE` and every id by the name the example gave it. Workflow 7 is
`workflow7.R`.

<!-- commands:start -->
**Workflow 1.** Create a project; register the trial data cut and its view once; add a one-compartment root.

```sh
mantra project init $PROJECT --name synthetic-trial
mantra project add-data --project $PROJECT validation/project_example/inputs/trial.events.json --name trial
mantra project add-model --project $PROJECT validation/project_example/inputs/base.model.json --name base
```

**Workflow 2.** Derive a two-compartment revision with a concise recorded transformation and an explanation.

```sh
mantra project transform --project $PROJECT base --op {"kind": "add_peripheral", "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"}, "volume": {"id": "VP", "value": 40.0, "unit": "L", "domain": "positive"}} --note a peripheral compartment: the late profiles fall slower than one compartment allows --name two-compartment
mantra project extract --project $PROJECT base --model-file $SCRATCH/base.model.json
mantra inspect-model $SCRATCH/base.model.json
mantra project extract --project $PROJECT two-compartment --model-file $SCRATCH/two-compartment.model.json
mantra inspect-model $SCRATCH/two-compartment.model.json
```

**Workflow 3.** Start an independent alternative; compose components from several revisions with explicit mappings.

```sh
mantra project add-model --project $PROJECT validation/model_composition/fixtures/pk_oral_concentration.model.json --name pk-alternative
mantra project add-model --project $PROJECT validation/model_composition/fixtures/pd_effect_emax.model.json --name pd-emax
mantra project compose --project $PROJECT validation/model_composition/fixtures/pkpd_effect_emax.composition.json --child pk=pd-emax --child pd=pk-alternative
mantra project compose --project $PROJECT validation/model_composition/fixtures/pkpd_effect_emax.composition.json --child pk=pk-alternative --child pd=pd-emax --note the alternative PK feeding an Emax effect --name pkpd
mantra project extract --project $PROJECT pkpd --model-file $SCRATCH/pkpd.model.json
mantra compose-rebind-events validation/model_composition/fixtures/pkpd_effect_emax.events.json --model $SCRATCH/pkpd.model.json --output $SCRATCH/pkpd.events.json
mantra project add-data --project $PROJECT $SCRATCH/pkpd.events.json --name pkpd-design
mantra project new-step --project $PROJECT simulate-pkpd --revision pkpd --view pkpd-design --command simulate -- --seed 7
mantra project submit --step $PROJECT/steps/simulate-pkpd --wait
```

**Workflow 4.** Fit one revision twice from different starts, keep a failed attempt, fit another revision on the same data.

```sh
mantra project new-step --project $PROJECT fit-base --revision base --view trial --command fit -- --max-iterations 200
mantra project submit --step $PROJECT/steps/fit-base --wait
mantra project transform --project $PROJECT base --op [{"kind": "set_initial", "parameter": "CL", "value": 6.0}, {"kind": "set_initial", "parameter": "V", "value": 15.0}] --note a second start --name base-start-2
mantra project new-step --project $PROJECT fit-base-start-2 --revision base-start-2 --view trial --command fit -- --max-iterations 200
mantra project submit --step $PROJECT/steps/fit-base-start-2 --wait
mantra project transform --project $PROJECT base --op {"kind": "add_covariate_effect", "individual_parameter": "CL_i", "covariate": "WT", "form": "power", "reference": 70.0, "coefficient": {"id": "THETA_WT_CL", "value": 0.75, "unit": "1", "domain": "real"}} --note allometric clearance; the trial cut carries no body weight --name base-weight
mantra project new-step --project $PROJECT fit-base-weight --revision base-weight --view trial --command fit -- --max-iterations 200
mantra project submit --step $PROJECT/steps/fit-base-weight --wait
mantra project transfer --project $PROJECT --from-attempt attempt:fit-base --to two-compartment --note the one-compartment estimates as the two-compartment start --name two-compartment-warm
mantra project new-step --project $PROJECT fit-two-compartment --revision two-compartment-warm --view trial --command fit -- --max-iterations 200
mantra project submit --step $PROJECT/steps/fit-two-compartment --wait
mantra project show --project $PROJECT run:fit-base
mantra project show --project $PROJECT run:fit-base-start-2
mantra project show --project $PROJECT run:fit-two-compartment
```

**Workflow 5.** Compare compatible runs and save a decision with its reason; selecting deletes nothing.

```sh
mantra project compare --project $PROJECT attempt:fit-base attempt:fit-base-start-2 attempt:fit-base-weight attempt:fit-two-compartment --note one and two compartments on the trial cut --name compared
mantra project decide --project $PROJECT --comparison compared --select attempt:fit-two-compartment --rationale the two-compartment model fits the late profiles the one-compartment fits miss, from either start --criterion lowest LaplaceContinuous objective among converged fits on one data cut --name selected
```

**Workflow 6.** Correct the trial data; show what needs recomputation; keep the earlier evidence on its cut.

```sh
mantra project add-data --project $PROJECT validation/project_example/inputs/trial_corrected.events.json --corrects trial --reason subject s07's dose was entered as 1000 mg; 100 mg was given --name trial-corrected
mantra project stale --project $PROJECT
mantra project new-step --project $PROJECT fit-two-compartment-corrected --revision two-compartment-warm --view trial-corrected --command fit -- --max-iterations 200
mantra project submit --step $PROJECT/steps/fit-two-compartment-corrected --wait
mantra project stale --project $PROJECT
mantra project show --project $PROJECT analysis:fit-two-compartment-corrected
mantra project compare --project $PROJECT attempt:fit-two-compartment attempt:fit-two-compartment-corrected
```

**Workflow 7.** Reopen from a fresh R process, retrieve a complete model by reference, extend it, simulate downstream.

```sh
Rscript validation/project_example/workflow7.R $PROJECT $SCRATCH/workflow7.json
mantra project show --project $PROJECT r-extended
mantra project show --project $PROJECT attempt:r-simulate
mantra project runs --project $PROJECT
```

**Workflow 8.** Export a standalone run and a multi-run archive; move them to an empty store; verify and reproduce.

```sh
mantra project export --project $PROJECT --archive $SCRATCH/archive
mantra project import --archive $ELSEWHERE/archive --into $ELSEWHERE/imported
mantra project materialize --project $ELSEWHERE/imported attempt:fit-two-compartment --bundle $ELSEWHERE/selected.bundle
mantra verify-bundle $ELSEWHERE/selected.bundle
mantra project show --project $ELSEWHERE/imported analysis:fit-two-compartment
mantra fit $ELSEWHERE/selected.bundle/model/package.json $ELSEWHERE/selected.bundle/events.json --max-iterations 200 --output $ELSEWHERE/refit.json
mantra project export --project $PROJECT --archive $ELSEWHERE/restricted --withhold-data
mantra project import --archive $ELSEWHERE/restricted --into $ELSEWHERE/restricted-import
```

**Workflow 9.** Import a legacy step and bundle with unknown history; keep the sources; branch from them.

```sh
mantra project add-model --project $PROJECT validation/project_example/inputs/legacy/run5.model.json --imported-from validation/project_example/inputs/legacy/run5.ctl --adapter hand-translation --note translated by hand from run5.ctl; nobody recorded how --name legacy-run5
mantra project record-attempt --project $PROJECT --bundle validation/run-bundle/golden_bundle --name legacy-fit
mantra project show --project $PROJECT an:<id>
mantra project show --project $PROJECT legacy-bundle-model
mantra project transform --project $PROJECT legacy-run5 --op {"kind": "set_initial", "parameter": "CL", "value": 4.0} --note a new branch from the legacy model --name legacy-branch
mantra project lineage --project $PROJECT legacy-branch
```

**The whole project.** The project as a whole.

```sh
mantra project verify --project $PROJECT
mantra project lineage --project $PROJECT base
mantra project runs --project $PROJECT
mantra project ls --project $PROJECT --kind revisions
```
<!-- commands:end -->

## How it runs

```sh
cargo build --release -p mantra-cli
just check-r                                   # installs the R package at this commit
python3 validation/scripts/project_example_inputs.py .
python3 validation/scripts/project_example.py .
python3 validation/scripts/plot_project_example.py .
python3 validation/scripts/render_project_example.py .
```

The report names occurrence ids, content ids and times by stable aliases, so two runs write the same
bytes and the drift gate compares it like any other report. The example needs the R package
installed at the current commit, and refuses by name when the installed package lacks the project
functions it calls.

## Not covered here

- The 1 GiB storage benchmark is issue #291. This trial is small on purpose.
- Data views other than the whole cut (subsets, exclusions, bootstrap multiplicities) are not
  exercised here; `crates/mantra-project/tests/views.rs` holds them (`docs/project-contract.md`
  section 17).
- The copy-step harness is `crates/mantra-cli/tests/project_cli.rs`.
