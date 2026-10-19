# Large-trial project storage (issue #291)

The storage row of issue #274's validation table: a project holds one copy of each distinct payload
representation however many runs reference it, so for shared data of size `D` and per-run metadata
and results of size `R` the store after `N` runs is near `D + N R`, not `N (D + R)`; and a step that
an external project manager copies adds about its own small size `S`, independent of `D` and of the
project's history. Nothing here relies on filesystem compression or clones: sizes are file lengths
and allocated blocks, and every copy is a plain read and write.

On demand: `just project-storage-benchmark` (`validation/scripts/project_storage_benchmark.py`, about
half an hour and 12 GiB of scratch disk), then `render_project_storage.py` and
`verify_project_storage.py`, which `just validation` reruns against the committed report.

<!-- summary:start -->
<!-- summary:end -->

![Store size against run count, and peak memory by storage operation](assets/storage-growth.svg)

## What was built and measured

`project_storage_payload.py` writes a deterministic synthetic oral trial as a long-form CSV with a
time-invariant weight covariate on every row and a time-varying creatinine clearance series measured
on every row, sized so that `mantra bind-data` makes a canonical event document of at least 1 GiB.
The four representations the binding leaves (the raw CSV, the binding profile, the binding report and
the canonical document) are registered once with `mantra project add-data --source --binding
--report`; each is one object, and raw and canonical are counted separately.

<!-- representations:start -->
<!-- representations:end -->

The project's analysis is a step, created in the manager's folder, whose command is a three-point `explore` of the population
objective with the nuisance parameters held, a real command over the whole dataset whose outputs are
a few kilobytes. 100 completed run records reference the one canonical document: the first submitted
with `mantra project submit --wait`, 97 through the run phase of
`crates/mantra-project/examples/storage_benchmark.rs`, which makes the calls a submitted step makes
(the analysis recorded from the step's request and policy, the command's bundle builder holding the
model, the events and the outputs, `publish_run` publishing them as a run record, the attempt
recorded completed) with the first run's outputs as templates, every number moved per run so that no
two runs share an output object; and two more submitted from copied steps. The store is measured between the batches. Objects and manifests grow by `R` per run. The job
directories of the three CLI submissions (`jobs/`, evictable once the attempt is recorded) are
shown apart, and so are the steps, which live in a `manager-steps/` folder beside the project
(`new-step --dir`), as an external project manager keeps them, and so are not in the store at all.

<!-- growth:start -->
<!-- growth:end -->

## Copy, edit, run

A step's copy boundary is its `source/` directory: the model, the analysis request, the request
documents, the derived runtime policy, the step descriptor and the launcher. Its receipts go to
`output/` beside it and the data stay in the store, so an ordinary `cp -R` of `source/`, with no
MANTRA call, copies the same six files before any run and after 98, and the same six in a project
whose data are 2 KB; the only difference is the project name in `step.json`.

<!-- copies:start -->
<!-- copies:end -->

One copy was edited (its first parameter's initial value) and submitted, another submitted
unchanged, each with the manager step id a launcher would pass (`--manager generic --manager-step
copy-001`), which its attempt keeps. Each run names the registered canonical document and adds no dataset object; the edited
copy recorded a new revision of unknown capture, the unchanged one reused the step's, and each
receipt is in its own step's `output/`.

<!-- submissions:start -->
<!-- submissions:end -->

## Time, memory and disk by phase

Each `mantra` and example process was measured as it ended: wall time, peak resident memory and the
bytes it read from and wrote to the disk (`proc_pid_rusage`; reads the page cache served are not disk
reads, which is why a phase can read far less than it hashes). The "before streaming" columns are the
same benchmark at the commit before the storage layer streamed its payloads: verification hashed each
object by reading it whole, export and materialization read each payload into memory to write it, and
import read each archived payload whole. Now each is hashed and copied a buffer at a time, an archive
or bundle is written by plain reads and writes rather than a clone, and a run's events are hashed
once, by its manifest, and not again when published. Registering a canonical event document still
reads it whole, because its record, subject and semantic-fingerprint summary is computed from the
parsed document; registering the other representations streams. A run holds its events in memory
because the command that produced it does.

<!-- phases:start -->
<!-- phases:end -->

## Exports

<!-- exports:start -->
<!-- exports:end -->

## What this does not show

The copy cost is measured for the generic copy boundary with `cp -R`. Verification against an
identified installation of Scinteco's improve or Certara's Pirana is pending; neither was available,
and Pirana's NONMEM duplicate feature is not evidence of a MANTRA adapter (`docs/project-contract.md`
section 16). The run phase records runs through the library rather than 97 more executions of the
command; the three CLI submissions show that a submitted run adds the same kind of objects and no
dataset. Garbage collection is not built, so no collection was measured.

<!-- provenance:start -->
<!-- provenance:end -->

<!-- evidence-tier: full -->
