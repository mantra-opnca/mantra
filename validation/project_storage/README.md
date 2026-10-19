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
|  |  |
|---|---|
| Synthetic trial | 85,608 subjects, 3,081,888 source rows, seed 291 |
| Shared data `D` (four representations, registered once) | 2.37 GiB (2,549,666,369 B) |
| Per-run metadata and results `R` (mean of 88 library runs) | 9.53 KiB (9,754 B) |
| Runs `N` and copied steps | 100 completed run records, 101 copies of one step |
| Store after the runs and copies | 2.38 GiB (2,550,680,204 B) logical, 2.39 GiB allocated |
| The manager's step folder (101 copies and the step) | 392.46 KiB |
| `D + N R` | 2.38 GiB (2,550,641,825 B) |
| `N (D + R)`, a dataset copied per run | 237.46 GiB (254,967,612,356 B) |
| Store / `(D + N R)` | 1.0000 |
| Store / `N (D + R)` | 0.0100 |
| One copied step `S` | 3,906 B logical in 6 files (24.00 KiB allocated) |
| Machine, filesystem | Apple M4 Pro, 48 GiB, macOS 26.6.2; APFS |
| MANTRA revision | `d56ae6d202` |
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
| Payload | Bytes | Digest | In the store |
|---|---:|---|---|
| Source CSV (raw) | 139.27 MiB (146,030,424 B) | `135548c94ba6` | one object |
| Binding profile | 1.88 KiB (1,923 B) | `490710789e97` | one object |
| Binding report | 1.19 GiB (1,279,366,446 B) | `0314fdd7707d` | one object |
| Canonical event document | 1.05 GiB (1,124,267,576 B) | `c1478bd0003b` | one object |
| Every other object (models, requests, policies, outputs) | 300 objects, 558.32 KiB |  | largest 3.39 KiB |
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
| Runs | Point | Objects | Manifests | Jobs | Manager's steps (outside the store) | Store total | Allocated | Objects + manifests added | Per run |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | registered | 2.37 GiB | 3.43 KiB | 0 B | 0 B | 2.37 GiB | 2.39 GiB |  |  |
| 1 | one submitted run | 2.37 GiB | 10.15 KiB | 8.44 KiB | 8.19 KiB | 2.37 GiB | 2.39 GiB | 12.71 KiB | 12.71 KiB |
| 10 | 10 runs | 2.37 GiB | 45.76 KiB | 8.44 KiB | 8.19 KiB | 2.37 GiB | 2.39 GiB | 85.75 KiB | 9.53 KiB |
| 50 | 50 runs | 2.37 GiB | 204.04 KiB | 8.44 KiB | 8.19 KiB | 2.38 GiB | 2.39 GiB | 380.96 KiB | 9.52 KiB |
| 98 | 98 runs | 2.38 GiB | 393.98 KiB | 8.44 KiB | 8.19 KiB | 2.38 GiB | 2.39 GiB | 457.32 KiB | 9.53 KiB |
| 100 | 100 runs, 101 copies | 2.38 GiB | 407.59 KiB | 25.48 KiB | 392.46 KiB | 2.38 GiB | 2.39 GiB | 21.92 KiB | 10.96 KiB |
<!-- growth:end -->

## Copy, edit, run

A step's copy boundary is its `source/` directory: the model, the analysis request, the request
documents, the derived runtime policy, the step descriptor and the launcher. Its receipts go to
`output/` beside it and the data stay in the store, so an ordinary `cp -R` of `source/`, with no
MANTRA call, copies the same six files before any run and after 98, and the same six in a project
whose data are 2 KB; the only difference is the project name in `step.json`.

<!-- copies:start -->
| Copy of `source/` by `cp -R` | Logical bytes | Files | Allocated |
|---|---:|---:|---:|
| Before any run (`copy-000`) | 3,906 | 6 | 24.00 KiB |
| After 98 runs, first (`copy-001`) | 3,906 | 6 | 24.00 KiB |
| After 98 runs, last (`copy-100`) | 3,906 | 6 | 24.00 KiB |
| In a project whose data is 2,385 B | 3,894 | 6 | 24.00 KiB |
| All 101 copies | 394,506 | 606 | 2.37 MiB |
<!-- copies:end -->

One copy was edited (its first parameter's initial value) and submitted, another submitted
unchanged, each with the manager step id a launcher would pass (`--manager generic --manager-step
copy-001`), which its attempt keeps. Each run names the registered canonical document and adds no dataset object; the edited
copy recorded a new revision of unknown capture, the unchanged one reused the step's, and each
receipt is in its own step's `output/`.

<!-- submissions:start -->
| Submitted from | Execution | Revision | Events | Objects added | Manifests added | Job directory | Wall | Peak RSS of `submit` |
|---|---|---|---|---:|---:|---:|---:|---:|
| step | completed | the step's | ✓ the registered document | 6.00 KiB | 6.71 KiB | 8.44 KiB | 22.3 s | 8.10 GiB |
| edited copy | completed | new (`transformed_from`, capture `unknown`) | ✓ the registered document | 8.31 KiB | 7.68 KiB | 8.52 KiB | 24.4 s | 9.58 GiB |
| unchanged copy | completed | the step's | ✓ the registered document | 0 B | 5.93 KiB | 8.52 KiB | 22.0 s | 8.25 GiB |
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
parsed document; registering the other representations streams. A run holds its events in memory because the command that produced it does. What a run still
costs in time and memory is not storage: building its bundle manifest parses the event document
again to count records and subjects, so recording a run over this dataset takes several seconds
however small its outputs.

<!-- phases:start -->
| Phase | Wall | Peak RSS | Disk read | Disk written | Wall, before streaming | Peak RSS, before streaming |
|---|---:|---:|---:|---:|---:|---:|
| Register the four representations (`add-data`) | 333.0 s | 6.96 GiB | 33.92 MiB | 2.37 GiB | 332.6 s | 7.37 GiB |
| 9 runs through the run phase (1..9) | 68.1 s | 3.35 GiB | 1.05 GiB | 216.00 KiB | 83.9 s | 4.42 GiB |
| 40 runs through the run phase (10..49) | 297.1 s | 3.36 GiB | 108.00 KiB | 960.00 KiB | 369.9 s | 5.44 GiB |
| 48 runs through the run phase (50..97) | 353.8 s | 3.35 GiB | 1.05 GiB | 1.12 MiB | 478.0 s | 5.12 GiB |
| Verify the whole project | 4.5 s | 9.61 MiB | 1.33 GiB | 0 B | 4.9 s | 1.34 GiB |
| Export the project archive | 10.9 s | 11.38 MiB | 44.93 MiB | 2.38 GiB | 7.5 s | 1.34 GiB |
| Export one run as a standalone bundle | 4.6 s | 8.17 MiB | 5.44 MiB | 1.05 GiB | 5.2 s | 1.05 GiB |
| Import the archive into a new project | 21.4 s | 12.33 MiB | 3.58 GiB | 2.38 GiB | 22.4 s | 1.34 GiB |
<!-- phases:end -->

## Exports

<!-- exports:start -->
| Export | Logical bytes | Files | What it holds |
|---|---:|---:|---|
| Project archive (`project export`) | 2.38 GiB | 612 | 1.0001 of the store's objects and manifests |
| One run as a standalone bundle (`project materialize`) | 1.05 GiB | 7 | the canonical document and one run's files: `D_canonical + R` |
| The archive imported (`project import`) | 2.38 GiB | 612 | the archive's objects and manifests, no jobs or steps |
| `project verify` after the runs |  |  | valid: True; 303 present |
<!-- exports:end -->

## What this does not show

The copy cost is measured for the generic copy boundary with `cp -R`. Verification against an
identified installation of Scinteco's improve or Certara's Pirana is pending; neither was available,
and Pirana's NONMEM duplicate feature is not evidence of a MANTRA adapter (`docs/project-contract.md`
section 16). The run phase records runs through the library rather than 97 more executions of the
command; the three CLI submissions show that a submitted run adds the same kind of objects and no
dataset. Garbage collection is not built, so no collection was measured.

<!-- provenance:start -->
The tables were rendered from `reports/storage_benchmark.json`, computed at `d56ae6d202`, and `reports/storage_benchmark_700085ef.json`, computed at `700085ef23`.
<!-- provenance:end -->

<!-- evidence-tier: full -->
