# Detached jobs change no byte of a result (issue #189, Stage 2)

A job is a directory and a supervisor (`docs/job-contract.md`). What the supervisor adds to a
command is presentation: the live feed's flags and, for a project job, the run-record
destination. This page runs two workloads directly and as jobs submitted from the CLI, from R,
under the workspace's monitor and through a project step, and hashes what each wrote.

## What is compared

For a bundle, every file but `manifest.json` (the manifest records the bundle id, the time and
the argv, which differ by construction); for an `--output` result, the file. The `cli` mode is
the reference. `job` is `mantra job submit --wait`; `monitored` submits without waiting and runs
`mantra-ui --headless` over the job directory until the command has ended (the last frame must
show the run completed); `r` is `mantra::mantra_job_submit(wait = TRUE)` in an R session with
`MANTRA_CLI` naming the same binary; `project` registers the inputs, makes a step, submits it
with `--wait` and materializes the run record back into a bundle.

<!-- summary:start -->
|  |  |
|---|---|
| Workloads whose every mode wrote the same bytes | 2 / 2 |
| Modes compared | cli, job, monitored, r, project |
| R | ran |
| Machine | Darwin arm64 |
| MANTRA revision | `7c2fb526f1b539deb7fef202256728b80e871ffe` (dirty tree) |
<!-- summary:end -->

<!-- workloads:start -->
| Workload | Compared | cli | job | monitored | r | project |
|---|---|---|---|---|---|---|
| `fit (8 iterations, bundle)` | 7 files of the bundle | ✓ identical | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) |
| `simulate (20 replicates, output)` | 1 output file | ✓ identical | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) | skipped: a step runs a bundle-writing command; this workload writes --output |
<!-- workloads:end -->

## The monitor

The workspace tails the job directory off-screen while the command runs: a tick that reads
nothing draws nothing, and the run's end reaches the screen through the exit record and the
feed's last event.

<!-- monitor:start -->
| Workload | Frames | Redraws | Last frame | Exit |
|---|---:|---:|---|---:|
| `fit (8 iterations, bundle)` | 2 | 2 | ✓ run ended on screen | 0 |
| `simulate (20 replicates, output)` | 3 | 3 | ✓ run ended on screen | 0 |
<!-- monitor:end -->

## Reproduce

```sh
just jobs-evidence      # builds the release binaries, runs every mode (needs R with the package installed, as just check-r leaves it), renders this page, verifies it
```

`cargo test -p mantra-cli --test jobs_cli` covers the supervisor's behaviour every commit (a
detached job's records, a cancelled job that leaves no result, a dead supervisor reconciled as
lost, a half-written exit record, a request the supervisor refuses); `cargo test -p mantra-tui
--test jobs` the monitor's controls.

<!-- provenance:start -->
a working tree based at `7c2fb526f1` with uncommitted changes to the code
<!-- provenance:end -->

<!-- evidence-tier: full -->
