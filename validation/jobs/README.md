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
| MANTRA revision | `eb3a2003f641745c4931c70aa0714614e04325cc` |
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
| `fit (8 iterations, bundle)` | 1 | 1 | ✓ run ended on screen | 0 |
| `simulate (20 replicates, output)` | 3 | 3 | ✓ run ended on screen | 0 |
<!-- monitor:end -->

## Windows (issue #292)

The supervisor on Windows uses different mechanisms for the same records (`docs/job-contract.md`
section 3). It is started with no console and out of the submitter's job object. The command runs in
a job object of its own, and a cancellation terminates that job. `jobs_windows_detachment.py` checks
each promise against the operating system's own process table (`tasklist`, `Win32_Process`).

A submitted job outlives the process that submitted it. It also outlives a closed terminal, which
closes the kill-on-close job object holding its children. Where that job object forbids breakaway
(some IDE terminals and test harnesses), the supervisor cannot leave it: it ends with the terminal,
`supervisor.log` says why, and the job reads `unknown`, never a success or a failure, until it is
reconciled. A cancel ends every process of the command's tree, not only the one the supervisor
started. The job then reads `cancelled`, exited with `STATUS_CONTROL_C_EXIT`, with no result
written. A supervisor killed alone leaves `unknown` behind. As on unix, the command runs on, since
the job object is not kill-on-close.

<!-- windows-summary:start -->
|  |  |
|---|---|
| Machine | Windows 11 AMD64 (10.0.26200) |
| R | ran |
| MANTRA revision | `b3f47d5f8d346c5606aff48a84db8c77e5c38b05` |
<!-- windows-summary:end -->

<!-- windows-arms:start -->
| What happens | Observed | The job reads |
|---|---|---|
| The submitter (`job submit --wait`) is killed | supervisor alive after: yes | `completed`, exited 0 |
| The submitter's kill-on-close job object is closed, breakaway allowed (a terminal closing) | supervisor alive after: yes | `completed`, exited 0 |
| The same, breakaway forbidden | supervisor alive after: no; `supervisor.log` says so: yes | `unknown`; reconciled: `unknown`, lost |
| `job cancel --wait` of a command whose tree is 4 processes | alive before: 4, after: 0; cancelled in 0.59 s | `cancelled`, exited -1073741510, `cancelled: true`, output written: no |
| The supervisor alone is killed | `supervisor_alive`: false; command alive after: yes | `unknown`; reconciled: `unknown`, lost |
<!-- windows-arms:end -->

The byte-identity workloads above, run on Windows (`cli` is the reference):

<!-- windows-identity:start -->
| Workload | cli | job | monitored | r | project |
|---|---|---|---|---|---|
| `fit (8 iterations, bundle)` | ✓ identical | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) |
| `simulate (20 replicates, output)` | ✓ identical | ✓ identical (completed) | ✓ identical (completed) | ✓ identical (completed) | skipped: a step runs a bundle-writing command; this workload writes --output |
<!-- windows-identity:end -->

<!-- windows-provenance:start -->
`b3f47d5f8d`
<!-- windows-provenance:end -->

## Reproduce

```sh
just jobs-evidence      # builds the release binaries, runs every mode (needs R with the package installed, as just check-r leaves it), renders this page, verifies it
just jobs-windows-evidence   # on Windows: the Windows section, by the same modes and the five detachment arms
```

`cargo test -p mantra-cli --test jobs_cli` covers the supervisor's behaviour every commit (a
detached job's records, a cancelled job that leaves no result, a dead supervisor reconciled as
lost, a half-written exit record, a request the supervisor refuses); `cargo test -p mantra-tui
--test jobs` the monitor's controls.

<!-- provenance:start -->
`eb3a2003f6`
<!-- provenance:end -->

<!-- evidence-tier: full -->
