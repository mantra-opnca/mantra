# Job contract

Issue #189. What a submitted analysis leaves on disk, how any reader tells its state, and what
the live feed is. A job is a directory; its state is a function of the files in it; closing the
interface that submitted it does not touch it. The types are `crates/mantra-jobs`
(`mantra.job-request/v1alpha1`, `mantra.job-supervisor/v1alpha1`, `mantra.job-exit/v1alpha1`),
the fixtures are `validation/project/fixtures/jobs/`, and the supervisor arm that writes two of
the three records is Stage 2 of the issue (this document is the contract it implements).

Execution is not science: a job that `completed` holds a result that says on its own whether the
fit converged, and a `partial` one holds every captured failure. A reader shows the two side by
side and never merges them.

## 1. The directory

`<jobs-root>/<job id>/`, where the job id is `<command>-<yyyymmdd>-<hhmmss>-<4 hex>`
(`fit-20261017-141832-9c3f`): readable, sortable by time within one root, and the whole name is
the identity. A project's attempt of the job carries the same id (`docs/project-contract.md`).

| File | Written by | Once? | Holds |
|---|---|---|---|
| `request.json` | the submitter | yes, first | `job_id`, `created_at`, `argv` (the user's, `mantra` first, paths made absolute), `cwd`, `result` (`bundle {path}`, `output {path}`, or `run_record {project, run_id}` for a project job, issue #288), `submitted_by {frontend, pid, hostname}`, `project? {root, analysis_id}` |
| `supervisor.json` | the supervisor | yes, after the command started | `supervisor_pid`, `child_pid`, `child_pgid?`, `started_at`, `hostname`, `mantra_version` |
| `progress.jsonl` | the command | appended | the `mantra.progress-event/v1alpha1` stream (`docs/cli-output.md`) |
| `stdout.log`, `stderr.log` | the command | appended | its streams; `stderr.log` holds the `warning:` lines |
| `cancel` | any client | yes | presence alone: a cancellation was requested |
| `exit.json` | the supervisor | yes, last | `ended_at`, `outcome` (`exited {code}`, `signaled {signal}`, `lost {reason}`), `cancelled`, `result_present`, `last_progress? {status, sequence, event}` |

A result is never on stdout: a request names `--bundle` or `--output`, and a submitter refuses one
with neither. The request's `argv` carries no `--progress*`, `-q` or `-v` flag; the supervisor
injects the feed's (`--progress on --progress-format jsonl --progress-file <dir>/progress.jsonl
--progress-interval 500ms --verbosity verbose`) and refuses a request that already has one. Those
flags change no byte of a result (`docs/cli-output.md`; `validation/cli_progress/`), and the
bundle's `environment.cli_args` records them as any other argument.

## 2. State

`mantra_jobs::job_state(&JobFiles)` reads the files present and nothing else: no field anywhere
is kept up to date.

| State | Files |
|---|---|
| `submitted` | `request.json` only |
| `running` | `supervisor.json`, no `exit.json`, the supervisor's pid alive on this host |
| `cancelling` | running, with `cancel` present |
| `completed` | `exit.json` with `exited {code: 0}` and `last_progress.status = completed` |
| `partial` | `exit.json` with `exited {code: 0}` and `last_progress.status = partial` |
| `failed` | a non-zero exit, a signal without a cancellation, a feed that ended in `run_failed`, or a zero exit whose feed never said the run completed |
| `cancelled` | `exit.json` with `cancelled: true` |
| `unknown` | `supervisor.json` without `exit.json`, and the supervisor dead or on another host; or `exit.json` with `lost` |

`unknown` is never coerced to success or failure. A later `mantra job reconcile` (Stage 2) may
write an `exit.json` with `lost {reason}` so the reason is kept; a reader never writes one. An
`exit.json` that does not parse is reported by name and treated as absent, so a half-written one
reads as `unknown`, not as a success. Tests: `crates/mantra-jobs/tests/state.rs`.

## 3. The supervisor (Stage 2)

As of issue #288, `mantra project submit` is the one submitter and runs the job in the
foreground: it writes `request.json`, spawns the `mantra` executable with the flags below
injected and `--record-run PROJECT --attempt ID` for the destination, writes `supervisor.json`
(its own pid as the supervisor's) and, when the command has ended, `exit.json`, then runs the
registrar. Every file is the one this section's supervisor writes, so the reader side is
unchanged when the arm below detaches it.

A hidden arm of the `mantra` binary, `mantra supervise-job --job-dir DIR`. The submitter writes
`request.json`, spawns `current_exe() supervise-job` detached (stdin null, stdio to the log
files, a new session on unix) and returns the id. The supervisor writes `supervisor.json`, spawns
the command with the injected flags in its own process group, polls it every 250 ms, on `cancel`
sends the group `SIGTERM`, waits ten seconds, then `SIGKILL`, and writes `exit.json` last, by
temporary file and rename. Cancellation is forced termination: a bundle write is atomic
(`validation/run-bundle/`), so no partial bundle survives one, and checkpoint or resume of a fit
is a separate scientific contract this document does not promise. The supervisor is a
supervisor: it computes nothing, and a result it did not see in the feed is not a result it
reports. Windows is declared unsupported until its detachment is measured.

Reattaching is opening the directory: read the three records, tail `progress.jsonl` from a
stored offset (`ProgressTail::read_from`), ask the host whether the supervisor is alive. A pid
reused by another process reads as alive; comparing process start times is a later refinement.

## 4. Where the directories are

`--jobs-root` > `MANTRA_JOBS_ROOT` > `<project>/jobs` when a project is given >
`$XDG_STATE_HOME/mantra/jobs`, else `~/.local/state/mantra/jobs` (macOS
`~/Library/Application Support/mantra/jobs`). `mantra_jobs::jobs_root` is the rule. A one-off
job's result is the `--bundle` or `--output` path the user gave. A project job's result is a run
record in the project (`docs/project-contract.md` §7), written by the command itself through its
one bundle-writing site: the events bytes already in memory are hashed, never copied, so a run
adds no second copy of its dataset.

## 5. The live feed

`progress.jsonl` is the command's own status stream: rate limited and coalesced, so never an
audit trail; every iteration and failure is in the result. `mantra_jobs::ProgressTail` is the
bounded reader a monitor uses: the phases, a window of the last iterations, the latest count, the
warnings, the artifacts written and the terminal event. A line split across two reads is joined;
an unparsable line is counted, not fatal; a truncated file starts the tail over. The type of a
line, `ProgressEvent`, lives in `mantra-jobs` so a reader of a job needs nothing of the CLI.
