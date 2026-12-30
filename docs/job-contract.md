# Job contract

Issue #189. What a submitted analysis leaves on disk, how any reader tells its state, and what
the live feed is. A job is a directory; its state is a function of the files in it; closing the
interface that submitted it does not touch it. The types are `crates/mantra-jobs`
(`mantra.job-request/v1alpha1`, `mantra.job-supervisor/v1alpha1`, `mantra.job-exit/v1alpha1`,
and the report `mantra.job-status/v1alpha1`), the fixtures are
`validation/project/fixtures/jobs/`, and the supervisor arm that writes two of the three records
is `mantra supervise-job` (issue #289, Stage 2; section 3), started by `mantra job submit`,
`mantra project submit` and their R wrappers. Section 6 is the command surface.

Execution is not science: a job that `completed` holds a result that says on its own whether the
fit converged, and a `partial` one holds every captured failure. A reader shows the two side by
side and never merges them.

## 1. The directory

`<jobs-root>/<job id>/`, where the job id is `<command>-<yyyymmdd>-<hhmmss>-<4 hex>`
(`fit-20261017-141832-9c3f`): readable, sortable by time within one root, and the whole name is
the identity. A project's attempt of the job carries the same id (`docs/project-contract.md`).

| File | Written by | Once? | Holds |
|---|---|---|---|
| `request.json` | the submitter | yes, first | `job_id`, `created_at`, `argv` (the user's, `mantra` first, paths made absolute), `cwd`, `result` (`bundle {path}`, `output {path}`, or `run_record {project, run_id}` for a project job, issue #288), `submitted_by {frontend, pid, hostname}`, `project? {root, analysis_id, activity? {kind, record, member, role, fold?, rerun_of?}}` (`activity`: the project activity the job is a member of, a tuning sweep's trial, issue #176; the registrar copies it onto the attempt), `external? {manager, project_id?, step_id?, job_id?}` (the ids an external project manager gave the work, issue #274) |
| `supervisor.json` | the supervisor | yes, after the command started | `supervisor_pid`, `child_pid`, `child_pgid?`, `started_at`, `hostname`, `mantra_version` |
| `progress.jsonl` | the command | appended | the `mantra.progress-event/v1alpha1` stream (`docs/cli-output.md`) |
| `stdout.log`, `stderr.log` | the command | appended | its streams; `stderr.log` holds the `warning:` lines |
| `cancel` | any client | yes | presence alone: a cancellation was requested |
| `children` | a driver job's command | appended | the job directories the command started (a tuning sweep's or a `fit-pipeline` step's trials, issue #176), one absolute path per line, each written before that child's supervisor is started; cancelling the job cancels each listed child |
| `exit.json` | the supervisor | yes, last | `ended_at`, `outcome` (`exited {code}`, `signaled {signal}`, `lost {reason}`), `cancelled`, `result_present`, `last_progress? {status, sequence, event}` |
| `supervisor.log` | the supervisor | appended | the supervisor's own stdout and stderr: a registrar error, a request it refused |

A result is never on stdout: a request names `--bundle` or `--output`, and a submitter refuses one
with neither. The request's `argv` carries no `--progress*`, `-q` or `-v` flag; the supervisor
injects the feed's (`--progress on --progress-format jsonl --progress-file <dir>/progress.jsonl
--progress-interval 500ms --verbosity verbose`) and refuses a request that already has one. Those
flags change no byte of a result (`docs/cli-output.md`; `validation/cli_progress/`), and the
bundle's `environment.cli_args` records them as any other argument.

A job directory names its host (`submitted_by.hostname`, `supervisor.json`'s `hostname`) and holds
absolute paths. A project archive never copies one, and its copies of attempts and runs make the
recorded command line's absolute paths project-relative or `<withheld>` (issue #430,
`docs/project-contract.md`, the archive).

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

A job at another site (`docs/remote-execution.md`) has two more files, `remote.json` (its
submission to the site's manager) and `remote-status.jsonl` (each observation, the manager's raw
words beside their normalized state), and one submitted under a profile written in Lua also has
`execution-profile.json` (what the profile resolved to) and `run.sh` (what was submitted). Until its `exit.json` is mirrored back its state is what the
site says: a refused submission is `failed`, an uncertain one `unknown`; `queued` is `submitted`
and `running` is `running` (`cancelling` with a request); a manager that says the job ended
without its exit record, a job it no longer knows, an unreachable site and an unmapped word are
`unknown`. Its mirrored `supervisor.json` names the site's host and is never asked about here.

`unknown` is never coerced to success or failure. `mantra job reconcile JOB --reason TEXT`
writes an `exit.json` with `lost {reason}` for exactly that state, so the reason is kept and the
job stays `unknown`; it refuses a running job and one that has an exit record, and a reader never
writes one. An `exit.json` that does not parse is reported by name (`unreadable` in the status
report) and treated as absent, so a half-written one reads as `unknown`, not as a success, and
blocks a reconcile until it is moved aside. Tests: `crates/mantra-jobs/tests/state.rs`,
`crates/mantra-jobs/src/directory.rs`, `crates/mantra-cli/tests/jobs_cli.rs`.

## 3. The supervisor

A hidden arm of the `mantra` binary, `mantra supervise-job --job-dir DIR`
(`crates/mantra-cli/src/jobs_cli.rs`). The submitter (`mantra job submit`, `mantra project
submit`, or the R wrapper of either, which runs the same code in process) checks the command
(section 1), creates the job directory, writes `request.json`, and starts the supervisor detached:
the `mantra` executable found by `MANTRA_CLI`, then this executable when it is `mantra`, then
`PATH`; stdin closed, its own stdout and stderr appended to `supervisor.log`, a new session on
unix (`setsid`). The submitter never waits for it and returns the job's status report; `--wait`
polls the directory until the command has ended. A language binding's process is not `mantra`,
which is why `MANTRA_CLI` is looked at first; the supervisor is reaped by init once the submitter
exits, and until then a long-lived submitter (an R session) holds a finished one as a zombie
entry.

The supervisor runs its command with `MANTRA_JOB_DIR` set to the job directory, so a command that
starts jobs of its own (a driver) knows where its `children` ledger is. A child runs in a session of
its own, which the driver's process group does not reach. So when the supervisor acts on a
cancellation, it first writes `cancel` into every job directory listed in `children`; each child's
own supervisor then ends it, and the child is recorded `cancelled` (issue #176).

The supervisor reads `request.json` and refuses, as a failed job with exit code 2 and the reason
in `stderr.log` and no supervisor record, a request that carries a status flag or whose command
cannot be started. Otherwise it spawns the command with the request's argv, the feed's flags
(section 1) and, for a project job (`result.kind = run_record`), `--record-run PROJECT --attempt
ID`, in its own process group (`child_pgid`), stdout and stderr to the log files, and writes
`supervisor.json`. It polls the command every 250 ms. When `cancel` appears it sends the group
`SIGTERM`, and `SIGKILL` ten seconds later if the command is still there. When the command has
ended it reads the feed's last event and writes `exit.json` last, by temporary file and rename,
then, for a project job, runs the registrar (`docs/project-contract.md` section 10), whose
failure it writes to `supervisor.log` without changing the exit record. Between the two, the job
reads ended and its attempt is not yet recorded; a reader that needs the attempt registers it
itself (issue #358). Cancellation is forced
termination: a bundle write is atomic (`validation/run-bundle/`), so no partial bundle survives
one, and checkpoint or resume of a fit is a separate scientific contract this document does not
promise. The supervisor is a supervisor: it computes nothing, and a result it did not see in the
feed is not a result it reports.

On Windows (issue #292) the same records are written by different mechanisms. The supervisor is
started with no console (`DETACHED_PROCESS`), in a new process group, and out of the submitter's
job object (`CREATE_BREAKAWAY_FROM_JOB`), so closing the console or terminal that submitted it
does not end it. A submitter whose job object forbids breakaway (a test harness, some IDE
terminals) gets a supervisor that stays in that job, said in `supervisor.log`. The command is
started suspended, with no console window, placed in a job object of its own, and resumed, so
everything it spawns is in that job from its first instruction. Windows has no signal a
console-less process can catch, so both steps of a cancellation terminate the job at once; the
command then ends `exited` with code `0xC000013A` (`STATUS_CONTROL_C_EXIT`, `-1073741510` as
recorded), not `signaled`, and `child_pgid` is absent. The job object is not kill-on-close: as on
unix, a command outlives a supervisor that died, and the job is `unknown` until reconciled.
Liveness is `OpenProcess` and `GetExitCodeProcess`; the host is `COMPUTERNAME`.
`validation/jobs/README.md` (the Windows section) is the measurement.

Reattaching is opening the directory: read the three records, tail `progress.jsonl` from a
stored offset (`ProgressTail::read_from`), ask the host whether the supervisor is alive
(`mantra job attach`, `mantra job status`, the workspace's monitor). A pid reused by another
process reads as alive; comparing process start times is a later refinement.

## 4. Where the directories are

`--jobs-root` > `MANTRA_JOBS_ROOT` > `<project>/jobs` when a project is given >
`$XDG_STATE_HOME/mantra/jobs`, else `~/.local/state/mantra/jobs` (macOS
`~/Library/Application Support/mantra/jobs`; Windows `%LOCALAPPDATA%\mantra\jobs`). `mantra_jobs::jobs_root` is the rule. A one-off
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
line, `ProgressEvent`, lives in `mantra-jobs` so a reader of a job needs nothing of the CLI. The
tail also keeps a population search's latest event and the latest stage (issue #417). A job's
command also keeps a status snapshot (`mantra status`, `docs/cli-output.md`), a second view of
the same events; `progress.jsonl` stays the job's authoritative feed.

## 6. The commands

`mantra job` (`crates/mantra-cli/src/jobs_cli.rs`); every arm prints one JSON document on
stdout, `--jobs-root DIR` or `--project DIR` chooses the root by section 4, and `JOB` is a job id
under the root or a path to a job directory. The R package generates `mantra_job_*` from the
command spec; `submit`, `attach`, `cancel` and `reconcile` write to a root and are left out of
the R/CLI parity matrix by name, `list` and `status` are in it over the committed fixture job.

| Command | Does | Exit status |
|---|---|---|
| `job submit [--wait] -- COMMAND...` | checks the command (an analysis command, `--bundle` or `--output`, no status flag; existing relative paths made absolute), writes the request, starts the supervisor, prints the status | the job's with `--wait`, else success once the supervisor is started |
| `job submit --dry-run -- COMMAND...` | the same checks, then prints the request preview (`mantra.request-preview/v1alpha1`, below) and creates nothing: no root, no directory, no supervisor | success, whether or not the preview is `refused` |
| `job submit --profile PROFILE -- COMMAND...` | the same checks; the job's inputs and request are staged at the site an execution profile describes and submitted to its manager (`docs/remote-execution.md`); writes `remote.json` | failure where the site refused it; success, with a warning, where the answer was lost |
| `job sync JOB` | a remote job's records copied back, a cancellation carried to the site, the manager asked; prints the sync report | success; the state is in the report |
| `job retrieve JOB` | an ended remote job's result copied back, verified, never over a path | failure where it cannot be |
| `job list` | every job one level under the root, oldest first, each as its status report | success |
| `job status JOB` | the `mantra.job-status/v1alpha1` report: the records, the state, the feed's last event, unreadable files | success for a job that exists, whatever its state, which is in the report; failure where `JOB` names no job directory (a `request.json`) |
| `job attach JOB [--timeout D]` | echoes new feed lines (stderr, or the binding's status host) until the command has ended, prints the status | failure for a failed, cancelled or unknown job |
| `job cancel JOB [--wait]` | creates `cancel`; an ended job is reported, not an error | success |
| `job reconcile JOB --reason TEXT` | section 2; a remote job whose submission is uncertain is reconciled by asking its manager for it by name (no `--reason`) | failure where refused |

**The request preview** (issue #189, `crates/mantra-cli/src/preview.rs`, the type in
`crates/mantra-jobs/src/preview.rs`) is the request as it would be submitted: the argument
vector `request.json` would hold, every option of the command with its value and `default:
true` where it was not given, the input files by SHA-256 (a model by its semantic hash and id,
events by their fingerprint and counts), the runtime policy, the result, whether something is
already there, the expected artifact and the jobs root. A `fit` is resolved by the fit arm
itself, not by a copy of it: the arm runs with a sink in its context, reads, compiles and checks
everything it checks before its first evaluation (the held request, the prior, the stage and
uncertainty requests, `validate_fit_request` and `AnyFitConfig::resolve`, the fitter's own entry
checks), leaves the latent structure, the objective by the name the result will report, the
optimizer, the configuration as the bundle records it and the uncertainty step in the sink, and
returns. What it refuses on the way is the preview's refusal in its own words; the arm stops at
its first, so a refusal is never a promise that there is no other. Another command's preview
checks its arguments, inputs and destination. A missing result directory is a notice, since the
command makes it; an existing file in its place is a refusal. `crates/mantra-cli/tests/
request_preview.rs` holds the previewed configuration and policy equal to the bundle's after the
same command runs.

A project job is submitted by `mantra project submit --step DIR` (`docs/project-contract.md`
section 9), which prints the step receipt at once and the recorded attempt with `--wait`.
`validation/jobs/README.md` is the evidence that a job's result is byte-identical to the same
command run directly, from the CLI, from R and under the workspace's monitor.
