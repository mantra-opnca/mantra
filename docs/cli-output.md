# Results, diagnostics and live status on the command line

Issue #76. How the `mantra` CLI uses stdout and stderr, and how it shows the progress of a long
command without changing the result or leaving a captured process to block on a full pipe.

## A result is produced, then serialized

The scientific crates (`mantra-engine`, `mantra-fit`, `mantra-information`, ...) return typed
results in memory. The CLI only chooses where to serialize one:

- the file `--output PATH` names;
- a run bundle, written atomically by `--bundle DIR`;
- stdout, when the command has neither. A bundle's manifest is printed there when no `--output`
  is given.

stdout has no scientific role beyond that. **Errors are diagnostics and go to stderr**: argument
and validation failures, the final error chain and its non-zero exit status. So do the `warning:`
lines a command gives:
- compilation notices;
- the conditional-Hessian audit of issue #271;
- the smooth-covariate approximation note.

## Live status

A long command (`fit*`, `sir`, `simulate`, `information`, `design`, `design-sampling`, `explore`,
`metrics`, ...) can say what it is doing while it runs:
- the phase it is in (load, compile, fit, uncertainty, bundle, ...);
- a coalesced count of completed tasks (replicates, draws, candidates, points, simulated subjects);
- the latest outer iteration of an optimizer, with the objective, gradient norm and step its trace
  stores;
- a warning count;
- a final summary.

Status is **presentation of one process**. It is not part of:
- the model package;
- the data binding;
- an analysis request;
- `RuntimePolicy` or a fit configuration;
- a run bundle's scientific content.

`benchmark-fit` (issue #86) installs its own observer to time each attempted outer iteration
(`docs/benchmark-fit.md`), and the innermost observer wins: while its arms run, the live outer-iteration
line is not shown, though its phases (load, compile, benchmark) are. The report and the table it prints
on stdout do not depend on whether status is on.

With status on or off, at any verbosity and any thread count, every result, report, bundle
artifact, seed, iteration trace and failure denominator is the same, byte for byte. The integration
tests (`crates/mantra-cli/tests/progress_cli.rs`) compare them.

### Where status goes

The destination is decided once per invocation, before any input is read. The decision uses
whether this invocation writes a structured payload (a JSON result or a bundle manifest) to stdout,
and which streams are terminals.

| This invocation | Status under `--progress auto` (the default) |
|---|---|
| Writes its result or manifest to stdout | stderr, if stderr is a terminal; otherwise off |
| Writes its result to a file (`--output`) | stdout if it is a terminal, else stderr if it is, else off |
| Is given `--progress-file PATH` | that file |
| Has no terminal to use | off |

So a captured or redirected invocation is silent by default, and its stdout is exactly what it
was. Status never shares a stream with a structured result: `--progress-destination stdout` is
refused, before any work, when the command writes its result or manifest there. The message
suggests `--output`, `--progress-destination stderr` or `--progress-file`.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--progress auto\|off\|on` | `auto` | `auto` shows status only where a safe terminal is found; `off` never; `on` also writes to a destination that is not a terminal. `on` does not waive the stdout check. |
| `--verbosity quiet\|normal\|verbose` | `normal` | Also `-q` and `-v`. These conflict with each other and with `--verbosity`; repeating `-v` is an error, not a trace level. |
| `--progress-interval DURATION` | `2s` | Least time between two periodic snapshots, written as `ms`, `s` or `m`, from `250ms` to `60s`. Phase changes and the final summary are not delayed. |
| `--progress-format human\|jsonl` | `human` | Formats status only, never a result. `jsonl` alone does not turn redirected status on: add `--progress on` or `--progress-file`. |
| `--progress-destination auto\|stdout\|stderr` | `auto` | The stream for status. Cannot be combined with `--progress-file`. |
| `--progress-file PATH` | none | Created or truncated before any work, so a path that cannot be created is an error before anything runs. Counts as asking for status under `auto`. |
| `--color auto\|always\|never` | `auto` | Applies to human status only. `auto` colors only a terminal whose `TERM` is set and is not `dumb`, with no `NO_COLOR`. `always` overrides that detection. `jsonl` is never colored. |

### Verbosity

- **`quiet`**: no status. Fatal errors and the `warning:` diagnostics above still print. A
  `jsonl` stream that was asked for receives one `run_failed` event if the run fails.
- **`normal`** emits:
  - the start;
  - each phase, except one that ends inside its first interval with nothing to say;
  - at most one snapshot per interval;
  - a warning count with one representative;
  - one final summary: completed, partial or failed.
- **`verbose`** adds:
  - the execution choices of a phase (optimizer, threads, maximum iterations, Monte Carlo samples
    and seed);
  - every phase at once;
  - an optimizer's rejection reasons with the trace's bounded detail;
  - the artifacts written;
  - up to five representative warnings.

  Snapshots are still at most one per interval.

A stage whose iterates have no objective of the fit's to report (SAEM, importance-sampling EM, the
variational stage) counts its iterations against its declared budget (`stage_iteration`); the
pretraining of an amortized run is a count of its own.

No level prints one line per subject, record, ODE solve, likelihood evaluation, candidate or draw.
`--solver-telemetry PATH` remains the per-solve cost diagnostic.

A run whose result records captured failures ends as **partial**, never "completed", with its
counts named. The kinds are failed subjects, simulation tasks, draws, candidates and points, and
`uncertainty_unavailable`. The result keeps every typed failure record; status only aggregates them.

A partial result is not a failed command: it exits 0. `mantra fit` and `mantra fit-pipeline` keep a
fit whose default uncertainty step ends in a named error (issue #323). The fit is written with
`uncertainty` null and `uncertainty_unavailable` naming the error, a warning says so on stderr, the
bundle is `partial` with the failure counted, and the progress ends `run_partial`. A request the
step would refuse on its own is refused before the fit runs, as an error.

An information phase names its declared operator (for example `monte_carlo_expected_fim`), never
"the FIM".

### Human status

On a terminal, a snapshot is redrawn in place on one line. It is erased before a warning or a
printed result. At a phase change and at the end of the run, the line it was on is replaced by
one that ends in a newline. Status that is forced onto a stream that is
not a terminal is appended, one line per event, with no cursor movement. Control characters in
paths and messages are replaced, every state has a word as well as a color, and a line is at most
16 KiB.

### JSON lines

Each line is one complete `mantra.progress-event/v1alpha1` object; its schema is
[`schemas/progress-event.schema.json`](../schemas/progress-event.schema.json). The fields:
- `schema_version`, `sequence`, `elapsed_ms`, `level`, `event`, `command` and `status` are always
  present;
- `sequence` increases by one per emitted event, and an update that was coalesced takes no number;
- `elapsed_ms` is monotonic time since the start, and the wall-clock start appears only on
  `run_started`;
- counts are integers, and a total that is not known is omitted;
- a metric that is not finite is omitted;
- free text cut to keep a line within 16 KiB is marked `truncated: true`.

The event kinds:
- `run_started`, `phase_started`, `phase_completed`;
- `progress` and `fit_iteration`, both coalesced: `coalesced` counts the updates a snapshot
  replaced;
- `warning_summary`, `artifact_written`;
- `run_completed`, `run_partial`, `run_failed`;
- `search_generation` (coalesced), `search_stopped`, `polish_started` and `stage_started`
  (issue #417; "Search events" below).

The stream is a live operational view, not a result and not an audit trail: it is rate-limited and
coalesced, and every iteration and failure is kept in the result instead.

### Buffers and pipes

Status cannot fill a pipe the caller is not draining, and cannot stall the run:
- Off a terminal the default is silent.
- Library threads only update a few atomic counters, replace the latest iteration under a
  `try_lock`, and `try_send` a bounded number of lifecycle messages. One reporter thread does the
  writing.
- A stalled destination therefore never blocks the computation or grows its memory.
- The end of the run waits at most two seconds for the last lines.
- The first failed write turns status off for the rest of the run, without touching its result.
  This includes a closed pipe.

A caller that forces status onto stdout or stderr is responsible for draining that pipe. To
monitor a run from another program, use `--progress-file`, or read its snapshot.

### Status snapshots and `mantra status`

Issue #417. A run whose status is captured, discarded or off can still be probed from another
terminal. Every run of the `mantra` binary keeps its latest status in a **snapshot**: one file per
process, `<pid>.json`, in a local runtime directory:
- `MANTRA_STATUS_DIR` when it is set;
- else `$XDG_RUNTIME_DIR/mantra/runs`;
- else the temporary directory's `mantra-runs-<uid>`.

The directory is created user-only (0700) and the file is user-only (0600); `mantra status` finds
only the user's own runs. The file is a `mantra.status-snapshot/v1alpha1` object
([`schemas/status-snapshot.schema.json`](../schemas/status-snapshot.schema.json)). It holds the
command, pid, host and wall-clock start, and the run's events in the vocabulary above, at normal
verbosity whatever status shows:
- `run_started`;
- the latest phase event;
- the latest count, iteration or search event;
- the latest stage;
- the warning summary;
- the end (`run_completed`, `run_partial` or `run_failed`), after which `ended` is true.

The reporter thread replaces the file by an atomic rename, at most once per `--progress-interval`
and at once when the run ends. It holds nothing a status event does not carry: no record values and
no file contents. Nothing is sent anywhere.

`--status-snapshot auto|on|off` (global; default `auto`) controls it. `auto` keeps a snapshot in the
`mantra` binary and not in a language binding (R runs commands in process and detaches only through
`mantra job submit`, whose `progress.jsonl` its `mantra_job_status` reads). `MANTRA_STATUS_SNAPSHOT=off`
(or `on`) sets what `auto` means for a script that starts many short commands. `mantra status` and
`mantra ui` keep none.

**Signals.** On a POSIX system, `SIGUSR1` (and `SIGINFO`, Ctrl-T in a BSD or macOS terminal) asks
for the snapshot now. It is rewritten within one wake-up of the reporter (50 ms), and printed on
stderr when stderr is a terminal. The handler only sets a flag; the reporter thread writes. Windows
has no such signal and relies on the periodic snapshot.

**`mantra status`** lists the runs that keep a snapshot: pid, command, elapsed time, phase and the
latest event. A run that has ended, or whose process is gone (a stale snapshot), is listed once
marked as such and its file removed. `mantra status PID` prints one run's snapshot, and `--follow`
prints it again at each rewrite until the run ends. A process that is gone without an ended snapshot
is reported as having stopped without finishing. `--format jsonl` prints the snapshot objects.
So that a script or test suite that starts many commands does not fill the directory, each run
removes, once at its start, the snapshots others left: ended ones last written more than 10
minutes ago, and those of this host's processes that are gone, last written more than a day ago.
`mantra status` is interactive: it reads the user's local runtime directory, so it has no R function.

Under `mantra job`, the job directory's `progress.jsonl` stays authoritative
(`docs/job-contract.md`); a job's supervised run also keeps a snapshot, a second view of the same
events.

**Search events.** A population search (`gage`, `cma-es`, `multistart`; `docs/global-start.md`)
reports:
- each generation as a coalesced `search_generation` event (restart, generation, the generation's
  best, the best so far, finite and failed counts);
- each run's stop as `search_stopped`, naming its stop test (`objective_flat`, `sigma_collapsed`,
  ...);
- each polish fit as `polish_started` (k of n), after which the polish fit's own iterations
  report as usual.

The shared trust-region core (`rtr_core`) reports its iterations under the loop its caller names:
`calibration_iteration` for `mantra qsp fit`'s `WeightedResidualCost`, `nuisance_iteration` for
`mantra causal-er`'s nuisance models, and `design_iteration` otherwise. `mantra qsp fit` marks the
stages of its fit with `stage_started`: `fit` or `search` and then `uncertainty and ledger` under
`DeterministicMechanisticLikelihood`; `local fit` or `search` and then `ledger and uncertainty`
under `WeightedResidualCost`. A milestone is written at once; the coalesced generation before it
is written first, so a run's last generation comes before its stop.

`mantra objective-decomposition` (issue #225, `docs/objective-decomposition.md`) is the one
command whose default result is a table, not JSON: it writes the decomposition's tables to stdout,
and `--format json` writes the full report there or to `--output`.

## The outcome record

`MANTRA_OUTCOME=FILE` (issue #464) makes the `mantra` binary write how the invocation ended to
`FILE`, so a caller reads a file and not stderr. It is a `mantra.command-outcome/v1alpha1` object
([`schemas/command-outcome.schema.json`](../schemas/command-outcome.schema.json)):

| `status` | The invocation |
|---|---|
| `success` | ran and wrote its result; also `--help` and `--version` |
| `partial` | ran and wrote its result, and the result is incomplete: `failures` counts what the run captured by kind, or its run bundle is `partial` |
| `failure` | ran and wrote its report, and the report says its subject failed: a bundle that does not verify (exit status 1), or a run bundle that is `failed` |
| `error` | gave no result: a refused command line, an error or a panic; `error` holds the message and its causes, outermost first |

`device` (issue #482) is there where `--device` asked for a device and it opened, on an error too
but not after a panic: its `name`, `items_on_device`, `items_on_host` by reason, how many of the
device's items it scored too (`items_scored_on_device`, and `items_scored_on_host` by reason, absent
where empty), `record_sets_checked` (the distinct sets of records whose first number the engine
checked), `start_seconds` (starting and compiling) and the wall seconds before, in and after the batches' solves. The results
are the same bytes wherever an item was solved, and the counts do not depend on the thread count.

`static_order` (issue #483) is there where `--generic-ode-solver-value-only rodas4_static_bdf` was
asked for and a solve ran: `solves`, and `returned_to_bdf`, the solves handed to `bdf` by reason.
They do not depend on the thread count, except where a failed solve ends a batch early. The fallback is part of that method (`docs/execution-contract.md`, "The fixed elimination order").

`warnings` holds each warning as it is printed after `warning: `. The exit status and both streams
are what they are without the variable. A file already at `FILE` is removed at the start, so one that
is there afterwards is this run's; a path that cannot be written is refused before any work. No
file means that the process was killed, or that it became another program (`mantra ui`).

`MANTRA_FRONTEND` (issue #463) names the program that started the binary, as a JSON object with
the strings `name`, `version` and `call`. A run bundle records it as `environment.frontend`, as it
does for a language binding. It is not in `cli_args`, a report or a scientific hash. Anything else in the
variable, or an empty `name` or `version`, is an error before any work.

```sh
MANTRA_OUTCOME=outcome.json MANTRA_FRONTEND='{"name": "my-tool", "version": "1.2", "call": "refit"}' \
    mantra fit model.json events.json --bundle run
```

Both are for one invocation. The binary takes them out of its environment as it starts, so a
detached job (`mantra job submit`) neither writes the file nor records the frontend. A binding that
runs commands in process gets the same record from `mantra_cli::outcome::recorded`.

## Which build this is

`mantra --version --verbose` (issue #465) prints, below the version line that `--version` prints
alone, and `mantra commands` carries as `build` and `surface`:

- `commit`: the full hash of the commit the binary was built from;
- `tree`: `clean` where the files the build read are that commit's own (the sources and manifests
  of `mantra-cli` and the crates it depends on, the workspace manifest and lock file and
  `docs/references`), else `modified`;
- `features`: the enabled features of the `mantra-cli` crate;
- `surface`: a SHA-256 of the commands and their arguments (names, flags, positions, arity, types,
  defaults, accepted values), and of none of the help, credits, version or build. Two builds with
  one digest take the same command lines, so a caller that caches the catalog keys it by this.

A build without git, or outside a repository that tracks the source, says `unknown` for `commit`
and `tree`. No result, report, bundle or hash reads any of the four.

## Examples

```sh
# Interactive: the result goes to a file, status to the terminal on stdout.
mantra fit model.json events.json --output fit.json

# The result piped on stdout; status on the terminal's stderr, never in the pipe.
mantra fit model.json events.json | jq .objective

# Nothing but the result and diagnostics.
mantra fit model.json events.json --output fit.json --quiet

# Every outer iteration, rate limited to two per second.
mantra fit model.json events.json --output fit.json -v --progress-interval 500ms

# Machine monitoring: JSON lines in a file, read by another process.
mantra sir model.json events.json --fit-result fit.json --output sir.json \
    --progress-format jsonl --progress-file sir.progress.jsonl

# Captured by a script, with status kept in a separate stream it drains itself.
mantra simulate model.json events.json --replicates 1000 --progress on \
    --progress-destination stderr 2> status.log > simulation.json
```

## R

The R package (`bindings/r`) runs the same commands in process (issue #43). Its status arrives as
the same JSON events, on R's own thread while the command runs, and is drawn with the `cli`
package:
- an alert for each phase;
- a progress bar for a count;
- a status line for an optimizer's iterations;
- a success, partial or failure alert at the end.

It is on by default in an interactive session and off otherwise (`Rscript`). Each `mantra_*`
function takes `progress = mantra_progress(...)`, and `options(mantra.progress = )` sets the
default:
- `show`;
- `verbosity`;
- `interval`;
- `file`, which writes the JSON lines to a path;
- `on_event`, a function given each event in place of the drawing.

R raises the command's warnings when it returns, as it did before.
