# The terminal workspace, Stage 0 (issue #189)

What `mantra ui` costs and how it behaves, for the prototype `docs/tui.md` describes. The
interaction tests (`cargo test -p mantra-tui --test interaction`) are the behavioural evidence
and run every commit; the measurements below are on demand (`just tui-stage0-measure`), and the
text screenshots under `assets/` are dumped from off-screen runs (`mantra-ui --headless --dump`).

## Measurements

The workspace runs off-screen over a scripted sequence of actions (focus ring, details, a subject,
the fit trace and its cursor, the timeline, the event table with paging, the observations with the
log axis toggled, two resizes, then five idle ticks). Latency is the time to handle one action and
draw the frame it changed; a tick that changes nothing draws nothing and is counted as idle; the
cells changed per redraw are what a diff-writing terminal backend would send.

<!-- measurements:start -->
Off-screen at 140x45, release build, Apple M4 Pro (14 cores), macOS 26.6.2; revision `5ee21e21bafd`. Rendered from [`reports/stage0_measurements.json`](reports/stage0_measurements.json) by `validation/scripts/render_tui.py`.

| Run | Workload | Frames | Idle ticks (no redraw) | Latency p50 (ms) | Latency p99 (ms) | Cells changed per redraw | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `golden_bundle` | golden_bundle | 34 | 5 | 0.4 | 1.8 | 185 | 10 |
| `large_events` | sparse_multidose_study_initial.model.json + sparse_multidose_study.events.json | 34 | 5 | 3.2 | 5.2 | 185 | 83 |
| `live_fit_feed` | progress stream of a 20-iteration fit on sparse_multidose_study | 34 | 5 | 0.1 | 0.6 | 185 | 6 |
<!-- measurements:end -->

## Terminal checks

The rows the headless tests cannot see, run in real terminals: raw mode and the alternate screen
on entry and exit, a resize delivered as `SIGWINCH`, a bracketed paste, a live fit feed that keeps
running after the workspace quits, and the terminal after `q`, `Ctrl-C` and a forced panic
(`mantra-ui --panic-after N` exercises the panic hook). Every entry of the declared matrix is
driven: tmux, kitty (remote control), iTerm2 and Terminal.app (AppleScript) on this Mac, and tmux
whose shell is an `ssh -t` into the remote-execution site's Linux container. Every row starts at
the shell and opens its own workspace. A row a terminal's automation cannot send is `not driven`,
never a pass: Terminal.app's scripting types Return after every text and cannot paste without the
Accessibility permission, so it quits by the palette's `quit` and its paste row is not driven.
Windows is untried.

Getting the matrix to pass found four harness defects and no workspace defect. iTerm2's
`contents` ends with a newline that `osascript` doubles, which cost the screen its first row. An
8000-replicate `simulate` used as the live job needed 14 GB, so the 8 GB site killed it; the
job is now a single-thread fit of 16 s in 250 MB. macOS `tar` copied extended attributes to the
site as AppleDouble `._*` files, and the workspace correctly refused the golden bundle there for
untracked files. Over ssh, an Escape and a `q` sent together arrive as Alt-q, so the harness sends
Escape alone, as a person types it.

<!-- terminal:start -->
Driven by `crates/mantra-tui/tests/terminal.rs` in each terminal (`just tui-terminal`); revision `9f8d2b12bc88`. Rendered from [`reports/terminal_rows.json`](reports/terminal_rows.json) by `validation/scripts/render_tui.py`.

| Check | Terminal | Outcome |
|---|---|---|
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: one paste, one command |
| tail a live `fit --progress-file`; quitting the workspace leaves the job running | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: running with its fit trace, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | kitty 0.50.0 with TERM=xterm-kitty, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | kitty 0.50.0 with TERM=xterm-kitty, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | kitty 0.50.0 with TERM=xterm-kitty, 140x45 | ✓ pass: one paste, one command |
| tail a live `fit --progress-file`; quitting the workspace leaves the job running | kitty 0.50.0 with TERM=xterm-kitty, 140x45 | ✓ pass: running with its fit trace, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | kitty 0.50.0 with TERM=xterm-kitty, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | iTerm2 3.7.7 with TERM=xterm-256color, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | iTerm2 3.7.7 with TERM=xterm-256color, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | iTerm2 3.7.7 with TERM=xterm-256color, 140x45 | ✓ pass: one paste, one command |
| tail a live `fit --progress-file`; quitting the workspace leaves the job running | iTerm2 3.7.7 with TERM=xterm-256color, 140x45 | ✓ pass: running with its fit trace, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | iTerm2 3.7.7 with TERM=xterm-256color, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | Terminal.app 2.15 with TERM=xterm-256color, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | Terminal.app 2.15 with TERM=xterm-256color, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | Terminal.app 2.15 with TERM=xterm-256color, 140x45 | · not driven: Terminal.app's scripting cannot paste without the Accessibility permission |
| tail a live `fit --progress-file`; quitting the workspace leaves the job running | Terminal.app 2.15 with TERM=xterm-256color, 140x45 | ✓ pass: running with its fit trace, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | Terminal.app 2.15 with TERM=xterm-256color, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | tmux 3.8 over ssh to the remote-execution site (Linux), TERM=xterm-256color, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | tmux 3.8 over ssh to the remote-execution site (Linux), TERM=xterm-256color, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | tmux 3.8 over ssh to the remote-execution site (Linux), TERM=xterm-256color, 140x45 | ✓ pass: one paste, one command |
| tail a live `fit --progress-file`; quitting the workspace leaves the job running | tmux 3.8 over ssh to the remote-execution site (Linux), TERM=xterm-256color, 140x45 | ✓ pass: running with its fit trace, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | tmux 3.8 over ssh to the remote-execution site (Linux), TERM=xterm-256color, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
<!-- terminal:end -->

## Usability: cold-user walkthroughs

No pharmacometrician sat at the workspace for this page. In their place, four fresh agents (Claude
Sonnet), given a task and the off-screen workspace and nothing else, no documentation and no
source, each kept a log of every step and every moment they hesitated, guessed or wondered
whether the tool was broken. Each ran on its own scratch copy, replaying its whole session per
step. Every finding below that was the tool's was fixed, and each fix is held by a test in
`crates/mantra-tui/tests/usability.rs` unless another test is named. This is evidence about a
new user's path through the screens, and it says nothing about domain judgement a real user
would bring.

| Task | Outcome |
|---|---|
| Understand a CSV before fitting: subjects, records by state, the censored record's source line; save the events | completed |
| Fit with at most 5 iterations: objective, optimizer, what was changed; submit; did it converge, where is the result | partly: the convergence was read from the files, not the screen (fixed below) |
| Change CL's and Ka's initial values, check, look at the change, save; could one edit be taken back | completed |
| Compare the first run with the second, say whether they are comparable and what differs most, record a decision | completed |

| Finding | Fix |
|---|---|
| `?` at start was typed into the focused palette; the footer says `? help` (three of four) | `?` with nothing typed opens help |
| An unknown word (`save events.json`) did nothing and said nothing | refused by name; familiar words fill the command they mean (`decision` → `decide`, `save` → `bind save`, `model save`, `compare save`) |
| After `fit`, the next typed command went to panel keys, silently | a command run from the palette leaves the palette focused, unless moving focus is its point |
| A finished fit's monitor never said whether it converged; no way to open its result | the monitor reads the ended job's bundle (converged or not, iterations of the budget, objective); `result` opens it |
| The preview said `ready` for a fit the fitter then refused (fewer subjects than Omega has coordinates) | the preview runs the fitter's population check (`mantra_fit::validate_population_size`; `crates/mantra-cli/tests/request_preview.rs`) |
| Opening a job's printed result before it was written said only "does not exist" | it says whose result it is and that the job has not written it |
| A jobs root not made yet was listed `invalid` at start | it is where submissions will go, and is not listed |
| `model check` replaced the draft page with a page of JSON and a temporary path | one line on the status (`the draft compiles, no notices`); the draft page stays; `model output` has the report |
| Long lines on the draft and request pages were cut at the panel's edge | those pages wrap |
| The details pane showed the file's hash beside a draft, unnamed | `file hash (the file as read)` and `draft hash (…, not saved)` |
| The details pane was cut off with no sign of more | the bottom border says how much more and how to reach it |
| The help overlay had no `End` and no sign that it scrolls | its title says which lines are shown; `End` goes to the last |
| Wording: "initial value" not said for `set-parameter`; "1 edits"; undo's scope; a save that rewrites the file's layout | said: the value is the initial estimate, undo takes the last edit, a save may change the layout, singulars |
| `bind`'s description was cut before "nothing is written"; its usage read like a pipe | the description says it first; `, or:` replaces the bar |
| The binding's counts were below the fold; "Cursor" and the record's source row could describe different records | the counts come first; `Plot cursor` and `Selected record (event table)`; a row is "counted from 0 after the header"; the declared series and covariates are said to be why records outnumber rows |
| "commensurate" beside an unconverged candidate, unexplained | it is said to be about the data cut, objective, likelihood and definitions and nothing of convergence; each run's convergence is listed, with a warning when one did not converge |
| The comparison table cut parameter names (covariance cells indistinguishable) | a wider name column and a one-word kind |
| `decide`'s confirmation was cut off, did not say where it went, and recorded the comparison silently | it says the project's decisions directory first, the selected run by its letter, and that the comparison was recorded with it |
| The project's earlier decisions were invisible from a comparison | the inspector counts them and names the command that lists them |
| `--bundle` listed as set though the workspace chose it; the budget's meaning at the limit | `(chosen by the workspace)`; a fit reaching the budget without converging is reported not converged |

### Second round

Two fresh agents took the fit and the comparison tasks again, on the workspace with the first
round's fixes. Both finished from the screen alone. What still made them hesitate:

| Finding | Fix |
|---|---|
| The palette's first screen listed six commands, none of them `fit`; nothing said what to type | an empty palette says `type a command: fit, open, compare, model, decide, help`, that Enter lists every one, and that keys like `m`, `C` and `n` act in the panels |
| The command list stayed drawn under the result of the command just run, so it looked as though nothing ran; `?` drew the list behind the help | the list drops below the input only when asked for (Ctrl+P, `:`, Enter or an arrow on an empty palette) or while typing; never under the help |
| A refusal was cut at the terminal's edge (`…the result of job fit-…, whic`) | a status that does not fit beside the keys is shown whole on up to three lines |
| What the request changed was below the fold; the resolved objective and optimizer had no default mark | `CHANGED FROM THE DEFAULTS` follows the command line, each with its default (`--max-iterations 5   (default 30)`), from the same command previewed with nothing set; the fit's lines say `(default)` or `(changed here; default 30)` |
| Paths on the request page broke inside a name (`model.jso` / `n`) | lines are broken after a `/` or at a space |
| A finished fit's monitor said `no points yet` and `0 iterations` beside a result with 5 | the live feed samples the latest iteration at its interval, so a short fit may report none: the ended job's trace comes from its result, and the records say `0 of 5 iterations sampled by the feed` |
| `supervisor … (alive)` beside `completed` | once the exit record is written the supervisor is `ended`, whatever a pid check says |
| `not converged` on an ended fit gave no next step | a fit stopped by its budget says so and names `request`, `set --max-iterations N`, `submit again`; the line is in the warning colour |
| `result` before the job ended said `(submitted) has not written` | it says the job is still running and where its result will be; after the end, that it ended without writing one |
| The run list did not say when each run was made or what made it; "earliest" meant opening each run | each bundle's command and creation time under its name; the list says it is in the order opened |
| The estimates table cut values to five characters and names to a stem; the selected row was invisible without colour | names and both estimates whole, the difference and its percentage; the sd and RSE of both runs and the difference in A's sds on the selected row's line; a `>` marks the row |
| `✓ commensurate` read as "fine" beside an unconverged run | the verdict line names the run that did not converge |
| `not qualified: metric positive definite` | `not qualified: the fit did not converge (metric positive definite)`: the reason that applies |
| `candidates 2 (2 compared…)` for one pair | `runs 2 (A and 1 candidate)`: the reference is counted |
| `compare save` was advertised beside "not recorded"; `decide` was found only in the help | the pane names `decide` (A, B or indeterminate, with a rationale) beside `compare save`; a recorded decision shows its outcome, its rationale and the directory it went to |

A decision is recorded without a confirmation step. That is by design. The command carries its
rationale in the same line, a decision is never removed, and a later one supersedes it.

Some reports came from the harness rather than the tool. The agents shared `/tmp` helper scripts,
and the fit agent's replays overlapped. That accounts for one agent's "state bleed" between
directories, for paths resolving against another agent's directory, and for a "changed on disk"
banner, which a clean run does not show. None of these was the tool's. Undo taking the last edit
only is by design.

## Running the examples yourself

The screenshots below and the sessions this page describes are reproduced from a built
workspace. Build the two executables once:

```sh
cargo build --release -p mantra-cli -p mantra-tui
```

Interactive, in a terminal (`q` quits; `?` lists every key and command; the palette is always
under the header, `Ctrl+P` or `:` focuses it):

```sh
# The results explorer over the golden run bundle: Tab to the runs, n/p for a subject,
# o/t/f for the observations, the timeline and the fit trace, l for the log axis.
./target/release/mantra ui validation/run-bundle/golden_bundle

# A model and its events, with nothing fitted: the event table and the timeline.
./target/release/mantra ui fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json

# The comparison workspace over the committed project store (issue #290): Tab to the runs,
# m on the first run (the reference A), down, m (B), down, m (C), down, m (D), then C to
# compare: the plots draw every compared candidate (B and D; C is a surface exploration and
# stays indeterminate in the counts), the table shows A beside one candidate and b / B move it
# to the next / previous one; v cycles the estimates, the spectrum and the subject terms;
# Tab twice reaches the inspector. `compare save compared` records the comparison;
# `decide A the converged fit` a decision.
./target/release/mantra ui --project validation/project/fixtures/store

# A live job: submit one, then open its directory (or the jobs root) and watch the monitor;
# c requests a cancellation, d detaches, q leaves the job running.
./target/release/mantra job submit --jobs-root /tmp/mantra-jobs -- simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --output /tmp/mantra-jobs/sim.json
./target/release/mantra ui --jobs-root /tmp/mantra-jobs
```

Off-screen, the way the screenshots were made (`--headless WxH` draws on a test backend,
`--script` is a comma-separated list of actions, `--dump` prints the last frame; `--theme none`
drops colour and `ascii` the Unicode glyphs too). The action names are `tab`, `backtab`,
`palette`, `up`, `down`, `left`, `right`, `pageup`, `pagedown`, `home`, `end`, `enter`, `escape`,
`backspace`, `delete`, `tick`, `char:X` for a key, `type:TEXT` for a string and `resize:WxH`
(`crates/mantra-tui/src/action.rs`):

```sh
# assets/compare.txt
./target/debug/mantra-ui --headless 140x45 --theme none --project validation/project/fixtures/store \
  --script "tab,char:m,down,char:m,down,char:m,down,char:m,char:C,tab,tab" --dump > validation/tui/assets/compare.txt

# assets/results-explorer.txt: the golden bundle, subject simple-01, the observations
# (event-timeline.txt ends in char:t; observations-window.txt adds
#  ",palette,type:window 0 4,enter,tab,tab"; fit-trace.txt is "tab,char:f,right,right,right";
#  help.txt "tab,char:?";
#  palette-fill.txt "char:p,char:l")
./target/debug/mantra-ui --headless 140x45 --theme none validation/run-bundle/golden_bundle \
  --script "type:subject simple-01,enter,tab,tab,char:o" --dump

# assets/model-map.txt: a model file on its own, its map
./target/debug/mantra-ui --headless 140x45 --theme none fixtures/parent_metabolite_enterohepatic.model.json \
  --script "type:model map,enter" --dump

# assets/model-draft.txt: two edits of a copy of a fixture, on the draft page (nothing is written)
cp fixtures/one_compartment_oral.model.json /tmp/oral.model.json
./target/debug/mantra-ui --headless 140x45 --theme none /tmp/oral.model.json \
  --script "type:model set-parameter CL --value 5,enter,palette,type:model add-parameter WT_EXP 0.75 --unit 1 --domain real,enter" --dump

# assets/diagnostic-record.txt: a refused key under a comparison, then `report`
./target/debug/mantra-ui --headless 140x45 --theme none --project validation/project/fixtures/store \
  --script "tab,char:m,down,down,down,char:m,char:C,char:N,palette,type:report,enter" --dump

# assets/narrow-ascii.txt: 60x20, one column, ASCII glyphs
./target/debug/mantra-ui --headless 60x20 --theme ascii validation/run-bundle/golden_bundle --dump

# assets/predictive-check.txt: a VPC summary on its figure, the second stratum's panel
./target/debug/mantra-ui --headless 140x45 --theme none validation/vpc/reports/summaries/binless_aqr_stratified.json \
  --script "type:panel next,enter" --dump

# assets/random-effects.txt: the golden bundle's subject-level estimates over the prior's density
./target/debug/mantra-ui --headless 140x45 --theme none validation/run-bundle/golden_bundle \
  --script "type:plot random-effects,enter" --dump

# assets/report-document.txt: an identifiability report on the page of its own fields
./target/debug/mantra-ui --headless 140x45 --theme none \
  validation/identifiability_design/reports/oral_monte_carlo.report.json --dump
```

The screenshots are text, so either build writes the same bytes; the debug build is the one
`just check` leaves in `target/`.

`just tui-stage0-measure` runs the measured workloads this way and `just tui-terminal` the
real-terminal rows through tmux; both render the tables below.

## Screenshots (text, off-screen, no colour)

- [`assets/results-explorer.txt`](assets/results-explorer.txt): the golden bundle with subject
  `simple-01` selected, observations with the individual and the population prediction, the
  cursor's record with its `ipred` and `pred` in the inspector.
- [`assets/fit-trace.txt`](assets/fit-trace.txt): objective and gradient norm per iteration,
  each on its own printed scale, the cursor three iterations in.
- [`assets/event-timeline.txt`](assets/event-timeline.txt): every record of the subject as a
  marker on the time axis, one lane per record state with the state's word beside it.
- [`assets/observations-window.txt`](assets/observations-window.txt): the same observations in
  the time window 0 … 4 h (`window 0 4`), the markers outside counted in the note, the axis
  ends marked `(window)`.
- [`assets/palette-fill.txt`](assets/palette-fill.txt): `pl` typed, the highlighted command's
  remainder and argument dimmed after the cursor, the ranked rows numbered for the digit keys.
- [`assets/help.txt`](assets/help.txt): the help overlay, one entry per line, opening on the
  focused panel's keys and what each acts on.
- [`assets/model-map.txt`](assets/model-map.txt): a model file opened on its own, its map (the
  N2 matrix read row source -> column target, issue #223) in the main column.
- [`assets/model-draft.txt`](assets/model-draft.txt): two edits typed as `mantra model` leaves,
  the draft page with each edit's operations, the compile status, the hash beside the file's
  and the diff against the file as read; the file is not written.
- [`assets/diagnostic-record.txt`](assets/diagnostic-record.txt): `report` after a refused key
  under a comparison: the record that would be written, redacted by default.
- [`assets/narrow-ascii.txt`](assets/narrow-ascii.txt): 60×20, one column, ASCII glyphs.
- [`assets/compare.txt`](assets/compare.txt): the comparison workspace (issue #290) over the
  committed project store, its four runs marked A, B, C and D and compared: the estimates of
  the five-iteration fit (B) and of the fit started at the truth values (D) beside the converged
  reference, each run on its own sub-row with its standard deviation as the whisker (no run took
  draws, so no interval is declared) on an axis in units of the reference's standard deviation,
  the side-by-side table for A and B with `b`/`B` to move it to D, and the inspector's
  checklist, verdicts and the exploration (C) listed indeterminate.
- [`assets/predictive-check.txt`](assets/predictive-check.txt): a VPC summary opened on its
  own: the figure `mantra plot vpc` builds, one stratum's panel at a time (`2/2`), the main
  column to itself, the document's replicates and strata in the inspector.
- [`assets/random-effects.txt`](assets/random-effects.txt): `plot random-effects` on the golden
  bundle, the first effect's panel of three: the estimates' histogram over the prior's density.
- [`assets/report-document.txt`](assets/report-document.txt): an identifiability report under the
  catalog's name for it: its status, the points assessed, failed and indeterminate, and the
  information operator's expectation, chart and random-effect treatment, each the document's
  own field.
- [`assets/live-monitor.txt`](assets/live-monitor.txt): the monitor over the progress stream of
  the measured fit, written by `just tui-stage0-measure`: the phase stepper, the trace, the
  progress records, execution state beside scientific state.
