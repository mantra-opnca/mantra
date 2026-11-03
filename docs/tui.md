# The terminal workspace (`mantra ui`)

Issue #189: Stage 0 (the interaction and rendering prototype), Stage 1 (the results explorer),
Stage 2 (the monitor over detached local jobs) and Stage 3 (the comparison workspace over a
project's runs, issue #290). `mantra ui PATH...` execs the
`mantra-ui` executable (`crates/mantra-tui`) found at `MANTRA_UI`, beside the `mantra` binary, or
on `PATH`; `cargo build -p mantra-tui` makes it. It is a Rust executable, not part of the R
package: `mantra-tui` depends on the CLI library, never the reverse, and `command_spec()` marks
`ui` interactive so the R generator writes no `mantra_ui()`
(`the_cli_library_depends_on_no_terminal_ui_crate`,
`command_spec_marks_ui_interactive_and_hides_hidden_commands`).

The workspace reads artifacts and shows them. It changes nothing scientific, and it is not a
result: every number on screen is one the CLI wrote, with the record states, denominators and
names it carries.

## What it opens

Paths on the command line or `open PATH` in the palette, in any mix, nothing registered anywhere:

- a run bundle directory (`manifest.json`), verified on opening with `verify_run_bundle`; an
  invalid one is listed with its verification errors and still opens what reads;
- a model package followed by its events document;
- a fit result, a simulation report or a diagnostics report written with `--output`;
- a progress stream (`.jsonl`) or a job directory (`request.json`), tailed live;
- a directory holding bundles or jobs one level down (a jobs root, `--jobs-root`);
- `--project DIR`, or `open DIR` on a directory holding a `project.json`, opens every run record
  of the project as the bundle `mantra project materialize` would write, read from the store's
  objects without writing it (a payload that is not present is a verification error by its
  state's word), listed by attempt id in attempt order as `project run`; and the project's
  `jobs/` where it holds a job. A store that does not open is listed invalid with the reason.
- `jobs [ROOT]` in the palette opens a root by the job contract's rule (`--jobs-root`,
  `MANTRA_JOBS_ROOT`, the project's `jobs/`, the user's state directory).

An artifact that does not parse (a report cut short, a bundle with a tampered file) is listed
with its reason beside the ones that do, never dropped; a simulation report with failures or a
diagnostics report with unavailable residuals is `partial`, with the count in the run list.

A bundle is self-contained, so one moved elsewhere opens where it is; `refresh` re-reads every
opened path after an edit outside the workspace. This is the owner's requirement that the
workspace serve one-off and shifting runs as well as projects.

## The frame

```text
 mantra ui │ <artifact> · <view>                                          v0.1.0
┌───────────────────────────────────────────────────────────────────────────────┐
│> <palette>                                   <context actions when unfocused> │
│  1 command    description (argument)         <ranked suggestions when focused>│
└───────────────────────────────────────────────────────────────────────────────┘
┌ RUNS ─────────┐┌ <PLOT> ───────────────────────────┐┌ DETAILS ──────────────┐
│ 001 ✓ completed││ legend: ○ observed (12) △ censored│── General              │
│     <name>     ││   <braille canvas>                │name       ...          │
│                ││ x 0 … 288 h   y 0.0 … 3.0 mg/L    │── Fit                  │
│                │└───────────────────────────────────┘│objective  Laplace...   │
│                │┌ EVENTS ───────────────────────────┐│── Parameters           │
│                ││ subject time state value ...      ││                        │
└───────────────┘└───────────────────────────────────┘└───────────────────────┘
 q quit │ ? help │ Ctrl+P palette │ Tab panel │ ↑↓ navigate │ Enter select   <status>
```

- The **palette** is always visible, directly under the header. Focused, it drops a ranked list
  of commands below the input (`nucleo` fuzzy matching, available commands first, an exact word
  first of all; with nothing typed, the registry's order, as `help` lists them); unfocused, its
  right side shows the focused panel's keys. The list *fills* the input before anything runs:
  the highlighted command's remainder is drawn dimmed after the cursor (`> pl` + `ot
  observations|timeline|…`), `Tab` fills it, a digit `1`–`6` with nothing typed fills that row,
  and `Enter` fills it and then runs it only when it takes no argument or the argument is already
  typed; a command that takes an argument waits for it (`open: type its PATH [EVENTS], then
  Enter`; `plot: … or Enter for the default`), and a bare Enter on an empty palette fills the
  highlighted row and never runs a command the user has not seen in the input. A command that
  cannot run says why, in the list and in the status line.
- The **body** is three columns at 100 columns or more (runs 20%, main 52%, inspector 28%); below
  that, one column showing the focused panel. The main column is a plot over a strip: the event
  table, or on the monitor the progress records.
- The **footer** is the key hints and, at the right, the last status message.
- **Panels** have single-line borders, an uppercase title at the top left, context at the top
  right, and the accent colour on the focused one.

## Colour, glyphs, words

One accent (cyan) for focus and selection. Four state colours, each always beside a glyph and a
word: `✓ completed` (green), `△ partial` or `△ warning` (yellow), `✕ failed` or `✕ invalid`
(red), `↻ running` (blue). No background is painted; the terminal's own stays (`--theme dark`
and `light` are the same tokens, `none` no colour, `ascii` no colour and ASCII glyphs). With
`NO_COLOR` or `TERM=dumb` nothing is coloured and every state is still a glyph and a word; in a
locale without UTF-8 the glyphs are ASCII (`+ completed`, `! warning`, `x failed`, `~ running`,
`| dose`, `o observed`, `^ censored`, `x excluded`, `# missing`).

One legend everywhere, from `mantra_plot::SeriesRole`: `↑` dose, `○` observed, `△` censored,
`✕` excluded, `□` missing, `◇` aggregate, `↺` reset. The event table and every plot use the same
glyph for the same state, and the states are never merged.

## Plots

A plot is a `mantra.plot-spec/v1alpha2` figure (`crates/mantra-plot-spec`, built by
`crates/mantra-plot`; `docs/plotting.md`): data plus what it is, so the terminal renderer and the
SVG/PNG renderer of `mantra plot render` (issue #87) draw the same thing. The terminal renderer
(`views/plot.rs`) draws each panel's flat view (`Figure::flatten`: role-tagged series of points, a
ribbon as its two edges, a geometry the flat view cannot hold named in the notes) on a braille canvas and markers as their glyphs, prints the axis
ranges and units under the canvas (notes that do not fit beside them take a row of their own),
keeps a cursor (`←`/`→`, `[`/`]`, `Home`/`End`) that walks every marker of every series in x
order (a censored or excluded point is a stop like an observed one; on a line plot, the first
series' points), draws the point under it in the accent over everything else, prints its exact
value and record in the inspector (with the `ipred` and `pred` at that record where a report
has them), and moves the strip's row to the record and back (a row selected in the strip moves
the cursor to its point). A **time window** (`window FROM TO|all`; in the plot `+`/`-` zoom
about the cursor, `<`/`>` pan by a quarter, `0` the whole range) applies to every plot against
time: markers outside are counted in a note, never drawn, the axis ends read `(window)`, and the
window is dropped when another artifact is selected. `labels` toggles display labels
(`docs/plotting.md` section 4): ids on the plot and in the inspector's parameter and shrinkage tables
are shown as their symbols (`ω²(CL)`, `η_CL`, `σ_add`), spelled in ASCII where glyphs are off; the
figures, exports and every record keep them exact. The renderer names what it could not show:
points off a log axis, markers thinned to the columns available (extrema kept), markers outside
the window, the last N iterations of a long feed. Views in Stage 0:

- **observations**: observed, censored (at their limit), excluded (at the value they kept) and
  aggregate records against time, and the selected subject's individual prediction from the
  fit's population evaluation beside its population prediction (`pred`) from the bundle's
  diagnostics report, each a line with its own glyph (`─`, `┄`); where the artifact has no
  diagnostics report the note says `no population prediction`; a diagnostics report opened on
  its own has the same view from its own `observation`, `ipred` and `pred`; missing records are
  counted in a note;
- **timeline**: every record of the subject as a marker on the time axis, one **lane** per record
  state with the state's word beside it (the dose lane on top), so a dose and an observation at
  one time never share a cell;
- **fit** (the trace): objective and gradient norm per outer iteration, each on its own scale
  (the ranges are printed), rejected steps marked;
- **monitor**: the phase stepper (`✓ LOAD ── ✓ COMPILE ── ● FIT ── ○ …`), the trace from the
  feed, the progress records (sequence, time, iteration, `step accepted`/`step rejected` with the
  rejection's name), and an inspector that keeps **execution state** (`↻ running`, iteration,
  elapsed, phase) apart from **scientific state** (`△ not yet converged`, objective, gradient
  norm, last step) and lists artifacts as pending until `artifact_written`. On a job directory
  the **job controls** section names the supervisor (pid, host, alive or dead), the command's
  pid, the result path, who submitted it, a requested cancellation, and the two controls:
  `c cancel` (creates the job's `cancel` file; the supervisor ends the command, the workspace
  touches no process) and `d detach` (closes the entry here; the job keeps running). A job
  whose supervisor is gone is `unknown`, by its word, and cannot be cancelled;
- **simulation** (Stage 1): simulated observations against time by record state, for one
  subject and one replicate with the template prediction as a line, or for every subject or
  replicate without it (the note says to select one); the strip is the report's own records;
- **residuals** (Stage 1): one residual (`cwres`, `npde`, `iwres`, `wres`, `res`, `ires`,
  `dev_res`, `geodesic`, chosen by name) against time or the population prediction, by record
  state, with a zero line; records without that residual are counted and the report's
  `unavailable_residuals` reasons are repeated; the strip is the residual records with the
  chosen residual's column;
- **shrinkage** (Stage 1): SD shrinkage per random effect as bars, in percent, with the
  epsilon shrinkage as a note.

The subject selection is one state: `subject ID`, Enter on a row of the event table or the
record strip, and `n`/`p` all set it, and the plot, the strip and the inspector (the subject's
mode search, diagnostics or predictions) follow. `Esc` in any panel returns to every subject
while one is selected (the plot's and the strip's context read `subject ID · Esc all`), and only
then to the palette. The plots are `mantra_plot`'s builders
(`fit`, `simulation`, `diagnostics`, `timeline`), so `mantra plot` writes the same figure and the
SVG/PNG renderer draws it (`crates/mantra-plot/tests/parity.rs` holds the two to the same marks).

Scientific names stay scientific: the objective by its name (`LaplaceContinuous`,
`AdaptiveGaussHermiteContinuous (n = 3)`), convergence as `converged`, `converged at the noise
floor` or `not converged` (never `yes`), an uncertainty report as `qualified` or `not qualified`
with its metric outcome, warnings as the CLI's own (boundary diagnostics, the conditional-Hessian
audit, compilation notices), failed subjects in their denominator (`8 evaluated, 0 failed of 8`).

## The comparison workspace (Stage 3, issue #290)

The workspace presents a `mantra.comparison/v1alpha1` record and records one; it computes
nothing of its own. `m` (`mark`) marks the selected project run: the first mark is the reference
A, the next B, C, ... (the letter shows in the run list and the inspector; `mark clear` unmarks
all). `C` (`compare`) builds the comparison of the marked runs through the same function
`mantra project compare` runs, over the same store, and shows it; the comparison stays on screen
while the selection moves over the runs. Its three views are on the `v` ring and under `compare
estimates|spectrum|subjects`:

- **estimates**: every parameter of the reference as a row, the reference at zero and **every
  compared candidate** beside it on a sub-row of its own, each named by its letter and drawn
  with its own glyph. The x axis is the difference from the reference in units of the
  reference's standard deviation where the reference states one for every parameter (so a
  covariance cell near zero shares the axis with a clearance, and a difference reads at once
  against the uncertainty); where it does not, the relative difference in percent. Each point
  carries a whisker: the interval its uncertainty report declares where draws were taken (the
  note names the interval's definition), else one standard deviation either side where the
  report states one (the note says `whiskers: ±1 standard deviation` and names the metric
  operator). A standard deviation is drawn and named as a standard deviation, never as an
  interval; a run that declares neither has no whisker, and the note says so. The strip is the
  table for the reference and one candidate: estimate, SD and RSE for A and for the candidate
  shown (its letter heads the columns, the panel's corner says which of the compared candidates
  it is), and the relative difference in percent; `b` / `B` (`compare next|prev`) move the table
  and the inspector to the next / previous compared candidate, and the plot stays the same. The
  cursor walks the points and moves the row.
- **spectrum**: the sorted eigenvalues of every compared run's metric spectrum on a log axis
  under the operator and chart of the report (the panel title), each run's null cutoff (`1e-10`
  of its largest eigenvalue, the report's `rank_tolerance`) as a line, and a note per run with
  how many eigenvalues are at or below it and the metric outcome; a run whose operator or chart
  differs from the reference's is said so. The strip lists the eigenvalues of the reference and
  the candidate shown side by side.
- **subjects**: every subject of the data cut as a bar of its difference of objective term
  (the candidate shown minus the reference, in the objective's own units, named by the
  objective), sorted by
  size, compared subjects first; a subject that failed in either run, or has no observation, is
  a bar of its own series at zero, so it stays in the picture and in the count (`8 subjects: 7
  compared, 1 failed, 0 not compared`). Where the ranking is incompatible there are no
  differences and the panel says why.

The inspector's comparison section comes first while a comparison is shown: the reference and
the candidate shown with its letter and its place among the compared candidates (`b` / `B`,
`compare next|prev`), the **ranking** and
**uncertainty** verdicts (`commensurate`, `incompatible`, `unavailable`), the counts with every
failed or indeterminate candidate listed with its reason; the `INCOMPATIBLE FOR DIRECT
COMPARISON` box with each reason where the objectives may not enter one ranking; the
**compatibility** checklist, one line per rule (data cut, effective observations, objective
declaration, likelihood treatment, numerical mode, parameter charts, uncertainty definition)
with what it gates and the values A and the shown candidate were compared on; the
**assumptions** of each run
(objective and quadrature, numerical mode, latent coordinates, metric, held parameters, chart);
the **subjects** totals with the failed subjects retained in the denominator; and the
**qualification** of each run's uncertainty report (`qualified`, or `not qualified` with the
metric outcome), its spectrum's operator, rank and null cutoff, and its conditional-Hessian
audit where the fit reported one, flagged blocks named.

`compare save [NAME]` records the comparison into the project (`manifests/comparisons/`, named
in `refs.json` where a name is given) and `decide LETTER|ATTEMPT|indeterminate RATIONALE`
records a decision over it (the comparison first, where it was not recorded yet): a letter is a
mark, `A` the reference and `B`, `C`, ... the candidates in the order they were marked, and the
store refuses one that was not compared by name; both are the records the
CLI writes, through the same functions, and the inspector shows their ids. A decision made here
carries no exclusions or criteria; `mantra project decide` takes them.

## Project figures (issue #87)

A project's figures (`docs/plotting.md` section 6) open in the plot panel, from the project of the
selected run or `--project`. `plotset NAME` steps through a plotset's plots in its order, each shown as
its current figure (`figure next|prev`, the status line naming the plot, its place, the figure's short
id, its lifecycle state and title); a plot not drawn yet says so. `plotset NAME render` draws the plotset
first through the same function `mantra project render-plotset` runs, recording the figures that
changed, and reports how many were written, unchanged and failed. `figure ID` opens one figure by ref,
id or the short id its footer prints. The panel draws the figure's recorded specification, so the cursor
and inspector read its own values, and `export PATH` writes the shown figure's export (`.svg` or
`.png`), its bytes verified against the manifest. The figure view is on the `v` ring once a figure is
shown.

## Keys and commands

`Tab`/`Shift+Tab` cycle palette → runs → plot → events → details (in the palette, `Tab` first
fills the highlighted command while there is one to fill); `Esc` returns to every subject while
one is selected, else to the palette without clearing it (in the palette, `Esc` clears, then
leaves). `↑↓`/`j k` move in a list, `Enter` selects (a run's details, a record's subject),
`←→` move the plot cursor, `+`/`-`/`<`/`>`/`0` the time window (plot panel). From any panel:
`n`/`p` the subject, `N`/`P` the replicate, `v`/`V` the next/previous view the artifact
supports, `o`/`t`/`f`/`s`/`e` a view by name (observations, timeline, fit, simulation,
residuals), `x` the next residual kind and `a` its axis, `l` the log axis (a plot that declares
one, the spectrum, starts on it), `c` cancels and `d` detaches the selected job, `m` marks the
selected project run, `C` compares the marked ones and `b` / `B` move the comparison's table to
the next / previous compared candidate, `/` opens a run search, `r` re-reads,
`?` help (one entry per line, `↑↓` scroll it), `q` or `Ctrl+C` quit (a running job is not
touched). The commands are `open`, `refresh`, `runs`, `events`, `plot observations|timeline|fit|
simulation|residuals|shrinkage|next|prev`, `details`, `monitor`, `subject ID|next|prev|all`,
`replicate N|next|prev|all`, `residual KIND [time|prediction]`, `log`, `window FROM TO|all`,
`jobs [ROOT]`, `cancel`, `detach`, `mark [clear]`, `compare [estimates|spectrum|subjects|next|
prev|save [NAME]|clear]`, `decide A|B|ATTEMPT|indeterminate RATIONALE`, `search TEXT`, `help`,
`quit` (`crates/mantra-tui/src/command.rs`). A paste is one action.

## Implementation

`ratatui 0.30` and `crossterm 0.29`, `nucleo-matcher 0.3` for the palette. No runtime, no
thread: the main loop polls input with a 50 ms timeout, ticks the feeds, and draws only when the
state changed (`App::dirty`), so an idle workspace redraws nothing. The terminal is put back on
drop and from the panic hook first. `ratatui-image` is evaluated as the transport for rendered
figures and is not wired: the rasterizer exists since issue #87 (`mantra plot render`), and the
portable views are the ones the workspace must stand on.

Modules: `app` (state and actions), `command` (registry and palette), `open` (what is opened,
through `mantra-api` only; a project's runs through the store), `views/{runs,events,records,
plot,details,monitor,compare}`, `theme`, `layout`, `keys`, `measure`. `tests/compare.rs` drives
the Stage 3 workspace: a project opens its runs from the store; four marked runs compare into
the checklist, the estimates side by side, the spectrum with its cutoff and the subject terms,
with the exploration listed indeterminate and counted; an incompatible pair shows the box and no
differences; `compare save` and `decide` record what `mantra project compare | decide` record
under the same recorder, byte for byte. `tests/explorer.rs` drives the Stage 1 views (a simulation report
and a diagnostics report on their own and in a bundle, the subject and replicate selection,
the residual by name, shrinkage, a report that does not parse, a partial simulation) and
`tests/jobs.rs` the Stage 2 monitor (a running job's controls, cancel as one file, detach and
quit leaving the job's process alive, a jobs root and a project's `jobs/`, a dead supervisor,
a half-written exit record); the real supervisor is `crates/mantra-cli/tests/jobs_cli.rs`. The library is driven by the tests on a `TestBackend`
(`crates/mantra-tui/tests/interaction.rs`): the palette stays while focus moves, focus cycles
and `Esc` keeps the text, a 40×12 terminal collapses without panicking and 200×60 restores the
columns, every record state has its word and glyph under both themes, the plain theme paints no
colour, a tampered bundle is listed invalid with the file named, an unavailable command gives
its reason, a feed drives the monitor to its outcome, execution state and scientific state are
separate, a Unicode subject id keeps the columns, a paste is one action, and the three plots
render with a cursor. `tests/intuitive.rs` holds the behaviours a user expects without reading
this page: the palette fills before it runs (Tab, digits, Enter), the cursor reaches a censored
point, is drawn in the accent and moves the strip (and back), Esc leaves the subject, the view
keys work from every panel and `v` skips unavailable views, the timeline is lanes, the help
overlay never splits an entry and scrolls, the observations carry the population prediction
(and say when they cannot), and the time window clips, counts and is moved by keys.

## Measurements and the compatibility matrix

The rows the headless tests cannot see are driven through tmux by
`crates/mantra-tui/tests/terminal.rs` (`just tui-terminal`; needs tmux): the workspace is launched
in a shell inside a detached tmux session, keys and a bracketed paste are sent to it, the window
is resized, a `simulate --progress-file` job is started in a second window and its feed opened,
the workspace is quit while the job runs and reopened after it ends, and after `q`, `Ctrl-C` and
a forced panic (`--panic-after N`, a hidden flag) the pane's `stty -a` must show `icanon` and
`echo` back on with the shell visible. The first run caught a double restore: the panic hook and
the guard's drop both left the alternate screen, and the second escape moved the cursor back
over the panic message; restoration now runs once. `validation/tui/README.md` renders the rows
from that run's report.

`just tui-stage0-measure` runs the workspace off-screen (`--headless 140x45 --script ...
--measure`) over three declared workloads and renders `validation/tui/README.md` from the
report: handle-plus-draw latency per action (p50, p99), redraws, idle ticks that drew nothing,
cells changed per redraw. An off-screen run has no terminal bytes; the cells changed are what a
diff-writing backend sends. The declared matrix is macOS Terminal.app, iTerm2, kitty and tmux
over ssh; tmux is the entry the harness drives, the others stay untried by any page, and Windows
is untried.
