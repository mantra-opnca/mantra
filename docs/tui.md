# The terminal workspace (`mantra ui`)

Issue #189: Stage 0 (the interaction and rendering prototype), Stage 1 (the results explorer),
Stage 2 (the monitor over detached local jobs), Stage 3 (the comparison workspace over a
project's runs, issue #290), and of Stage 5 the model view and editing a model file as a draft.
The interaction rules of the issue's 11 and 12 November comments are in "Selection, status and
the monitor's strip", "The comparison workspace" and "The diagnostic record". `mantra ui PATH...` execs the
`mantra-ui` executable (`crates/mantra-tui`) found at `MANTRA_UI`, beside the `mantra` binary, or
on `PATH`; `cargo build -p mantra-tui` makes it. It is a Rust executable, not part of the R
package: `mantra-tui` depends on the CLI library, never the reverse, and `command_spec()` marks
`ui` interactive so the R generator writes no `mantra_ui()`
(`the_cli_library_depends_on_no_terminal_ui_crate`,
`command_spec_marks_ui_interactive_and_hides_hidden_commands`).

The workspace reads artifacts and shows them. It changes nothing scientific, and it is not a
result: every number on screen is one the CLI wrote, with the record states, denominators and
names it carries. The one thing it writes besides a project's comparison, decision and figure
records is a model file, on an explicit `model save`, and the edits are the CLI's own.

## What it opens

Paths on the command line or `open PATH` in the palette, in any mix, nothing registered anywhere:

- a run bundle directory (`manifest.json`), verified on opening with `verify_run_bundle`; an
  invalid one is listed with its verification errors and still opens what reads;
- a model package followed by its events document, or a model package on its own (it opens on
  its listing; one that loads against the grammar opens whether or not it compiles);
- a source CSV followed by its binding profile (and, after that, a unit-definitions document
  where the profile names one): the data preview of "Data before a fit" below. A CSV on its own
  is listed invalid with what it needs, and nothing is inferred from its columns;
- a fit result, a simulation report or a diagnostics report written with `--output`; a fit
  result's own uncertainty report and diagnostics are read from it, so its parameter table has
  its relative standard errors and its residual and shrinkage views open;
- a stage result (`mantra.stage-result/v1alpha1`, a bundle's `stage-result.json` or a pipeline
  stage's file) or a pipeline result (`mantra.fit-pipeline-result/v1alpha1`), each on its result
  page ("Results by their own law" below);
- a predictive check's summary (`mantra vpc --output`, `mantra nca-check --output`: the VPC,
  categorical, state-occupancy, survival and derived-metric VPC summaries and the NCA check's)
  and a figure file (`mantra.plot-spec/v1alpha2`, what `mantra plot ... --output` wrote), each
  opened on its figure ("Diagnostic figures, checks and figure files" below);
- any other registered contract a command writes (`mantra document schemas` lists them with the
  role `output`: an identifiability, SIR, uncertainty, geometry, design, screening, tuning, QSP,
  causal-er or bioequivalence report), on a page of its own fields ("Report documents" below).
  An input (a request, a profile) or a record on its own, and a document whose version no
  contract registers, is listed invalid with the version;
- a progress stream (`.jsonl`) or a job directory (`request.json`), tailed live;
- a directory holding bundles or jobs one level down (a jobs root, `--jobs-root`);
- `--project DIR`, or `open DIR` on a directory holding a `project.json`, opens every run record
  of the project as the bundle `mantra project materialize` would write, read from the store's
  objects without writing it (a payload that is not present is a verification error by its
  state's word), listed by attempt id in attempt order as `project run`; and the project's
  `jobs/` where it holds a job. A store that does not open is listed invalid with the reason.
- `jobs [ROOT]` in the palette opens a root by the job contract's rule (`--jobs-root`,
  `MANTRA_JOBS_ROOT`, the project's `jobs/`, the user's state directory).

`open` reads its argument as a shell does: quotes and backslashes keep a space, an open quote is
refused (on Windows a backslash separates a path's names: it escapes only a space or a quote
outside quotes, and nothing inside them, #369), a path typed or pasted exactly as it is on disk (spaces and all) is one path, `~/` is
the home directory, and a path that does not exist is refused rather than listed. Wherever a
command's argument is a path (`open`, `bind`, `jobs`, `export`, `report PATH`, `model save|new`)
the paths it could be are listed under the palette after the command's own row: `Tab` completes
what is typed to what the matches share and says how many there are, the arrows move onto a
path, and `Enter` or `Tab` on one fills it in. A picked path is filled, never run.

Typed text that is no command's word lists the opened artifacts whose name or kind holds it,
each as `select NAME`; `select NAME|NUMBER` selects an artifact by its name, a part of it that
names only one, or its number in the run list. Choosing one selects it and runs nothing else.

A file an artifact was read from is looked at every two seconds (size and time, then content):
when it differs from what was read the run list marks the artifact `changed`, the header says
`changed on disk (r re-reads)` and the status line names the file once. What is shown stays what
was read until `refresh`; a file rewritten with the same bytes is not a change, and one that is
gone is. A project run's payloads are immutable objects and a feed is followed live, so neither
is watched; a model under a draft keeps the draft's own rule.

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
┌ RUNS ─ 1 of 1 ┐┌ <PLOT> ───────────────────────────┐┌ DETAILS ──── <name> ──┐
│ 001 <name>     ││ legend: ○ observed (12) △ censored│── General              │
│   ✓ completed  ││ 2 <braille canvas>                │name       ...          │
│   fit · <date> ││      50     100     150     200   │── Fit                  │
│                ││ x 0 … 288 h   y 0.0 … 3.0 mg/L    │objective  Laplace...   │
│                │└───────────────────────────────────┘│── Parameters           │
│                │┌ EVENTS ────────────── row 1 of 72 ┐│name estimate rse% unit │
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
- The **body** is three columns at 100 columns or more. The run list is as wide as its longest
  name and state line need, between 24 and 36 columns and never more than a quarter of the
  screen; the inspector is 28% of it, between 30 and 48 columns; the main column has the rest.
  Below 100 columns the body is one column showing the focused panel, under a strip that names
  the panels with the shown one in brackets (`  runs  [plot]  table   details`; `Tab` moves, a
  click on a word shows that panel). The main column is a plot over a strip: the event table,
  or on the monitor the progress records.
- The **run list** gives each run two or three lines: its number and name; under it the state's
  glyph and word, what the list counts against the run (`1 warn`, `2 failed`, `changed`) and
  its kind, opened by its comparison mark and role where it has one (`A ref`, `B shown`); and
  for a bundle the command that made it and when, on that line where it fits and on a third
  where it does not. A name longer than the list keeps both its ends
  (`import-2026…20000-0002`): runs made in a sweep differ at the end.
- The **header** names what is selected: its name, kind and execution state, the selected
  subject, the view (`run-… · bundle · completed · subject 4 · observations`); while a
  comparison is shown it names the pair instead. The view's word is always shown: a name or a
  pair too long for the line gives way first, its middle cut.
- The **footer** is the key hints and, at the right, the last status message. Every command,
  from the palette or a key, ends on it: a key that cannot act says why, in the command's own
  words, and never leaves the previous message standing (`App::dispatch`).
- **Panels** have single-line borders, an uppercase title at the top left, context at the top
  right, and the accent colour on the focused one. The title is shown whole first; the context
  keeps both its ends in the room that is left, or is left out. A table's context is the
  cursor's place (`row 4 of 72`), and a pane whose text overflows has a scrollbar.
- **Text that does not fit** breaks at a space, or after a separator (`/`, `_`, `-`, `.`, `:`)
  where there is none, so a path or an identifier is never cut inside a name; what follows a
  break is set in by two columns, and a value too long to sit beside its key moves under it
  whole. **Tables** size their columns from what they hold: a subject id is shown whole, numbers
  are set to the right under right-set headers, a column with nothing in it (an endpoint, where
  no record has one; an RSE, where no uncertainty report was read) is not drawn, and a name
  longer than its column keeps the end that tells it from its neighbours
  (`omega_va…[ETA_CL]`).

## Colour, glyphs, words

One accent (cyan) for focus and selection. Four state colours, each always beside a glyph and a
word: `✓ completed` (green), `△ partial` or `△ warning` (yellow), `✕ failed` or `✕ invalid`
(red), `↻ running` (blue). No background is painted; the terminal's own stays (`--theme dark`
and `light` are the same tokens, `none` no colour, `ascii` no colour and ASCII glyphs). With
`NO_COLOR` or `TERM=dumb` nothing is coloured and every state is still a glyph and a word; in a
locale without UTF-8 the glyphs are ASCII (`+ completed`, `! warning`, `x failed`, `~ running`,
`| dose`, `o observed`, `^ censored`, `x excluded`, `# missing`). The ASCII theme holds for the
whole frame: after everything is drawn, any other glyph that reached the screen through a
report's text, a figure's title or a cut (`…`, `·`, `—`, an arrow) is written as its one-column
stand-in (`~`, `.`, `-`, `>`), so the screen is 7-bit but for the box-drawing borders and the
signs that have no stand-in meaning the same (`±`, `≤`, `≥`, `σ`).

One legend everywhere, from `mantra_plot::SeriesRole`: `↑` dose, `○` observed, `△` censored,
`✕` excluded, `□` missing, `◇` aggregate, `↺` reset. The event table and every plot use the same
glyph for the same state, and the states are never merged.

## Plots

A plot is a `mantra.plot-spec/v1alpha2` figure (`crates/mantra-plot-spec`, built by
`crates/mantra-plot`; `docs/plotting.md`): data plus what it is, so the terminal renderer and the
SVG/PNG renderer of `mantra plot render` (issue #87) draw the same thing. The terminal renderer
(`views/plot.rs`) draws each panel's flat view (`Figure::flatten`: role-tagged series of points, a
ribbon as its two edges, a geometry the flat view cannot hold named in the notes) on a braille canvas and markers as their glyphs, labels
round tick values beside the y axis and on a row under the x axis where the panel has the room
(a step of 1, 2, 2.5 or 5 times a power of ten, with as many decimals as the step needs; on a
log axis the value a decade stands for; none on a fit trace, whose series are each scaled to
their own range, and on a comparison's estimates the parameter names in place of row numbers),
prints the axis
ranges and units under the canvas (notes that do not fit beside them take a row of their own;
a legend takes up to three rows, an entry never split, and one with more series than its rows
hold ends with `+N more`, issue #423),
keeps a cursor (`←`/`→`, `[`/`]`, `Home`/`End`) that walks every marker of every series in x
order (a censored or excluded point is a stop like an observed one; on a line plot, the first
series' points), draws the point under it in the accent over everything else, prints its exact
value and record in the inspector (with the `ipred` and `pred` at that record where a report
has them), and moves the strip's row to the record and back (a row selected in the strip moves
the cursor to its point). A **time window** (`window FROM TO|all`; in the plot `+`/`-` zoom
about the cursor, `<`/`>` pan by a quarter, `0` the whole range) applies to every plot against
time: markers outside are counted in a note, never drawn, the axis ends read `(window)`, and the
window is kept across a re-read and a change of view and dropped, by name, when another
artifact is selected. `labels` toggles display labels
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
  counted in a note. `curves trace` (issue #327) draws instead, for the selected subject, the
  run's output traces (`mantra fit --output-trace-request`, repeatable): the individual curve from
  a `conditional_modes` trace and the typical curve from a `typical_for_subject` trace, each named
  by its context, split at every dose, reset and occasion change; the figure is the one `mantra
  plot observations --curve-source trace` builds (`docs/plotting.md` section 2; the fitted-record
  points of `--record-predictions` are left to the command, so both curves keep their legend rows). Without a selected subject, or where
  the traces do not match the run, the observations are drawn alone and the note names why;
  `curves record` goes back;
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

## Selection, status and the monitor's strip

What the views show of an artifact is an identity, not a row number (issue #189, the 11 November
comment):

- `refresh` finds the selected artifact again by its path and name and keeps the subject, the
  replicate, the time window, the view and the strip's record (its subject and source row)
  where they still exist. What does not is said, with the fallback: `re-read 3 paths; subject 7
  is not in run-…: every subject shown`; an artifact that is gone, `… is no longer there: …
  selected`.
- Selecting another artifact keeps the subject and the replicate where it has them and the view
  where it supports it (a comparison or a project figure stays as it is); what it lacks is
  named on the status line, and the time window goes with the artifact it belonged to.
- A change of view keeps the record under the cursor where the new view has it.
- **The endpoint** (issue #423). A model of several endpoints is followed one endpoint at a time
  or all together (`endpoint NAME|next|prev|all`, `E` steps through each endpoint and then all;
  the header says `endpoint CONC` or `every endpoint`). Endpoints are named by their declared id
  and drawn with their declared unit, never by an index. The records table and the residuals
  keep every endpoint until one is chosen. The observation overlay never puts two units on one
  axis: with every endpoint selected, it draws all of them only where they declare one unit, and
  otherwise the first, saying so in a note. A record naming no endpoint, a dose or a covariate is
  kept under every selection. The selection is part of the diagnostic record.
- The monitor's record strip follows the tail until `↑` leaves the last record. It then holds
  the record reached, by its sequence number: records that arrive lengthen the list below and
  move nothing, the corner counts them (`held · 5 new · End follows`), and `End`, or walking
  down to the last record, follows again. A held record that leaves the feed's 2000-record
  window is let go by name.
- `?` opens on `This panel: <name>`: the keys that act in the focused panel and what each acts
  on now (the selected artifact, the subject, the candidate shown, what Enter would run).
- An empty workspace lists what works from there.

Scientific names stay scientific: the objective by its name (`LaplaceContinuous`,
`AdaptiveGaussHermiteContinuous (3 nodes per dimension)`), convergence as `converged`, `converged at the noise
floor` or `not converged` (never `yes`), an uncertainty report as `qualified` or `not qualified`
with its metric outcome, warnings as the CLI's own (boundary diagnostics, the conditional-Hessian
audit, compilation notices), failed subjects in their denominator (`8 evaluated, 0 failed of 8`).

## Results by their own law

The inspector names what a fit minimized by the name its own record gives it, and the value
beside it is of that function: a fit under a declared prior is `map(<objective>)` (#202) and a
penalized one `lasso(<objective>)` (#368), each with its two parts (the likelihood's value under
the likelihood's own name, then the prior's or the penalty's); a segmented fit is
`SegmentedIovMixtureLaplace`. A result in which no record names an objective reads `objective
not named by this result`: the workspace never supplies a default. The fit trace's title and the
agent's record carry the same name. Under the fit the inspector lists what the result recorded
and the workspace used to drop: the prior's factors with each `-log pi`, the penalty's groups
(in, or held out by the penalty), held parameters, the stopping rule, the gradient backend and
joint pass, a population search's stop, the saddle audit's outcome, the objective's terms at
their own levels, and why an uncertainty report is not applicable or diagnostics are
unavailable.

A stage result that is not a marginal fit has no fit view (the refusal every marginal-fit reader
gives is in the inspector) and opens on its **result page** (`plot result`, first in the `v`
ring), worded by its law:

| Stage | State shown | What the page holds |
| --- | --- | --- |
| first-order Gaussian | converged or not | value, iterations, whether its own Fisher uncertainty is in the result |
| iterative two-stage | converged or not | value, evaluator and surrogate, whether a latent seed is carried; "never a final estimate" |
| SAEM | stationary or not, never "converged" | the one evaluation at the last iterate (or that none was asked for), the stationarity test; "never the production estimator" |
| importance evaluation | evaluation qualified or not | value with its standard error and expected bias, draws with failed and zero-weight ones in the denominator, smallest ESS; "it moved no parameter" |
| importance EM | stationary or not | the same, for its final evaluation |
| variational | stationary or not | the bound and its standard error (or that a closing draw failed), the divergence; "a bound, never a marginal likelihood, and never ranked against one" |
| posterior sample | sample qualified or not | chains, divergences and failed transitions, each natural parameter's mean, SD, 5% and 95% quantiles, R-hat and bulk ESS, and every reason it is unqualified; the word "converged" does not appear |
| support distribution (NPAG) | grid converged or not | log-likelihood, the support points by weight, failed grid points, the certificate on the grid |

A pipeline's result (in a `fit-pipeline` bundle or as a file) lists every declared stage in
order with its objective and state, or `failed` or `not run` with the reason, the hand-over into
it, and the authoritative stage, or that there is none. `stage NAME|next|prev` shows one stage's
own page under the list. A pipeline bundle's fit views read the authoritative stage's fit and no
other's, and the inspector says so; a pipeline with a failed or unrun stage is `partial`. A
stage result marked for a comparison is named by its objective and listed indeterminate, never
ranked. An ended job whose bundle holds a stage result shows that stage's objective and state in
the monitor.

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

The selected run, the reference and the candidate shown are three things (the 12 November
comment), and every panel says which is which in the same words:

- the header reads `comparison · A reference <id> vs B candidate <id> (1 of 3) · <view>`;
- the run list writes the role beside each mark: `A ref`, `B shown` (the candidate the table
  and the inspector show), `C cand`;
- the strip's corner reads `B vs A: <id> (1 of 3) b/B`, and its difference columns `B−A`;
- the inspector, titled `COMPARISON · A vs B` while a comparison is shown, says `differences: B −
  A (the candidate less the reference)` and `selected run: <name>: <its role>`: the reference,
  the candidate shown, a compared candidate (with the command that shows it), a failed or
  indeterminate one with its reason, or not in this comparison.

Moving over the run list changes the selection and never the pair. The pair changes by `b` /
`B`, or by letter with `compare show LETTER` (a candidate that was not compared is refused with
its standing). `mark` on a run that is not a fit says at once that a comparison will list it
indeterminate. `compare with` is the two-run path: with the reference marked, it compares it
with the selected run. `compare open [LETTER]` selects one run of the pair on its own and leaves
the comparison standing; `C` (`compare`) then returns to it at the view, row and cursor it was
left on, without recomputing, for as long as the marks are the ones it was built from.
`compare clear` goes back to the run, view and panel the comparison was started from.

`compare save [NAME]` records the comparison into the project (`manifests/comparisons/`, named
in `refs.json` where a name is given) and `decide LETTER|ATTEMPT|indeterminate RATIONALE`
records a decision over it (the comparison first, where it was not recorded yet): a letter is a
mark, `A` the reference and `B`, `C`, ... the candidates in the order they were marked, and the
store refuses one that was not compared by name; both are the records the
CLI writes, through the same functions, and the inspector shows their ids. A decision made here
carries no exclusions or criteria; `mantra project decide` takes them. Both end on a status that
says what was written and where (`recorded dec:…: selected <attempt> over cmp:…, because:
<rationale>; in <project>/manifests/decisions`).

## Data before a fit

`bind SOURCE.csv PROFILE [UNIT-DEFINITIONS]` (or the same paths after `open`, or on the command
line) binds the source by its declared `mantra.data-binding` profile in memory, with the
function `mantra bind-data` calls, and shows what that command would write. Nothing is written.

- The run list has the binding as `bound` or `failed`. The details pane gives the source's,
  the profile's and the bound events' hashes, the source and canonical record counts, the
  records by state each under its own word (`observed`, `censored`, `missing`, `excluded`,
  `dose`, `series_event`, `covariate_value`), every unit rule (`as written`, or source unit,
  canonical unit and factor, `declared` where a unit definition backs it) with how many values
  it converted, and the declared covariates and series.
- The event table, the timeline and the observations are the ordinary views over the bound
  document. The record the strip is on is shown with its source row: the data row and the
  file's line, the header, the line as written, how many canonical records it became and each
  derivation the binding recorded for it.
- A binding that is refused is listed `failed` with the binding's own message (an unordered
  tie, an unmapped endpoint, state or event code, a censored record with no limit, a
  time-invariant covariate that differs within a subject, an undeclared level). It holds no
  events at all, the plot panel says so, and `refresh` re-binds after the source or the profile
  is fixed.
- `bind save EVENTS [REPORT]` writes the events and the report by running the CLI's own
  `bind-data` in process, so the bytes are that command's; it refuses a path where something is.
- A subject or a time window chosen in the workspace filters the display and says so; the
  fingerprint of the bound events does not move. For a project run the details pane names the
  analysis data instead: the view, what it selects from its source, the effective record and
  subject counts and digest, the revision and the analysis.

`tests/data_preview.rs` holds it against `bind-data`'s report and bytes over
`tests/fixtures/all_states.*` (five record states, two endpoints, a time-invariant covariate, a
series, a dose and observation tie with its order), with seven invalid declarations each
refused by name.

## An analysis request

`fit [--FLAG VALUE...]` (likewise `simulate`, `diagnostics`, `evaluate-population`) on a model
opened with its events, a bundle directory or a job of one of those commands starts a
**request** over the same model and events files and shows the request page. A data binding
first needs `bind save`, a model on its own its events; a project run's analysis is an attempt
in its project (`fit revision`, below).

`request COMMAND [INPUT...] [--FLAG VALUE...]` starts one for any other analysis: every top-level
command the command catalog (`mantra commands`, `mantra.command-spec/v1alpha1`) lists as taking a
model and its events first and writing `--bundle` or `--output`, which is what the job contract
asks of a command (`sir`, `uncertainty`, `vpc`, `nca-check`, `fit-pipeline`, `identifiability`,
`explore`, `information`, `screen-models`, `screen-covariates`, `search-covariates` and the rest;
the workspace keeps no list of its own). The result goes to `--bundle` where the command writes
one, else to `--output` as a `.json` file. The words before the first option are the command's
further positionals (a request document), each a file that is there, and never more than it
declares. A command that requires `--fit-result` reads the selected bundle's fit result or the
selected fit output, said on the status line and shown on the page as an option set and required;
`--fit-result PATH` names another. What a command still requires is named from the catalog on the
status line and under `NEEDS` on the page, with the document kinds it reads, and the parser's own
refusal is shown whole; nothing is submitted until the dry run is ready. A command that is no such analysis, or no command,
is refused by name. A project attempt stays one of the four commands `project submit` runs.

- The page is `mantra job submit --dry-run` run in process: the status (`ready` or `refused`
  with the refusals in the command's words), the command line, the inputs by digest and
  identity, for a fit the objective by its own name, the optimizer, the latent structure, the
  iteration budget (called a budget, never progress), what is held, the prior, the uncertainty
  step and the stopping policy, then the result path, the expected artifact, the jobs root, the
  runtime policy (said to be neither the model nor the request's science), the options set in
  this request and every other option at its default.
- `set --FLAG [VALUE...]` and `unset --FLAG` change the request and preview it again; they
  never touch the model or the data. `set --bundle PATH` (or `--output`) names the result; the
  default is chosen by the workspace beside the jobs root and says so. A status flag is the
  supervisor's and is refused.
- `submit` is one action, refused while the preview is refused (no job directory is made) or
  while the model has unsaved draft edits (the job would read the file as saved). It runs
  `mantra job submit` in process, says the job id and opens the job on its monitor. The same
  request is submitted once: `submit` again is refused naming the job, and `submit again` is a
  new attempt, with the next free result path where the workspace chose it and refused where
  the user set it. If the submission's acknowledgement fails after the job was written (the
  supervisor could not be started, say), the jobs root is searched for a job holding this exact
  request and that job is reported as the attempt; nothing is submitted a second time.
- The supervisor is the `mantra` beside `mantra-ui` (or `MANTRA_CLI`, or `PATH`).
- `submit --profile PATH` runs the request at the site an execution profile describes
  (`docs/remote-execution.md`). The monitor's inspector then has a section for the site: the
  site, the profile, the submission (`acknowledged`, `uncertain`, `refused`), the manager's id,
  what the site last said (normalized, with the manager's own words) and when. `sync` brings the
  job up to date and `retrieve` copies its ended result back, verified, and opens it; `c` cancels
  at the site too. A site is reached only by those commands, never on a tick.

`tests/request.rs` holds the result of a request submitted from the workspace equal to the same
command run by the CLI (the estimates, the configuration and the runtime policy, byte for byte).

## The model view and a draft (Stage 5)

`M` (`model`, `model listing`, `model map`; on the `v` ring) shows the model package of the
selected artifact, a model file's, a pair's, or the one a bundle or a project run recorded, as
scrollable text in the main column:

- **listing**: `mantra model show`'s text, from `mantra_authoring::render::render`;
- **map** (issue #223, `docs/model-map.md`): the N2 matrix of the compiled plan, read row source
  -> column target, with its node list, relation ledger and "not drawn" list, from
  `model_map::project` and `model_map::render` at the panel's own width (tiles of whole columns
  where the matrix is wider, the coordinate list where one column does not fit; issue #334) and in
  the theme's charset. A model that does not compile has no
  map: the panel and the status line give the projection's refusal and point at the listing.

`model status` and `model review` (issue #336) run the CLI's own leaves on the draft where
there is one (the file otherwise) and show what they print on the output page, as text unless
`--format json` is asked for: what the draft still lacks with the commands that add it, and what
the model means (how each effect enters, each variance with its standard deviation, each residual
scale, each covariate it reads). `model explain TOPIC [KIND]` prints what a component, likelihood,
expression node or operation takes. None of them is an edit.

Any other word after `model` is a `mantra model` leaf with the CLI's own arguments, the model
path left out: `model set-parameter CL --value 5`, `model set-expression CL_i --expression "CL *
(WT / 70) ^ 0.75 * exp(ETA_CL)"`, `model add-effect …`, `model rename --class parameter Ka KA`,
`model apply --op …`. It edits a **draft**, never the file:

- The leaf is run by the CLI's own command, in process, on a working copy of the draft
  (`crates/mantra-tui/src/draft.rs`), so the operations, the structural diff, whether the result
  compiles and its semantic hash are the report `mantra model` prints, by construction.
  `--dry-run` reports and changes nothing; `--output` is refused (`model save PATH`).
- After each edit the **draft page** shows every edit as typed with its operations, whether the
  draft compiles (one that does not is named in progress, with the compiler's reason), its
  semantic hash beside the file's, and the diff against the file as read. The listing and the
  map show the draft; the plots and the details pane stay the file's and say so.
- A refused edit changes nothing, and one that names a column of an expression puts the
  palette's cursor on that column of the text still in the input.
- `model undo` takes the last edit back, `model revert` all of them, `model draft` returns to
  the page, `model check` reports on the draft.
- `model save` writes the file atomically and is refused, by name, when the file is no longer
  what was read (`model reload` takes the file's and drops the draft; `refresh` says so too).
  `model save PATH` writes the draft to a path where nothing is and keeps the draft.
- `model new PATH [--template T] [--id ID]` writes a new package and opens it; `model kinds` and
  `model templates` show what the CLI prints.

A bundle's or a project run's model is a record and is not edited. A project run's model is
revised instead:

- `model revise` on a project run starts a draft of the run's revision, read from the store; the
  run and the store are not touched. Edits are the same `mantra model` leaves, `undo`, `revert`
  and the draft page; `model save` is refused (a revision is recorded, never saved over a file;
  `model save PATH` writes a new file).
- `model commit [--note TEXT] [--name NAME]` records the draft's operations, in order, with
  `mantra_project::transform_model`, the function `mantra project transform` calls: a
  `transformed_from` revision under the compile gate, with the operations and the structural
  diff, named in `refs.json` where `--name` is given. A draft that does not compile, or has no
  edit, is refused and nothing is recorded.
- `fit revision` (or `simulate revision`, ...) then prepares a request for an attempt of the
  committed revision on the view of the run it was revised from; with nothing committed, of the
  selected run's own revision; `fit revision REVISION VIEW` names both (ids or ref names). The
  request's inputs are the store's own objects, the paths `project submit` gives the command,
  so the preview is what the attempt runs. Its result is a run record, so `set --bundle` is
  refused; `submit` writes a step with `project new-step` and submits it with `project submit
  --step`, the step's receipt being the acknowledgement (a lost one is read back from the step,
  never submitted again). A project job reads ended only once its attempt is recorded: the
  supervisor writes the exit record before it registers the attempt, so the read that finds the
  exit record registers it first where it is missing (`project record-attempt --job` in process;
  `docs/project-contract.md` section 10), as does opening a project whose job ended unregistered.
  An attempt that could not be recorded is named on the status line and in the monitor's
  `attempt` row, never shown as a run that compares (issue #358).
- From a comparison, `compare revise LETTER` opens that run and starts the draft of its
  revision; `C` still returns to the comparison.

`project LEAF ARGS...` runs a `mantra project` leaf with the CLI's own arguments (`init`,
`add-model`, `add-data`, `add-view`, `ls`, `show`, `lineage`, ...) and shows what it printed; a
project it names with `--project` is the one `fit revision` and `jobs` use. `submit`, `tune`
and `run-pipeline` are refused there: a submission is a request, previewed first.
`tests/workflow.rs` types the continuous path into the palette from nothing: a model from the
`one_compartment_oral` template, `tests/fixtures/workflow.csv` bound by its profile and saved,
a project with the model and the data, a fit of the base revision, a revision of the fitted
run's model committed (its bytes, operations and diff equal to `mantra project transform`'s for
the same operation), a fit of that revision, the two attempts compared and a decision recorded,
and `compare revise B`.

## An optional agent (Stage 6)

A coding agent can sit behind the palette. None is configured by default, and without one the
workspace is the same workspace (`@` and `ask` say no agent is configured and how to start one).
`--agent CMD` (or `MANTRA_UI_AGENT`) names a command; `@TEXT` (or `ask TEXT`) starts it with a
`mantra.ui-agent-request/v1alpha2` on its standard input (issue #335; `docs/agents.md` is the guide
for an agent's author, `schemas/ui-agent-request.schema.json` the contract):

- the question, and the session's id (the same for every question of one run);
- the rules it answers by;
- every workspace command with whether it can run now and why not;
- the session's earlier questions, oldest first (at most eight, each text cut at 1000
  characters), with what became of each proposal;
- what each opened artifact's own records report (`reported`): a fit's declared objective, its
  own convergence flag, its failed subjects, its conditional-Hessian audit and its uncertainty's
  qualification, read and never derived, so an agent need not take a `completed` run for a
  converged fit;
- the screen's diagnostic record in its redacted form, with no directory, subject id or typed
  text.

The request and the answer pass through files, never a thread, and the tick loop polls the
agent: the workspace stays live while it thinks, `Esc` stops it, and past 300 s it is stopped.
The agent runs in its own process group, and stopping it (or leaving the workspace while it
runs) stops every process it started. A `--script` waits for an answer with `wait-agent` (or
`wait-agent:SECONDS`; issue #430), so a headless run can `accept` a proposal once it is in; past
its limit the wait says so and the agent is still being asked. A refused command, an accepted
proposal's included, stays in the palette for the user to correct; a script that goes on after
one types `esc` before its next `type:`.

It answers with `mantra.ui-agent-response/v1alpha1`: a message and proposed palette commands,
each with its argument and rationale. The answer opens the **agent page**, the review:

- Each proposal shows whether it can run now.
- A proposal that writes or starts something says so (`it submits a job`, `it records a decision
  in the project`).
- A proposal that is not a workspace command, or is `ask`, `accept`, `reject` or `quit`, is
  refused and never runs.

In a panel `@` opens the palette with `@` typed, and with an agent configured the empty palette
says so. A click on a proposal fills `accept N` in the palette and runs nothing.

Nothing runs until `accept N`. An accepted proposal runs once, through the same dispatch as a
typed command, journaled with the source `agent`, so `report` names what the agent's
commands did. `reject N|all` sets proposals aside. The agent never reaches a file, a job or a
model except through the commands the user accepts.

The agents themselves live in the `mantra-agents` hub, the `agents/` submodule (issue #335): six
specialists and an orchestrator, each speaking this contract (`just check-agents` runs the hub's
offline tests against this tree's binaries and schemas). `tests/agent.rs` holds the contract with
a deterministic stand-in agent (`tests/fixtures/fake-agent`), each request and answer validated
against the published schemas, and `just on-demand tui-agent` records one real session through
the hub's `navigator` in `validation/tui/reports/agent_session.json`.

## The diagnostic record

`report` shows, and `report PATH` writes, a record of the screen to hand to someone else: the
workspace version, the terminal's size and theme, the focus and view, every opened artifact by
kind, name, state and identity (bundle id, model semantic hash, attempt), the selection, the
marks and the comparison's pair with every candidate's standing and the verdicts, the status
line, the latest refusal, and every command run with where it came from (`palette` or `key`)
and how it ended. The overlay shows exactly the text that is written; `y` sends it to the
clipboard where the terminal accepts OSC 52, `f` toggles the full form.

By default the record holds no directory (a path is its file name), no subject id and no typed
text, and no record value in either form. `report --full` adds paths, subject ids and a
`script`: the actions since the workspace opened, as `mantra-ui --headless --script` takes
them, which replay to the same focus, view, pair and status
(`the_full_record_replays_to_the_same_focus_view_pair_and_status`). Where they cannot be written
as a script (typed text holding a comma, more than 2000 actions) the record says why. It is the
workspace's own record (`mantra.ui-diagnostic/v1alpha1`, `crates/mantra-tui/src/diagnostic.rs`),
typed in the CLI library's `ui_contract` so that `mantra schema` publishes it
(`schemas/ui-diagnostic.schema.json`, issue #335); the CLI library cannot depend on this crate.

## Project figures (issue #87)

A project's figures (`docs/plotting.md` section 6) open in the plot panel, from the project of the
selected run or `--project`. `plotset NAME` steps through a plotset's plots in its order, each shown as
its current figure (`figure next|prev`, the status line naming the plot, its place, the figure's short
id, its lifecycle state and title); a plot not drawn yet says so. `plotset NAME render` draws the plotset
first through the same function `mantra project render-plotset` runs, recording the figures that
changed, and reports how many were written, unchanged and failed. `figure ID` opens one figure by ref,
id or the short id its footer prints. The panel draws the figure's recorded specification, so the cursor
and inspector read its own values, and `export PATH` writes the shown figure's export (`.svg`, `.png`,
or `.html` for a figure with a 3-D scene whose plotset records the page), its bytes verified against the
manifest. The terminal does not draw a 3-D scene: its panel says so, and the export is how to see one. The figure view is on the `v` ring once a figure is
shown.

## Diagnostic figures, checks and figure files

Where an artifact holds a diagnostics report, five more of `mantra plot`'s figures join the views,
each built by the command's own builder with its defaults: `plot gof` (observations against a
prediction, `mantra plot gof`; `plot gof pred|ipred|cpred` picks the prediction, IPRED first, and
EPRED is refused here because it is read from a simulation of the fitted model), `plot histogram`
and `plot qq` (`plot residual-histogram`, `plot residual-qq`, of the residual `x` or `residual KIND`
chose), `plot random-effects` and `plot random-effects-qq` (`mantra plot random-effects`: the
subject-level estimates over the prior's density, and their quantiles). They sit on the `v` ring
after the residuals. A view its builder refuses (a discrete endpoint's goodness of fit, a model with
no random effect) is unavailable with the builder's reason.

A figure of several panels (an effect, a stratum, a metric each) is drawn one panel at a time. The
title starts with the panel's place (`2/3 · ...`) and names it; `panel next|prev|N`, or `}` and `{`
from a panel, step through them. Another view or artifact starts at the first panel.

A predictive check's summary opens on the figure its plot command draws by default (`mantra plot
vpc`, `mantra plot nca-check`), with the main column to itself: it has no records for a strip. Its
other figures are listed by name on its page and chosen with `check NAME|next|prev`: a VPC's
`percentiles` and, where it has censored records, `censored-fraction`; a derived-metric VPC's
views; an NCA check's requested statistics and `percentiles`. A figure the builder does not draw
for the summary is listed with its reason and refused by `check`. `plot result` is the check's
page: what the document says of itself (schema, endpoint, replicates, the request's and the
events' digests), each stratum with its bins, records, censored records and the records with no
simulated value, the figures, and the document's own notes. These are the document's counts; the
workspace recomputes none.

A figure file opens as its figure, read by the reader `mantra plot render` uses, so a version or an
extension the renderer does not know is that reader's refusal and the file is listed invalid.

`export PATH` away from a project figure writes the figure the plot shows, whole (every panel), by
running `mantra plot render` in process with its defaults: the builder's figure is handed to the
command and the workspace draws nothing itself. A figure file is rendered from the file. A page
(model, result, request) shows no figure and says so.

## Report documents

A JSON document that states the version of a registered contract of role `output` and has no
reader of its own above opens under the catalog's name for it (`identifiability report`), on its result page. The
page is the document's own fields and nothing computed from them: the schema and the contract's
key and role; then `status`, `state`, `outcome`, `verdict`, `kind`, `mode`, the objective's or
law's name, `converged`, `qualified`, `total`, `failed` and `failures` where it has them; then
every other field in the document's order. An object's fields are listed under its name
(`denominators: points failed 0`), so a report's counts of what failed or was left out sit beside
what succeeded, an empty list of failures included. A list of records (a report's parameters,
candidates, experiments, at the top level or one object down) is a table of the records' scalar
fields, a naming field first, numbers to the right, at most six columns and forty rows: the title
gives the list's own count, and the records past the rows shown and the fields not shown (nested,
or past the sixth column) are named under it. Lists of strings (`notes`, `warnings`) are quoted
under their field's name.

Where a `mantra plot` command draws the report from its file alone with its defaults, the figures
are listed and `check NAME` shows one: `forest`, `correlation` and `spectrum` of a parameter
uncertainty report, `spectrum` of a geometry report. Each is that command run in process on the
file; a refusal is listed in its words. A plot that needs an option or a sibling file (an
exploration report's point table, a sensitivity report's view) is the CLI's to run, and its
figure file opens here. A report with no such command says so on `plot document`.

## Paging, search, the mouse and the palette's line

`PgUp` and `PgDn` move one page of the focused panel, a page being the rows that panel shows less
one kept for context; `Home`/`End` and `g`/`G` are the first and the last row or line, in every
list, table, text page and overlay (in the palette `g` is a letter). A table's corner says `row N
of M`, and a pane whose text overflows carries a scrollbar on its right border.

`/` searches the focused panel. In a table (events, simulated or residual records, the
comparison's rows) it moves the cursor between the rows whose text holds what is typed; in a
text pane (the details, a model, request or result page, the help) it scrolls between the lines
that match and marks them, the current one reversed. The search is typed in the palette's box,
which says `match N of M`; `Enter` or `↓` is the next match, `↑` the previous, `Esc` closes the
search and leaves the panel where it is, and `Tab` closes it and moves on. Every other key is
text while it is open. In the runs `/` is the run filter (`search TEXT`), as before; the
monitor's progress records have no text search and say so. A search moves a cursor or a scroll
offset and filters nothing: no row leaves a table.

The mouse is on by default (`--no-mouse` starts without it; `mouse on|off`, or `mouse` to
toggle). A click focuses the panel under it and selects what it is on: a run in the list (the
`select` command, journaled with the source `mouse`), a table row, the plot marker whose x is
nearest the column clicked, a palette suggestion (filled, never run) or a footer key hint (what
its key does). The wheel scrolls what is under the pointer without moving the focus. A click
outside the help or the diagnostic record closes it. While the workspace has the mouse the
terminal's own text selection needs the terminal's modifier (often `Shift`; `Option` in macOS
Terminal and iTerm2); `mouse off` gives it back. Mouse reporting is switched off on every exit,
a panic included. A `--script` writes a click as `click:COLxROW` and the wheel as
`wheel-up:COLxROW` and `wheel-down:COLxROW`.

In the palette, `↑` with nothing typed recalls the commands run before, older each press, and
`↓` comes back to the empty line (a command run twice in a row is one entry); `Ctrl+A` and
`Ctrl+E` are the line's start and end, `Ctrl+U` deletes to the start, `Ctrl+W` deletes the word
before the cursor, and `Ctrl` or `Alt` with `←` `→` (or `Alt+B`, `Alt+F`) move by word. A line
longer than the box shows the part around the cursor.

## Keys and commands

`Tab`/`Shift+Tab` cycle palette → runs → plot → events → details (in the palette, `Tab` first
fills the highlighted command while there is one to fill); `Esc` returns to every subject while
one is selected, else to the palette without clearing it (in the palette, `Esc` clears, then
leaves). `↑↓`/`j k` move in a list, `Enter` selects (a run's details, a record's subject),
`←→` move the plot cursor, `+`/`-`/`<`/`>`/`0` the time window (plot panel). From any panel:
`n`/`p` the subject, `N`/`P` the replicate, `E` the endpoint, `v`/`V` the next/previous view the artifact
supports, `o`/`t`/`f`/`s`/`e` a view by name (observations, timeline, fit, simulation,
residuals), `x` the next residual kind and `a` its axis, `l` the log axis (a plot that declares
one, the spectrum, starts on it), `c` cancels and `d` detaches the selected job, `m` marks the
selected project run, `C` compares the marked ones and `b` / `B` move the comparison's table to
the next / previous compared candidate, `}` / `{` the next / previous panel of a figure of several, `/` opens a run search, `r` re-reads,
`?` help (one entry per line, `↑↓` scroll it), `q` or `Ctrl+C` quit (a running job is not
touched), `M` the model's listing, then its map (arrows scroll it). The commands are `open`, `refresh`, `bind SOURCE.csv PROFILE [UNIT-DEFINITIONS]|save EVENTS
[REPORT]`, `select NAME|NUMBER`, `fit|simulate|diagnostics|evaluate-population [--FLAG VALUE...]`,
`request [COMMAND [INPUT...] [--FLAG VALUE...]]`, `set --FLAG [VALUE...]`, `unset --FLAG`, `submit [again] [--profile PATH]`, `sync`,
`retrieve`, `project LEAF ARGS...`, `@TEXT` or `ask TEXT`, `accept N`, `reject N|all`, `agent`,
`runs`, `events`, `plot observations|timeline|fit|
simulation|residuals|gof [pred|ipred|cpred]|histogram|qq|shrinkage|random-effects|random-effects-qq|result|document|next|prev`, `panel next|prev|N`, `check NAME|next|prev`, `stage NAME|next|prev`, `mouse [on|off]`, `details`, `monitor`, `subject ID|next|prev|all`,
`endpoint NAME|next|prev|all`, `replicate N|next|prev|all`, `residual KIND [time|prediction]`, `curves record|trace`, `log`, `labels`,
`window FROM TO|all`,
`jobs [ROOT]`, `result`, `cancel`, `detach`, `mark [clear]`, `compare [with|estimates|spectrum|subjects|
next|prev|show LETTER|open LETTER|revise LETTER|save [NAME]|clear]`, `decide A|B|ATTEMPT|indeterminate
RATIONALE`, `model [listing|map|draft|LEAF ARGS...|undo|revert|save [PATH]|reload|check|new
PATH|kinds|templates|revise|commit [--note T] [--name N]]`, `plotset NAME [render]`, `figure ID|next|prev`,
`export PATH`, `report [--full] [PATH]`, `search TEXT`, `help`, `quit`
(`crates/mantra-tui/src/command.rs`; `tests/docs_commands.rs` holds this list to it). A paste is one
action.

## Implementation

`ratatui 0.30` and `crossterm 0.29`, `nucleo-matcher 0.3` for the palette. No runtime, no
thread: the main loop polls input with a 50 ms timeout, ticks the feeds, and draws only when the
state changed (`App::dirty`), so an idle workspace redraws nothing. The terminal is put back on
drop and from the panic hook first. `ratatui-image` is evaluated as the transport for rendered
figures and is not wired: the rasterizer exists since issue #87 (`mantra plot render`), and the
portable views are the ones the workspace must stand on.

Modules: `app` (state and actions), `command` (registry, palette, the argument reader and path
completion), `open` (what is opened, through `mantra-api` only; a project's runs through the
store), `draft` (a model being edited), `diagnostic` (the record of the screen),
`views/{runs,events,records,plot,details,monitor,compare,model}`, `theme`, `layout`, `keys`,
`measure`. `tests/consistency.rs` holds the selection and status rules, `tests/model_view.rs`
the listing and the map against `mantra-authoring`'s own text, `tests/comparison_roles.rs` the
pair, `tests/diagnostic.rs` the record, its privacy and its replay, and `tests/authoring.rs` the
draft: the committed authoring study's commands for `fixtures/one_compartment_oral.model.json`
typed into the palette from `model new` reach the committed semantic hash and the fixture's
listing, an edit's report and bytes are the CLI's for the same leaf, and a save is refused over
a file changed under the draft. `tests/compare.rs` drives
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

The rows the headless tests cannot see are driven in real terminals by
`crates/mantra-tui/tests/terminal.rs` (`just tui-terminal`): tmux, kitty (remote control),
iTerm2 and Terminal.app (AppleScript, each window addressed by its own id or title, never the
current one), and tmux whose shell is an `ssh -t` into the remote-execution site's Linux
container (`validation/scripts/tui_terminal_matrix.py` starts it). Every row starts at the shell
and opens its own workspace: the workspace is launched, keys and a bracketed paste are sent to
it, the window is resized, a small single-thread `fit --progress-file` job is started beside it
and its feed opened, the workspace is quit while the job runs and reopened after it ends, and
after `q`, `Ctrl-C` and a forced panic (`--panic-after N`, a hidden flag) the shell's `stty -a`
must show `icanon` and `echo` back on with the shell visible. A row a terminal cannot be driven
through (Terminal.app's scripting cannot paste without the Accessibility permission) is recorded
as `not driven`, never as a pass. The harness ends every terminal process it started and
removes its scratch directory. The first run caught a double restore: the panic hook and the
guard's drop both left the alternate screen, and the second escape moved the cursor back over
the panic message; restoration now runs once. `validation/tui/README.md` renders the rows from
the latest run's report.

`just tui-stage0-measure` runs the workspace off-screen (`--headless 140x45 --script ...
--measure`) over three declared workloads and renders `validation/tui/README.md` from the
report: handle-plus-draw latency per action (p50, p99), redraws, idle ticks that drew nothing,
cells changed per redraw. An off-screen run has no terminal bytes; the cells changed are what a
diff-writing backend sends. The declared matrix is macOS Terminal.app, iTerm2, kitty, tmux and
tmux over ssh, all driven by the harness above; Windows is untried.
