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

The rows the headless tests cannot see, run in a real pseudo-terminal under tmux's emulator: raw
mode and the alternate screen on entry and exit, a resize delivered as `SIGWINCH`, a bracketed
paste, a live fit feed that keeps running after the workspace quits, and the terminal after `q`,
`Ctrl-C` and a forced panic (`mantra-ui --panic-after N` exercises the panic hook). tmux is the
one entry of the declared matrix (macOS Terminal.app, iTerm2, kitty, tmux over ssh) that can be
driven from a test; the others, and Windows, stay untried by this page.

<!-- terminal:start -->
Driven through tmux by `crates/mantra-tui/tests/terminal.rs` (`just tui-terminal`); revision `357946ed54de`. Rendered from [`reports/terminal_rows.json`](reports/terminal_rows.json) by `validation/scripts/render_tui.py`.

| Check | Terminal | Outcome |
|---|---|---|
| open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: palette, subject, fit trace and details reached |
| Tab through the panels; resize to 60 columns and back | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: one column at 60x20 (20 rows), three at 140x45 |
| paste into the palette | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: one paste, one command |
| tail a live `simulate --progress-file`; quitting the workspace leaves the job running | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: running with its simulated-subject count, still running after the workspace quit, completed when reopened |
| `q`, Ctrl-C and a forced panic leave the terminal restored | tmux 3.8 with TERM=xterm-256color, 140x45 | ✓ pass: icanon and echo back on, the shell visible, after each |
<!-- terminal:end -->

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
./target/release/mantra-ui --headless 140x45 --theme none --project validation/project/fixtures/store \
  --script "tab,char:m,down,char:m,down,char:m,down,char:m,char:C,tab,tab" --dump > validation/tui/assets/compare.txt

# assets/results-explorer.txt: the golden bundle, subject simple-01, the observations
# (event-timeline.txt ends in char:t; observations-window.txt adds
#  ",palette,type:window 0 4,enter,tab,tab"; fit-trace.txt is "tab,char:f,right,right,right";
#  help.txt "tab,char:?";
#  palette-fill.txt "char:p,char:l")
./target/release/mantra-ui --headless 140x45 --theme none validation/run-bundle/golden_bundle \
  --script "type:subject simple-01,enter,tab,tab,char:o" --dump

# assets/model-map.txt: a model file on its own, its map
./target/release/mantra-ui --headless 140x45 --theme none fixtures/parent_metabolite_enterohepatic.model.json \
  --script "type:model map,enter" --dump

# assets/model-draft.txt: two edits of a copy of a fixture, on the draft page (nothing is written)
cp fixtures/one_compartment_oral.model.json /tmp/oral.model.json
./target/release/mantra-ui --headless 140x45 --theme none /tmp/oral.model.json \
  --script "type:model set-parameter CL --value 5,enter,palette,type:model add-parameter WT_EXP 0.75 --unit 1 --domain real,enter" --dump

# assets/diagnostic-record.txt: a refused key under a comparison, then `report`
./target/release/mantra-ui --headless 140x45 --theme none --project validation/project/fixtures/store \
  --script "tab,char:m,down,down,down,char:m,char:C,char:N,palette,type:report,enter" --dump

# assets/narrow-ascii.txt: 60x20, one column, ASCII glyphs
./target/release/mantra-ui --headless 60x20 --theme ascii validation/run-bundle/golden_bundle --dump
```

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
- [`assets/live-monitor.txt`](assets/live-monitor.txt): the monitor over the progress stream of
  the measured fit, written by `just tui-stage0-measure`: the phase stepper, the trace, the
  progress records, execution state beside scientific state.
