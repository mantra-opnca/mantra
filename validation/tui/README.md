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

## Interactive checks

Tried by hand in a terminal after the measurements (`docs/tui.md` lists the keys):

| Check | Terminals | Outcome |
|---|---|---|
| Open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details` | pending | pending |
| Tab through the panels; resize to 40 columns and back | pending | pending |
| Paste into the palette | pending | pending |
| Tail a live `fit --progress-file` | pending | pending |
| Ctrl-C and a forced panic leave the terminal restored | pending | pending |

The declared matrix is macOS Terminal.app, iTerm2, kitty and tmux over ssh; Linux terminals are
expected to behave the same and Windows is untried. A row stays `pending` until it was tried in
the terminal named.

## Screenshots (text, off-screen, no colour)

- [`assets/results-explorer.txt`](assets/results-explorer.txt): the golden bundle with subject
  `simple-01` selected, observations and the individual prediction, the cursor's record in the
  inspector.
- [`assets/fit-trace.txt`](assets/fit-trace.txt): objective and gradient norm per iteration,
  each on its own printed scale, the cursor three iterations in.
- [`assets/event-timeline.txt`](assets/event-timeline.txt): every record as a marker on the time
  axis, one series per state.
- [`assets/narrow-ascii.txt`](assets/narrow-ascii.txt): 60×20, one column, ASCII glyphs.
- [`assets/live-monitor.txt`](assets/live-monitor.txt): the monitor over the progress stream of
  the measured fit, written by `just tui-stage0-measure`: the phase stepper, the trace, the
  progress records, execution state beside scientific state.
