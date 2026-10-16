# What live status costs, and that it changes no result (issue #76)

The CLI can say what a long command is doing while it runs (`docs/cli-output.md`). Status is
presentation of one process. It must change no result, and it must not slow a run in a way anyone
would notice.

This page measures both on three representative long commands, with the release binary.

## How status stays off the computation's path

Library code reports at semantic commit points through `mantra_exec::progress`, a task context:
- a finalized optimizer iteration, with the values its trace stores;
- the tasks of an outer axis, counted by `map_outer` itself;
- the few serial or flattened loops that are a command's long part: Monte Carlo replicates,
  uncertainty draws, simulated subjects.

With no observer installed, each commit point is one thread-local lookup made outside any loop.
With one installed, a worker's report is one of:
- a few atomic stores;
- a replaced latest iteration under a `try_lock`;
- a `try_send` into a small bounded queue.

It never formats, locks a stream or waits. One reporter thread renders, at most once per interval.

## What is measured

Each workload runs in four modes:

| Mode | Flags | What it exercises |
|---|---|---|
| `off` | `--progress off` | No observer: the baseline |
| `auto` | none, with stdout and stderr captured | The default under automation: the resolver finds no terminal, so status is off |
| `file` | `--progress on --progress-format jsonl --progress-file F -v --progress-interval 250ms` | The most status the CLI gives, as JSON lines in a file |
| `stderr` | `--progress on --progress-destination stderr -v --progress-interval 250ms` | The same, as human text into a captured pipe |

The workloads:
- a 300-subject, 56,401-record population fit (`validation/large_scale`), at most ten outer
  iterations, four threads;
- the same study simulated 200 times, four threads;
- a Monte Carlo expected Fisher information over 2,000 simulated replicates.

Each workload runs once unrecorded, then the repeats. In each repeat the four modes run in a
rotating order, so drift of the machine falls on every mode alike. Every run's result file is
hashed.

## Results

<!-- summary:start -->
|  |  |
|---|---|
| Workloads whose result is the same bytes in every run of every mode | 3 / 3 |
| Runs | 84 (7 per mode and workload, modes interleaved) |
| Largest departure of a mode's median wall time from `off` | 3.4% |
| Longest status line written | 356 bytes |
| Machine | Darwin arm64 |
| MANTRA revision | `fb812ed2a330cd144cbb008deb8e2723eaf6a122` |
<!-- summary:end -->

<!-- workloads:start -->
| Workload | Result identical | `off` | `auto` | `file` | `stderr` | Status lines (`file`) |
|---|---|---:|---:|---:|---:|---:|
| fit (300 subjects, 56,401 records, 10 iterations) | yes | 2.083 s (1.000x; 2.058-2.177) | 2.112 s (1.014x; 2.081-2.189) | 2.128 s (1.022x; 2.052-2.192) | 2.127 s (1.021x; 2.073-2.181) | 15 |
| simulate (300 subjects x 200 replicates) | yes | 0.565 s (1.000x; 0.430-0.590) | 0.574 s (1.016x; 0.491-0.590) | 0.584 s (1.034x; 0.537-0.671) | 0.567 s (1.002x; 0.554-0.598) | 10 |
| information (Monte Carlo expected FIM, 2,000 replicates) | yes | 2.302 s (1.000x; 2.276-2.319) | 2.299 s (0.998x; 2.279-2.307) | 2.302 s (1.000x; 2.287-2.431) | 2.290 s (0.994x; 2.273-2.362) | 17 |
<!-- workloads:end -->

Each cell is the median wall time, its ratio to the `off` median, and the range over the repeats.

![Every run's wall time, relative to the median with status off](assets/cli-progress.svg)

## What this shows

- **No result moved.** In every workload, every run of every mode wrote the same result bytes.
  That includes the two modes that render verbose status four times a second.
- **The default under automation is silent.** With both streams captured and no status flag,
  nothing at all reached stdout or stderr. The same held with `--progress off`.
- **Volume is bounded by time, not by data.** A run emits at most one snapshot per 250 ms
  interval, whether it fits 300 subjects or simulates 60,000 subject-replicates. The rest is the
  command's fixed phase graph.
- **The cost.** The tables give each mode's wall time as measured, against the spread of `off`'s
  own repeats. The page states no threshold on it: a rerun on a busier machine moves every mode
  together.

`python3 validation/scripts/verify_cli_progress.py` asserts each claim above against the report.
The CLI integration tests repeat the result invariance on every commit
(`crates/mantra-cli/tests/progress_cli.rs`), for `fit`, `simulate`, `information`, `sir`, `explore`
and `design-sampling`, at one and four threads.

## Reproduce

<!-- reproduce:start -->
```sh
just cli-progress        # runs the study (its 84 timed runs took 140 s here), renders this page, verifies it
```
<!-- reproduce:end -->

The report is stamped with the revision it ran at (issue #279). Run it on a clean tree and commit
the report.

<!-- evidence-tier: full -->
