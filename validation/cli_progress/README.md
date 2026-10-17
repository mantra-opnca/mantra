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
| Largest departure of a mode's median wall time from `off` | 2.7% |
| Longest status line written | 356 bytes |
| Machine | Darwin arm64 |
| MANTRA revision | `13b10a03cfe9c681e7bbccebd0ed00a9242bd7b7` |
<!-- summary:end -->

<!-- workloads:start -->
| Workload | Result identical | `off` | `auto` | `file` | `stderr` | Status lines (`file`) |
|---|---|---:|---:|---:|---:|---:|
| fit (300 subjects, 56,401 records, 10 iterations) | yes | 2.137 s (1.000x; 2.047-2.190) | 2.136 s (0.999x; 2.117-2.170) | 2.138 s (1.000x; 2.069-2.187) | 2.122 s (0.993x; 2.093-2.164) | 15 |
| simulate (300 subjects x 200 replicates) | yes | 0.489 s (1.000x; 0.471-0.500) | 0.475 s (0.973x; 0.464-0.506) | 0.480 s (0.983x; 0.460-0.498) | 0.483 s (0.988x; 0.464-0.493) | 10 |
| information (Monte Carlo expected FIM, 2,000 replicates) | yes | 2.120 s (1.000x; 2.105-2.154) | 2.124 s (1.002x; 2.107-2.131) | 2.133 s (1.006x; 2.112-2.138) | 2.126 s (1.003x; 2.099-2.136) | 16 |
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
just cli-progress        # runs the study (its 84 timed runs took 133 s here), renders this page, verifies it
```
<!-- reproduce:end -->

The report is stamped with the revision it ran at (issue #279). Run it on a clean tree and commit
the report.

<!-- evidence-tier: full -->
