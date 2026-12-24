# Where SAEM's time goes on a neural ODE

Issue #462 asked why `StochasticApproximationEm` fell from nlmixr2's speed at a short schedule to 1.64
times its time at a long one, on the theophylline network of
[`neural_published`](../neural_published/README.md): 62 weights, each with a random effect, and 8
training subjects. This page holds the measurement before and after the cost work. **The algorithm did
not change: every fit below gives the earlier binary's bytes, at every thread count.**

The fits use the published study's settings for both tools: three chains, two proposals of each of three
kernels, the same annealing, and a solver tolerance of 1e-6. One fit ran at a time. nlmixr2 is a separate
implementation of the same algorithm, so its estimates are not expected to match MANTRA's.

![Whole fits by tool and schedule, the processor time of one iteration by phase, and scaling with threads](assets/saem_time.png)

## Time

Each entry is the median of three repeats, with their range. "Before" is revision 1f82b4f07.

**At four threads MANTRA now takes 0.60 of nlmixr2's time on the short schedule and 0.71 on the long
one.** The earlier revision, timed again here, took 1.01 and 1.16. The issue had recorded 1.07 and 1.64,
but its long fit ran on three threads and its short one on four. The earlier revision is about 1.3 times
slower on three threads than on four (below), which accounts for most of the larger number.

<!-- times:start -->
| schedule | nlmixr2 (s) | MANTRA before (s) | MANTRA after (s) | ratio before | ratio after | ratio after, nlmixr2's start-up taken out |
|:---|---:|---:|---:|---:|---:|---:|
| 120+60 | 57.6 (56.4 to 59.2) | 58.3 (57.4 to 58.9) | 34.7 (34.4 to 35.7) | 1.01 | 0.60 | 0.75 |
| 300+200 | 141.7 (139.0 to 143.2) | 163.8 (163.3 to 171.9) | 101.2 (98.1 to 101.9) | 1.16 | 0.71 | 0.78 |

nlmixr2's start-up, a fit of one burn-in and one averaging iteration, took 11.3 (11.2 to 11.4) s.
<!-- times:end -->

nlmixr2 generates and compiles its model at the start of every fit. That cost is fixed, so it weighs more
on a short schedule, which is part of why the ratio moved with the schedule. The last column takes it out.

<!-- threads:start -->
| threads | nlmixr2 (s) | MANTRA before (s) | MANTRA after (s) |
|---:|---:|---:|---:|
| 1 | 26.4 | 49.5 | 37.9 |
| 3 | 26.3 | 25.1 | 17.2 |
| 4 | 26.4 | 19.4 | 12.0 |
| 8 | 26.6 | 14.1 | 7.4 |
<!-- threads:end -->

The lead depends on threads. On one, MANTRA still takes 1.4 times nlmixr2's time. nlmixr2's time did not
change with the number of threads it was given.

These are times of nlmixr2est 7.0.2. The current release, 7.2.1, was not part of the study. In a rough trial
on a busy machine it started several seconds faster and otherwise took about as long, so the last column
of the first table is the one to carry over to it.

## Where the time went

Stacks sampled on one thread give each phase's share. The seconds are that share of the long schedule's
processor time for one iteration.

<!-- phases:start -->
| phase | before (s an iteration) | after (s an iteration) | share before | share after |
|:---|---:|---:|---:|---:|
| evaluating the network's right-hand side | 0.299 | 0.322 | 31% | 42% |
| gathering the network's weights | 0.181 | 0.088 | 19% | 12% |
| placing the switch times | 0.077 | 0.078 | 8% | 10% |
| recompiling the model | 0.134 | 0.002 | 14% | 0% |
| the rest of the sampler's solves | 0.259 | 0.272 | 27% | 36% |
| the rest of the M-step and driver | 0.006 | 0.004 | 1% | 1% |
| **all** | **0.956** | **0.767** |  |  |
<!-- phases:end -->

- **Recompiling the model.** An iteration wrote its new values into the model about nine times and
  compiled it again each time. Only the main thread did this, so at four threads the others waited.
  The values are now written in place, which the compiler's own result is tested to equal on every
  model in the repository.
- **Gathering the weights.** Each solver segment looked up every weight by name in a search of its own.
  The order is now worked out once, at compilation, and one pass collects them all.

The issue's first guess was that averaging rereads every retained draw. It does not: their predictions
are held, and apart from recompiling, the M-step is about a hundredth of either profile.

## The proportional residual SD

MANTRA's proportional residual SD ends at zero in every fit below. nlmixr2's stays near 0.09 on split 0 and
is small, but not zero, on split 17. The issue suggested the averaging rule as the cause: MANTRA maximizes
over all retained draws, and nlmixr2 averages each iteration's maximizer. **That cannot be the whole
cause.** During burn-in both tools use the current iteration's draws alone, and in four of these six fits
MANTRA's SD was at most 0.0005 when burn-in ended. In the other two it was 0.017 and 0.025, and reached
zero during averaging.

<!-- residual:start -->
| split | tool | schedule | seed | additive, proportional SD at the end of burn-in | at the end |
|---:|:---|:---|---:|---:|---:|
| 0 | nlmixr2 | 120+60 | 1 | not reported | 0.510, 0.0917 |
| 0 | nlmixr2 | 300+200 | 1 | not reported | 0.468, 0.0815 |
| 0 | MANTRA | 120+60 | 1 | 0.327, 0.0000 | 0.337, 0.0000 |
| 0 | MANTRA | 120+60 | 2 | 0.339, 0.0000 | 0.342, 0.0000 |
| 0 | MANTRA | 120+60 | 3 | 0.371, 0.0005 | 0.365, 0.0000 |
| 17 | nlmixr2 | 120+60 | 1 | not reported | 0.838, 0.0008 |
| 17 | nlmixr2 | 300+200 | 1 | not reported | 0.548, 0.0023 |
| 17 | MANTRA | 120+60 | 1 | 0.445, 0.0001 | 0.441, 0.0000 |
| 17 | MANTRA | 120+60 | 2 | 0.592, 0.0173 | 0.564, 0.0000 |
| 17 | MANTRA | 120+60 | 3 | 0.562, 0.0251 | 0.566, 0.0000 |
<!-- residual:end -->

**Part of the difference is a known defect in the nlmixr2est used here, 7.0.2.** For a `combined2` error its
SAEM samples the random effects under `a + b|f|` and then updates `a` and `b` under `sqrt(a^2 + b^2 f^2)`
([nlmixr2est #912](https://github.com/nlmixr2/nlmixr2est/issues/912), closed as fixed after that release).
On three simulated data sets this put its proportional SD about 11% above its own FOCEI's, and correcting
that one formula brought the two together. On split 0, over three seeds, the correction took nlmixr2's
proportional SD from 0.09 to 0.10 down to 0.025 to 0.05. These were side checks and are not in the
report.

What is left of the difference is not explained. MANTRA's step is not trapped at zero: in
`a_residual_scale_caught_near_zero_reaches_the_estimate_of_an_ordinary_start`
(`crates/mantra-fit/tests/saem.rs`) it recovers a true 0.15 from a start at almost zero. Whether zero is
the maximum of the likelihood on these splits was not checked. No option was added.

## Reproduce

```sh
git worktree add target/saem-before 1f82b4f07
(cd target/saem-before && cargo build --release -p mantra-cli --bin mantra)
just on-demand saem-time
```

This needs R with nlmixr2 and macOS's `sample`.
