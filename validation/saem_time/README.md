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

<!-- times:start -->
<!-- times:end -->

nlmixr2 generates and compiles its model at the start of every fit. That cost is fixed, so it weighs more
on a short schedule, which is part of why the ratio moved with the schedule. The last column takes it out.

<!-- threads:start -->
<!-- threads:end -->

## Where the time went

Stacks sampled on one thread give each phase's share. The seconds are that share of the long schedule's
processor time for one iteration.

<!-- phases:start -->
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

On this data MANTRA's proportional residual SD goes to zero where nlmixr2's usually does not. The issue
suggested the averaging rule as the cause: MANTRA maximizes over all retained draws, and nlmixr2 averages
each iteration's maximizer. **That is not the cause.** During burn-in both tools use the current
iteration's draws alone, and MANTRA's SD is already near zero when burn-in ends.

<!-- residual:start -->
<!-- residual:end -->

nlmixr2's own value depends on the schedule. What separates the two tools is not established, and no
option was added.

## Reproduce

```sh
git worktree add target/saem-before 1f82b4f07
(cd target/saem-before && cargo build --release -p mantra-cli --bin mantra)
just on-demand saem-time
```

This needs R with nlmixr2 and macOS's `sample`.
