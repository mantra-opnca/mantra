# Laplace fits on a GPU (#480)

**Built, as a choice (2026-12-29).** The first decision the same day was not to build it: against the agreed rule (at least 2x at 3,000
subjects on an A100) a whole `lbfgs` or `bfgs` fit was predicted at 0.87 to 0.96x. The owner then set the rule aside for this issue: a run
is given the card where the card gives the processor's bytes, faster or not. So `fit --device cuda` takes a `LaplaceContinuous` fit under
`--ode-gradient contracted_adjoint`: its mode searches (`evaluate_populations_together`) and its contracted gradient passes
(`contracted_adjoint::batch::effects`, the device's `effects.rs` and `effects_drive.h`), resets included. A fit by the forward gradient is
refused by name. What is in `docs/execution-contract.md`, "On a CUDA device", is the contract; this page keeps the measurements.

## Whole fits as built (2026-12-29)

`mantra fit --optimizer lbfgs|bfgs --ode-gradient contracted_adjoint --max-iterations 5 --no-uncertainty`, `tsit45_jet` at every order,
the myelosuppression model with its 24 subjects repeated, on the PC (RTX 4070 SUPER against 20 threads of an i9-10850K, Linux in WSL 2,
NVRTC 12.9, commit `2f4926ac1`). One run each, whole process, seconds. The two results of every pair are the same bytes
(`data/laplace-fits-4070.jsonl`).

| Subjects | lbfgs, threads | lbfgs, card | Gain | bfgs, threads | bfgs, card | Gain |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 11.1 | 38.5 | 0.29 | 11.2 | 38.5 | 0.29 |
| 1,000 | 37.1 | 54.6 | 0.68 | 39.6 | 55.6 | 0.71 |
| 3,000 | 121.3 | 100.1 | 1.21 | 121.4 | 100.9 | 1.20 |
| 9,000 | 364.4 | 254.6 | 1.43 | not run | not run | |

- The card passes the threads near 2,500 subjects on this machine, and at 9,000 it is 1.4 times as fast. The prediction below gave 1.8 to
  2.2 at 3,000 on this card; the fit as built gave 1.2.
- At up to 3,000 subjects the card's time is mostly a floor of about 30 s that does not depend on the size: at 1,000 subjects 22.1 s in
  2,135 derivative launches and 4.3 s in 2,310 scored launches, with 5.6 s on the host before the solves and 1.3 s after
  (`MANTRA_BATCH_SPLIT`). Five iterations are many rounds of a search, each a chain of launches that wait for each other.
- At 9,000 the host's share shows: 41.4 s before the solves, 49.6 s in them and 6.6 s after, of 255 s.
- No A100 run of the whole fit was made. Its passes took as long as this card's (below) and its server's processor is about twice as fast,
  so the whole fit is expected behind the threads there at these sizes.

The sections below are the measurements of the passes and the earlier prediction, kept as they were written.

## The prototype's passes on a card (2026-12-29)

The timing program `effects` of the prototype branch ran on the PC (RTX 4070 SUPER against 20 threads of an i9-10850K, Linux in WSL 2,
NVRTC 12.9), on the myelosuppression model with its 24 subjects repeated to 300, 1,000 and 3,000. Every pass and every search gave the
processor's bits (`different: 0` in each row; the bit test `host_effects` passes on that machine too). Least of three warm runs, seconds,
processor / card:

| Pass | 300 subjects | Gain | 1,000 | Gain | 3,000 | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Value solve of every subject | 0.020 / 0.029 | 0.68 | 0.061 / 0.035 | 1.77 | 0.189 / 0.048 | 3.93 |
| Second-order solve over the random effects | 0.064 / 0.155 | 0.41 | 0.196 / 0.212 | 0.92 | 0.623 / 0.390 | 1.60 |
| Gradient pass (contracted adjoint, the prototype) | 0.149 / 0.341 | 0.44 | 0.488 / 0.348 | 1.40 | 1.445 / 0.392 | 3.69 |
| Whole search from the last modes ("near") | 0.341 / 1.043 | 0.33 | 1.112 / 1.328 | 0.84 | 3.772 / 2.155 | 1.75 |
| Whole search from zero ("cold") | 0.622 / 4.426 | 0.14 | 2.110 / 4.999 | 0.42 | 7.266 / 6.382 | 1.14 |

- **The gradient pass is the best part and the smallest.** It is 12 launches forward and 22 back, about 0.34 s whatever the size, so it
  passes the processor near 700 subjects. The gradients are about a fifth of an `lbfgs` fit's time on the processor.
- **The search is most of a fit, and it gains least.** A search is rounds that wait for each other: 11 solves of every subject from the
  last modes, 51 from zero, each about 13 launches. Its wide launches slow with the subjects on this card (0.155 s a solve at 300, 0.390 s at
  3,000), which the earlier prediction took as its worst case and the card exceeded.
- **Whole fits, from these passes.** A fit by `lbfgs` or `bfgs` is evaluations (a near search each) and gradients (a pass each). On the
  processor those two account for 81 to 91% of the measured fit at every size, so the same count is taken for the card, with the rest of
  the processor's fit counted in full (worst) or not at all (best):

  | Optimizer | 4070 at 300 | 1,000 | 3,000 | A100 at 300 | 1,000 | 3,000 |
  |---|---:|---:|---:|---:|---:|---:|
  | lbfgs | 0.39-0.42x | 0.95-1.15x | 1.78-2.24x | 0.19-0.26x | 0.58-0.85x | 1.48-2.33x |
  | bfgs | 0.39-0.42x | 0.96-1.17x | 1.85-2.24x | 0.20-0.27x | 0.58-0.85x | 1.49-2.26x |
  | rbfgs | 0.58-0.88x | 0.98-2.40x | 1.28-4.73x | 0.36-0.59x | 0.78-1.95x | 1.22-5.32x |

  The 4070 columns rest on measured passes. The A100 columns here did not, when this was written (the next section measures them): its passes are the 4070's launches at the A100's measured launch
  times, against the server's own processor (measured to 1,000 subjects, scaled beyond). For `rbfgs` the two passes are only 40% of the
  processor's fit (the rest is its metric), so its range says little.
- **Against the agreed rule** (at least 2x at 3,000 subjects on an A100): `lbfgs` and `bfgs` come to 1.5 to 2.3x, so the rule is met only
  in the better half of the range, and below about 1,000 subjects the processor wins on both cards. `rtr` and the conventional region
  need the Hessian pass, which is not written and was not timed; their rows below stay predictions.
- Rows: `data/effects-4070.jsonl`. `data/predict6.py` prints the tables above and writes `data/predict6.json`.

## The same passes on an A100 (2026-12-29)

One rented A100-SXM4-80GB (driver 595.112, NVRTC 12.8, a pod of 13 threads of an EPYC 7742) ran the same program on the same case. Every
row gave the processor's bits there too. Least of three warm runs, seconds, the pod's 13 threads / card:

| Pass | 300 subjects | Gain | 1,000 | Gain | 3,000 | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Value solve of every subject | 0.024 / 0.018 | 1.37 | 0.074 / 0.025 | 2.96 | 0.221 / 0.048 | 4.62 |
| Second-order solve over the random effects | 0.065 / 0.140 | 0.47 | 0.205 / 0.206 | 1.00 | 0.638 / 0.388 | 1.64 |
| Gradient pass | 0.158 / 0.257 | 0.61 | 0.511 / 0.293 | 1.75 | 1.546 / 0.421 | 3.67 |
| Whole search from the last modes | 0.386 / 0.820 | 0.47 | 1.240 / 1.211 | 1.02 | 3.769 / 2.235 | 1.69 |
| Whole search from zero | 0.740 / 3.030 | 0.24 | 2.387 / 4.005 | 0.60 | 7.200 / 5.971 | 1.21 |

- **The larger card is no faster at 3,000 subjects.** Its gradient pass takes 0.421 s against the 4070's 0.392 s, its near search 2.235 s
  against 2.155 s. The time is the chain of launches that wait for each other (12 forward and 22 back a pass, about 13 a solve of a
  search), not the card's throughput, so a card with more of it changes nothing at these sizes. The earlier inference assumed the A100's
  launches would be 0.6 to 0.9 of the 4070's; measured, they are level.
- **Whole fits on the A100, from its measured passes**, against the server whose fits were measured (27 threads of an EPYC 7763; scaled
  from 1,000 subjects at 3,000), and, last column, the passes alone against the pod's own 13 threads:

  | Optimizer | 300 | 1,000 | 3,000 | 3,000, passes against the pod's 13 threads |
  |---|---:|---:|---:|---:|
  | lbfgs | 0.24x | 0.52-0.57x | 0.87-0.96x | 1.93x |
  | bfgs | 0.24-0.25x | 0.52-0.57x | 0.87-0.95x | 1.99x |
  | rbfgs | 0.42-0.56x | 0.73-1.32x | 0.98-2.23x | 1.99x |

- **Against the rule: not met.** At 3,000 subjects the A100 is level with its server's processor, and does not reach 2x even against
  half of that processor. The gradient pass alone would pay (3.7x), but it is a fifth of a fit: the mode search is most of it and gains
  1.7x at best. So the gradient pass is not built into `fit`, and the Hessian pass for `rtr` is not written. What would change this is a
  search of fewer, wider launches (many subjects' Newton rounds in one launch), which is a different design from the prototype's.
- Rows: `data/effects-a100.jsonl`; `data/predict6.py` prints both tables.

## The earlier prediction (2026-12-27)


**Answer.** Not for populations of a few hundred subjects: at 300 the processor wins or ties for every optimizer. For a few thousand it probably pays.
Against its own server's processor, an A100 should reach twice the speed somewhere between about 1,350 and 4,150 subjects for `rtr` and the
conventional region, and between about 1,650 and 8,100 for `rbfgs`, `bfgs` and `lbfgs`. The agreed rule (at least 2x at 3,000 subjects on an A100)
is met in the best case by all five and in the worst case by none.

## From which size does a card reach 2x?
Each card against the processor of its own machine, best to worst case, in subjects.

| Optimizer | A100: wins from | A100: 2x from | 4070 SUPER: wins from | 4070 SUPER: 2x from |
|---|---|---|---|---|
| rtr | 600 to 1,450 | 1,350 to 4,150 | 300 to 650 | 600 at best |
| conventional region | 600 to 1,400 | 1,350 to 3,800 | 350 to 700 | 650 at best |
| rbfgs | 700 to 1,900 | 1,750 to 7,150 | 400 to 1,050 | 950 at best |
| bfgs | 800 to 2,450 | 1,650 to 8,100 | 400 to 1,100 | 800 at best |
| lbfgs | 750 to 2,350 | 1,650 to 7,400 | 400 to 1,100 | 800 at best |

"At best": the worst case never gets there, because this card may slow in step with the subjects above about 1,600.

## Times and gains
Contracted adjoint, whole fit, seconds. Server: A100-SXM4-80GB, 27 threads of an EPYC 7763. PC: RTX 4070 SUPER, 20 threads of an i9-10850K.

| Optimizer | Server CPU at 300 / 1,000 / 3,000 | A100 gain at 300 / 1,000 / 3,000 | PC CPU at 300 / 1,000 / 3,000 | 4070 gain at 300 / 1,000 / 3,000 |
|---|---|---|---|---|
| rtr | 22 / 65 / 210* | 0.3-0.6x / 0.7-1.5x / 1.6-3.4x | 48 / 159 / 511 | 0.5-1.1x / 1.3-3.1x / 1.5-6.0x |
| conventional region | 15 / 44 / 130* | 0.3-0.6x / 0.8-1.6x / 1.7-3.6x | 29 / 99 / 295 | 0.4-1.0x / 1.3-3.1x / 1.5-6.1x |
| rbfgs | 13 / 41 / 123* | 0.2-0.5x / 0.6-1.4x / 1.3-2.7x | 25 / 84 / 251 | 0.3-0.8x / 1.0-2.1x / 1.4-3.9x |
| bfgs | 22 / 72 / 215* | 0.2-0.4x / 0.5-1.3x / 1.2-3.0x | 48 / 164 / 487 | 0.3-0.8x / 0.9-2.5x / 1.4-6.5x |
| lbfgs | 24 / 76 / 231* | 0.2-0.4x / 0.5-1.3x / 1.2-3.1x | 53 / 170 / 516 | 0.3-0.8x / 0.9-2.5x / 1.4-6.5x |

\* not measured: the time at 1,000 scaled by the growth measured on the PC, which is close to in step with subjects (1.07 times that for `rtr`, which took more steps).

**The processor matters as much as the card.** The server's is about twice as fast as the PC's on these fits, which is why the A100 wins later than
the 4070 does. A job given twice the processors would move the A100's sizes to about twice the subjects, if the fit scales to them.

## Why a card needs many subjects
A fit is a chain of steps that wait for each other: each optimizer step searches every subject's random effects, each search takes several rounds, each round
solves the ODE from start to end. A card does more subjects at once, not the chain faster. So its time hardly changes from 300 to 1,000 subjects,
while the processor's grows with every one.

## What would have to be built
| Part | State | Needed by |
|---|---|---|
| Batched search for the random effects | exists (SIR, banks, population searches); to be attached to a fit | all five |
| Gradient pass (contracted backward sweep) | prototype for two random effects, no resets; equal bits on 12 items on a processor, never run on a card | all five |
| The same for 1 to 6 random effects, and resets | not written | all five |
| Hessian pass (the sweep on tangents) | not written; the largest part | `rtr`, conventional region |
| Expected-information metric | stays on the processor: about 13% of `rbfgs`, 2% of the two others | `rbfgs`, `rtr`, conventional |
| Refusals by name, counts of what went back to the processor, thread-count tests, a card gate | not written | all five |

The optimizers do not change, and nothing changes without `--device`. With it, a fit would need `--ode-gradient contracted_adjoint` and an explicit ODE
method, so **stiff models gain nothing from this** (#483 is separate).

## The choices
1. **Stay on the processor.** Nothing to build. The contracted adjoint is already 4 to 5 times faster than the default route (300 subjects, all five).
2. **Search and gradient only: `bfgs`, `lbfgs`, `rbfgs`.** The smaller work; pays latest.
3. **The Hessian pass too: `rtr`, conventional region.** The most work; pays earliest.

**Suggested first step for 2 or 3:** time the prototype's passes on a card before building anything. A timing program for this exists on the prototype branch.
It would replace the widest guesses below, and could still end in choice 1.

## What the ranges rest on
- **Measured:** the processor times; the time of a launch on both cards for values, gradients and wide derivatives, and its growth on the A100.
- **Counted:** evaluations, gradients and ODE solves in the same fits at 300 subjects, and the steps at every size.
- **Inferred:** 12 to 17 launches a pass; the time of launches of a width that was not run, the Hessian's most of all.
- **Assumed:** the slowest subject needs 1 to 1.5 times the average rounds of a search; a sweep for four quantities costs 2 to 4 times one; how the 4070 slows
  above 1,600 subjects.
- **One model only:** friberg, short records, two random effects. Longer records lengthen the chain for the card and the work for the processor; not measured.

## Picking it up later
- **Code:** branch `laplace-prototype-480`, tip `5e60ed8a0` (local, not pushed, not in the batch). The gradient pass and
  its bit test (`host_effects`) are there, and `effects`, the program that times the passes and whole searches.
- **Design:** `laplace-fits-design.md`: what runs where, the code seams, the refusals, the risks.
- **Numbers:** `data/rows-pc.jsonl`, `data/rows-pod.jsonl` (processor), the A100's split runs in `data/results-a100.json`; `data/predict5.py` and `data/page.py` rebuild this page.
- **First step:** build `effects`, check its bits, time it on the A100 at 1,000 and 3,000 subjects, put the launch times into `predict5.py`, then choose.
