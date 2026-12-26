# Laplace fits on a GPU: is it worth building? (#480)

**The processor times are measured on both machines. The card times are predicted from measured launch times: no Laplace fit has run on a card.**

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
