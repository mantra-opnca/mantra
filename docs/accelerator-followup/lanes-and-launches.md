> Times and gains in this file are older predictions; `laplace-fits.md` replaces them. The rest still holds.

# Lanes a launch, launches a fit, and the batch size where the card starts to win (#480)

Friberg, `tsit45_jet`. Card: RTX 4070 SUPER, 68be8aa58, two runs, CPU on all 20 threads (`passes.py` recomputes it).
**Measured** = from run records. **Counted** = items over the request's sizes. **Expected** = reasoning, not run.
A pass is one batch taken to its end. By count it is at least 11 launches (690 step attempts, 64 a launch), 22 for a gradient.
The run records hold no launch count.

## What each job asks for (counted)
| Job | Lanes a launch | Passes a run | Launches, at least |
|---|---|---|---|
| Variational, no encoder | subjects x draws: 120 at 30 x 4 | 401 (2 a step) | 8,800 |
| Variational, encoder | subjects x draws: 1,200 at 300 x 4; 128 with batches of 32 | about 102 (1 a step) | 2,250 |
| Metropolis-Gibbs | subjects, a chain at a time: 30 at 30 | 1,152 value | 12,700 |
| Louis | subjects x 4 chains: 120 at 30 | 560 value, 50 joint | 6,700 |
| SAEM | value: subjects x 3 chains: 90 at 30. M-step: about 2 a subject (offload agent's run) | 288 value, about 460 M-step | 8,200 |
| Bank, SIR, CMA-ES | points x subjects, falling as searches end: first round 60,000 (SIR 300), 3,600 (CMA-ES 300) | not counted | - |
| Laplace fit (not built) | subjects: 300 at 300 | about 2,000 search, 80 gradient (lbfgs) | 24,000 |

## Time of a pass (measured, but where marked)
| Pass | Lanes | Card | CPU an item | Card wins from |
|---|---|---|---|---|
| Gradient (variational) | 120 | 138-143 ms | 0.57 ms | 210-250 lanes |
| Gradient (variational) | 1,200 | 110-129 ms | 0.52 ms | the same |
| Value (Gibbs) | 30 | 23-25 ms | 0.18 ms here; 0.055 ms on the Mac | 130-440 lanes |
| Joint second order (Louis) | 120 | about 140 ms, if a value pass is 24 ms | about 3 ms (inferred) | about 50 lanes |
| M-step (SAEM, before narrow-480) | about 60 | about 0.47 s | about 2.8 ms (inferred) | about 170 lanes, if flat |

**Ten times the lanes cost no more time.** So below some size a pass costs its floor, whatever it holds.
CPU an item includes the job's other host work, so for Gibbs, whose 4 chains use 20 threads badly, it is an upper value.

## From what size each job gains on this card
| Job | Break-even | Checked by |
|---|---|---|
| Variational, 4 draws | about 55-65 subjects | 30 lost (0.47x), 300 with encoder won (2.65x) |
| Variational, encoder, batches of 32 | loses (128 lanes) unless draws are 8 or more, which changes the training | to run |
| Metropolis-Gibbs | about 130-440 subjects | 30 lost (0.21x, one cold run) |
| Louis, 4 chains | about 30 subjects without the 9.5 s compile; that is paid in every run | 30 lost (0.71x) |
| SAEM | about 85 subjects on the old pass; the narrow one is not timed | 30 lost (0.35x) |
| SIR, CMA-ES at 300 | already past it | 2.2x and 1.5x, but against 4 threads: not speeds |

## Expected above that, and on an A100
A block of 64 lanes stays on one processor. The 4070 SUPER has 56 processors with 2 f64 units each; an A100 has 108 with 32 each,
at a little over half the clock. So:
- 4070 SUPER: flat to somewhere in 1,700-3,600 lanes (SIR's rate gives the low end, 56 x 64 the high), then linear.
- A100: flat to at least 6,900 lanes. Its floor is latency, not f64 rate: 0.5-1.8 times this card's. **At a few hundred lanes
  it may be no faster than this card.**

| Solves alone, gradient pass | CPU | 4070 SUPER | A100 |
|---|---|---|---|
| 1,200 lanes (300 x 4) | 0.65 s | 4.4-5.9x | 2.6-12x |
| 12,000 lanes (3,000 x 4) | 6.5 s | 6-16x | 14-63x |

Whole runs gain less: with the encoder at 300 x 4, 17 s of the CPU's 80 s are outside the solves, so 4.7x is that run's ceiling.
My step B estimates used a card speed of 5-17 times this one at every size. That holds only for full batches, so their
low ends at 300 subjects are too high for one-lane-a-subject jobs (Gibbs, SAEM, Laplace fits) and must be read again.

## What follows
- Rent an A100 for jobs of about 3,600 lanes or more (3,000 subjects, bank, SIR), not for 300-subject fits.
- Smaller blocks do not help much. The offload agent timed them (24 subjects, SAEM's old pass, one run an arm, split counters on):
  derivative launches of 48.7 lanes took 146 ms in blocks of 64 and 140 ms spread, value launches of 41.2 lanes 2.24 and 1.92 ms.
  So lanes sharing the f64 units is not what sets the floor, and the two-unit argument above does not explain it. The knee it
  gives is therefore weaker evidence than SIR's rate. Their 100, 300 and 1,000 subject runs will show whether time stays flat.
- Louis pays 9.5 s of compiling in every run, warm ones too. A kernel cache on disk would save it.

# Revised low ends and the prototype's prediction, written before its run (`predict.py`, output in `predict.out`)
**Assumption under all of it: a pass takes the same time up to a knee** (4070 SUPER 1,700-3,600 lanes, A100 at least 6,900), an A100's
pass takes 0.5-1.8 times this card's. Measured: the value pass (30 lanes), the variational gradient pass (120 and 1,200 lanes),
4 us of host work an item, the CPU fits at 300 (Mac, 5 threads). Everything else is counted, inferred or assumed; the script marks each.

| Job | Old full-rate low end | New, A100 | New, 4070 SUPER |
|---|---|---|---|
| Gibbs ode 300 | - | 0.4x | 0.6x |
| Gibbs ode 3000 | 3x | 2.4x | 2.4x |
| SAEM ode 300 (old M-step pass) | 4x | 1.5x | 2.7x |
| SAEM ode 3000 | 4x | kept: past the knee | - |

Whole Laplace fits (search, gradients and host parts) over the contracted adjoint on the CPU. The CPU's times above 300 are scaled by
the number of subjects. "All threads" divides them by 2.5, the ratio of 20 to 4 threads measured on the PC for another job.

| Fit | Subjects | CPU, 5 threads | 4070 SUPER | A100 | A100 against all threads |
|---|---|---|---|---|---|
| lbfgs | 300 | 49 s | 79-176 s, 0.3-0.6x | 41-312 s, 0.2-1.2x | 0.06-0.5x |
| lbfgs | 1,000 | 163 s | 85-191 s, 0.9-1.9x | 47-327 s, 0.5-3.5x | 0.2-1.4x |
| lbfgs | 3,000 | 489 s | 102-363 s, 1.3-4.8x | 64-369 s, 1.3-7.6x | 0.5-3.0x |
| rbfgs | 300 | 21 s | 22-47 s, 0.4-0.9x | 13-81 s, 0.3-1.6x | 0.1-0.6x |
| rbfgs | 3,000 | 208 s | 53-118 s, 1.8-4.0x | 43-119 s, 1.7-4.8x | 0.7-1.9x |

The mode search, not the gradient, takes most of the card's time (lbfgs: 60-125 s against 16-45 s at 300). The prototype times
the gradient pass alone: 0.20-0.56 s expected on the 4070 SUPER, against 0.23, 0.75 and 2.25 s on the CPU at 300, 1,000 and 3,000.

## The run that decides (fixed before it, coordinator's rule)
Go on only if a whole fit predicted from measured passes is at least **2x over the contracted adjoint on all threads, at 3,000
subjects, on an A100**. Otherwise Laplace fits stay on the CPU and these numbers are the documentation.
- `effects ode-3000 300,1000,3000`: the gradient pass, the search's value and second-order passes, and whole searches (cold, and from
  the modes of a point 0.02 away) with their launches counted. The CPU side runs the compiled steps, as `mantra` does.
- CPU reference on the same PC, 20 threads: whole `mantra` fits with `--ode-gradient contracted_adjoint`, lbfgs and rbfgs, at 300,
  1,000 and 3,000 subjects, each under 10 minutes. This replaces the scaled Mac times and the assumed 2.5x for all threads.
- Whole fit = evaluations x search (between near and cold) + gradients x gradient pass + host parts, with the evaluations and
  gradients of those same fits. The A100 figure stays a scaling (0.5-1.8 times a pass) until one is rented.

## Byte jobs beside another agent's build (68be8aa58, 6 CPU threads, one run a side: NOT speeds)
Same bytes: Gibbs ode 300 and 3000 (3 of 864,000 items went to the engine: the step budget), Louis ode 300, bank ode and net 300,
variational ode 300 x 4, net32 30 and 300, encoder with batches of 32. Items on the card: 86,400; 863,997; 177,600; 364,637; 284,554;
240,600; 9,660; 29,400; 25,928.
Louis net 300: no comparison. The CPU side passed 590 s and the card side ended at once with no item solved.

# Prediction again, with measured launch times (`predict2.py`)
The offload agent's split runs: a launch is flat from 49 to 1,570 lanes (narrow 46.6 to 49.3 ms, joint 146 to 174.6), and takes about 2.0-2.35 ms for each
number a state carries, at 1, 21 and 73 numbers. Interpolated to the search's 6 numbers it is dearer than `predict.py` had it.
```
1 numbers: 1.95-2.30 ms a number
21 numbers: 2.22-2.35 ms a number
73 numbers: 2.00-2.39 ms a number
value pass 0.021-0.025, eta second 0.132-0.155, contracted gradient 0.30-0.64 s
lbfgs 300: CPU 5 threads 49 s, all threads about 20 s | 4070: 146-241 s = 0.08-0.13x of all threads (search 119-183, gradients 24-51, host 3-6) | A100: 74-428 s = 0.05-0.26x of all threads (search 59-329, gradients 12-92, host 3-6)
lbfgs 1000: CPU 5 threads 163 s, all threads about 65 s | 4070: 152-255 s = 0.26-0.43x of all threads (search 119-183, gradients 24-51, host 9-21) | A100: 80-443 s = 0.15-0.81x of all threads (search 59-329, gradients 12-92, host 9-21)
lbfgs 3000: CPU 5 threads 489 s, all threads about 196 s | 4070: 169-511 s = 0.38-1.16x of all threads (search 119-349, gradients 24-98, host 26-63) | A100: 98-485 s = 0.40-2.00x of all threads (search 59-329, gradients 12-92, host 26-63)
rbfgs 300: CPU 5 threads 21 s, all threads about 8 s | 4070: 38-61 s = 0.14-0.22x of all threads (search 30-46, gradients 6-13, host 2-3) | A100: 20-108 s = 0.08-0.42x of all threads (search 15-82, gradients 3-23, host 2-3)
rbfgs 1000: CPU 5 threads 69 s, all threads about 28 s | 4070: 42-67 s = 0.41-0.67x of all threads (search 30-46, gradients 6-13, host 6-9) | A100: 24-114 s = 0.24-1.17x of all threads (search 15-82, gradients 3-23, host 6-9)
rbfgs 3000: CPU 5 threads 208 s, all threads about 83 s | 4070: 53-138 s = 0.60-1.57x of all threads (search 30-87, gradients 6-25, host 17-27) | A100: 35-132 s = 0.63-2.36x of all threads (search 15-82, gradients 3-23, host 17-27)
```

Five optimizers with counted passes: `data/predict5.py`; the page for the user is `laplace-fits.md`.
