> Times and gains in this file are older predictions; `laplace-fits.md` replaces them. The rest still holds.

# Laplace fits on the device (#480): design, nothing built

## Where whole fits spend their time
Share of busy worker time, fits run to their own stop (the network ones to 100 iterations, unconverged), 6 threads,
sampled every 20 ms on a Mac in use: shares, not timings. Ceiling = the moved part costs nothing.

| Fit | Mode search | Gradient and Hessian | Rest | Search alone | Derivatives alone | Both |
|---|---|---|---|---|---|---|
| friberg 300, lbfgs (80 iterations) | 34% | 66% | <1% | 1.5x | 2.9x | >50x |
| friberg 300, bfgs (79) | 28% | 71% | <1% | 1.4x | 3.4x | >50x |
| friberg 300, rbfgs (20) | 36% | 51% | 13% | 1.6x | 2.0x | 8x |
| friberg 300, rtr (13) | 7% | 91% | 2% | 1.1x | 11x | ~50x |
| friberg 300, conventional (8) | 10% | 88% | 2% | 1.1x | 9x | ~50x |
| friberg, 100 doses and 40 records, 30 subjects, lbfgs (84) | 30% | 70% | <1% | 1.4x | 3.3x | >50x |
| the same, rtr (9) | 7% | 91% | 2% | 1.1x | 11x | ~50x |
| network (43 parameters) 300, lbfgs, forward gradient | 32% | 67% | 2% | 1.5x | 3.0x | >50x |
| the same, contracted adjoint | 72% | 24% | 4% | 3.6x | 1.3x | 29x |
| network 300, rtr, contracted adjoint | 8% | 62% | 30% | 1.1x | 2.6x | 3.3x |

Rest: the expected-information metric (first-order sensitivities) for rbfgs, rtr and conventional.
Outside the solves, the forward gradient's own work is about 1% or less.

## Two routes for the derivatives
- **Forward (the default).** Third order for a gradient, fourth for rtr's Hessian. Friberg's state carries 67 and 201
  numbers, by count. The kernels have second order only; the fourth order needs about 100 kB of local memory a lane.
- **Contracted adjoint (declared, `--ode-gradient contracted_adjoint`).** 6 numbers a state forward and 4 back at two
  effects, for any parameter count. rtr's Hessian is the same sweep on tangents, 8 directions at a time.
  On the network model one gradient costs 6.8x less CPU than the forward one (measured, both arms above).
  It refused friberg for its declared initial states until c265b5a27.

**Decided (coordinator, 26 December; the user can overturn it): the adjoint only.** With `--device cuda` a Laplace fit
requires `--ode-gradient contracted_adjoint` and refuses the forward gradient by name, with the flag to use. No forward
third- or fourth-order passes on the device. The default gradient stays forward everywhere.

**What each optimizer needs to read it.** bfgs, lbfgs, rtr: nothing, they do. Conventional trust region: nothing, it is
rtr with another step on the same formed Hessian; it only refuses the matrix-free products. rbfgs: one line of the
admission rule (`dispatch.rs`); its gradient comes through the same `derivatives.rs` seam, and its metric is an expected
information that reads no gradient. Built on `laplace-fits-480`, with a test of all five on friberg, 3 subjects.

## What runs where
| Step | Where |
|---|---|
| Mode search's value and second-order solves | device: exists (`evaluate_populations_together`, one point) |
| The search's decisions, scoring, Cholesky | host: the engine's own code |
| Forward solve on the effects' second-order jets | device: new kernel, steps stored |
| Record scoring, latent Hessian, directions `D` | host, between the two launches |
| Backward sweep; on tangents for the Hessian | device: new kernel |
| Omega chart, mode correction, sum over subjects, prior, optimizer | host, unchanged |
| Expected-information metric | host at first, on all threads, named in the report |

Attached once: `run_context.rs` `try_plan` for the search, `derivatives.rs`'s contracted branch for the gradient,
`contracted_curvature.rs` `block` for the Hessian. No optimizer file changes. Unfinished lanes go to the engine, counted.
Without `--device` nothing changes.

## Refused by name with `--device cuda`
- A fit on the forward gradient: the message names `--ode-gradient contracted_adjoint`.
- All the adjoint refuses: over 6 effects, model events, clocks or time in the dynamics, delays, transit input, a dose
  the model computes, likelihoods that read the state or are not scored record by record.
- Mixtures, occasion and group structures, quadrature and expected-curvature objectives, implicit solvers (#483).

## Lanes a launch, and what a launch may cost
Friberg, 300 subjects, 2 effects, 6 states. A subject's pass takes about 690 steps (98 a solve, 7 solves: telemetry), so
at 64 attempts a launch a pass is at least 11 launches, whatever the lanes. By count:

| Pass | Lanes | Numbers a state | Launches a pass, at least | Passes a fit |
|---|---|---|---|---|
| Mode search, second order | up to 300, falling as searches end | 6 | 11 | ~1,000 (lbfgs; assumes 10 rounds) |
| Mode search, value | up to 300, falling | 1 | 11 | ~1,000 (same) |
| Gradient, forward half | 300 | 6 | 11 | ~80 (lbfgs) |
| Gradient, backward half | 300 | 4 | 11 | ~80 |
| Hessian, each half | 600 (10 directions, 8 a lane) | 54 and 36 | 11 | ~13 (rtr) |

Measured so far (offload agent, one PC run, friberg, 24 subjects, 64 attempts a launch): 0.146 s a derivative launch at
about 49 lanes and 73 numbers a state, 2.2 ms a value launch at about 41 lanes. Nothing above 49 lanes, and nothing at
another width. What that would mean for lbfgs's 80 gradients at 22 launches each:
- if a launch keeps costing 0.146 s: 257 s, three times the CPU's whole fit (84 s, 6 threads);
- if its time follows the numbers a state (12 and 8 ms): about 18 s. An assumption, not a measurement.

Their runs at 300 and 1,000 subjects, and at 21 numbers a state against 73, come after my card turn and decide which.

## Risks
- **Time of a launch at few lanes.** One fit has one lane a subject, so 300 lanes, falling as searches end. See the
  section above: this decides the feature and has to be timed first.
- **Number of launches.** An evaluation's search is about 20 passes (10 rounds of 2: assumed, to be counted), so
  lbfgs's 96 evaluations are ~2,000 passes, whatever the population. A gradient is 2 passes, ~160 a fit. A solve of
  more than 64 attempts takes several launches. At 5-30 ms a pass (assumed in step B, and the run above puts
  derivative passes higher) the search costs at least 10-58 s, which at 300 subjects can cancel its gain.
- **Memory.** Storing every stage is about 2.7 kB a step a lane, by count: 26 MB a lane at the long record's 9,500 steps,
  7.8 GB for 300 lanes. Storing states and redoing stages is an eighth of that: use it from the start.
- **Bits.** The contracted carriers are types of their own; their recorded forms must keep each operation's owned or
  borrowed form (the #484 trap).
- Speeds: none claimed.

## Order
1. Initial states and resets in the contracted adjoint, CPU only, against the forward closure to its rounding: built,
   c265b5a27. Time friberg on it: next. Worth having with no card; stop here if friberg gains little.
   No device code before the variational card runs and the offload agent's SAEM runs are read.
2. Prototype: forward jets and backward sweep for one model, bits and time at 300, 1,000 and 3,000 lanes, before any
   seam is built. Stop if it does not beat all the threads.
3. The gradient for bfgs, lbfgs, rbfgs. 4. The mode search attached, passes counted, crossover at the same sizes.
5. The tangents for rtr and conventional. 6. The metric, if still worth it.

## CPU timings of step 1 (c46bd9510, 2026-12-26, Mac, 5 threads, one run each, machine not quiet)

Whole friberg fits, 300 subjects, `--max-iterations 100`, all converged; rows in `fits/adjoint.jsonl`.

| Optimizer | default (`auto`/`bdf`) s | forward `tsit45_jet` s | contracted adjoint s | over default | over forward | iterations |
|---|---|---|---|---|---|---|
| conventional | 111.2 | 62.6 | 27.0 | 4.1x | 2.3x | 8, 8, 8 |
| rtr | 179.9 | 104.3 | 41.4 | 4.3x | 2.5x | 13, 13, 13 |
| rbfgs | 106.5 | 32.5 | 20.8 | 5.1x | 1.6x | 21, 20, 20 |
| lbfgs | 207.3 | 91.5 | 48.9 | 4.2x | 1.9x | 66, 80, 80 |
| bfgs | 236.1 | 85.4 | 44.2 | 5.3x | 1.9x | 78, 79, 79 |

Objectives: forward and adjoint within 4e-6 (lbfgs; 1.4e-10 or less for the others); default within 1.2e-5 of them, lbfgs
7.1e-4 above. A device fit is to be compared with the adjoint column on all threads, the best CPU route.
