# One backward pass on the device (#484): split, ceilings, design (approved with changes, included below)
**Built since** (#484, batch 24): this is the design as approved before the code, kept for its measured split (section 1). The gains of section 2 were estimates; measured ones are in `validation/accelerator_g3/`.
"Measured" = this Mac, 14 threads, `release`, 300 subjects x 4 draws unless said.

## 1. Where a training step goes (measured)
A step of the plain bound evaluates it twice (the accepted point on fresh draws, then the trial; `variational/fit.rs`
`iterate`); a step with the encoder evaluates it once (`amortized.rs` `descend`). Times are per evaluation; shares are of
busy thread time, from one 4 s profile an arm. CPU baseline: the faster working route of each model.

| model, route | arm | items | ms | solve + gradient | encoder, both passes | rest |
|---|---|---|---|---|---|---|
| friberg, forward | no encoder | 1,200 | 121 | 99.7% | - | 0.3% |
| | encoder | 1,200 | 162 | 75.6% | 23.8% | 0.6% |
| | encoder, 32 subjects | 128 | 17.8 | 73.8% | 24.9% | 1.3% |
| 32-wide network, checkpointed adjoint | no encoder | 1,200 | 1,044 | 99.9% | - | 0.1% |
| | encoder | 1,200 | 1,012 | 98.1% | 1.8% | 0.1% |
| | encoder, 32 subjects | 128 | 120 | 98.3% | 1.5% | 0.2% |

On friberg the CPU's adjoint takes 2.2x (no encoder) and 2.0x (encoder) as long as its forward route.
Our recorded amortized runs use 4 fresh draws and the full population, so 1,200 items is the realistic batch here.

## 2. Gain of the device pass, per evaluation (estimated, not measured)
"Ceiling" = the solve and its gradient take no time and the encoder stays on the host.

| model | arm | items | ceiling | 4070 SUPER | full-rate card (**unsupported**) |
|---|---|---|---|---|---|
| friberg | no encoder | 1,200 | none | 1.0-1.9x | 1.5-6.2x |
| friberg | encoder | 1,200 | 4x | 1.0-1.6x | 1.3-2.8x |
| friberg | encoder, 32 subjects | 128 | 4x | 0.2-0.9x | 0.3-1.1x |
| network | no encoder | 1,200 | none | 2.4-5.1x | 7-37x |
| network | encoder | 1,200 | 53x | 2.2-4.6x | 6-22x |
| network | encoder, 32 subjects | 128 | 59x | 1.2-3.7x | 1.7-8.6x |

Assumed: a gradient costs 4.2-5.2 value solves (the CPU's sweep: 4.2 friberg, 4.65 network); value solve on the 4070 SUPER
9 us an item for friberg (6.4 measured, x1.4 for these draws' extra steps), 37-58 us for the network (scaled, never run);
full-rate = 5-17x that card (**no measured kernel time supports this**; the one
measurement is about 3x in friberg importance's solve phase, 4.69 s to 1.46 s, most of it not the kernel); two launches of 5-30 ms; 5-8 us host work an item. The launch cost decides friberg's range.
**Plainly:** friberg with the encoder may stay under 2x even on a full-rate card, and small batches of it lose. The network
clears 2x everywhere at the full population. A larger batch would flatter friberg but changes the training.

## 3. The pass
Forward launch: the value solve finds the accepted steps' ends; the steps are then repeated over the sweep's own layout of the
right-hand side, as the CPU's sweep does (`forward_step`: other sums, so other last bits), and each end and repeated state is kept.
Records: each target's state cotangent. On the card for the Gaussian residual laws, from `residual_law.rs`, which is written once
over a carrier (offload-480), so that forward, records and backward are one submission; on the host (`score`, `pull_record`,
unchanged) for the other likelihoods.
Backward launch: spans, steps and stages in reverse, as `Solved::run` does. Returns the leaves' cotangents per run of constant
leaves, and the state's at each reset and start. Host: `close`, `gather`, encoder, sums.
- **Seam**: one request beside `solve` in `ode_batch`, which states where the records' cotangents come from: `Law` (the residual
  law with its records and constants; nothing returns to the host in between) or `Given` (the target states go to the host and
  cotangents come back). The kept steps belong to the back end's own submission and never appear in the seam as something the host
  must hold. `Given` is built first, to prove bits. One new recording, the transposed right-hand side: (leaves, state, cotangent) -> (state and leaf cotangents).
  Default bodies refuse by name, so a back end without the pass still solves values.
- **Carriers**: the recording and the sweep are generic in the number of carriers C. Variational and SAEM use one. The contracted
  sweep adds its q + 2, and its second-order forward states, with no second sweep. The CPU's gradient carries two today (`run::<0, 1, 2>`): the
  second is half the gradient over again and nothing reads it. It reaches the first only times a second-derivative entry that is zero,
  and every accumulator starts at +0, so one carrier gives the same bits. Exception: where a second derivative
  overflows and the first does not (`1/x` near 1e-110), two carriers give NaN and a refusal, one gives the gradient. Tested.
- **Step rule**: the sweep calls the rule for a step's forward, pull and interpolation. Explicit pairs (`tsit45_jet`, `vern7_jet`)
  come first; a Rosenbrock rule needs the same transposed recording and a transposed LU, after a CPU transpose exists
  (`design-stiff.md`).
- **Bits**: the additions are the CPU's additions, in its order. The kernel makes the CPU's own test (`is_zero`) on the same vector at
  the same places: a stage's cotangents before its walk, each tape operation's own before its pull, and nothing is added where the
  CPU adds nothing. An item goes back to the engine only where the CPU itself would fail. If the branch costs, the number comes first.
- **Refusals** stay `sweep_refusal`'s, by name; `bdf`, `auto` and `rodas4_jet` are refused.

## 4. Memory a lane: keep states only
Friberg has 6 states (an earlier version of this page said 8). "Working" is the kernel's own memory: one step's stage values, the
transpose's accumulators and the leaves' part of the tape (counted: friberg 20 + 26 slots a stage, network 1,245 + 145).

| case | states | accepted steps | kept: states and stages | kept: states only | working | 1,200 lanes, states only + working |
|---|---|---|---|---|---|---|
| friberg | 6 | 673 | 264 kB | 38 kB | 2 kB | 0.05 GB |
| friberg, ~100 doses | 6 | 9,524 | 3,733 kB | 533 kB | 2 kB | 0.64 GB |
| network, 32 wide | 3 | 165 | 33 kB | 5 kB | 29 kB | 0.04 GB |

The network's accumulators are 1,245 numbers (10 kB) a lane, one for each operation that does not read the state, held over a run
of steps; its leaves' part is another 10 kB, equal in every lane except where a random effect enters, so it can be shared. Neither
belongs in a thread's private memory.
Steps are at zero effects; these draws take about 1.4x as many. The CPU's sweep keeps the stages but walks each stage again
anyway, for the operations' values. With states only, that walk rebuilds the stage too: one more walk a step (7 for 6), and the
values of one step's stages held in the kernel. So: states only, no sparser checkpoints. Lanes a launch are bounded by this memory.

## 5. What the network's transpose needs
The looped recording has the forward loops and their weights by index. The transpose needs those loops reversed, with one
accumulator a weight (the CPU's `back` slots, kept over a whole run of steps and closed by `end_pull`), each activation's value
from the forward walk, and the walk's order of additions. A network's accumulators are the lane's largest item (section 4). `relu`, `abs`, `min`, `max`, `select` and linear algebra stay refused, as on the CPU.

## 6. Build order
1. C = 1 against C = 2 on the CPU, same bytes. 2. The transposed recording, held to `pull_stage` bit for bit on the Mac.
3. The sweep in C on the Mac's harness, friberg then the network. 4. The card. 5. The two variational callers. Then the
contracted carriers for Laplace fits. SAEM's M-step from gradients alone stays a declared option.
The variational bound stays first (decided).
