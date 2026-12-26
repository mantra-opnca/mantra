# A stiff method for processor and device (#483): design

## 0. Start here

**State.** The processor form is built: `rodas4_static_bdf`, with the whole step recorded as one source. No device form exists and no command runs it on a card. Work is frozen here; the owner decides whether the device form is built.

**Where**

| What | Place |
| --- | --- |
| The method | branch `rodas4-static-bdf`, commit ef5cecb78 (not in main) |
| Its code | `crates/mantra-engine/src/rodas4_static.rs`, `rodas4_static/whole_step.rs`; its tests, `crates/mantra-engine/tests/rodas4_static_bdf.rs` |
| Its contract | `docs/execution-contract.md`, "The fixed elimination order" |
| The device prototype | branch `stiff-probe-483`, commit e890563ac: `crates/mantra-kernel-cuda/examples/stiff_probe/`; an example, reached by no command |

**The gate before device work, as written: the whole step costs within about 2x of the probe's cost per lane.** It is not fully met. Two of three systems pass; `tmdd-4` misses narrowly.

| System | Cost against `bdf`, whole step | The probe's | Limit | |
| --- | ---: | ---: | ---: | --- |
| `tmdd-4`, 4 states | 2.1 to 2.2 | 1.0 | about 2.0 | misses |
| `cascade-25`, 25 states | 0.89 to 0.90 | 1.0 | about 2.0 | passes |
| `binding-22`, 22 states | 1.6 | 2.1 | about 4.3 | passes |

Both sides run at the probe's own `rtol` (9.35e-8, 4.97e-8, 8.28e-8) against `bdf` at 1e-8. The probe ran on the PC with 20 threads and the whole step on one Mac thread, so this assumes that the ratio to `bdf` carries over. The Mac ran no build but was not idle (load 5 to 6.5). Read here as a conditional go; the owner decides.

**Next, in order**

1. Profile `tmdd-4` and remove the allocations a step makes outside its programs, then time it again. The allocations are the suspected cause; nothing has been profiled. This settles the miss before any device code.
2. Section 7, "Stage 2, in order", from step 3.

**Stop if**

- `tmdd-4` still costs clearly more than twice `bdf` after step 1: report before any device code.
- a bit differs between the program, the plain form and the device and cannot be traced to an operation.
- the bits or the counts depend on the number of threads.
- no whole command reaches 2x at 131,072 items on either card (stage 3).

**Ruled out, with the reason**

- Row exchanges written out in the kernel: the first design, and the source of an earlier no-go.
- The engine's other methods as the card's form (`rodas4_jet`, sparse LU, `tsit45_jet`, `vern7_jet`): slower than dense `bdf` on the six systems where they were run.
- Single precision for the matrix: gains 0.2 to 0.4 more at 4 to 15 states, but hands back nearly every Zheng lane.
- Affine systems (exchange, Zheng): the matrix exponential solves them by default.
- Raimundez 2020 without its output stops: the states' error reaches 0.21.
- Very stiff systems (fast rates 10,000 times larger): about 80% of lanes go back to `bdf` and the gain is gone.

**Time it again.** The harness and generators are in `stiff-rerun/` beside this file.

1. `python3 make_invented.py DIR` writes `exchange-15`, `cascade-25`, `binding-22`; `python3 make_small.py DIR` (NumPy, SciPy) writes `tmdd-4`, `bispecific-9`. Rerun on 2026-12-26, they gave the timed files exactly. Copy each to `STEM.model.json` and `STEM.events.json` in one folder.
2. Copy `zz_scratch_whole_step_cost.rs` to `crates/mantra-kernel-jit/examples/`, build it with `--release`, and remove it afterwards.
3. In the models' folder: `zz_scratch_whole_step_cost --time --points 32 --repeats 12 tmdd-4`. All three systems with three whole runs of both harnesses take 90 seconds (`ws-time.sh`).

**The timed models**

| Model | Origin | May be committed |
| --- | --- | --- |
| `cascade-25`, `binding-22`, `exchange-15` | invented here: made-up networks, rates drawn from a fixed seed | yes |
| `tmdd-4` | the repository's `examples/models/tmdd-full` with the volume and random effects left out: the structure of Mager and Jusko (2001), values chosen for illustration | yes, with that example's credit |
| `bispecific-9` | written here as mass-action binding of one drug to two targets with a ternary complex; its generator names no source for structure or values | yes, but its structure has not been compared with published ones |
| `friberg-myelosuppression` | already committed under `examples/models/`, unchanged; adapted from Friberg et al. (2002), values as listed by Puisset et al. (2007) | already is |
| `stiff_binding`, `_8x`, `_64x` | already committed under `validation/execution/fixtures/`, unchanged | already are |

"May be committed" is a reading of where they came from, not legal advice. The published models the prototype also ran (Bachmann 2011, Zheng 2012, Raimundez 2020) are not to be committed; none was used for the timings of the engine's form.

Stages 1 and 2a are built; the rest is not. Code facts are from d061bc51a. Timings are the probe's: 163,840 lanes at equal error unless stated; "PC" is the RTX 4070 SUPER with 20 threads. Equal error is not equal `rtol` in any ratio here (section 1, "Tolerance"). The exchange and Zheng systems are affine in their state, so by default MANTRA solves them by the matrix exponential; their gains over `bdf` are not claimed.

## 1. The method

**`rodas4_static_bdf`**, a new solver method, first for `value_only`; other orders refuse it by name. It is Rodas4 with a fixed elimination order, and `bdf` for any single solve that Rodas4 gives up. The fallback is part of the declared method, as in `auto`, so nothing falls back silently.

- **Reference:** the engine's Rust form, one lane at a time. The device form must give its bits: same operation order, no fused operations, the ported `math.h`.
- **Elimination order:** once per plan, by symmetric minimum degree on the compiled `jacobian_pattern`; ties go to the lowest compartment position. No parameter, data or thread count enters. It is never written into a package.
- **Pivot test:** per column, `d` = shift + |original diagonal|, `g` = sum of the absolute updates to it, `o` = original shifted diagonal, `v` = pivot. Accept if `|v| > 1e-6 (d + g)` and `|o| >= 1e-6 g`. This keeps about ten digits and has no units. The threshold is a constant of the method.
- **Giving up:** a refused pivot, a step below the least size, too many rejections, or the step budget. Both forms stop at the same solve with the same status; the processor then runs `bdf` on that solve from its start. If `bdf` fails too, the item fails and names both reasons.
- **Change to the seam:** today the engine repeats an unfinished lane in full. The device should return the finished solves and "solve k ended with status s", taken under the same bit-for-bit input check (cost in section 5).
- **Tolerance:** equal error is not equal `rtol`. On the card's systems the probe needed 5e-8 to 3e-7 against 1e-8 for `bdf`; stage 1, over nine systems and asking for the largest error too, needed 1e-8 to 1e-6. At 1e-8 the method takes more steps, which could remove the gain. The documentation says so.

## 2. What takes it

All of these already go through `ode_batch::batched`; they need tests, not new wiring.

| Entry | Items in a run | Most in one batch |
| --- | --- | ---: |
| `simulate` | replicates x subjects | 131,072 |
| `importance-sampling`, E-step of `importance-em`, `postre` draw banks | subjects x draws | 131,072 |
| `held-out-density` | parameter draws x subjects x effect draws | 131,072 |
| `npag` | subjects x support points | no item limit |
| `qsp` cohorts, `simulate --vpop`, `abc`, `sensitivity` of an output | points x experiments | 65,536 |
| `qsp fit`, search of the residual cost | one generation x experiments | 65,536 |
| `metropolis-gibbs` | one chain's subjects, a proposal or a few each | the subjects |

**Not at first:** SIR, population searches of a Laplace objective, `saem` and the Louis information. SIR scores candidates by `LaplaceContinuous`, whose mode searches need derivatives; SAEM's sweeps are values but its M-step is not.

**Derivatives** are a later stage. They need the same steps at second order and an exact Jacobian, since differentiating a finite-difference one loses about half the digits. That gives other bits, so it is another method. Nothing has been timed.

## 3. What it refuses

- **By plan, as the device does now:** no `generic_ode`, delays, algebraic variables, transit dosing, model events, processed values, the affine split.
- **New, in both forms:** dynamics that read time or a clock, and smoothly interpolated covariates. Rodas4 then needs a time derivative the probe did not have. Process noise and spatial fields are checked in stage 1 and refused unless shown to work.
- **By subject, solved by the processor form and counted:** doses that depend on the item's parameters. Fixed doses, infusions and stepwise covariates work.

## 4. Without a card

The probe's processor form against `bdf` on the PC at equal error, preparation included: Bachmann 1.6, TMDD 1.0, cascade 1.0, binder 0.8, binding 0.5. On the A100's host nothing nonlinear gained.

The engine's form on one Mac thread, with the whole step recorded:

| | Both at `rtol` 1e-8 | Equal error | `rtol` of equal error |
| --- | ---: | ---: | ---: |
| TMDD | 0.21 to 0.22 | 0.46 to 0.49 | 1e-7 |
| Binding | 0.31 | 0.31 | 1e-8 |
| Cascade | 0.69 | 1.8 to 1.9 | 3e-7 |

Only these three were timed again. Compiling, about 0.1 s once a model at 22 to 25 states, is left out. Before that, with the elimination alone as a program (stage 1), it was slower than `bdf` on all nine systems timed:

| | Both at `rtol` 1e-8 | Equal error | `rtol` of equal error |
| --- | ---: | ---: | ---: |
| TMDD | 0.10 | 0.23 | 1e-7 |
| Binder | 0.06 | 0.15 | 1e-7 |
| Binding | 0.07 | 0.07 | 1e-8 |
| Cascade | 0.15 | 0.43 | 3e-7 |
| Friberg | 0.28 | 0.84 | 1e-6 |
| `stiff_binding`, 8x, 64x | 0.11 to 0.13 | 0.30 to 0.42 | 1e-7 |

Exchange was 0.21 and 0.36, but its default is the matrix exponential, about 6 times faster than `bdf`. Equal error is not equal `rtol`.

So it is the reference for the card's form, never the default, and not a choice for a processor run without timing the model at hand.

## 5. The very stiff end

With the fast rates 10,000 times larger, Rodas4 gives up on about 80% of lanes. Milliseconds per solve, PC:

| | `bdf` alone | Method, no card | Method, card | Card, if the engine repeats each attempt |
| --- | ---: | ---: | ---: | ---: |
| TMDD (4 states) | 0.047 | 0.055 | 0.048 | up to 0.065 |
| Cascade (25 states) | 0.244 | 0.249 | 0.233 | up to 0.285 |

The card then gains nothing useful over `bdf`. Equal error is not equal `rtol` here either. All but the first column are sums of measured parts, with returned lanes charged `bdf`'s average.

**What the user sees:** a count per reason, for example "131,072 solves by bdf, as the method declares: the step fell below its least size". The counts are the same with and without a card, so they go into the result as well as stderr. Above half, a warning suggests plain `bdf`.

## 6. Lanes needed

On the PC the card overtakes the best processor method at about 2,000 (binder), 2,700 (TMDD), 3,500 (cascade) and 7,000 lanes (Bachmann); binding had not crossed by 1,280. On the A100 at 2,560 lanes only TMDD (1.1) beat `bdf`.

- **Easily reached:** importance sampling, held-out density, draw banks, simulation (100 subjects x 1,000 draws is 100,000).
- **Depends on the request:** cohorts, ABC, sensitivity (2,000 points x 5 experiments is 10,000).
- **Usually not:** a search generation (100 candidates x 10 experiments is 1,000) and Gibbs sweeps (hundreds).

Compiling adds 1 to 5 s a model. Whole commands gain less than these ratios, since their other work stays on the processor.

## 7. Stages

| Stage | Test | Stop if |
| --- | --- | --- |
| 1. Processor form, refusals, counts | Closed-form stiff systems; error against `bdf` at 1e-12; feedback systems end by refused pivot; a planted wrong order or threshold fails; same bits on 1, 2 and 8 threads | Done. A system misses `bdf`'s error at every rtol, or the bits depend on threads (neither happened) |
| 2a. The whole step as one recorded program: stages, right-hand side, Jacobian, elimination, error estimate | The bits of stage 1's code; binding, TMDD and cascade timed again | Done; the limit is not fully met (section 0). It is not within about 2x of the probe's cost per lane |
| 2b. Device form, from the same program | The source as C on the processor, then on a card: states, statuses and stopping solve bit for bit, very stiff and feedback systems included | A difference cannot be traced to an operation |
| 3. Seam and entries | Each command: same bytes and counts with and without the card | No whole command reaches 2x at 131,072 items on either card |
| 4. Recorded study, documents, credit, schemas, R | Limits committed before the run; full gates once | - |
| 5. Derivatives | Its own design | Decided after stage 4 |

**Time for stages 1 to 3:** my writing is about 7 minutes (a guessed 60,000 tokens). Builds dominate: 24 minutes each on the PC, so four to eight of them (a guess) are 1.6 to 3.2 hours, plus test runs and a second rental.

**To decide first:** the name, and `bdf` as the declared fallback. Failing such items by name is simpler but loses about 80% of a very stiff run.

### Stage 2, in order

1. **One recorded step.** Done, as two programs (the start's evaluation and Jacobian, then the attempt), so that a rejected attempt repeats only the second. The plan was: write the step (stages, right-hand side, coloured differences for the Jacobian, elimination with its pivot test, error estimate) once over `LaneScalar`, and record it as one `ScalarProgram` per path of the right-hand side. Parts that do not read the state, above all `exp` and `ln` of parameters, are computed once per solve. Stage 1's code stays as the bit reference: states, attempts, rejections and reason must match on every test system.
2. **Compile it for the processor.** Done; result in section 0. The plan was: through the existing `ProgramBackend`, then time binding, TMDD and cascade again on a quiet Mac. The probe's cost was measured on the PC, so its processor form is run on the same machine, or the ratio to `bdf` is compared. Stop and report if it is not within about 2x of the probe's cost per lane. No device work before this.
3. **The same program as C and CUDA text** through `mantra-kernel-cuda/src/emit.rs`. A failed path guard and a refused pivot become two different lane statuses. The host's C compiler runs it first and must match step 1 bit for bit.
4. **The drive.** `ode_drive.h` holds the explicit pairs' step control and first step. Rodas4's own controller, step limits and record timeline need a sibling header; the operations, lane state, rates, jumps and record scoring are shared, not copied.
5. **Admission.** `ode_batch.rs`, `problem`, takes only an `ExplicitPair` today and `OdeBatchProblem` carries its tableau. Make the method a choice of explicit pair or fixed-order Rodas4 (elimination order, colours, pivot floor). Value order only. The plan refusals already there stay; dynamics that read time are refused as in stage 1.
6. **Handing back, as section 1 has it.** First the existing `LaneEnd::Unfinished`: the engine solves the whole item, meets the same refusal and goes to `bdf`, so the bits are right before any seam change. Then the change: finished solves and "solve k ended with status s", with only solve k given to `bdf`, which saves the repeated attempt (section 5). Solves finished on the card join the `static_order` counts, and none is counted twice, so a result states the same counts with and without the card.
7. **On a card, bit for bit:** the nine timed systems, the very stiff forms and the feedback systems that end by refused pivot; plus a planted wrong order and a planted wrong floor, which must fail. The binding system's stack need (it once exceeded the default) is checked before launch.

Then stage 3 (the commands and their timings) and stage 4 (the recorded study). The card against the matrix exponential is measured in stage 4 if any affine system is to be claimed.
