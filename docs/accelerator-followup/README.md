# GPU work that is not finished: where to pick it up

Notes from batch 24 (December 2026), for issues #480 and #483. What runs on a CUDA device today is in `docs/execution-contract.md`, "On a CUDA device"; recorded times are in `validation/accelerator_g3/`. The files here are designs, predictions and exploratory runs, not validation evidence.

| Work | State | Read | Code | First step | Stop if |
|---|---|---|---|---|---|
| Stiff models (#483) | Processor form built; a probe ran on two cards | `stiff.md` | `rodas4-static-bdf`; probe on `stiff-probe-483` | Profile the 4-state model, remove the small allocations around each step, time it again | The whole step stays over about twice the probe's cost against `bdf` |
| Laplace fits (#480, 3a) | Built, as a choice: mode searches and the contracted gradient on the card | `laplace-fits.md` | `contracted_adjoint/batch/effects.rs`, `effects_device.rs` | A device pass for the metric, `rtr`'s Hessian by tangents and the forward gradient (the issue is open for it) | - |
| Memory around a simulation's solves (#480) | Built: the binary keeps freed memory on Linux | "Memory around a simulation" below | `keep_freed_memory` in `mantra-cli`'s `main.rs` | - | - |
| Closed-form models on the card (#480) | Built, as a choice, for every closed form but transit absorption; observation terms and `simulate` | "Closed forms and NUTS on the card" below | `ode_batch/terms.rs`, `value_batch.rs`, `kernel_program/stepped.rs` | Transit absorption (#504) | - |
| NUTS on the card (#480) | Built, by the declared checkpointed adjoint; behind the threads on a network | the same section | `PosteriorTarget::adjoint_terms`, `subject_gradient::SharedGradients` | Count why a network's items go back to the engine, and record its branches before the first batch | - |
| MIE bioequivalence on the card (#505) | Not built; moved out of #480 | the same section | - | Occasion effects and derived metrics on the device | - |
| More than one card (#480) | Tested on two A100s: two fits at once, one card each, the bytes of the threads | `docs/execution-contract.md`, `data/two-cards-a100.jsonl` | `CUDA_VISIBLE_DEVICES` | - | - |
| A many-core processor or a card? | Not started | below | - | Time the study's jobs at 8 to 128 threads on a named processor | - |

Also here: `long-records.md`, single runs with 100 doses a subject and the byte comparisons that were never made; `backward-pass.md`, the approved design of the gradient pass that was built (#484), with its measured split; and `lanes-and-launches.md`, what sets the time of a launch. `data/` holds the exploratory rows behind the pages: `results-a100.json` and `results-h100.json` for SAEM, Gibbs and variational fits on rented cards, `first-a100.json` for an earlier rental (importance sampling, a draw bank, a held-out density, a cohort, stiff models), `stiff-cards.json` for the stiff probe.

## Memory around a simulation

Open item. In the recorded study the device's arm of `simulate` (myelosuppression model, 256 subjects x 1,024 replicates) took 13.4 s, against 10.2 s in the first study, which ran on Windows itself with older code. The solves took less time than then; the host's work before and after them took 3.8 s more.

What was measured, on Linux in WSL 2 with the study's binary (commit `62aa3ac2d`, RTX 4070 SUPER, i9-10850K with 20 threads, 2026-12-26):

| Run | Whole, s | Before, in and after the solves, s | Page faults | Peak memory, GB |
|---|---:|---|---:|---:|
| Card, as shipped, two runs | 13.5 and 13.8 | 1.3, 1.9, 4.3 | 500,000 | 5.0 |
| Card, freed memory kept, one run | 8.8 | 0.4, 1.8, 0.8 | 27,000 | 5.2 |
| Processor, as shipped, one run | 26.9 | | 430,000 | 4.7 |
| Processor, freed memory kept, one run | 27.3 | | 4,900 | 4.8 |

"Kept" is three variables of glibc: `MALLOC_TRIM_THRESHOLD_` and `MALLOC_MMAP_THRESHOLD_` at 68719476736, `MALLOC_TOP_PAD_` at 1073741824. So the time goes into returning memory to the system and faulting it in again.

That check was repeated on 2026-12-29 with the limits set inside the binary (`mallopt` at the start of `main`, glibc only, skipped where the caller sets glibc's own variables) against the same source without them, three runs each (`data/memory-4070.jsonl`):

| Run | Without, s | With, s |
|---|---:|---:|
| `simulate`, myelosuppression, 262,144 items, card | 13.0 | 8.6 |
| `simulate`, indirect response, 262,144 items, card | 11.8 | 6.4 |
| posterior predictive simulation, 65,536 items, card | 3.8 | 2.3 |
| the same three on the threads | 23.4, 9.5, 6.2 | 23.3, 7.8, 6.1 |
| `simulate`, 2,048 items, card | 0.61 | 0.59 |

Every output had the same bytes, and peak memory was the same to 0.03% in the three largest runs. So it is set in the binary. Not known: whether Linux without WSL loses as much without it.

## Closed forms and NUTS on the card

Both were built so that a run can be given the card, not because the card is faster there (issue #480; `data/terms-nuts-4070.jsonl`, RTX 4070 SUPER against 20 threads, every card run the bytes of its run on the threads).

| Run | Threads, s | Card, s |
|---|---:|---:|
| Importance sampling, one-compartment oral, 24 subjects x 200 records, 24,000 items | 0.11 | 0.51 |
| the same, 1,000 x 8, 1,000,000 items | 0.17 | 0.96 |
| the same, 1,000 x 200, 1,000,000 items | 2.1 | 1.8 |
| the same, 10,000 x 8, 10,000,000 items | 1.7 | 5.6 |
| SAEM, 1,000 x 8 (6.6 of 7.0 million items on the card; the M-step's derivative passes on the threads) | 48.8 | 84.6 |

A closed form's term costs the processor about as much as handing it to a card does, so the card is ahead only at long records, and then barely. The kernel alone was 2.4 to 4.8 times as fast at long records (`data/values-4070.jsonl`); the rest of an item is the host's.

The other closed forms, the ported functions and the other optimizers were timed on the same machine on 2026-12-29 (`data/batch28-4070.jsonl`; every card run the bytes of its run on the threads):

| Run | Threads, s | Card, s |
|---|---:|---:|
| Importance sampling, two-compartment oral, 1,024,000 items | 0.68 | 1.73 |
| `simulate`, two-compartment oral, 1,024,000 items | 12.4 | 13.5 |
| Importance sampling, three-compartment infusion, 1,024,000 items | 0.82 | 2.02 |
| `simulate`, one-compartment oral, 1,024,000 items | 5.8 | 7.7 |
| Importance sampling, Michaelis-Menten elimination, 64,000 items | 0.10 | 0.61 |
| Importance sampling, matrix exponential, 64,000 items | 0.09 | 0.63 |
| `simulate`, an indirect response with `asin`, `atan` and the gamma functions in its right-hand side, 262,144 items | 168.0 | 8.6 |
| Importance sampling, the same model, 262,144 items | 159.2 | 6.9 |
| Laplace fit, `rtr`, contracted adjoint, 1,000 subjects, 3 iterations | 54.1 | 60.4 |
| Laplace fit, `rbfgs`, contracted adjoint, the same | 31.0 | 33.4 |
| Laplace fit, `natural-gradient`, forward gradient (mode searches on the card), the same | 93.5 | 98.1 |
| Laplace fit, `fisher`, forward gradient, the same | 50.4 | 55.6 |
| Laplace fit, `lbfgs`, 300 subjects, every state restored twice | 8.2 | 20.8 |

The function gate on the card held all 58 cases, none refused, 3,454,986 points equal. Not measured: zero-order elimination (the example run for it was zero-order absorption, whose items stayed on the threads) and the three-compartment simulation at 1,024,000 items (the timing program was killed there). In the fit with restored states only 1,800 of 32,609 items were solved on the card; the rest went to the threads, counted as "a record's action depends on the item", and why is not yet known.

| NUTS, myelosuppression, 4 chains, 12 transitions | Threads, forward, s | Threads, checkpointed adjoint, s | Card, checkpointed adjoint, s |
|---|---:|---:|---:|
| 24 subjects | 1.9 | 2.4 | 16.9 |
| 96 | 4.6 | 6.5 | 16.1 |
| 384 | 14.4 | 25.5 | 24.5 |
| 1,536 | 48.9 | 86.0 | 55.3 |

The card passes the same route on the threads at about 400 subjects and is 1.6 times as fast at 1,536. It does not pass the forward route on this model, which has ten coordinates: the backward pass pays where there are many parameters.

| NUTS, a 125-weight network (131 coordinates), 4 chains, 8 transitions | Threads, forward, s | Threads, checkpointed adjoint, s | Card, checkpointed adjoint, s | of which starting and compiling, s |
|---|---:|---:|---:|---:|
| 8 subjects | 22.6 | 1.3 | 46.6 | 14.7 |
| 64 | 34.6 | 4.0 | 66.0 | 26.7 |
| 256 | not run | 9.5 | 76.3 | 41.9 |
| 1,024 | not run | 33.0 | 100.0 | 34.5 |

On the network the gain is the route, not the card: the adjoint on the threads is 9 to 17 times as fast as forward sensitivities, with or without a device. The card gave the same bytes and was behind at every size on this machine. Its time is mostly not solving: a network's right-hand side branches (its activations), each branch a lane meets is recorded and compiled, which took 15 to 42 s of these short runs and would be paid once in a long one; and three items in ten went back to the engine for a branch not yet recorded. Without the compiling the card took 65 s against 33 s at 1,024 subjects. So for a network, `nuts` on this card is a choice that costs time, and whether a data-centre card or a long run changes that is not known. About one item in seven went back to the engine (a lane that met an unrecorded branch of the right-hand side, the smallest step or the step budget), each counted by its reason.

MIE bioequivalence was not built. A study has 24 to 40 subjects; its draws' terms are a closed form's, where the card is behind at that size, and its SIR arm is mode searches, whose passes were not faster on either card at 3,000 subjects (`laplace-fits.md`), far above a study's size. It is issue #505 now: it needs occasion effects and derived metrics on the device, which nothing here has.

## Processor or card

The question is for users who can take 64 or more cores as easily as a card. What is known:

- A card's time hardly grows with the number of subjects until it is full, and a run is a chain of launches that wait for each other. A processor's time grows with every subject. So size decides, and the method sets the size.
- The same card looks worse beside a better processor. SAEM at 1,000 subjects was 1.8 times as fast on an RTX 4070 SUPER as on 20 threads of an i9-10850K, and level on an A100 against 27 threads of an EPYC 7763.
- An H100 was 1.2 to 1.4 times as fast as an A100 on the three jobs tried.
- One fit uses one card. Several fits on several cards, one each by `CUDA_VISIBLE_DEVICES`, was run on two A100s (`data/two-cards-a100.jsonl`): two Laplace fits at once took 56.8 and 57.3 s at 1,000 subjects against 56.9 s for one alone, and 105.6 and 105.9 s against 94.2 s at 3,000, where the two share the host's 32 processors for the work around the solves. Each gave the bytes of its run on the threads.

What is missing: how each job scales from 8 to 128 threads, on processors named by model; one large fit against many small ones; and cost per job.
