# GPU work that is not finished: where to pick it up

Notes from batch 24 (December 2026), for issues #480 and #483. What runs on a CUDA device today is in `docs/execution-contract.md`, "On a CUDA device"; recorded times are in `validation/accelerator_g3/`. The files here are designs, predictions and exploratory runs, not validation evidence.

| Work | State | Read | Code | First step | Stop if |
|---|---|---|---|---|---|
| Stiff models (#483) | Processor form built; a probe ran on two cards | `stiff.md` | `rodas4-static-bdf`; probe on `stiff-probe-483` | Profile the 4-state model, remove the small allocations around each step, time it again | The whole step stays over about twice the probe's cost against `bdf` |
| Laplace fits (#480, 3a) | Prototype of the gradient pass; no card run | `laplace-fits.md`, then `laplace-fits-design.md` | `laplace-prototype-480` | Time the prototype's passes on an A100 at 1,000 and 3,000 subjects | The new prediction is under 2x at 3,000 subjects |
| Memory around a simulation's solves (#480) | Cause found on one machine; nothing built | "Memory around a simulation" below | the binary's allocator settings; none changed | Repeat the check with the outputs compared, then set it inside the binary | The bytes differ, or a Linux machine without WSL gains nothing |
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

Not known: **the output bytes of these runs were not compared**; whether Linux without WSL loses as much; what the newer code adds; whether other commands that bring states back gain too.

First step: repeat the two card runs, three times each, and compare their outputs. If they are equal, set the same limits inside the binary at its start and time `simulate` and the posterior predictive simulation, with and without the card. Watch the peak memory of a long run, since memory kept is not given back.

## Processor or card

The question is for users who can take 64 or more cores as easily as a card. What is known:

- A card's time hardly grows with the number of subjects until it is full, and a run is a chain of launches that wait for each other. A processor's time grows with every subject. So size decides, and the method sets the size.
- The same card looks worse beside a better processor. SAEM at 1,000 subjects was 1.8 times as fast on an RTX 4070 SUPER as on 20 threads of an i9-10850K, and level on an A100 against 27 threads of an EPYC 7763.
- An H100 was 1.2 to 1.4 times as fast as an A100 on the three jobs tried.
- One fit uses one card. Several fits on several cards, one each by `CUDA_VISIBLE_DEVICES`, is untested.

What is missing: how each job scales from 8 to 128 threads, on processors named by model; one large fit against many small ones; and cost per job.
