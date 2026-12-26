# Long dosing records on a card

Exploratory, not validation evidence: one run an arm. The myelosuppression model of the example library with
100 doses and 40 observations a subject, where the recorded study (`validation/accelerator_g3/`) has 3 doses
and 21 observations. RTX 4070 SUPER against 20 threads of an i9-10850K, Linux in WSL 2, `release` build of
commit `62aa3ac2d`, 2026-12-26. Seconds are the whole command, the card's start included. "Same" means both runs
ended, their outputs were equal bytes once times were removed, and the card solved items.

| Job | Subjects | Processor s | Card s | of which start | Items solved on the card | Bytes |
|---|---:|---:|---:|---:|---:|---|
| `saem`, 2 chains, 7 iterations | 100 | 72.9 | 175.8 | 31.3 | 13,200 of 13,200 | same |
| `metropolis-gibbs`, 4 chains of 20 sweeps | 100 | 125.1 | 112.8 | 1.4 | 119,995 of 120,000 | same |
| `variational`, 4 draws, 20 steps | 100 | 93.8 | 56.9 | 3.2 | 16,200 of 16,200 | same |
| `complete_data_louis`, 4 chains, 2 burn-in sweeps, 4 draws | 100 | 87.0 | 47.8 | 0.7 | 20,793 of 20,800 | same |
| the same four | 300 | running | | | | |
| the same four | 1,000 | running | | | | |

**The table is open.** 100 subjects do not stand for the case that matters, hundreds or thousands of patients
with long records, so nothing is concluded from these four rows alone. The rows at 300 and 1,000 subjects
repeat the same 100 subjects under other names.

SAEM is the one job here that ended later on the card. Its start, with an empty store of kernels, was 31.3 s. That
leaves 144.5 s on the card against 72.9 s, and why is not known. 164.9 s of the run were spent in the solves,
compilation included.

The items that went to the engine: 5 for Gibbs and 6 for Louis with "no recorded path of the right-hand side",
and 1 for Louis on the step budget.

## Byte jobs that never got a comparison

Card against processor on the same card, commit `8d56dc3f9`, 2026-12-26. `odelong` is the same model with the same long
records at shifted starting values; `ode` has the study's records.

| Job | Why | Covered elsewhere? |
|---|---|---|
| Louis `odelong` 300 | CPU run passed 590 s; card took 295 s | at 100 subjects, above |
| Louis ode 3000 | not reached | only at 300 subjects, same bytes |
| variational `odelong` 300 × 4 | stopped after 106 s for the handover | at 100 subjects, above |
| variational ode 3000 × 4 | not reached | yes: same bytes on the PC and an A100, and in the recorded study |
| variational ode 300 × 32 | not reached | only with 4 draws, same bytes |
| large surface bank, ode 300 | not reached | smaller banks at 256 and 300 subjects, same bytes |
| SAEM ode 300 | not reached | yes: same bytes on an A100, and in the recorded study |
| SAEM `odelong` 300 | not reached | at 100 subjects, above |

The rows are in `data/long-records.jsonl`; `data/long-records.py` wrote them.
