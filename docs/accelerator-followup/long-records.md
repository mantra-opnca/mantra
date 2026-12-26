# Long dosing records on a card

Exploratory, not validation evidence: one run an arm. The myelosuppression model of the example library with
100 doses and 40 observations a subject, where the recorded study (`validation/accelerator_g3/`) has 3 doses
and 21 observations. RTX 4070 SUPER against 20 threads of an i9-10850K, Linux in WSL 2, `release` build of
commit `62aa3ac2d`, 2026-12-26. Seconds are the whole command, the card's start included. "Same" means both runs
ended, their outputs were equal bytes once times were removed, and the card solved items.

| Job | Subjects | Processor s | Card s | of which start | Processor over card | Items solved on the card | Bytes |
|---|---:|---:|---:|---:|---:|---:|---|
| `saem`, 2 chains, 7 iterations | 100 | 72.9 | 175.8 | 31.3 | 0.41 | 13,200 of 13,200 | same |
| `saem`, 2 chains, 7 iterations | 300 | 206.4 | 170.4 | 0.8 | 1.21 | 39,599 of 39,600 | same |
| `saem`, 2 chains, 7 iterations | 1,000 | 735.6 | 290.2 | 0.8 | 2.54 | 135,992 of 136,000 | same |
| `metropolis-gibbs`, 4 chains of 20 sweeps | 100 | 125.1 | 112.8 | 1.4 | 1.11 | 119,995 of 120,000 | same |
| `metropolis-gibbs`, 4 chains of 20 sweeps | 300 | 381.9 | 130.6 | 0.4 | 2.92 | 359,985 of 360,000 | same |
| `metropolis-gibbs`, 4 chains of 20 sweeps | 1,000 | 1,275.1 | 240.2 | 0.5 | 5.31 | 1,199,944 of 1,200,000 | same |
| `variational`, 4 draws, 20 steps | 100 | 93.8 | 56.9 | 3.2 | 1.65 | 16,200 of 16,200 | same |
| `variational`, 4 draws, 20 steps | 300 | 274.6 | 58.3 | 0.6 | 4.71 | 48,600 of 48,600 | same |
| `variational`, 4 draws, 20 steps | 1,000 | 915.4 | 138.9 | 0.6 | 6.59 | 162,000 of 162,000 | same |
| `complete_data_louis`, 4 chains, 2 burn-in sweeps, 4 draws | 100 | 87.0 | 47.8 | 0.7 | 1.82 | 20,793 of 20,800 | same |
| `complete_data_louis`, 4 chains, 2 burn-in sweeps, 4 draws | 300 | 254.7 | 115.9 | 0.7 | 2.20 | 62,368 of 62,400 | same |
| `complete_data_louis`, 4 chains, 2 burn-in sweeps, 4 draws | 1,000 | 846.4 | 299.8 | 0.7 | 2.82 | 207,909 of 208,000 | same |

- **At 300 and 1,000 subjects every job ended sooner on the card.** At 1,000: SAEM 2.5 times as fast, Louis 2.8, Gibbs
  5.3 and the variational fit 6.6. At 300: 1.2, 2.2, 2.9 and 4.7. At 100 SAEM ended later there (0.41) and the
  others 1.1 to 1.8 times as fast. One run an arm, on one consumer card.
- **The card's time grew less than the processor's.** From 100 to 1,000 subjects the processor took 9.7 to 10.2 times
  as long in every job. The card, its start left out, took 2.0 times as long for SAEM, 2.2 for Gibbs, 2.6 for the
  variational fit and 6.3 for Louis.
- **SAEM's start at 100 subjects, 31.3 s, was an empty store of kernels.** That run was the first job on a new store.
  The later runs used the same store and started in 0.8 s. The start does not explain SAEM's loss at 100
  subjects: without it the card still took 144.5 s against 72.9 s. What makes it that long was not measured.

**The 300 and 1,000 subjects are the same 100 records copied under other names.** So the rows show what size does and
not what a varied population does. No code reuses work between equal subjects. In the SAEM and variational
outputs at 300 subjects none of the first 100 copies has the numbers of its original, because every subject has
its own draws. Copies do share a dosing and sampling schedule. That may help the lanes of a batch a little, and was
not measured.

Items that went to the engine, at 100, 300 and 1,000 subjects: with "no recorded path of the right-hand side" 0, 1 and 8
for SAEM, 5, 15 and 56 for Gibbs, 6, 29 and 85 for Louis; on the step budget 1, 3 and 6 for Louis.

## Byte jobs that never got a comparison

Card against processor on the same card, commit `8d56dc3f9`, 2026-12-26. `odelong` is the same model with the same long
records at shifted starting values; `ode` has the study's records.

| Job | Why | Covered elsewhere? |
|---|---|---|
| Louis `odelong` 300 | CPU run passed 590 s; card took 295 s | at 100, 300 and 1,000 subjects, above |
| Louis ode 3000 | not reached | only at 300 subjects, same bytes |
| variational `odelong` 300 × 4 | stopped after 106 s for the handover | at 100, 300 and 1,000 subjects, above |
| variational ode 3000 × 4 | not reached | yes: same bytes on the PC and an A100, and in the recorded study |
| variational ode 300 × 32 | not reached | only with 4 draws, same bytes |
| large surface bank, ode 300 | not reached | smaller banks at 256 and 300 subjects, same bytes |
| SAEM ode 300 | not reached | yes: same bytes on an A100, and in the recorded study |
| SAEM `odelong` 300 | not reached | at 100, 300 and 1,000 subjects, above |

The rows are in `data/long-records.jsonl`; `data/long-records.py` wrote them (with longer time limits at 300 and 1,000).
