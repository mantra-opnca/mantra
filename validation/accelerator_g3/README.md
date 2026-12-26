# Where a CUDA device overtakes the host's threads

Issues #425, #88, #480, #481, #484 and #485. Tier X, research. NVIDIA only, and one card was measured.

`mantra --device cuda` solves a run's batches of `generic_ode` items on the device: values, and where the
workload asks for them second-order derivatives and gradients. Everything else stays on the host. Its
results are the host's bits, or the item is solved by the engine. This study asks at which sizes the whole
command then ends sooner than the same command on all of the host's threads.

The cells, the limit and the claim were committed before the recorded run
([`protocol.json`](protocol.json)), after exploratory runs had been read. This is the second recorded run;
it replaces the first (2026-12-25, code `679970c68`), whose cells are all here again and whose report is in
the history (commit `8da06115b`). "Warm" leaves out the device's start and compilation, which the binary
reports; "cold" is the whole process. "Faster" means a warm ratio of at least 2.

<!-- environment:start -->
|  |  |
|---|---|
| Device | NVIDIA GeForce RTX 4070 SUPER, 12282 MiB, driver 617.42; its double precision runs at 1/64 of its single |
| Host processor | Intel(R) Core(TM) i9-10850K CPU @ 3.60GHz, 20 threads |
| System | Ubuntu 24.04.2 LTS in WSL 2 on Windows 11 Pro |
| Revision | code of `62aa3ac2d`, release build; the protocol of `202af8451` |
| Compiler | NVRTC 12.9, its store filled by the smoke run |
| Date | 2026-12-26 |
| Machine state | a personal machine with its usual desktop programs; nothing else started (0% load inside WSL before the run) |
<!-- environment:end -->

## Where it is faster

"Faster from" is the fewest items at which the device is faster with every larger measured cell faster too.

<!-- crossover:start -->
| model | workload | faster from (items) | warm ratios | cells with no ratio |
|:---|:---|---:|---:|---:|
| friberg-myelosuppression | importance | 32,768 | 1.22 to 10.43 | 0 |
| indirect-response-type-1 | importance | 262,144 | 0.59 to 4.95 | 0 |
| neural-w4 | importance | 32,768 | 0.64 to 6.12 | 0 |
| neural-w32 | importance | 32,768 | 1.07 to 3.69 | 0 |
| friberg-myelosuppression | simulate | 262,144 | 0.97 to 2.01 | 0 |
| indirect-response-type-1 | simulate | none | 0.60 to 0.98 | 0 |
| friberg-myelosuppression | importance-em | none | 0.97 to 0.97 | 0 |
| tolerance-moderator | npag | 16,384 | 1.00 to 2.37 | 0 |
| qsp-ligand-receptor-signal | cohort | none | 0.59 to 1.32 | 0 |
| qsp-ligand-receptor-signal | abc | none | 0.44 to 1.30 | 0 |
| qsp-ligand-receptor-signal | sensitivity | none | 0.54 to 1.69 | 0 |
| qsp-ligand-receptor-signal | surrogate | none | 0.62 to 1.21 | 0 |
| qsp-ligand-receptor-signal | search | none | 0.68 to 0.90 | 0 |
| friberg-myelosuppression | draw-bank | 32,768 | 1.34 to 9.05 | 0 |
| indirect-response-type-1 | draw-bank | 262,144 | 1.96 to 3.34 | 0 |
| friberg-myelosuppression | held-out | 8,192 | 2.08 to 10.37 | 0 |
| friberg-myelosuppression | predictive | none | 0.68 to 1.98 | 0 |
| friberg-myelosuppression | surface-bank | none | 0.52 to 1.34 | 0 |
| friberg-myelosuppression | sir | none | 1.40 to 1.64 | 0 |
| friberg-myelosuppression | importance-em-second | 2,048 | 1.29 to 2.25 | 0 |
| friberg-myelosuppression | saem | 2,000 | 0.13 to 3.24 | 0 |
| friberg-myelosuppression | metropolis-gibbs | 4,000 | 0.19 to 3.39 | 0 |
| friberg-myelosuppression | variational | 1,200 | 2.16 to 5.21 | 0 |
| friberg-myelosuppression | variational-encoder | 1,200 | 2.10 to 2.10 | 0 |
| friberg-myelosuppression | cma-es | none | 0.80 to 1.27 | 0 |
| friberg-myelosuppression | gage | none | 0.63 to 0.63 | 0 |
| friberg-myelosuppression | multistart | none | 0.72 to 0.72 | 0 |
| friberg-myelosuppression | ess | none | 0.60 to 0.60 | 0 |
<!-- crossover:end -->

![Warm ratio by items, one panel a model and workload](assets/crossover.png)

**Every cell gave the same bytes on both arms, and none failed.** Of 12.1 million items five passed the
device's step budget and were solved by the engine. 29 of the 82 cells are faster by the rule above, and
28 end later with the device than without, its start left out.

Where it is faster:

- **Work with many draws a subject gains most.** At its largest size, importance sampling is 10.4 times as
  fast for the myelosuppression model, 6.1 for the narrow network and 5.0 for the indirect-response model.
  A held-out density reaches 10.4 and a draw bank 9.0. Many draws a subject gain more than many subjects,
  because each subject's mode search stays on the host.
- **SAEM, Gibbs and variational fits gain with the number of subjects.** SAEM is 2.2 times as fast at 1,000
  subjects and 3.2 at 3,000. Gibbs is 1.8 at 300 and 3.4 at 1,000. A variational fit is 2.2 at 300 and 5.2 at
  3,000, and with an encoder 2.1 at 300.
- **NPAG** is 2.3 to 2.4 times as fast from 16,384 items.
- **Importance EM gains only where the method of its M-step is named** (`importance-em-second`): 2.25 times
  at 32 subjects. Most of the improvement there is not the device's. Naming the method took the host alone from
  48.3 s to 10.5 s, and the device then took it to 5.2 s.

Where it is not:

- **SAEM and Gibbs on few subjects are far slower on the device.** At 24 subjects SAEM took 13.0 s against
  1.6 s, and Gibbs 11.4 s against 2.1 s. SAEM's time in the solves was 11.9 s at 24 subjects and 13.6 s at
  300: it hardly falls with the subjects. At 300 subjects SAEM is level.
- **Population searches of a Laplace objective do not gain at these sizes.** At 100 subjects `gage` runs at
  0.63 of the host's speed, `multistart` at 0.72 and `ess` at 0.60. `cma-es` is 0.80 at 300 subjects and 1.27
  at 1,000.
- **A surface bank and SIR stay under 2.** The bank is 0.52 at 32 subjects and 1.34 at 256; SIR is 1.40
  and 1.64.
- **The QSP commands never reach 2.** Cohorts, surrogate cohorts, ABC and sensitivity designs are slower on
  the device at the two smaller sizes, and 1.2 to 1.7 times as fast at the largest. A cost search is
  slower at every size, 0.90 at best.
- **Simulation gains little.** The larger model reaches 2.0 at 262,144 items only, and the smaller model is
  slower on the device at every size. A posterior predictive simulation ends just under 2 at 65,536 items.
- **Importance EM without its M-step's method named** is slower at both sizes (0.97): its time is in
  second-order solves that stay on the threads.

### Simulation was faster in the first run

The first run ran on Windows itself; this one ran on Linux, in WSL 2 on the same machine, with newer code.
For the larger model at 262,144 items the device's arm went from 10.2 s to 13.4 s and the ratio from 2.7 to
2.0; at 32,768 items the ratio went from 2.5 to 1.7. The solves took less time than before (1.9 s against
2.4 s). The loss is in the host's work around them, before (1.4 s against 0.6 s) and after (4.1 s against
1.1 s).

The extra time is spent on memory. A simulation brings every state back to the host. In a check after the
recorded run (one run with the setting, the same binary and cell, not part of this study), glibc was told
to keep freed memory instead of returning it to the system. The device's arm then took 8.8 s instead of 13.5 to 13.8 s,
page faults fell from about 500,000 to 27,000, and the host's arm did not change (27.3 s against 26.9 s).
Whether a Linux machine without WSL loses as much, and what the newer code adds, was not measured. The
settings were `MALLOC_TRIM_THRESHOLD_` and `MALLOC_MMAP_THRESHOLD_` at 68719476736, and
`MALLOC_TOP_PAD_` at 1073741824.

## What a faster card could change

This card's double precision is slow, so the table's "at most" gives what a cell could reach if the
solves took no time at all. It is an upper limit, worked out from the times the binary reports, not a
measurement of another card. For the shortest runs it is loose.

- 28 of the 53 cells under 2 stay there whatever the card, because the host's own work holds them back.
  Among them are the smaller model's simulations, importance EM without its method named, Gibbs at 24
  subjects, `cma-es`, `multistart`, `ess`, and every QSP cell but the largest sensitivity design.
- The other 25 could pass 2. The ones that take the host longest are SIR, the surface bank, Gibbs and SAEM
  at 300 subjects, the wide network at 256 subjects, `gage` at 100, and the largest sensitivity design.

An A100 and an H100 ran some of these workloads outside this study, beside other processors:
[`docs/accelerator-followup/`](../../docs/accelerator-followup/README.md) holds those rows.

## Every cell

Seconds are the faster of two runs.

<!-- cells:start -->
| model | workload | subjects | draws | items | host s | device s | cold ratio | warm ratio | at most, solves free | solved on the device | left to the engine |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| friberg-myelosuppression | importance | 32 | 64 | 2,048 | 0.29 | 0.65 | 0.44 | 1.22 | 2.82 | 2,048 | 0 |
| friberg-myelosuppression | importance | 32 | 1,024 | 32,768 | 2.61 | 0.94 | 2.78 | 5.09 | 13.42 | 32,768 | 0 |
| friberg-myelosuppression | importance | 32 | 16,384 | 524,288 | 43.98 | 4.63 | 9.49 | 10.43 | 40.79 | 524,288 | 0 |
| friberg-myelosuppression | importance | 256 | 64 | 16,384 | 1.88 | 1.45 | 1.30 | 1.84 | 2.38 | 16,384 | 0 |
| friberg-myelosuppression | importance | 256 | 1,024 | 262,144 | 22.19 | 4.12 | 5.38 | 6.02 | 17.34 | 262,143 | 1 |
| friberg-myelosuppression | importance | 2048 | 64 | 131,072 | 16.65 | 8.09 | 2.06 | 2.17 | 2.52 | 131,072 | 0 |
| indirect-response-type-1 | importance | 32 | 64 | 2,048 | 0.08 | 0.55 | 0.15 | 0.59 | 3.78 | 2,048 | 0 |
| indirect-response-type-1 | importance | 32 | 1,024 | 32,768 | 0.50 | 0.66 | 0.75 | 2.00 | 5.08 | 32,768 | 0 |
| indirect-response-type-1 | importance | 32 | 16,384 | 524,288 | 8.09 | 2.06 | 3.93 | 4.95 | 8.66 | 524,288 | 0 |
| indirect-response-type-1 | importance | 256 | 64 | 16,384 | 0.43 | 0.76 | 0.56 | 1.23 | 1.87 | 16,384 | 0 |
| indirect-response-type-1 | importance | 256 | 1,024 | 262,144 | 4.15 | 1.51 | 2.75 | 3.81 | 6.20 | 262,144 | 0 |
| indirect-response-type-1 | importance | 2048 | 64 | 131,072 | 3.59 | 2.72 | 1.32 | 1.53 | 1.76 | 131,072 | 0 |
| neural-w4 | importance | 4 | 64 | 256 | 0.10 | 0.57 | 0.18 | 0.64 | 2.93 | 256 | 0 |
| neural-w4 | importance | 32 | 64 | 2,048 | 0.18 | 0.62 | 0.29 | 0.92 | 2.38 | 2,048 | 0 |
| neural-w4 | importance | 32 | 1,024 | 32,768 | 1.24 | 0.84 | 1.48 | 2.97 | 6.75 | 32,768 | 0 |
| neural-w4 | importance | 32 | 16,384 | 524,288 | 20.19 | 3.71 | 5.44 | 6.12 | 14.55 | 524,288 | 0 |
| neural-w4 | importance | 256 | 64 | 16,384 | 0.86 | 1.02 | 0.84 | 1.43 | 2.14 | 16,384 | 0 |
| neural-w4 | importance | 256 | 1,024 | 262,144 | 9.63 | 2.47 | 3.90 | 4.69 | 9.38 | 262,144 | 0 |
| neural-w4 | importance | 2048 | 64 | 131,072 | 7.46 | 4.14 | 1.80 | 2.00 | 2.40 | 131,072 | 0 |
| neural-w32 | importance | 4 | 64 | 256 | 3.24 | 3.72 | 0.87 | 1.07 | 1.24 | 256 | 0 |
| neural-w32 | importance | 32 | 64 | 2,048 | 4.83 | 4.66 | 1.04 | 1.22 | 1.43 | 2,048 | 0 |
| neural-w32 | importance | 32 | 1,024 | 32,768 | 30.11 | 8.85 | 3.40 | 3.69 | 5.92 | 32,768 | 0 |
| neural-w32 | importance | 256 | 64 | 16,384 | 23.47 | 14.37 | 1.63 | 1.71 | 2.01 | 16,384 | 0 |
| friberg-myelosuppression | simulate | 32 | 64 | 2,048 | 0.20 | 0.61 | 0.33 | 0.97 | 3.87 | 2,048 | 0 |
| friberg-myelosuppression | simulate | 32 | 1,024 | 32,768 | 3.01 | 2.16 | 1.39 | 1.72 | 2.18 | 32,768 | 0 |
| friberg-myelosuppression | simulate | 256 | 1,024 | 262,144 | 26.07 | 13.43 | 1.94 | 2.01 | 2.35 | 262,144 | 0 |
| indirect-response-type-1 | simulate | 32 | 64 | 2,048 | 0.10 | 0.61 | 0.16 | 0.60 | 1.17 | 2,048 | 0 |
| indirect-response-type-1 | simulate | 32 | 1,024 | 32,768 | 1.19 | 1.96 | 0.61 | 0.80 | 0.86 | 32,768 | 0 |
| indirect-response-type-1 | simulate | 256 | 1,024 | 262,144 | 11.04 | 11.63 | 0.95 | 0.98 | 1.03 | 262,144 | 0 |
| friberg-myelosuppression | importance-em | 8 | 64 | 512 | 16.29 | 17.17 | 0.95 | 0.97 | 1.01 | 2,048 | 0 |
| friberg-myelosuppression | importance-em | 32 | 64 | 2,048 | 48.34 | 50.27 | 0.96 | 0.97 | 0.99 | 8,192 | 0 |
| tolerance-moderator | npag | 32 | 64 | 2,048 | 0.21 | 0.59 | 0.36 | 1.00 | 6.09 | 7,392 | 0 |
| tolerance-moderator | npag | 32 | 1,024 | 32,768 | 0.88 | 0.79 | 1.12 | 2.37 | 5.34 | 41,216 | 0 |
| tolerance-moderator | npag | 256 | 64 | 16,384 | 1.25 | 0.95 | 1.32 | 2.32 | 3.91 | 58,112 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 2,000 | 2,000 | 0.23 | 0.80 | 0.29 | 0.59 | 1.03 | 10,000 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 10,000 | 10,000 | 1.07 | 1.86 | 0.58 | 0.74 | 0.91 | 50,000 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 50,000 | 50,000 | 5.75 | 4.78 | 1.20 | 1.32 | 1.64 | 250,000 | 0 |
| qsp-ligand-receptor-signal | abc | 1 | 100 | 100 | 0.27 | 1.02 | 0.27 | 0.44 | 0.90 | 16,495 | 0 |
| qsp-ligand-receptor-signal | abc | 1 | 1,000 | 1,000 | 1.92 | 2.60 | 0.74 | 0.89 | 1.22 | 139,230 | 0 |
| qsp-ligand-receptor-signal | abc | 1 | 4,000 | 4,000 | 9.69 | 7.88 | 1.23 | 1.30 | 1.55 | 490,005 | 0 |
| qsp-ligand-receptor-signal | sensitivity | 1 | 8 | 2,048 | 0.22 | 0.80 | 0.27 | 0.54 | 0.90 | 10,240 | 0 |
| qsp-ligand-receptor-signal | sensitivity | 1 | 11 | 16,384 | 1.63 | 2.34 | 0.70 | 0.84 | 1.05 | 81,920 | 0 |
| qsp-ligand-receptor-signal | sensitivity | 1 | 14 | 131,072 | 14.04 | 8.70 | 1.61 | 1.69 | 2.12 | 655,360 | 0 |
| qsp-ligand-receptor-signal | surrogate | 1 | 2,000 | 2,000 | 0.28 | 0.88 | 0.32 | 0.62 | 0.98 | 9,995 | 0 |
| qsp-ligand-receptor-signal | surrogate | 1 | 10,000 | 10,000 | 1.22 | 2.04 | 0.60 | 0.75 | 0.94 | 49,970 | 0 |
| qsp-ligand-receptor-signal | surrogate | 1 | 50,000 | 50,000 | 6.24 | 5.57 | 1.12 | 1.21 | 1.47 | 249,710 | 0 |
| qsp-ligand-receptor-signal | search | 1 | 100 | 100 | 0.14 | 0.61 | 0.23 | 0.68 | 1.76 | 800 | 0 |
| qsp-ligand-receptor-signal | search | 1 | 1,000 | 1,000 | 0.24 | 0.74 | 0.32 | 0.72 | 1.27 | 8,000 | 0 |
| qsp-ligand-receptor-signal | search | 1 | 10,000 | 10,000 | 1.74 | 2.36 | 0.74 | 0.90 | 1.10 | 80,000 | 0 |
| friberg-myelosuppression | draw-bank | 32 | 64 | 2,048 | 0.25 | 0.60 | 0.42 | 1.34 | 5.53 | 2,048 | 0 |
| friberg-myelosuppression | draw-bank | 32 | 1,024 | 32,768 | 2.86 | 0.90 | 3.17 | 5.81 | 18.25 | 32,768 | 0 |
| friberg-myelosuppression | draw-bank | 32 | 8,192 | 262,144 | 22.74 | 2.89 | 7.87 | 9.05 | 27.45 | 262,144 | 0 |
| friberg-myelosuppression | draw-bank | 256 | 256 | 65,536 | 5.80 | 1.44 | 4.03 | 5.66 | 11.40 | 65,536 | 0 |
| indirect-response-type-1 | draw-bank | 32 | 1,024 | 32,768 | 0.61 | 0.73 | 0.84 | 1.96 | 4.02 | 32,768 | 0 |
| indirect-response-type-1 | draw-bank | 32 | 8,192 | 262,144 | 4.33 | 1.71 | 2.54 | 3.34 | 4.91 | 262,144 | 0 |
| friberg-myelosuppression | held-out | 32 | 1 | 8,192 | 0.86 | 0.83 | 1.03 | 2.08 | 3.49 | 8,192 | 0 |
| friberg-myelosuppression | held-out | 32 | 8 | 65,536 | 5.67 | 1.34 | 4.23 | 6.29 | 14.65 | 65,536 | 0 |
| friberg-myelosuppression | held-out | 32 | 64 | 524,288 | 44.34 | 4.70 | 9.43 | 10.37 | 40.00 | 524,288 | 0 |
| friberg-myelosuppression | predictive | 32 | 8 | 1,024 | 0.12 | 0.60 | 0.20 | 0.68 | 3.06 | 1,024 | 0 |
| friberg-myelosuppression | predictive | 32 | 1 | 8,192 | 0.79 | 0.93 | 0.85 | 1.50 | 2.39 | 8,192 | 0 |
| friberg-myelosuppression | predictive | 256 | 1 | 65,536 | 6.81 | 3.85 | 1.77 | 1.98 | 2.37 | 65,536 | 0 |
| friberg-myelosuppression | surface-bank | 32 | 64 | 2,048 | 7.17 | 14.15 | 0.51 | 0.52 | 2.15 | 50,000 | 0 |
| friberg-myelosuppression | surface-bank | 256 | 64 | 16,384 | 52.91 | 40.01 | 1.32 | 1.34 | 2.63 | 315,973 | 0 |
| friberg-myelosuppression | sir | 32 | 200 | 6,400 | 16.10 | 11.91 | 1.35 | 1.40 | 3.24 | 113,672 | 0 |
| friberg-myelosuppression | sir | 256 | 200 | 51,200 | 135.80 | 83.27 | 1.63 | 1.64 | 3.30 | 941,162 | 0 |
| friberg-myelosuppression | importance-em-second | 8 | 64 | 512 | 3.52 | 3.24 | 1.09 | 1.29 | 7.32 | 5,118 | 0 |
| friberg-myelosuppression | importance-em-second | 32 | 64 | 2,048 | 10.48 | 5.16 | 2.03 | 2.25 | 8.38 | 20,476 | 0 |
| friberg-myelosuppression | saem | 24 | 2 | 48 | 1.61 | 12.99 | 0.12 | 0.13 | 2.54 | 3,264 | 0 |
| friberg-myelosuppression | saem | 300 | 2 | 600 | 15.68 | 16.49 | 0.95 | 1.00 | 6.61 | 41,400 | 0 |
| friberg-myelosuppression | saem | 1000 | 2 | 2,000 | 52.98 | 25.03 | 2.12 | 2.19 | 7.78 | 138,000 | 0 |
| friberg-myelosuppression | saem | 3000 | 2 | 6,000 | 169.82 | 53.12 | 3.20 | 3.24 | 8.13 | 425,999 | 1 |
| friberg-myelosuppression | metropolis-gibbs | 24 | 4 | 96 | 2.11 | 11.42 | 0.18 | 0.19 | 0.72 | 28,800 | 0 |
| friberg-myelosuppression | metropolis-gibbs | 300 | 4 | 1,200 | 27.58 | 15.74 | 1.75 | 1.80 | 5.06 | 359,999 | 1 |
| friberg-myelosuppression | metropolis-gibbs | 1000 | 4 | 4,000 | 94.29 | 28.26 | 3.34 | 3.39 | 7.84 | 1,199,998 | 2 |
| friberg-myelosuppression | variational | 300 | 4 | 1,200 | 19.30 | 9.45 | 2.04 | 2.16 | 25.10 | 48,600 | 0 |
| friberg-myelosuppression | variational | 3000 | 4 | 12,000 | 198.75 | 38.67 | 5.14 | 5.21 | 35.02 | 486,000 | 0 |
| friberg-myelosuppression | variational-encoder | 300 | 4 | 1,200 | 59.76 | 28.98 | 2.06 | 2.10 | 3.20 | 123,000 | 0 |
| friberg-myelosuppression | cma-es | 300 | 9 | 2,700 | 26.94 | 34.01 | 0.79 | 0.80 | 1.90 | 111,820 | 0 |
| friberg-myelosuppression | cma-es | 1000 | 9 | 9,000 | 90.29 | 71.74 | 1.26 | 1.27 | 1.97 | 373,264 | 0 |
| friberg-myelosuppression | gage | 100 | 20 | 2,000 | 19.36 | 31.00 | 0.62 | 0.63 | 2.57 | 90,011 | 0 |
| friberg-myelosuppression | multistart | 100 | 16 | 1,600 | 20.55 | 28.98 | 0.71 | 0.72 | 1.36 | 35,324 | 0 |
| friberg-myelosuppression | ess | 100 | 5 | 2,000 | 33.39 | 55.93 | 0.60 | 0.60 | 1.82 | 107,212 | 0 |
<!-- cells:end -->

## What a first run costs

Seconds of the device's start and compilation in the smoke cells: the first run of each, begun with an
empty store of compiled kernels, and the second, which finds them there. A model's later workloads can
reuse what its earlier ones compiled.

<!-- starts:start -->
| model | workload | first run | second run |
|:---|:---|---:|---:|
| friberg-myelosuppression | importance | 1.6 | 0.4 |
| indirect-response-type-1 | importance | 1.4 | 0.4 |
| neural-w4 | importance | 1.5 | 0.4 |
| neural-w32 | importance | 12.5 | 0.7 |
| friberg-myelosuppression | simulate | 1.4 | 0.4 |
| indirect-response-type-1 | simulate | 1.2 | 0.4 |
| friberg-myelosuppression | importance-em | 0.4 | 0.4 |
| tolerance-moderator | npag | 1.4 | 0.4 |
| qsp-ligand-receptor-signal | cohort | 1.3 | 0.4 |
| qsp-ligand-receptor-signal | abc | 0.4 | 0.4 |
| qsp-ligand-receptor-signal | sensitivity | 0.4 | 0.4 |
| qsp-ligand-receptor-signal | surrogate | 0.4 | 0.4 |
| qsp-ligand-receptor-signal | search | 0.4 | 0.4 |
| friberg-myelosuppression | draw-bank | 0.4 | 0.4 |
| indirect-response-type-1 | draw-bank | 0.4 | 0.4 |
| friberg-myelosuppression | held-out | 0.4 | 0.4 |
| friberg-myelosuppression | predictive | 0.4 | 0.4 |
| friberg-myelosuppression | surface-bank | 4.1 | 0.5 |
| friberg-myelosuppression | sir | 0.5 | 0.5 |
| friberg-myelosuppression | importance-em-second | 13.7 | 0.5 |
| friberg-myelosuppression | saem | 18.0 | 0.8 |
| friberg-myelosuppression | metropolis-gibbs | 0.4 | 0.4 |
| friberg-myelosuppression | variational | 3.2 | 0.5 |
| friberg-myelosuppression | variational-encoder | 0.5 | 0.5 |
| friberg-myelosuppression | cma-es | 0.5 | 0.5 |
| friberg-myelosuppression | gage | 0.4 | 0.5 |
| friberg-myelosuppression | multistart | 0.4 | 0.5 |
| friberg-myelosuppression | ess | 0.5 | 0.5 |
<!-- starts:end -->

**What it does not show.** Both arms name `tsit45_jet`, an explicit stepper; the default (`bdf`) is refused
on the device and is not compared, so nothing here speaks for a stiff model. SAEM, Gibbs, the variational
fits and the searches ran a short, stated amount of work, so they time an iteration and not a finished fit.
Another card, host or model may cross elsewhere.

To run it, on a host with a CUDA device and NVRTC 12.9, with `neural_case.py` having written the two
networks and `CUDA_CACHE_PATH` naming a new empty folder: `crossover.py --mantra BIN --models DIRS --work
DIR --out SMOKE --protocol protocol.json --mode smoke`, then the same with `--mode full` and another
`--out`. Then `validation/scripts/render_accelerator_g3.py . --rows ROWS --smoke SMOKE --environment FILE`
here.
