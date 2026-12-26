# Where a CUDA device overtakes the host's threads

Issues #425 and #88. Tier X, research. NVIDIA only, and one card was measured.

`mantra --device cuda` solves a run's batches of `generic_ode` items on the device and leaves everything
else on the host. Its results are the host's bits, or the item is solved by the engine. This study asks
at which sizes the whole command then ends sooner than the same command on all of the host's threads.

The cells, the limit and the claim were committed before the recorded run
([`protocol.json`](protocol.json)), after exploratory runs had been read. "Warm" leaves out the device's
start and compilation, which the binary reports; "cold" is the whole process. "Faster" means a warm ratio
of at least 2.

<!-- environment:start -->
|  |  |
|---|---|
| Device | NVIDIA GeForce RTX 4070 SUPER, 12 GB, driver 617.42; its double precision runs at 1/64 of its single |
| Host processor | Intel Core i9-10850K, 20 threads |
| System | Windows 11 Pro |
| Revision | code of `679970c68`, release build; the protocol of `9f6b290dd` |
| Date | 2026-12-25 |
| Machine state | a personal machine, not idle (about 14% processor load before the run) |
<!-- environment:end -->

## Where it is faster

"Faster from" is the fewest items at which the device is faster with every larger measured cell faster too.

<!-- crossover:start -->
| model | workload | faster from (items) | warm ratios | cells with no ratio |
|:---|:---|---:|---:|---:|
| friberg-myelosuppression | importance | 32,768 | 1.36 to 7.47 | 0 |
| indirect-response-type-1 | importance | 262,144 | 0.85 to 3.05 | 0 |
| neural-w4 | importance | 262,144 | 0.91 to 3.84 | 0 |
| neural-w32 | importance | 32,768 | 1.01 to 2.46 | 0 |
| friberg-myelosuppression | simulate | 32,768 | 1.26 to 2.73 | 0 |
| indirect-response-type-1 | simulate | none | 0.82 to 1.23 | 0 |
| friberg-myelosuppression | importance-em | none | 0.98 to 0.99 | 0 |
| tolerance-moderator | npag | 16,384 | 1.33 to 2.21 | 0 |
| qsp-ligand-receptor-signal | cohort | none | 0.80 to 0.90 | 0 |
<!-- crossover:end -->

![Warm ratio by items, one panel a model and workload](assets/crossover.png)

- **Every cell gave the same bytes on both arms, and none failed.** One item in the whole study passed the
  device's step budget and was solved by the engine.
- **Importance sampling gains most**, from 32,768 items for the myelosuppression model and the wide
  network, and from 262,144 for the other two. The best cell is between 7 and 8 times faster. Many draws a
  subject gain more than many subjects, because each subject's mode search stays on the host.
- **Simulation gains for the larger model only.** For the small one, most of the run is outside the solves.
- **NPAG** gains from 16,384 items.
- **QSP cohorts and importance EM are slower on the device at every size.** A cohort's candidates cost the
  host too little. For this model importance EM spends its time in the second-order derivative solves of its
  M-step, which the device does not take.
- **Network training batches do not gain.** At 256 value solves, a training batch's size, both networks are
  level with the host at best. No device gradient was built for that reason. That is an inference from
  value solves: no device gradient exists or was timed.

## What a faster card could change

This card's double precision is slow, so the table's last ratio gives the most a cell could reach if the
solves took no time at all. It is an upper limit, worked out from the times the binary reports, not a
measurement of another card. For the shortest runs it is loose.

- Cohorts, importance EM, the small model's larger simulations and the wide network below 32,768 items
  stay under 2 whatever the card. Work on the host holds them back.
- Ten cells under 2 could pass it. The host ends nine of them within about two seconds; the other is the
  narrow network at 2,048 subjects.
- A cell already faster could gain up to about 2.5 times more.

So a faster card could move a crossover to smaller runs, and would not bring in a workload that gains
nothing here. No other card was rented to confirm this.

## Every cell

Seconds are the faster of two runs.

<!-- cells:start -->
| model | workload | subjects | draws | host s | device s | cold ratio | warm ratio | at most, solves free | solved on the device | left to the engine |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| friberg-myelosuppression | importance | 32 | 64 | 0.33 | 0.73 | 0.45 | 1.36 | 2.63 | 2,048 | 0 |
| friberg-myelosuppression | importance | 32 | 1,024 | 2.74 | 1.10 | 2.48 | 4.44 | 9.34 | 32,768 | 0 |
| friberg-myelosuppression | importance | 32 | 16,384 | 46.93 | 6.76 | 6.94 | 7.47 | 16.57 | 524,288 | 0 |
| friberg-myelosuppression | importance | 256 | 64 | 2.14 | 1.57 | 1.36 | 1.97 | 2.51 | 16,384 | 0 |
| friberg-myelosuppression | importance | 256 | 1,024 | 22.99 | 5.29 | 4.35 | 4.79 | 11.39 | 262,143 | 1 |
| friberg-myelosuppression | importance | 2048 | 64 | 17.28 | 8.61 | 2.01 | 2.13 | 2.46 | 131,072 | 0 |
| indirect-response-type-1 | importance | 32 | 64 | 0.13 | 0.53 | 0.24 | 0.85 | 2.08 | 2,048 | 0 |
| indirect-response-type-1 | importance | 32 | 1,024 | 0.57 | 0.67 | 0.85 | 1.94 | 3.48 | 32,768 | 0 |
| indirect-response-type-1 | importance | 32 | 16,384 | 8.46 | 3.15 | 2.69 | 3.05 | 4.18 | 524,288 | 0 |
| indirect-response-type-1 | importance | 256 | 64 | 0.56 | 0.77 | 0.72 | 1.44 | 1.97 | 16,384 | 0 |
| indirect-response-type-1 | importance | 256 | 1,024 | 4.29 | 2.00 | 2.15 | 2.66 | 3.62 | 262,144 | 0 |
| indirect-response-type-1 | importance | 2048 | 64 | 3.81 | 2.86 | 1.33 | 1.53 | 1.71 | 131,072 | 0 |
| neural-w4 | importance | 4 | 64 | 0.16 | 0.62 | 0.26 | 0.91 | 2.15 | 256 | 0 |
| neural-w4 | importance | 32 | 64 | 0.33 | 0.76 | 0.44 | 1.05 | 1.56 | 2,048 | 0 |
| neural-w4 | importance | 32 | 1,024 | 1.34 | 1.06 | 1.26 | 2.20 | 3.60 | 32,768 | 0 |
| neural-w4 | importance | 32 | 16,384 | 19.31 | 5.47 | 3.53 | 3.84 | 6.68 | 524,288 | 0 |
| neural-w4 | importance | 256 | 64 | 1.10 | 1.15 | 0.95 | 1.55 | 2.12 | 16,384 | 0 |
| neural-w4 | importance | 256 | 1,024 | 9.29 | 3.40 | 2.74 | 3.16 | 5.11 | 262,144 | 0 |
| neural-w4 | importance | 2048 | 64 | 7.09 | 4.40 | 1.61 | 1.80 | 2.12 | 131,072 | 0 |
| neural-w32 | importance | 4 | 64 | 4.98 | 10.82 | 0.46 | 1.01 | 1.13 | 256 | 0 |
| neural-w32 | importance | 32 | 64 | 13.14 | 18.01 | 0.73 | 1.10 | 1.17 | 2,048 | 0 |
| neural-w32 | importance | 32 | 1,024 | 47.73 | 25.23 | 1.89 | 2.46 | 2.97 | 32,768 | 0 |
| neural-w32 | importance | 256 | 64 | 38.02 | 30.94 | 1.23 | 1.52 | 1.65 | 16,384 | 0 |
| friberg-myelosuppression | simulate | 32 | 64 | 0.23 | 0.66 | 0.35 | 1.26 | 5.02 | 2,048 | 0 |
| friberg-myelosuppression | simulate | 32 | 1,024 | 3.11 | 1.75 | 1.78 | 2.45 | 3.51 | 32,768 | 0 |
| friberg-myelosuppression | simulate | 256 | 1,024 | 26.41 | 10.15 | 2.60 | 2.73 | 3.51 | 262,144 | 0 |
| indirect-response-type-1 | simulate | 32 | 64 | 0.11 | 0.52 | 0.20 | 0.82 | 2.29 | 2,048 | 0 |
| indirect-response-type-1 | simulate | 32 | 1,024 | 1.15 | 1.38 | 0.83 | 1.17 | 1.36 | 32,768 | 0 |
| indirect-response-type-1 | simulate | 256 | 1,024 | 9.33 | 7.96 | 1.17 | 1.23 | 1.34 | 262,144 | 0 |
| friberg-myelosuppression | importance-em | 8 | 64 | 14.58 | 15.40 | 0.95 | 0.98 | 1.03 | 2,048 | 0 |
| friberg-myelosuppression | importance-em | 32 | 64 | 45.71 | 46.59 | 0.98 | 0.99 | 1.01 | 8,192 | 0 |
| tolerance-moderator | npag | 32 | 64 | 0.20 | 0.56 | 0.36 | 1.33 | 5.64 | 7,392 | 0 |
| tolerance-moderator | npag | 32 | 1,024 | 0.86 | 0.79 | 1.10 | 2.20 | 4.35 | 41,216 | 0 |
| tolerance-moderator | npag | 256 | 64 | 1.38 | 1.03 | 1.34 | 2.21 | 3.36 | 58,112 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 2,000 | 0.31 | 0.81 | 0.38 | 0.80 | 1.20 | 10,000 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 10,000 | 1.35 | 2.12 | 0.64 | 0.80 | 0.97 | 50,000 | 0 |
| qsp-ligand-receptor-signal | cohort | 1 | 50,000 | 6.95 | 8.17 | 0.85 | 0.90 | 1.05 | 250,000 | 0 |
<!-- cells:end -->

## What a first run costs

Seconds of the device's start and compilation in the smoke cells: the first run of each, begun with an
empty store of compiled kernels, and the second, which finds them there. A model's later workloads can
reuse what its earlier ones compiled.

<!-- starts:start -->
<!-- starts:end -->

**What it does not show.** The device runs explicit steppers on value solves only, so both arms name
`tsit45_jet`; the default stepper (`bdf`) is refused there and is not compared. Another card, host or model
may cross elsewhere.

To run it, on a host with a CUDA device and NVRTC 12.9, with `neural_case.py` having written the two
networks and `CUDA_CACHE_PATH` naming a new empty folder: `crossover.py --mantra BIN --models DIRS --work
DIR --out SMOKE --protocol protocol.json --mode smoke`, then the same with `--mode full` and another
`--out`. Then `validation/scripts/render_accelerator_g3.py . --rows ROWS --smoke SMOKE --environment FILE`
here.
