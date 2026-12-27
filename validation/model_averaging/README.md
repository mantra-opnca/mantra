# Model averaging over repeated studies (issue #322)

<!-- Rendered by validation/scripts/model_averaging_study.py from its report. Do not edit by hand. -->

`mantra average-models` ([docs/model-averaging.md](../../docs/model-averaging.md)) on data simulated in NumPy. Each study is fitted by every candidate. Its answers are the lowest-AIC fit alone, equal weights, AIC weights (500 parameter draws a model) and bootstrap selection by AIC (50 refitted samples). *True shape alone* is what the analyst would get who knew it. Shares are over every planned study, so one with no answer counts against its procedure; brackets are 95% Wilson intervals.

![Dose choice and bioequivalence decisions by procedure](assets/dose-and-equivalence.png)

## Dose choice

100 studies a row, 4 arms. The rich design has 12 subjects an arm and 6 samples each, the sparse one 8 and 3. The candidates are linear, Emax and sigmoid (exponent 3). The target is the smallest of 7 doses whose effect above placebo, averaged over 12 h, is 5 or more. RMSE and coverage (of the 90% intervals) are over those doses in the studies a procedure answered.

| truth | design | true shape | procedure | answered | right dose | dose too low | RMSE | coverage |
|---|---|---|---|---|---|---|---|---|
| emax | rich | in the set | true shape alone | 99/100 | 58% (48–67) | 5% (2–11) | 0.71 | 88% |
| emax | rich | in the set | lowest AIC | 100/100 | 57% (47–66) | 5% (2–11) | 0.73 | 86% |
| emax | rich | in the set | equal weights | 100/100 | 1% (0–5) | 0% (0–4) | 1.55 | 86% |
| emax | rich | in the set | AIC weights | 100/100 | 56% (46–65) | 5% (2–11) | 0.72 | 87% |
| emax | rich | in the set | bootstrap selection | 100/100 | 61% (51–70) | 5% (2–11) | 0.70 | 90% |
| emax | rich | left out | lowest AIC | 97/100 | 6% (3–12) | 0% (0–4) | 2.02 | 29% |
| emax | rich | left out | equal weights | 97/100 | 0% (0–4) | 0% (0–4) | 2.28 | 22% |
| emax | rich | left out | AIC weights | 97/100 | 6% (3–12) | 0% (0–4) | 2.02 | 29% |
| emax | rich | left out | bootstrap selection | 100/100 | 3% (1–8) | 0% (0–4) | 1.86 | 37% |
| emax | sparse | in the set | true shape alone | 79/100 | 37% (28–47) | 12% (7–20) | 1.11 | 87% |
| emax | sparse | in the set | lowest AIC | 88/100 | 29% (21–39) | 12% (7–20) | 1.37 | 75% |
| emax | sparse | in the set | equal weights | 88/100 | 11% (6–19) | 0% (0–4) | 1.65 | 80% |
| emax | sparse | in the set | AIC weights | 88/100 | 30% (22–40) | 11% (6–19) | 1.39 | 80% |
| emax | sparse | in the set | bootstrap selection | 100/100 | 36% (27–46) | 16% (10–24) | 1.14 | 90% |
| emax | sparse | left out | lowest AIC | 84/100 | 7% (3–14) | 0% (0–4) | 1.99 | 39% |
| emax | sparse | left out | equal weights | 84/100 | 1% (0–5) | 0% (0–4) | 2.20 | 36% |
| emax | sparse | left out | AIC weights | 84/100 | 7% (3–14) | 0% (0–4) | 1.97 | 40% |
| emax | sparse | left out | bootstrap selection | 100/100 | 8% (4–15) | 0% (0–4) | 1.80 | 49% |
| sigmoid | rich | in the set | true shape alone | 97/100 | 87% (79–92) | 10% (6–17) | 0.47 | 89% |
| sigmoid | rich | in the set | lowest AIC | 99/100 | 84% (76–90) | 15% (9–23) | 0.59 | 86% |
| sigmoid | rich | in the set | equal weights | 99/100 | 58% (48–67) | 41% (32–51) | 0.89 | 88% |
| sigmoid | rich | in the set | AIC weights | 99/100 | 85% (77–91) | 14% (9–22) | 0.55 | 88% |
| sigmoid | rich | in the set | bootstrap selection | 100/100 | 83% (74–89) | 17% (11–26) | 0.51 | 87% |
| sigmoid | rich | left out | lowest AIC | 99/100 | 9% (5–16) | 90% (83–94) | 1.62 | 24% |
| sigmoid | rich | left out | equal weights | 99/100 | 41% (32–51) | 58% (48–67) | 1.22 | 39% |
| sigmoid | rich | left out | AIC weights | 99/100 | 13% (8–21) | 86% (78–91) | 1.60 | 25% |
| sigmoid | rich | left out | bootstrap selection | 100/100 | 8% (4–15) | 92% (85–96) | 1.66 | 24% |
| sigmoid | sparse | in the set | true shape alone | 85/100 | 65% (55–74) | 19% (13–28) | 0.69 | 86% |
| sigmoid | sparse | in the set | lowest AIC | 88/100 | 61% (51–70) | 26% (18–35) | 0.82 | 81% |
| sigmoid | sparse | in the set | equal weights | 88/100 | 46% (37–56) | 41% (32–51) | 0.97 | 87% |
| sigmoid | sparse | in the set | AIC weights | 88/100 | 59% (49–68) | 28% (20–37) | 0.76 | 86% |
| sigmoid | sparse | in the set | bootstrap selection | 100/100 | 64% (54–73) | 35% (26–45) | 0.75 | 84% |
| sigmoid | sparse | left out | lowest AIC | 80/100 | 30% (22–40) | 50% (40–60) | 1.57 | 34% |
| sigmoid | sparse | left out | equal weights | 80/100 | 30% (22–40) | 50% (40–60) | 1.30 | 42% |
| sigmoid | sparse | left out | AIC weights | 80/100 | 30% (22–40) | 50% (40–60) | 1.49 | 38% |
| sigmoid | sparse | left out | bootstrap selection | 100/100 | 24% (17–33) | 76% (67–83) | 1.68 | 34% |

## Bioequivalence

100 crossover studies a row of 24 subjects. The candidates are the true structure, the same with a residual SD that is an estimated power of the prediction, and one without variability on absorption. All three metrics must lie inside 0.80–1.25 by the 90% interval of the geometric mean ratio. At a true ratio of 1.25 an acceptance is a type I error (nominal 5%).

| true ratio | procedure | answered | accepted |
|---|---|---|---|
| 1.25 | true structure alone | 97/100 | 5% (2–11) |
| 1.25 | lowest AIC | 100/100 | 5% (2–11) |
| 1.25 | equal weights | 100/100 | 5% (2–11) |
| 1.25 | AIC weights | 100/100 | 5% (2–11) |
| 1.25 | bootstrap selection | 100/100 | 7% (3–14) |
| 1.05 | true structure alone | 96/100 | 96% (90–98) |
| 1.05 | lowest AIC | 99/100 | 99% (95–100) |
| 1.05 | equal weights | 99/100 | 99% (95–100) |
| 1.05 | AIC weights | 99/100 | 99% (95–100) |
| 1.05 | bootstrap selection | 100/100 | 100% (96–100) |

## Failures

Fits that ended in an error: 0 of 1800. Fits that gave a result the averaging would not use: 170. AIC averages renormalized over the survivors: 98.

The procedures do not turn away the same fits. The first four need a converged fit with no variance at its boundary and no other finding; bootstrap selection chooses among the refits that converged. It therefore answers more of the sparse studies, and part of its lead there is that count.

These are two simulated settings. They say nothing of a dose-response or a crossover unlike them, and no agreement with NONMEM or PsN is claimed.

Run it with `just on-demand model-averaging`.

<!-- evidence-tier: full -->
