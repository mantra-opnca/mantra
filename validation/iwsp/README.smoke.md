# Programmed-network replay (smoke)

Written by `validation/scripts/iwsp_replay.py` from `reports/replay_smoke.json`. Synthetic
subjects and a script written, after a first look at these data, to reach every kind of
outcome: a check that the evaluator runs, not evidence for any covariate effect.

Table: what became of each trial. A gain is the visible subjects' summed
`PlugInHeldOutDensity` log density over the baseline's, in nats.

| Trial | Proposal | Status | Nonzero slots | Gain (nats) |
| ---: | --- | --- | ---: | ---: |
| 0 | rising | insufficient_gain | 1 | -0.935 |
| 1 | rising-again | duplicate | 1 |  |
| 2 | falling | accepted | 1 | 1.650 |
| 3 | sine | rejected |  |  |
| 4 | stale | rejected |  |  |
| 5 | wide | rejected |  |  |
| 6 | unscaled | not_converged | 1 |  |
| 7 | cliff | scoring_failed | 1 |  |
| 8 | falling-more | accepted | 1 | 3.902 |

Not attempted for want of budget: late.
Chosen: falling-more (the highest visible density).
Hidden subjects, read once after the choice: gain 1.837 nats.

<!-- evidence-tier: smoke -->
