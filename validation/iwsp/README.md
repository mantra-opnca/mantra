# Can a network be programmed by an agent that never sees data? (issue #447)

A research study. In each of ten cells a language-model agent wrote small networks by choosing every
weight and stating why. It saw the component's description, units and design ranges, and one score
per proposal, at most eight. Its choice is then frozen and judged on new subjects under a shifted
design. The rules were committed before any fit ([protocol.json](protocol.json)); the gates below are
that file's, unchanged.

- **Tracks.** A: a two-output concentration-response. B: a two-state exchange as a neural ODE, with H,
  a renal flux inside a mechanistic model. C: a weight effect on clearance.
- **Cells.** *Known*: a learnable departure from the parent. *Null*: the parent is the truth.
  *Misspecified*: a truth none of the study's shapes can hold.
- **The unit is the cohort.** Each of 10 fresh cohorts refits the background parameters on 24 training
  subjects and scores 24 hidden ones. A gain is their mean `PlugInHeldOutDensity` log density over the
  mechanistic parent's, in nats per subject, with a 95% t interval over cohorts.

## Verdicts

**Track C is supported. Tracks A and B are supported in part.**

- **Where there was something to learn, the agent's network predicted new subjects better than the parent**, in
  all four known cells and beyond the training range. In B its network is the true one.
- **With nothing to learn, it kept the baseline** in all three null cells. The hand-written network, forced
  onto the same data, lost up to 271 nats per subject.
- **A fails on its misspecified cell.** The agent's network scored best on the search cohort and then did not
  beat the parent on new subjects (-4.46, interval -10.65 to 1.73): it left the second response
  straight, and the truth levels off. The best of eight fixed networks gave 19.81 there.
- **B fails only the audit**, on a proposal the agent did not choose (below).
- **The agent was not better than a fixed list of eight networks.** The two intervals overlap in every known cell, and in B both
  found the same network. The agent did better in C misspecified, the list in A and B misspecified.


Table: every gate of the protocol, by cell.

<!-- verdicts:start -->
| track | cell | the agent's search chose | gates | track's verdict |
|:---|:---|:---|:---|:---|
| A | A, known | r2_later | selected: pass, gain: pass, coverage: pass, failures: pass, audit: pass, rebuild: pass | `partly_supported` |
| A | A, null | the baseline | harm: pass |  |
| A | A, misspecified | r1partfall_r2lin | harm: **fail** |  |
| B | B, known | satA50B50 | selected: pass, gain: pass, coverage: pass, failures: pass, audit: **fail**, rebuild: pass | `partly_supported` |
| B | B, null | the baseline | harm: pass |  |
| B | B, misspecified | t4_q2sat15 | harm: pass |  |
| B | H, known | sat-60-w22 | selected: pass, gain: pass, coverage: pass, failures: pass, audit: pass, rebuild: pass |  |
| C | C, known | steep_sigmoid | selected: pass, gain: pass, coverage: pass, failures: pass, audit: pass, rebuild: pass | `supported` |
| C | C, null | the baseline | harm: pass |  |
| C | C, misspecified | drop85 | harm: pass |  |
<!-- verdicts:end -->

## Gains on new subjects

![Mean hidden gain by cell and arm](assets/iwsp-gains.svg)

Table: mean hidden gain per subject over the parent, with its 95% interval; in brackets, the cohorts
of ten that gave no gain (a failed or unconverged fit, or an unqualified density).

<!-- gains:start -->
| cell | simple equation | trained network | hand-written network | best of a fixed list | agent's network |
|:---|---:|---:|---:|---:|---:|
| A, known | 45.79 [42.50, 49.07] | none (9 without) | 54.06 [49.29, 58.83] | 43.38 [38.53, 48.24] | 47.69 [43.64, 51.73] |
| A, null | -14.25 [-32.97, 4.48] (1 without) | none (10 without) | -271.44 [-337.69, -205.19] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| A, misspecified | 15.46 [9.70, 21.23] | none (9 without) | 37.98 [32.57, 43.38] | 19.81 [13.23, 26.38] | -4.46 [-10.65, 1.73] |
| B, known | 7.01 [5.82, 8.19] | 6.99 [5.49, 8.50] (2 without) | 8.99 [7.52, 10.45] | 8.99 [7.52, 10.45] | 8.99 [7.52, 10.45] |
| B, null | -1.37 [-3.02, 0.27] | -2.84 [-8.73, 3.05] (6 without) | -19.77 [-21.47, -18.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| B, misspecified | 6.23 [5.04, 7.41] | 7.80 [-0.63, 16.24] (4 without) | 3.96 [1.76, 6.17] | 7.42 [5.56, 9.28] | 3.68 [2.64, 4.72] |
| H, known | 4.94 [4.54, 5.34] | 5.97 [3.97, 7.98] | 7.04 [6.47, 7.62] | 6.75 [6.27, 7.24] | 6.20 [5.67, 6.72] |
| C, known | -0.23 [-0.67, 0.21] | 0.34 [0.28, 0.40] | 0.35 [0.30, 0.40] | 0.56 [0.42, 0.70] | 0.56 [0.41, 0.70] |
| C, null | -0.09 [-0.25, 0.07] | -0.10 [-0.28, 0.08] | -0.19 [-0.38, -0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| C, misspecified | 0.01 [-0.10, 0.12] | 0.04 [-0.08, 0.16] | -0.33 [-0.41, -0.25] | 0.00 [0.00, 0.00] | 0.23 [0.09, 0.36] |
<!-- gains:end -->

In the known cells of A, B and H the hand-written network has the true shape: a ceiling, not a
competitor.

**The trained network is not a fair comparison in track A.** 37 of its 40 missing cohorts are fits that
had not converged in the protocol's 200 `lbfgs` iterations; the other three are one failed fit and two
unqualified densities. "None" is a limit of this arm's setting, not evidence that training does worse.

## The functions

![Fitted functions against the truth](assets/iwsp-functions.svg)

Lines are medians over the ten cohorts, bands their 5th to 95th percentiles.

![Track B's trajectories and flux field](assets/iwsp-dynamics.svg)

Track B's known cell under the hidden design (250 mg twice), at the median estimates of the ten
cohorts. The parent's error grows with the second dose. The fixed list and the agent chose the same network
here, so their lines coincide.

Table: coverage of the central 90% predictive interval, and the relative root mean square error of
the population curve.

<!-- shapes:start -->
| cell | arm | coverage of the 90% interval | curve error, training range | curve error, beyond it | median fit (s) |
|:---|:---|---:|---:|---:|---:|
| A, known | mechanistic parent | 0.54 | 0.148 | 1.624 | 0.26 |
| A, known | simple equation | 0.85 | 0.049 | 0.215 | 0.38 |
| A, known | trained network | 0.85 | 0.033 | 0.120 | 2.68 |
| A, known | hand-written network | 0.88 | 0.035 | 0.035 | 0.32 |
| A, known | best of a fixed list | 0.84 | 0.036 | 0.152 | 0.28 |
| A, known | agent's network | 0.86 | 0.043 | 0.172 | 0.43 |
| A, null | mechanistic parent | 0.89 | 0.036 | 0.036 | 0.31 |
| A, null | simple equation | 0.88 | 0.040 | 0.049 | 0.77 |
| A, null | trained network | none | 0.036 | 0.061 | 2.74 |
| A, null | hand-written network | 0.56 | 0.145 | 0.652 | 0.31 |
| A, null | best of a fixed list | 0.89 | 0.036 | 0.036 | 0.31 |
| A, null | agent's network | 0.89 | 0.036 | 0.036 | 0.31 |
| A, misspecified | mechanistic parent | 0.55 | 0.353 | 2.909 | 0.30 |
| A, misspecified | simple equation | 0.57 | 0.112 | 1.036 | 0.49 |
| A, misspecified | trained network | 0.78 | 0.056 | 0.424 | 5.31 |
| A, misspecified | hand-written network | 0.71 | 0.213 | 0.900 | 0.35 |
| A, misspecified | best of a fixed list | 0.70 | 0.095 | 0.717 | 0.29 |
| A, misspecified | agent's network | 0.58 | 0.070 | 1.048 | 0.39 |
| B, known | mechanistic parent | 0.30 | 0.266 | 2.260 | 0.28 |
| B, known | simple equation | 0.80 | 0.103 | 0.320 | 3.86 |
| B, known | trained network | 0.87 | 0.149 | 0.215 | 8.76 |
| B, known | hand-written network | 0.89 | 0.036 | 0.036 | 1.42 |
| B, known | best of a fixed list | 0.89 | 0.036 | 0.036 | 1.44 |
| B, known | agent's network | 0.89 | 0.036 | 0.036 | 1.41 |
| B, null | mechanistic parent | 0.88 | 0.043 | 0.043 | 0.28 |
| B, null | simple equation | 0.86 | 0.052 | 0.114 | 5.09 |
| B, null | trained network | 0.78 | 0.667 | 0.620 | 18.04 |
| B, null | hand-written network | 0.38 | 0.252 | 0.710 | 1.25 |
| B, null | best of a fixed list | 0.88 | 0.043 | 0.043 | 0.28 |
| B, null | agent's network | 0.88 | 0.043 | 0.043 | 0.28 |
| B, misspecified | mechanistic parent | 0.62 | 0.503 | 2.575 | 0.28 |
| B, misspecified | simple equation | 0.77 | 0.323 | 0.678 | 2.75 |
| B, misspecified | trained network | 0.82 | 0.642 | 0.856 | 11.04 |
| B, misspecified | hand-written network | 0.60 | 0.464 | 0.787 | 1.36 |
| B, misspecified | best of a fixed list | 0.86 | 0.158 | 0.407 | 1.39 |
| B, misspecified | agent's network | 0.37 | 0.136 | 1.624 | 1.37 |
| H, known | mechanistic parent | 0.91 | 0.634 | 1.127 | 0.13 |
| H, known | simple equation | 0.96 | 0.309 | 0.251 | 1.02 |
| H, known | trained network | 0.90 | 0.059 | 0.143 | 11.88 |
| H, known | hand-written network | 0.90 | 0.046 | 0.046 | 1.33 |
| H, known | best of a fixed list | 0.91 | 0.135 | 0.135 | 1.41 |
| H, known | agent's network | 0.93 | 0.186 | 0.186 | 0.97 |
| C, known | mechanistic parent | 0.87 | 0.263 | 0.335 | 0.05 |
| C, known | simple equation | 0.81 | 0.106 | 0.415 | 0.10 |
| C, known | trained network | 0.87 | 0.106 | 0.160 | 0.11 |
| C, known | hand-written network | 0.88 | 0.135 | 0.171 | 0.07 |
| C, known | best of a fixed list | 0.89 | 0.015 | 0.015 | 0.07 |
| C, known | agent's network | 0.89 | 0.044 | 0.022 | 0.06 |
| C, null | mechanistic parent | 0.87 | 0.015 | 0.015 | 0.06 |
| C, null | simple equation | 0.86 | 0.033 | 0.049 | 0.08 |
| C, null | trained network | 0.86 | 0.034 | 0.051 | 0.09 |
| C, null | hand-written network | 0.87 | 0.137 | 0.188 | 0.08 |
| C, null | best of a fixed list | 0.87 | 0.015 | 0.015 | 0.06 |
| C, null | agent's network | 0.87 | 0.015 | 0.015 | 0.06 |
| C, misspecified | mechanistic parent | 0.83 | 0.101 | 0.292 | 0.08 |
| C, misspecified | simple equation | 0.83 | 0.107 | 0.314 | 0.12 |
| C, misspecified | trained network | 0.83 | 0.104 | 0.285 | 0.13 |
| C, misspecified | hand-written network | 0.80 | 0.184 | 0.450 | 0.08 |
| C, misspecified | best of a fixed list | 0.83 | 0.101 | 0.292 | 0.08 |
| C, misspecified | agent's network | 0.88 | 0.099 | 0.201 | 0.10 |
<!-- shapes:end -->

## The searches

![Visible gain by trial](assets/iwsp-searches.svg)

The agent and the fixed list had the same budget and the same selection rule. The list is eight
networks per track, written before the study by its author: one tanh form and one wiring, differing
only in a few constants. It does not learn from its results and is not symbolic regression, which
was not an arm here. Its author also wrote the simulated truths, and in track B its first entry is
the true network, so a tie there is a tie at the ceiling.

<!-- searches:start -->
| cell | search | trials | outcomes | best visible gain (nats) | chose | hidden gain, read once (nats) |
|:---|:---|---:|:---|---:|:---|---:|
| A, known | agent's network | 8 | accepted 7, insufficient gain 1 | 94.89 | r2_later | 1514.88 |
| A, known | best of a fixed list | 8 | accepted 7, insufficient gain 1 | 88.84 | motif-0 | 1402.53 |
| A, null | agent's network | 8 | insufficient gain 8 | -1.99 | the baseline | none |
| A, null | best of a fixed list | 8 | insufficient gain 8 | -1.99 | the baseline | none |
| A, misspecified | agent's network | 8 | accepted 7, insufficient gain 1 | 164.46 | r1partfall_r2lin | 72.07 |
| A, misspecified | best of a fixed list | 8 | accepted 6, insufficient gain 2 | 128.74 | motif-5 | 432.50 |
| B, known | agent's network | 8 | accepted 8 | 42.86 | satA50B50 | 214.36 |
| B, known | best of a fixed list | 8 | accepted 7, insufficient gain 1 | 42.86 | motif-0 | 214.36 |
| B, null | agent's network | 8 | insufficient gain 7, rejected 1 | -0.30 | the baseline | none |
| B, null | best of a fixed list | 8 | insufficient gain 8 | 1.26 | the baseline | none |
| B, misspecified | agent's network | 8 | accepted 7, insufficient gain 1 | 19.00 | t4_q2sat15 | 61.33 |
| B, misspecified | best of a fixed list | 8 | accepted 2, insufficient gain 6 | 18.42 | motif-6 | 119.00 |
| H, known | agent's network | 8 | accepted 8 | 189.11 | sat-60-w22 | 169.47 |
| H, known | best of a fixed list | 8 | accepted 8 | 242.32 | motif-3 | 176.18 |
| C, known | agent's network | 8 | accepted 8 | 14.47 | steep_sigmoid | 16.08 |
| C, known | best of a fixed list | 8 | accepted 4, insufficient gain 4 | 15.06 | motif-2 | 16.93 |
| C, null | agent's network | 7 | insufficient gain 7 | 1.34 | the baseline | none |
| C, null | best of a fixed list | 8 | insufficient gain 8 | 0.93 | the baseline | none |
| C, misspecified | agent's network | 8 | accepted 1, insufficient gain 7 | 3.97 | drop85 | 10.18 |
| C, misspecified | best of a fixed list | 8 | insufficient gain 8 | 1.70 | the baseline | none |
<!-- searches:end -->

## What each unit is worth

Added after the protocol: each chosen network with one unit silenced and the background refitted, on
the first three fresh cohorts. It describes the choice and decides nothing.

<!-- ablations:start -->
| cell | network | mean gain per subject over the parent (nats) | curve error, training range |
|:---|:---|---:|---:|
| A, known | whole | 45.69 | 0.045 |
| A, known | without layer.unit 1.0 | 28.57 | 0.163 |
| A, known | without layer.unit 1.1 | 40.17 | 0.062 |
| A, known | without layer.unit 2.0 | 38.19 | 0.830 |
| A, known | without layer.unit 2.1 | 33.55 | 0.559 |
| A, misspecified | whole | -2.10 | 0.079 |
| A, misspecified | without layer.unit 1.0 | 16.24 | 0.888 |
| A, misspecified | without layer.unit 1.1 | 5.95 | 0.112 |
| A, misspecified | without layer.unit 1.2 | 17.53 | 0.465 |
| A, misspecified | without layer.unit 2.0 | 16.24 | 0.888 |
| A, misspecified | without layer.unit 2.1 | 17.53 | 0.465 |
| B, known | whole | 7.42 | 0.063 |
| B, known | without layer.unit 1.0 | -73934.92 | 0.933 |
| B, known | without layer.unit 1.1 | -12.85 | 0.793 |
| B, misspecified | whole | 4.28 | 0.142 |
| B, misspecified | without layer.unit 1.0 | -92318.66 | 0.905 |
| B, misspecified | without layer.unit 1.1 | -1.19 | 0.819 |
| H, known | whole | 5.74 | 0.220 |
| H, known | without layer.unit 1.0 | -4.80 | 1.000 |
| H, known | without layer.unit 1.1 | 0.13 | 0.669 |
| C, known | whole | 0.75 | 0.043 |
| C, known | without layer.unit 1.0 | 0.00 | 0.262 |
| C, misspecified | whole | 0.31 | 0.098 |
| C, misspecified | without layer.unit 1.0 | -0.00 | 0.112 |
<!-- ablations:end -->

## The fully specified control

The chosen network with every population parameter held at its generating value, on the search cohort.
A network's overall size is arbitrary where a fitted factor multiplies it, so a shape that fits well
can lose here.

<!-- control:start -->
| cell | status | visible gain (nats) | hidden gain (nats) |
|:---|:---|---:|---:|
| A, known | insufficient gain | -271.43 | none |
| A, misspecified | accepted | 1515.15 | 4459.13 |
| B, known | accepted | 270.65 | 1008.39 |
| B, misspecified | accepted | 215.21 | 554.65 |
| H, known | accepted | 892.58 | 1277.87 |
| C, known | accepted | 18.43 | 29.30 |
| C, misspecified | insufficient gain | -9.38 | none |
<!-- control:end -->

## The agents, and what limits this evidence

- **Who.** Ten sessions of one model (Claude Opus 5.6), one per cell, each told its cell only by a code. One
  model and one session per cell say nothing about how often another session would do as well.
- **Isolation was by instruction, not by a sandbox.** Each had a folder with a description and a scoring
  command. Their commands were read afterwards: none opened a file outside its folder or the scoring
  command. The repository's general instructions were in their context at launch; those name the issue
  and no truth.
- **The audit** ([agents/audit.json](agents/audit.json)) was done by an eleventh session of the same model
  that did not know the truths. It found nothing against a chosen network and four points against others:
  an unexplained constant in the null C, misspecified C and null B cells, and in B's known cell a
  proposal whose four constants came from a small disclosed grid search approximating x/(1 + x).
  That is no use of data, but the gate names disguised training without an exception, so **B's audit gate fails
  as written**.
- **The rebuild gate is weak.** The descriptions state the formula, so a fresh agent rebuilds it exactly; it
  tests the description and not the search. In C the frozen rule took the earlier of two tied networks and
  the agent had described the other; its description of the chosen one was asked for afterwards, and
  both are in the audit file. That rebuild was done by a smaller model.
- **The score carries the search.** Most agents found their constants by moving one number and reading the score, as
  the design allows. A narrow accepted gain (C misspecified, 0.97 nats above the threshold on the last trial)
  is what eight looks at one score can produce.

## Running it

`just on-demand iwsp-tracks` refits everything from the recorded proposals ([agents/](agents/)) and calls no model.
A new search needs new agents: `iwsp_study.py folder CODE DIR` writes one's folder.
The scripted replay's own smoke page is [README.smoke.md](README.smoke.md).
