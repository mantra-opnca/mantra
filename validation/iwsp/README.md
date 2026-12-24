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

RESULT_PROSE

Table: every gate of the protocol, by cell.

<!-- verdicts:start -->
<!-- verdicts:end -->

## Gains on new subjects

![Mean hidden gain by cell and arm](assets/iwsp-gains.svg)

Table: mean hidden gain per subject over the parent, with its 95% interval; in brackets, the cohorts
of ten that gave no gain (a failed or unconverged fit, or an unqualified density).

<!-- gains:start -->
<!-- gains:end -->

In the known cells of A, B and H the hand-written network has the true shape: a ceiling, not a
competitor.

## The functions

![Fitted functions against the truth](assets/iwsp-functions.svg)

Lines are medians over the ten cohorts, bands their 5th to 95th percentiles.

![Track B's trajectories and flux field](assets/iwsp-dynamics.svg)

Track B's known cell under the hidden design (250 mg twice), at the median estimates of the ten
cohorts. The parent's error grows with the second dose.

Table: coverage of the central 90% predictive interval, and the relative root mean square error of
the population curve.

<!-- shapes:start -->
<!-- shapes:end -->

## The searches

![Visible gain by trial](assets/iwsp-searches.svg)

The agent and the enumeration of eight fixed motifs had the same budget and the same selection rule.

<!-- searches:start -->
<!-- searches:end -->

## What each unit is worth

Added after the protocol: each chosen network with one unit silenced and the background refitted, on
the first three fresh cohorts. It describes the choice and decides nothing.

<!-- ablations:start -->
<!-- ablations:end -->

## The fully specified control

The chosen network with every population parameter held at its generating value, on the search cohort.
A network's overall size is arbitrary where a fitted factor multiplies it, so a shape that fits well
can lose here.

<!-- control:start -->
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
