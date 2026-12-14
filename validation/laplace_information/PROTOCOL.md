# Protocol: where the Laplace information can stand for the exact one (issue #53)

`protocol.json` holds every value below and its `frozen_digest`. The full tier refuses to run
unless the protocol is `frozen` and that digest is its own, and the renderer refuses a report
computed under another digest or on a dirty tree. A change after freezing is an amendment with a
new digest, never an edit.

STATUS

## Classes

A cell's **factor** is the largest ratio between the Laplace and the exact information in any
direction. The limits were proposed in the plan of the study, before any pilot:

| class | factor | reading |
|---|---:|---|
| supported | at most 1.1 | standard errors within 5% in every direction |
| degraded | at most 1.5 | standard errors within about 22% |
| unsupported | beyond, or a different inertia | the matrix does not stand for the exact one |
| inconclusive | | more than 10% of the cell's data sets decide nothing |

**Observed information** is classified by the factor that 90% of the cell's data sets are at or
under, at their Laplace fits. A data set whose fit fails or does not converge, or whose two
matrices have different inertia, has an infinite factor and stays in the count.

**Expected information** is classified by the factor of the two simulated matrices at the truth.

A data set decides nothing about Laplace, and is counted apart, where the reference itself is
missing an entry, singular, moves by more than 3% in some direction when its nodes are doubled (or
its key changed), or is indefinite with the Laplace Hessian's own inertia.

## What the pilot settled

PILOT_PROSE
