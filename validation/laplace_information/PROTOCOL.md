# Protocol: where the Laplace information can stand for the exact one (issue #53)

`protocol.json` holds every value below and its `frozen_digest`. The full tier refuses to run
unless the protocol is `frozen` and that digest is its own, and the renderer refuses a report
computed under another digest or on a dirty tree. A change after freezing is an amendment with a
new digest, never an edit.

**Status: frozen 2026-12-14** from the development pilot (`reports/pilot.json`, computed at
`9992a69cfc` on a clean tree; 10 data sets of 100 subjects per cell on the pilot's seed), before
any data set of the full tier was generated.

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

The class limits did not move. These did, on development seeds:

- **The sparse cells have one effect.** With two effects and one or two records a subject the
  residual scale collapsed in many fits. One such cell is kept, as `saturated`.
- **The quadrature's nodes.** Each cell's rule was raised until doubling it moved the information
  by well under 3%: 64 nodes for the single effect of `sparse1`, 40 per effect in `saturated`. The
  finer grid is the reference, because at 12 nodes the `iov2` oracle was six Monte Carlo errors
  from the importance sample and at 24 within two.
- **The importance sample holds the individual parameters**, not the effects, as its integration
  variable: with the effects held the error of the structural coordinates is over five times
  larger at the same draws.
- **A different inertia is evidence.** A first version counted a data set whose exact information
  is indefinite at the Laplace fit as deciding nothing; where the Laplace Hessian is positive
  definite there, the two disagree on what the records inform, and the factor is infinite.
- **The exact score's mean is tested by a t statistic over batches.** It failed a normal limit at
  five batches; 40,000 subjects then put every coordinate within 1.1 standard errors of zero.

## Controls that must hold

The renderer refuses the page otherwise.

- In `linear` every factor is one within `1e-6`.
- The Hessian without its log-determinant term differs from the exact information by ten times
  the reference's resolution in every compared fit, and by more than the Laplace Hessian does in
  every compared fit of a supported cell.
- The two oracles agree within five Monte Carlo errors, and the command's section reads the
  oracle's relative eigenvalues within 2%.
- No coordinate of the exact score has a mean away from zero at `p = 1e-4`.
- The runner writes the same bytes at 1, 2 and 8 threads.
