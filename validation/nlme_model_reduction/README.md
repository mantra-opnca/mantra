# Boundary reduction of a population predictive law

Issue #446, phase 1, research. The method is in
[`docs/nlme-model-reduction.md`](../../docs/nlme-model-reduction.md). It follows the first-order
Gaussian law of a new subject's records. It has no path of the nonlinear marginal law.

Run it with `just on-demand nlme-model-reduction`. `fixtures/protocol.json` holds the settings, gates and
criteria. It was committed before the scored run.

**What was known before the run.** A pilot on the same three models set the numerical settings. The four
first-order gates are the first values written, and were not changed. Three things were changed after
pilot output was seen, none of them a gate: the linear model's intercept was moved from 2 to 10, because
the comparator's nodes started a state below zero; the limit of the linear model's branch was first
declared as a dropped effect, which was the wrong reading, and is now a merge, with the drop kept as
a case that must be refused; and the quadrature's grid was refined, with its refinement criterion restated
relative to each gate.

**The models.**

1. *Linear mixed.* An intercept and a slope with correlated random effects, irregular times. The
   first-order law is exact.
2. *Eta squared.* $y = \mathrm{BASE} + \mathrm{GAIN}\,\eta^2 + e$, three records a subject.
3. *Two compartments.* An intravenous bolus with correlated random effects on CL and V1 and a
   weak distribution clearance Q. The child sets Q to 0. A second child also drops the volume's random
   effect, as a control that must fail.

The scored run was made twice. The first met every criterion. The second followed two stricter
refusals in the library (a removed parameter or effect that the approach does not name, and a child the
parent does not converge to), a change of the figure's first axis, and findings written from the report.
Settings, gates and criteria were the same.

The references are computed in Python from closed-form predictions. They share no code with MANTRA.

<!-- results:start -->
<!-- results:end -->
