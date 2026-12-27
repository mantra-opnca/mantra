# Model reduction by manifold boundaries

Status: built 2026-12-20 for issue #445 (G3). The commands are `mantra reduce trace` and
`mantra reduce limit`, and the code is in `crates/mantra-qsp/src/reduction/`. The method is Transtrum and
Qiu's manifold boundary approximation method (MBAM), applied to a deterministic model's predictions.
The evidence is in `validation/model_reduction/`.

A reduction starts from a model with no random effect, an anchor (the package's values) and a
declared set of predictions to preserve. It follows the direction in which those predictions are
least sensitive along a geodesic of the prediction manifold. Where the geodesic runs to a boundary,
it reads that boundary as a limit of the model. It then compiles the limit into a smaller ordinary
package and qualifies the package on held-out experiments. One step removes one parameter combination. A further step is
another trace from the accepted child.

A population model, with random effects, has another law and another metric: see
[`nlme-model-reduction.md`](nlme-model-reduction.md) (issue #446, research, library calls only).

## Scope and refusals

- **Model.** A model package with no random effect and no population mixture. IIV, IOV, grouped effects
  and mixtures are refused by name. A typical prediction, a conditional observation law and a
  population-marginal law define different geometries. A population reduction would need its own
  derivation and evidence.
- **Input adapter.** The QSP protocol (`docs/qsp.md`). Its experiments carry conditions,
  interventions and equilibrated starts. A fixed-effects PK/PD model is reduced through a protocol
  whose experiments are its regimens. The design QoIs lie on the protocol's calibration split and the
  validation QoIs on its validation split, so nothing held out reaches the trace or the
  calibration.
- **Anchor.** The package's values, with the request's `held` parameters fixed. A fit's estimates
  enter by writing them into the package first (`qsp fit` and `qsp profile` read a fit through
  `fitted_package`). The trace records the package's semantic hash.
- **QoIs.** A QoI is an endpoint of an experiment at a time, with a fixed positive scale `s` in the
  endpoint's unit. Each QoI is compiled as a missing record, so no observation is made for it. A
  QoI at an intervention's time is refused, because which side of the intervention it reads is not
  declared.

## The trace (`mantra reduce trace`)

The request is `mantra.reduction-request/v1alpha1`. It declares the design and validation QoIs,
the tracing settings, the calibration optimizer and the gates. None of these has a default.

**The metric.** With $h_i(c)$ the compiled prediction at QoI $i$ and $r_i = h_i / s_i$,

$$
J_{ia}(c) = \partial_a r_i(c), \qquad G(c) = J(c)^\mathsf{T} J(c),
$$

in the plan's fixed chart, which is the log chart for a positive parameter. The trace names this
metric `prediction_gauss_newton_pullback`. It is the expected Fisher information of an independent
Gaussian law of the QoIs with constant variances $s_i^2$ only where that law is declared. Scales and
tolerances alone carry no likelihood claim.

**The anchor.** The scaled Jacobian comes from the engine's first-order pass and is decomposed by an
SVD, never through the normal equations. Two conditions stop both branches before any integration:

- `rank_deficient_anchor`: the smallest singular value is below `rank_tolerance` of the largest. A
  structural null direction is a question for `mantra identifiability` and `mantra
  structural-identifiability`, not a boundary.
- `unresolved_direction`: the smallest singular value is above `eigengap` of the second smallest,
  so the weakest direction is not resolved.

**The geodesic.** Both signs of the weakest right singular vector are followed. The vector is
normalised to unit metric speed and oriented so its largest entry is positive. At every evaluation
the trace rebuilds $J(c)$ and solves the embedded geodesic equation

$$
\dot c = v, \qquad J^\mathsf{T} J \, \dot v = - J^\mathsf{T} D^2 r(c)[v, v]
$$

through the SVD of $J$, with the rank tolerance as its cutoff. $D^2 r[v, v]$ is $v^\mathsf{T} H v$
from the engine's exact joint second-order pass, so there is no finite-difference stencil. The
integrator is `mantra-manifolds`'s adaptive Dormand-Prince 5(4) pair (`second_order_path.rs`). Its
test holds the embedded path to the Levi-Civita path that `integrate_geodesic` computes from the
metric field.

**When a branch stops.** At every accepted point the trace records:

- the singular values and the weakest direction;
- the displacement $|r(c) - r(c_0)|$;
- the metric speed's drift.

A branch is a `boundary_candidate` where all four clauses of the boundary rule hold at one point:

1. the smallest singular value is at most `singular_value_decline` of its anchor value;
2. with two or more coordinates, it is at most `separation` of the second smallest;
3. over `window` accepted points the scaled predictions moved at most `plateau_tolerance`;
4. over the same window the weakest directions kept a cosine of at least `loading_stability`.

The other outcomes:

| Outcome | When |
| --- | --- |
| `parameter_box_hit` | A coordinate left `box_radius` of the anchor before the rule held |
| `solver_or_derivative_failure` | The interior solve lost resolution (below the rank tolerance), a QoI or the acceleration failed, or the integrator's step underflowed |
| `no_boundary_within_budget` | The affine-time or step budget ran out |

A box hit or a loss of resolution with no earlier qualifying point is never a boundary.

**Refinement.** A candidate is traced again with its tolerances and smallest step divided by
`refinement_factor`. If the second trace does not also end at a candidate whose weakest direction keeps a cosine of
at least `loading_agreement`, the branch is a `refinement_disagreement`.

**The report.** `mantra.reduction-trace/v1alpha1` lists every branch, failed ones included, with:

- its points;
- its work counts;
- the speed drift;
- at a boundary, each coordinate's velocity and weakest-direction load and its natural value.

## The limit (`mantra reduce limit`)

The caller reads the boundary and declares the limit (`mantra.reduction-limit/v1alpha1`). The
declaration is anchored to the trace file by its SHA-256 and to one branch, and that branch must be a
boundary candidate. A trace made from other model, protocol or request files is refused. There are
two kinds of limit:

- `rewrite`: each named parameter is replaced by a constant wherever an expression reads it, then
  removed. The change goes through the authoring operations under the compile gate.
  - A zero is carried through whatever it annihilates: a product, a quotient's numerator, a
    negation, a sum's term. A vanishing rate therefore removes its term rather than leaving a
    dimensionless literal where a rate was. The grammar has no literal with a unit, and the unit
    checker refuses a dimensionless factor in a rate's place.
  - A constant other than zero that the unit checker refuses makes the candidate invalid, by name.
- `supplied`: the caller's own reduced package (`--reduced-package`), used for coupled and
  fast-equilibrium limits.
  - Each free child parameter starts from a monomial of the parent's natural values (`coefficient *
    prod parent^power`), or from the parent parameter with the same id.
  - An object map names what became of the parent's states, inputs, endpoints and reactions. Every
    name in it must exist on its side.

**Checks.** Each check is a refusal in the report, never an error:

- the child compiles;
- it has no random effect or mixture;
- it predicts every design QoI under the protocol, so its endpoints and the interventions' targets exist;
- it has exactly one free coordinate fewer than the parent;
- every protected validation endpoint is in the child.

The report gives the parent's and the child's counts of free parameters, states and reactions.

**The approach.** The parent is moved toward the limit: each named parameter is divided
(`vanishing`) or multiplied (`diverging`) by each factor, with the others held at the anchor. The
child is set from the map at that point. The sequence converges where the root-mean-square scaled
distance between the two falls strictly from factor to factor and ends within the gate's
`approach_tolerance`.

**Calibration.** The child is fitted by the existing `WeightedResidualCost` fit (`qsp fit`'s, unchanged). It
minimises

$$
\tfrac12 \sum_i \big( (h^{\rm child}_i(\phi) - h^{\rm full}_i(c_0)) / s_i \big)^2
$$

over the design QoIs, with weights $1/s_i^2$ and `uninterpreted` variance meaning. The targets are
the parent's predictions, never observations, and the cost is reported as `prediction_matching_cost`.
For independent Gaussian QoI laws with shared scales it is the forward KL divergence from the full
model to the reduced one. The ledger also gives the design QoIs' root-mean-square and largest scaled
error at the calibrated child.

**Validation.** The calibrated child and the parent at its anchor are evaluated on every validation
QoI. A row:

- passes where both `|child - full| <= tolerance` and the scaled error is at most `max_scaled_error`;
- fails where either solve failed;
- is `unavailable` where it is unprotected and the child lacks its endpoint (a protected row in
  that case fails).

The report groups the root-mean-square scaled errors by experiment and by endpoint and names the
first failure.

**Qualification.** Candidate validity, the approach, the calibration's convergence and the gates
are separate fields. The child is `accepted` only when all of them hold on a non-empty validation
set. With no validation QoI it is `exploratory`; otherwise it is `rejected`, with every reason. Only
an accepted child is written (`--child`), as an ordinary `mantra.model-package/v1alpha5` with the
calibrated values.

## Not built

These are follow-up work:

- refits of parent and child to measurements, which the existing `qsp fit` runs on the written child;
- the iteration across steps with cumulative lineage. The caller traces again from the accepted
  child, and each report names the parent's and the child's semantic hashes;
- a fit artifact as the anchor;
- unit checking of a parameter map's monomial;
- arbitrary symbolic limits and DAE lowering;
- the profile-guided comparator (Maiwald et al. 2016). The validation study computes it in its own
  code beside the straight weak direction, and neither is a command, so it is not credited as a
  method here.

## Evidence

`crates/mantra-manifolds/tests/second_order_path.rs` checks:

- the integrator against a closed-form oscillator;
- the embedded geodesic of a sum of exponentials against the Levi-Civita geodesic of the same
  pullback metric;
- each termination.

`crates/mantra-qsp/tests/reduction.rs` checks:

- the anchor's singular values against the closed form for `y = A exp(-K t) / V`;
- the vanishing-rate boundary, its refinement and its loads;
- the rewritten child, accepted under a loose held-out tolerance and rejected (and not written) under
  a tight one, with the calibrated constant equal to the least-squares mean of the design predictions;
- an aliased pair as a rank-deficient anchor;
- thread invariance at 1, 2 and 8 threads;
- the refusals.

`validation/model_reduction/` covers:

- the sum-of-exponentials trace against closed-form singular values and the Levi-Civita geodesic
  of the same metric (scipy's DOP853), its rewritten child against scipy's least squares, and two
  comparators: the straight weak direction and a profile along the vanishing rate;
- a PK/PD Emax example with a supplied linear child, accepted at doses below the EC50 and rejected
  on a high-dose regimen;
- a reaction network with a fast equilibrium: an accepted context, and an incompatible one whose
  protected early transient fails;
- stability to tighter tolerances and nearby anchors;
- byte-identical traces and limit reports at 1, 2 and 8 threads (the policy digest leaves the
  thread count out).

## Credits

`docs/references/methods.json` credits two works:

- Transtrum and Qiu (2014) as the origin;
- Transtrum and Qiu (2016) for the steps implemented.

MANTRA's departures from them are listed there.
