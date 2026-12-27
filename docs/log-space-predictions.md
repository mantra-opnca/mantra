# Log-space predictions (issue #357)

Status: built (2026-12-21). The owner first chose a focused subset of this design; the slices
that followed built the rest the owner approved. The log-space carrier is built, and every pass
that scores a record read by a logarithm takes the rerun: the value pass, the first-order pass,
the joint second-order pass, the mode search's eta-only pass, the joint pass through third and
fourth order, the factored joint pass, the lane passes and the occasion, group, group-chain and
group-occasion loops. It covers the `one_compartment_linear`, analytical `mammillary_linear`,
Michaelis-Menten, zero-order elimination and transit absorption kernels and, since issue #454,
the matrix exponential. What stays refused is
stated in "What stays refused", and each such refusal names this issue.

## What is built

- **The carrier.** `mantra_model::scaled::Scaled<T>`, `2^exponent * unit` over any `DualNumber`,
  with the rules of "Representation" below. Its unit is moved only when it leaves
  `binary_scale::MARGIN`, so arithmetic on moderate numbers is the carrier's own, bit for bit.
- **The second-order pass over it.** `CarrierChoice::Scaled` runs a closed-form kernel's
  second-order pass over `Scaled<SecondOrderDual>`. Each row reports its prediction's binary units
  (`binary_units: (exponent, unit value)`) and its gradient and Hessian in those units.
  `Prediction` itself is unchanged: its `prediction` field is the number rounded to `f64`
  (possibly `0`).
- **The rerun** (`mantra-engine`'s `log_space.rs`).
  - **When it runs.** Only where a pass returned an error and one of its scored records, read by
    a logarithm (a custom likelihood other than hidden Markov, or the built-in `log_normal`), has
    a zero or subnormal prediction. The subject is then run again over the log-space carrier and
    each record is scored at its binary units:
    - a custom likelihood's expression is evaluated over `Scaled`, so `log(prediction)` is exact;
    - `log_normal` reads `ln(pred) = ln(unit) + exponent ln 2`;
    - a normal-family kernel is scored at the rounded prediction, its derivatives carried into the
      units.
  - **What it covers.** The value pass (`observation_nll_at_eta`: the conditional sampler, the
    importance-sampling evaluation, importance-sampling EM's E-step) and the joint second-order
    pass (`observation_nll_joint_gradient_hessian` and `conditional_nll_joint_gradient_hessian`:
    the M-step over draws and the Louis information). A lane of the joint lane passes that fails
    at such a record is taken again by the per-subject function.
  - **The conditional-mode search (second slice).** The eta-only second-order pass
    (`observation_nll_gradient_hessian_internal`, and its kernel-program route
    `observation_nll_gradient_hessian_through`), which every Laplace, AGQ and expected-curvature
    mode search and the prior-whitened curvature read, takes the same rerun
    (`log_space::mode_rerun`): the subject's eta-seeded pass over the log-space carrier, each
    record's derivatives in its prediction's binary units composed with the row's eta
    sensitivities in the same units (`d1 g` and `d2 g g^T + d1 H`), as the plain pass composes
    them.
  - **Which plans.** The `one_compartment_linear`, analytical `mammillary_linear`,
    `one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination` and
    `transit_absorption_linear` kernels and those the matrix exponential solves (issue #454), on a
    plan with no residual-effect binding, `iov_lumped`,
    held-zero effect, hidden-Markov endpoint or likelihood that reads the state.
  - **A true zero stays a refusal.** A prediction that is truly zero (before a dose reaches the
    compartment) is zero on the log-space carrier too, and the record is refused as before.
- **The joint pass through third and fourth order (third slice).**
  - **What it serves.** `conditional_nll_joint_higher_order_derivatives` (the Laplace
    log-determinant's `theta`-sensitivity, the two-stage stage's spread term) and its third-order
    sibling take the same rerun (`log_space::higher_order_rerun`).
  - **The kernel pass.** It runs over `Scaled<HigherOrderDual>`. Each kernel's joint pass is one
    generic function (`one_compartment_joint_through_order`, `mammillary_joint_through_order`,
    `michaelis_menten_joint_through_order`, `zero_order_elimination_joint_through_order`,
    `transit_absorption_joint_through_order`) that takes its seeded values into a carrier by a
    declared lift: the identity in production, which moves the same values, and
    `Scaled::from_plain` in the rerun.
  - **The record terms.** Each is scored by the record functions the plain pass uses, made generic
    over the carrier (`record_nll_dual`, `custom_likelihood::evaluate_custom_nll_dual`), so every
    term reaches fourth order in the prediction's binary units: a custom likelihood's expression,
    and `log_normal`'s observed and censored terms. `log` is exact on the carrier. The guard on a
    log-normal prediction reads its logarithm only where its `f64` value refuses it, so a plain
    carrier is refused exactly where it was.
- **The remaining entry points (fourth round, 2026-12-21).**
  - **The first-order pass** (`observation_nll_joint_gradient`: the posterior samplers' and the
    quadrature objective's gradient, `FirstOrderFrame::pass_and_score`) takes
    `log_space::first_order_rerun`: the joint second-order rerun's value and gradient, which is
    the same derivative in the same coordinate. Its Hessian is left unread.
  - **The factored joint pass** (#434, `factored_joint.rs`) takes `log_space::factored_rerun`.
    Its kernel pass runs over `Scaled<HigherOrderDual>` of `u = [v; s]`. Each record is scored
    by `record_nll_dual` over that carrier, and the normal-range total is composed into the joint
    coordinate as the plain pass composes its own.
  - **The lane passes.** A lane whose scoring fails at such a record is the per-subject
    function's, which reruns it. Every other lane in the group is its own bits. This covers the
    first-order batches (`observation_nll_joint_gradients` and `_at`), the higher-order batches
    (`conditional_nll_joint_derivatives` and `_at`) and the joint second-order points. No
    per-lane exponent (`Scaled<HigherOrderDual<F64x<L>>>`) is built, because the fallback serves
    every lane pass that scores. The row-only lane passes (`joint_second_order_sensitivities`,
    `joint_higher_order_sensitivities`) score nothing and report the rounded prediction.
  - **The structured loops** take `log_space::structured_rerun`, at the full derivative scope:
    - the occasion pass's mode search and joint term (`occasion_aware_observation_gradient_hessian_and_period`,
      `occasion_aware_joint_observation_term_and_period`);
    - the group pass's value and joint term (`conditional_nll_with_group`,
      `observation_nll_with_group_joint_terms`), which the group and group-chain executions read;
    - the group-occasion joint term (`occasion_aware_with_group_joint_observation_terms`).

    Each runs its own pass again over `CarrierChoice::Scaled`. Its rows carry their binary units
    (`OccasionSecondOrderRecord::binary_units`; the raised readout keeps them), and each record is
    scored by `record_nll_derivatives_in` or `record_nll_joint_derivatives_in`. With no units,
    those are the plain functions themselves.
  - **The other kernels.** Michaelis-Menten's step decides whether an amount is empty or
    negative on the amount's own sign (`DualNumber::value_for_sign`, the unit's value on
    `Scaled`), not on its value rounded to `f64`. Its Lambert `W0` Halley iteration runs on the
    carrier unchanged. Transit absorption keeps every dose on the log-space carrier
    (`DualNumber::holds_an_unbounded_exponent`). A dose's pruning cutoff (#196) holds what it has
    left below `1e-15` of its amount, which is not small beside an amount below `f64`'s range.
    Zero-order elimination's `max(A0 - K0 t, 0)` compares by the unit's sign. Its true zero
    after depletion stays a refusal; a concentration below the range from a positive amount is
    taken.
- **What stays refused** (each refusal names this issue, the record and what the rerun does not
  cover, in the variant the pass failed with, so a caller that counts numerical failures still
  counts it; `log_space::applies`, `refused_on_a_pass_not_built`):
  - a linear system with a negative transfer rate, inflow or amount, on the matrix exponential
    (see "The matrix exponential" below);
  - an integrated `generic_ode`'s amount below the solver's absolute tolerance is the solver's
    noise, not a number with a logarithm (see "An integrated `generic_ode`" below for the setting
    that resolves it);
  - the occasion pass through third and fourth order (`occasion_aware_joint_higher_order_observation`)
    seeds its latent jets on the plain carrier only.

  Two paths refuse such a record as before, with the plain pass's own message. The truncated
  occasion scopes (block elimination, washout, lookahead) move derivative blocks between steps,
  which the log-space carrier does not hold. The occasion third-order directional contractions
  are an unadopted research primitive.
- **Tests.**
  - `crates/mantra-engine/tests/record_terms_in_binary_units.rs` holds the value and joint passes
    at a rate of `1e-400` to the closed form in `ln lambda` (Poisson, negative binomial,
    log-normal; one-compartment), and the analytical two-compartment kernel to its closed form.
  - The same file holds the conditional-mode search's pass at that rate to the same closed form
    with the prior added (Poisson, negative binomial, log-normal; and the analytical
    two-compartment kernel against its joint pass), and checks that a subject inside the range takes
    the plain pass.
  - It also holds the fourth-order pass at a rate of `1e-400` to the closed form's value and every
    derivative through fourth order (Poisson, negative binomial, log-normal). There `z` is about
    920, so the pass's own cancellation of about `z^3` leaves the fourth order about seven digits.
    The third-order pass agrees with the fourth through third order, and the analytical
    two-compartment kernel's fourth-order pass agrees with its joint pass, and with the central
    difference of the joint pass's eta Hessian at third order.
  - `mantra_model::scaled`'s own tests check the carrier's arithmetic, including bit identity
    within the margin.
  - `validation/saem/README.md` section 7 is the evidence on the Poisson fixture. Every failure
    listed under "The defect" is gone:
    - SAEM has 0 failed proposals on all three seeds;
    - every importance-sampling evaluation has 0 failed draws and is qualified;
    - the Louis run has 0 failed proposals;
    - all three importance-sampling EM seeds end `stationary`.

    Every subject that did not fail is computed as before, bit for bit. The censored fixture's
    results and the counts' SAEM, importance-sampling and Louis numbers are unchanged.
  - `crates/mantra-engine/tests/log_space_kernels_and_passes.rs` holds the Michaelis-Menten,
    zero-order elimination and transit kernels at a prediction near `1e-400` to their closed forms
    on the value, joint, first-order and third- and fourth-order passes (and the factored pass on
    Michaelis-Menten). The Michaelis-Menten case has two records, so its second segment starts
    from an amount below the range; without the sign hook the value comes out wrong. The transit
    record is past its dose's pruning cutoff, so it is refused without the pruning hook. The file
    also checks that a lane below the range is the per-subject function's bits and every other lane
    its own, that a subject inside the range takes the plain passes, and that the batches are the
    same bits at 1, 2 and 8 threads. For the matrix exponential (issue #454) it holds a depot and
    central system, authored as `matrix_exponential` and as an affine `generic_ode`, to its closed
    form on every pass, and a mammillary system of four equal peripherals to its lumped analytical
    twin; a system with a negative transfer rate and an integrated `generic_ode` are refused naming
    the issue on every pass.
  - `crates/mantra-engine/tests/log_space_structured_loops.rs` holds the occasion, group and
    group-occasion joint terms, and the group value pass, to the closed form of a two-dose
    one-compartment bolus. `log_space.rs`'s unit test does the same for the occasion mode
    search's pass.

## The matrix exponential (issue #454)

This design first refused the matrix exponential, because a general matrix has no scalar to take
out of its exponential. None is needed: the step's own scaling and squaring, run on the log-space
carrier, holds every entry of the exponential in binary units. What decides whether those entries
have digits is sign, not size.

- **One sign: exact.** A compartmental system has no negative transfer rate (an off-diagonal entry
  of its generator), no negative inflow and no negative amount. Its scaled generator's exponential
  is then non-negative, so every squaring, and the product with the amounts, adds terms of one
  sign. An entry of `1e-400` keeps the relative accuracy of its factors, as a scalar product does.
  The relative error grows with the number of squarings, as it does inside `f64`'s range.
- **Mixed signs: refused.** Two large terms can cancel, and what is left can be their rounding,
  which the carrier would report as a number with a logarithm. The step refuses such a system by
  name (`require_one_sign` in `matrix_exponential.rs`). A `generic_ode` proved affine can be
  authored this way. The check runs on the log-space carrier only.

No substitution is therefore needed on this backend, declared or not, and none is offered.

## An integrated `generic_ode` (issue #454)

A record the default solve cannot resolve is resolved by a tighter one. The absolute tolerance is a
declared setting: with `--generic-ode-atol 1e-300` and `vern7_jet` at every order, a Poisson
record's term, score and Hessian match Michaelis-Menten's exact solution to about `1e-8` at every
amount down to `1e-290` (`validation/ode_resolution/README.md`). `rodas4_jet` is the choice for a
stiff model. The refusal names both.

So no substitution rule was built. Issue #454 proposed three (a log-linear continuation, a record
read as censored at a floor, and the floor itself), each of which would report a value that is not
the model's where the model's own value is available.

**Near the tolerance nothing is refused.** A positive prediction a little above or below the
absolute tolerance (default `1e-10`) is scored as it is, and its relative error is about the
tolerance divided by the prediction. At `1e-11` the default solve's Hessian is off by about a third.
A model whose likelihood reads the logarithm of so small a prediction should declare a tolerance
far below it.

## The defect

At extreme random effects a closed-form kernel's predicted amount, concentration or rate
underflows to exactly `0` in the value pass. A likelihood that reads the prediction's logarithm
(`poisson`'s `y ln lambda`, `log_normal`'s `ln(pred)`, any custom `log(prediction)`) then refuses
the record with "log expression received a non-positive value". The true prediction is positive,
for example about `1e-400`, and its negative log-likelihood is finite (`-y ln lambda` is about
`921 y`).

On issue #355's Poisson fixture this is every remaining failure in `validation/saem/README.md`
section 7:

- SAEM's failed proposals (1, 0 and 4 of 72,000);
- importance-sampling EM seeds 2 and 3 ending at `draw_budget`;
- the importance-sampling evaluation's 2 failed draws per run;
- the Louis run's 18 failed proposals.

Each failure is counted and named today, never dropped. Issue #356 fixed a different mechanism:
derivatives that overflow while the value is finite. Its binary units (`mantra_model::binary_scale`)
need a value that is a normal or subnormal number. They cannot reach a value that is already `0`.

## Where the underflow happens

Every closed-form kernel builds its amounts from factors `exp(-lambda t)` (or `t^n exp(-k t)`),
and each factor underflows once its exponent is below about `-745`. The kernels are generic over
`mantra_model::lanes::JetAlgebra`, so one carrier change reaches all of them:

| kernel | form | underflow |
|---|---|---|
| one-compartment linear (`kernel_steps/one_compartment.rs`) | `A0 e^(-k dt)` per segment; oral and infusion terms as differences of exponentials | the segment factor; an oral difference `e^(-k t) - e^(-ka t)` loses its smaller term first, which is ordinary rounding |
| transit absorption | Erlang terms `t^n e^(-ktr t)` and the same disposition | the exponential factor, and the pruning of a dose whose contribution is below `1e-15` of its amount (#196), which gives an exact zero; the log-space carrier keeps every dose (built) |
| mammillary, analytical (`mammillary.rs`, arrowhead decomposition) | `sum_i P_i e^(-lambda_i dt)` per segment | each eigen-term; the sum underflows when its slowest term does |
| mammillary/linear, matrix-exponential backend (`matrix_exponential.rs`) | Pade [6/6] with scaling and squaring | inside the squaring; the same step runs on the extended carrier, exact entry by entry for a system of one sign (built, issue #454) |
| Michaelis-Menten (`kernel_steps/michaelis_menten.rs`) | `Km W0(z)`, `z = (A0/Km) exp((A0 - Vmax t)/Km)` | `z`, then `W0(z) ~ z`; the Halley iteration runs on the extended carrier, and the step reads an amount's own sign (built) |
| zero-order elimination | reaches an amount of exactly zero in finite time | not an underflow: the true amount is zero, and the refusal is right; a positive amount over a large volume can be below the range, and is taken (built) |
| `generic_ode` (integrator and affine exponential backend) | integrates amounts under an absolute tolerance | an amount below `atol` is the solver's noise, not a number with a logarithm. It cannot be carried in log space in general, so the refusal stays, by name |

## Representation

The proposed representation is a carrier with an unbounded binary exponent: `Scaled<T> { exponent:
i64, unit: T }`, meaning `2^exponent * unit`, where `T` is any carrier (`f64`, `ForwardValue`,
`SecondOrderDual`, the fixed jets, `HigherOrderDual`) and the lane carriers hold one exponent per
lane. This is issue #356's binary unit with the exponent freed from `f64`'s range. The rules:

- `exp(x)` of a normal jet returns `exponent = floor(x0 / ln 2)` and `unit = exp(jet - exponent
  ln 2)`, whose value is in `[1, 2)`. The jet's derivatives are all proportional to `e^x`, so they
  live in the unit too.
- `*` and `/` add and subtract exponents and multiply or divide units.
- `+` and `-` align the smaller exponent to the larger, scaling the smaller unit by `2^-diff`.
  When that addend underflows, the sum is correctly rounded: that is a sum's rounding, not a
  floor. Results are renormalized when a unit leaves `[2^-MARGIN, 2^MARGIN]`.
- `log` returns a plain carrier, `unit.log() + exponent ln 2`. It is normal: its derivatives are
  `d unit / unit`.
- Every other function (`sqrt`, `pow` through `log`, the special functions) either has an exact
  rule on `(exponent, unit)` or converts the scaled number to `T` first, and that conversion's
  underflow is the value's own rounding.

A prediction leaves the kernel as `Scaled<T>`. A record whose likelihood reads the prediction is
scored by evaluating the likelihood expression on `Scaled<T>`:

- `log(prediction)` is then exact.
- `lambda - y ln lambda` adds a `lambda` near `1e-400` to a term near `921 y`, and the sum is
  correctly rounded.
- The result is a plain finite carrier.

The custom path's record derivatives are already taken with respect to `prediction / s`
(issue #356); `s` becomes `2^exponent`. The sensitivities are kept scaled and divided by `s`,
which makes them normal, so every composing site in `lib.rs`, `occasion_execution.rs` and
`block_elimination.rs` keeps its arithmetic.

## Keeping existing results byte-identical (built)

The scaled carrier runs only where the plain carrier underflowed, by detection and rerun.
Whenever a pass produces a record whose prediction is `0` or subnormal, and the record is read by
a likelihood that takes its logarithm, the pass reruns that subject on `Scaled<T>`. Today such a
record is a refusal, or a subnormal with lost digits. The rerun computes the same mathematical
quantity in a wider exponent range, and it is never a substitute value.

Every subject whose predictions are normal numbers takes exactly the code it takes today, bit
for bit. That covers every result in the committed evidence except the failures listed above.
A subject that underflows takes the rerun at every thread count, so results stay bitwise
thread-invariant.

## The derivative carriers (built)

`Scaled<T>` over a `DualNumber` gets `JetAlgebra` through the blanket implementation, so the
generic kernels take it unchanged. What did not come for free, and how it was done:

- **Each pass's entry point.** The value pass, first order, the joint second order
  (`SecondOrderJoint`), the fourth order (`ConditionalJoint`), the factored pass and the lane
  passes each take the rerun dispatch, as "What is built" lists. The checkpointed adjoint is
  `generic_ode`-only and keeps its refusal.
- **Lane carriers.** No per-lane exponent was built. A lane group with an underflowing lane falls
  back to the per-subject function for that lane, as a short group already does, and that
  serves every lane pass that scores.
- **The occasion, group, group-chain and group-occasion kernel loops** run their own pass again
  over `CarrierChoice::Scaled`, at the full scope.
- **`Prediction`** was to carry the exponent as a never-serialized field. As built, the passes'
  rows carry it instead (`binary_units`), which reached every pass without touching the
  hundred-odd sites that construct a `Prediction`. Reports print the rounded prediction, `0`
  below `f64`'s range, so the wire format is unchanged. No grammar or wire change was needed.
