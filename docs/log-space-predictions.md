# Log-space predictions (issue #357)

Status: the owner chose the focused subset of this design (section "What is built"). The
log-space carrier, and the rerun of the value pass, the joint second-order pass, (since the second
slice, 2026-12-19) the eta-only second-order pass of the conditional-mode search and (since the
third, 2026-12-20) the joint pass through third and fourth order, for the `one_compartment_linear`
and analytical `mammillary_linear` kernels, are built. The rest of the design below is what is
left; each part of it keeps the record's refusal.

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
  - **Which plans.** `one_compartment_linear` and the analytical `mammillary_linear` kernel, on a
    plan with no residual-effect binding, `iov_lumped`, held-zero effect, hidden-Markov endpoint
    or likelihood that reads the state.
  - **A true zero stays a refusal.** A prediction that is truly zero (before a dose reaches the
    compartment) is zero on the log-space carrier too, and the record is refused as before.
- **The joint pass through third and fourth order (third slice).**
  - **What it serves.** `conditional_nll_joint_higher_order_derivatives` (the Laplace
    log-determinant's `theta`-sensitivity, the two-stage stage's spread term) and its third-order
    sibling take the same rerun (`log_space::higher_order_rerun`).
  - **The kernel pass.** It runs over `Scaled<HigherOrderDual>`. Each kernel's joint pass is one
    generic function (`one_compartment_joint_through_order`, `mammillary_joint_through_order`) that
    takes its seeded values into a carrier by a declared lift: the identity in production, which
    moves the same values, and `Scaled::from_plain` in the rerun.
  - **The record terms.** Each is scored by the record functions the plain pass uses, made generic
    over the carrier (`record_nll_dual`, `custom_likelihood::evaluate_custom_nll_dual`), so every
    term reaches fourth order in the prediction's binary units: a custom likelihood's expression,
    and `log_normal`'s observed and censored terms. `log` is exact on the carrier. The guard on a
    log-normal prediction reads its logarithm only where its `f64` value refuses it, so a plain
    carrier is refused exactly where it was.
  - **Not covered.** The factored joint pass (#434, a declared realization) does not take the
    rerun and refuses such a record as before.
- **What still refuses.** Every other kernel (transit absorption, Michaelis-Menten, zero-order
  elimination, the matrix-exponential backends, `generic_ode`) and every structured loop refuses the
  record exactly as before: nothing that worked changes.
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
| transit absorption | Erlang terms `t^n e^(-ktr t)` and the same disposition | the exponential factor |
| mammillary, analytical (`mammillary.rs`, arrowhead decomposition) | `sum_i P_i e^(-lambda_i dt)` per segment | each eigen-term; the sum underflows when its slowest term does |
| mammillary/linear, matrix-exponential backend (`matrix_exponential.rs`) | Pade [6/6] with scaling and squaring | inside the squaring; a scaled matrix would need a shift whose exponential is taken apart, which a general `A` has no exact form for |
| Michaelis-Menten (`kernel_steps/michaelis_menten.rs`) | `Km W0(z)`, `z = (A0/Km) exp((A0 - Vmax t)/Km)` | `z`, then `W0(z) ~ z`; the Halley iteration would have to run on the extended carrier |
| zero-order elimination | reaches an amount of exactly zero in finite time | not an underflow: the true amount is zero, and the refusal is right |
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

## The derivative carriers (left, except the joint second-order pass)

`Scaled<T>` over a `DualNumber` gets `JetAlgebra` through the blanket implementation, so the
generic kernels take it unchanged. What does not come for free:

- **Each pass's entry point.** The value pass, first order, the joint second order
  (`SecondOrderJoint`), the fourth order (`ConditionalJoint`, built in the third slice), the adjoint
  and the lane passes each instantiate a concrete carrier. Each needs a `Scaled` instantiation and the rerun
  dispatch. A lane group with an underflowing lane falls back to the per-subject function, as a
  short group already does.
- **Lane carriers** need a per-lane exponent: `Scaled<HigherOrderDual<F64x<L>>>`, `Scaled<SecondOrderFixed<N, F64x<L>>>`.
- **The occasion, group, group-chain and group-occasion kernel loops** (`occasion_kernel_loops.rs`
  and the group executions) instantiate their own carriers and need the same rerun.
- **The checkpointed adjoint** is `generic_ode`-only and keeps its refusal.
- **`Prediction`** was to carry the exponent as a never-serialized field. As built, the second-
  order pass's rows carry it instead (`binary_units`), which reached the passes in scope without
  touching the hundred-odd sites that construct a `Prediction`. Reports print the rounded
  prediction, `0` below `f64`'s range, so the wire format is unchanged.

## Scope of what is left

The estimates written before the subset was chosen (the carrier and the evidence are now done):

- `Scaled<T>` with the full `DualNumber` surface and its tests: about two days.
- The lane variant: one to two days.
- The rerun dispatch in every pass entry point and structured loop, and the `Prediction` field:
  three to five days.
- Michaelis-Menten's `W0` on the extended carrier: one day, if its branches read only rates.
- Evidence (closed-form tests at a prediction near `1e-400`, section 7 rerun, thread invariance):
  about two days.

Together that is roughly two weeks. The matrix-exponential backend and `generic_ode` stay refused
by name. No grammar or wire change is needed. A focused subset is possible: the scalar
one-compartment and analytical mammillary kernels on the value and joint second-order passes,
which are what SAEM, importance sampling, importance-sampling EM and Louis read on the Poisson
fixture. The occasion and group loops and the fourth-order and lane passes would then refuse the
rerun by name until they are done.
