# The tutorials' categorical FREM case, worked (issue #302)

On demand (`just frem-categorical-example`, `validation/scripts/frem_categorical_pharmpy_example.py`,
stamped with the revision it ran at). It needs the PharmPy adapter's environment.

## The tutorials' surrogate

The Pharmpy and PMXFrem FREM tutorials model a binary covariate as one more Gaussian coordinate of
the joint block:

- a 0/1 column, with its proportion as its mean;
- its covariance with the response effects estimated like a continuous covariate's;
- a multi-level covariate becomes one such column per non-reference level.

Pharmpy's FREM post-processing (`calculate_results_from_samples` with `categorical=[...]`) reports a
categorical covariate's effect as a ratio. It compares a parameter's conditional median at the
non-mode value with its median at the mode.

## The population and the two fits

numpy simulates one population of 300 subjects:

- one-compartment oral PK;
- weight on the identity scale, as Pharmpy's FREM models a continuous covariate;
- sex F with probability 0.4, where F shifts ETA_CL by 0.3 and weight by -6 kg;
- a quarter of the sexes missing completely at random.

MANTRA fits it twice:

- **The general location model.** SEX is categorical with reference M. Its contrast of F against M
  on ETA_CL has a delta-method interval, and is reported unadjusted and adjusted for weight.
- **The tutorials' surrogate.** SEX is a 0/1 numeric column, a continuous FREM covariate with an
  identity transform at zero. It is drawn from 500 times. Its joint block and those draws go to
  Pharmpy's `calculate_results_from_samples` (`pharmpy-core` 2.4.0, `rescale=False`).

One population's estimates follow its own draws, not the generating model's. So the table also
gives this population's drawn effects (F's mean ETA_CL less M's, over every subject), which the
estimates are set against. The recovery study ([`../README.md`](../README.md)) is the evidence on
bias and coverage over many populations.

Pharmpy's effect is set beside the same quantity computed here from the same draws. They must agree
to rounding, so what differs is the convention, not the arithmetic. Nothing NONMEM runs, and no
objective is compared.

<!-- example:start -->
Revision `c27fa1ff2355`. pharmpy-core 2.2.0, 300 subjects (227 sexes recorded), 500 draws; fits converged: general location True, surrogate True.

| CL ratio | estimate | 95% interval |
|---|---:|---:|
| truth: F against M | 1.35 |  |
| truth: F against M, adjusted for weight | 1.477 |  |
| this population's drawn effects: F against M | 1.235 |  |
| general location: F against M | 1.23 | 1.14 to 1.327 |
| general location: adjusted for weight | 1.412 | 1.329 to 1.499 |
| surrogate, Pharmpy (draw mean of the ratio) | 1.23 |  |
| surrogate, the same draws by formula | 1.23 |  |
| surrogate at its estimate | 1.231 |  |

| quantity | value |
|---|---:|
| P(F), general location | 0.3762 |
| mean of the 0/1 column, surrogate | 0.3728 |
| surrogate's mass below -0.5 or above 1.5 | 0.0484 |
| Pharmpy's mode and other value | 0, 1 |
<!-- example:end -->

## How the surrogate differs from the general location model

1. **What the effect measures.** Pharmpy's categorical effect is the Gaussian regression of the
   effect on the 0/1 column: the slope `Omega_ps / Omega_ss`, times one.
   - On complete data that slope is the difference in group means, the general location contrast.
   - Where a category is missing, the surrogate marginalizes the column as a Gaussian coordinate.
     The general location model marginalizes it as the exact mixture over the two levels.
2. **What the objective is.** The surrogate's density at a 0/1 value is a Gaussian density at a
   point, not a probability. So its objective is not the likelihood of the data, and it puts
   probability on values that are neither 0 nor 1 (the table's mass off the levels).
3. **What the contrast is conditional on.** The surrogate's effect is "each": the column alone. The
   general location model names what each contrast is conditional on: unadjusted, or adjusted for
   the continuous covariates.
4. **More than two levels.** A multi-level covariate's dummies are jointly Gaussian in the
   surrogate, and put mass on two levels at once. The recovery study ([`../README.md`](../README.md))
   measures that mass for a four-level covariate. Under the general location model it is zero.
