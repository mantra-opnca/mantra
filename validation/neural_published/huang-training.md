# Enfortumab vedotin after three doses

**The joint CLI fit improved on dose 1 but extrapolated poorly.** Its negative log
likelihood fell from 1,391.31 at step 50 to 1,201.43. At the final point, 33 of the 59
held-out predictions were nonpositive. For both arms the predicted ADC and free MMAE
areas were nonpositive, while TAb exposure was more than ten times the observed area.

All three approaches use the same first-dose means and starting weights. The plots include
each method's last iterate, even when the optimizer did not converge.

- **Pink** shows the standard `mantra fit` run. It fits the reported means with an aggregate
  Gaussian likelihood and a fixed working SD of 1 nM for each analyte. This gives each
  squared error the same weight in nM. It uses no temporal term or prefix augmentation.
- **Teal** shows [a custom Rust example](../../crates/mantra-fit/examples/huang_training.rs).
  It uses MANTRA's model compiler, event records, network derivatives and Adam updates. The
  example implements its own RK4 steps, discrete reverse pass, Eq. 7 loss and epoch loop.
  Both pink and teal predictions come from `mantra simulate` on their own fitted packages.
- **Dashed orange** shows the independent NumPy implementation of Eq. 7 with exact SELU.
  The other two approaches use the pilot's smooth approximation to SELU.

See the [constant-rate PK baseline](huang-pk.md) for a joint mechanistic comparison on the same records.

## One joint fit per method

Each method fits one eight-state network across both arms and all three analytes.
The 46 first-dose means comprise 16 TAb, 14 ADC and 16 free MMAE values. Conjugated
MMAE receives dose but has no observed endpoint in this study. The four latent states
start at zero. Days 7 and 14 add a new dose without refitting the network.

![Joint network across all three doses and both arms](assets/huang_joint.png)

Filled circles show the 46 training means. Open circles show the 59 held-out means. Vertical
lines mark the second and third doses. The axes are linear near zero so negative predictions
remain visible. The two dose levels use the same scale for each analyte.

## Standard MANTRA fit

The CLI reports `FixedEffectsLikelihood` for these models with no random effects. Each run
uses L-BFGS, a budget of 200 iterations, two threads and no uncertainty step. The request
selects the checkpointed ODE adjoint and the fit reports `network_forward` as its gradient
realization. The negative log likelihood (NLL) and Eq. 7 loss have different scales.

The CLI reported convergence under its plateau rule for separate ADC at iteration 114
and the joint network at iteration 179. In both cases the line search could resolve no
further decrease while the gradient norm was still above its tolerance. Separate TAb
and free MMAE reached the iteration limit without converging.

Both arms contributed to every fit. The NLL at 50 is the value after the 50th accepted
step. The [report](reports/huang_training.json) keeps the NLL of every accepted step. Each
final value was checked against the sum of the Gaussian terms for the individual reported
means, matching both arm and source row.

<!-- cli:start -->
| Network | Means | Iterations | Converged | Initial NLL | NLL at 50 | Final NLL | Failed arms |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| TAb | 16 | 200 | no | 43871.036 | 362.395 | 313.764 | 0 of 2 |
| ADC | 14 | 114 | yes | 83700.068 | 779.826 | 741.712 | 0 of 2 |
| fMMAE | 16 | 200 | no | 52.349 | 16.670 | 14.900 | 0 of 2 |
| Joint | 46 | 179 | yes | 127543.608 | 1391.306 | 1201.426 | 0 of 2 |
<!-- cli:end -->

## Separate versus joint predictions

![Separate and joint networks trained on dose 1 and followed through doses 2 and 3](assets/huang_training.png)

Compare methods within the same panel on held-out predictions. The CLI optimizes a
different criterion, and its folded coordinates differ from the coordinates used by
Adam. This comparison cannot isolate the effect of the optimizer.

Both Eq. 7 implementations gave positive predictions at all 59 held-out observations with
separate networks. Their free MMAE AUC errors over doses 2 and 3 were still large, at +318% and +210% in custom Rust and
+336% and +228% in NumPy for 1 and 1.25 mg/kg, respectively. The joint networks gave
nonpositive predictions at 25 of 59 held-out observations in custom Rust and 17 of 59 in NumPy.
A nonpositive predicted AUC makes the percentage error undefined. All such values remain
in the [full report](reports/huang_training.json) as `null`.

Each cell gives the signed AUC error across doses 2 and 3 followed by the count of
nonpositive predictions over all held-out records for that curve. Arm A received 1 mg/kg
and arm B received 1.25 mg/kg.

<!-- held:start -->
| Network | Analyte | Arm | mantra fit | Custom Rust | NumPy |
| --- | --- | --- | ---: | ---: | ---: |
| Separate | TAb | A | -18.2% (0/10) | -17.9% (0/10) | -18.1% (0/10) |
| Separate | TAb | B | -10.0% (0/10) | +2.0% (0/10) | +0.7% (0/10) |
| Separate | ADC | A | -54.1% (0/9) | -47.9% (0/9) | -47.8% (0/9) |
| Separate | ADC | B | +12.8% (0/10) | +16.9% (0/10) | +16.6% (0/10) |
| Separate | fMMAE | A | undefined (8/10) | +318.4% (0/10) | +336.2% (0/10) |
| Separate | fMMAE | B | undefined (9/10) | +209.6% (0/10) | +228.3% (0/10) |
| Joint | TAb | A | +1044.3% (0/10) | -123.0% (4/10) | -116.2% (3/10) |
| Joint | TAb | B | +1004.7% (0/10) | -87.4% (5/10) | -171.7% (4/10) |
| Joint | fMMAE | A | undefined (8/10) | undefined (5/10) | +60.9% (0/10) |
| Joint | fMMAE | B | undefined (8/10) | -84.3% (1/10) | +73.3% (0/10) |
| Joint | ADC | A | undefined (8/9) | -98.6% (5/9) | -273.8% (5/9) |
| Joint | ADC | B | undefined (9/10) | -23.2% (5/10) | -137.4% (5/10) |
<!-- held:end -->

AUC uses the trapezoidal rule at the digitized times in each window. Percentage error follows
Huang et al. (2026), Eq. 9, $100(P-O)/\min(P,O)$ for positive predicted and observed areas.
These are study means from [Takahashi et al. (2020), Fig. 1a–c](https://doi.org/10.1007/s10637-019-00844-x),
[digitized and converted to nM](data/huang_takahashi2020_fig1.json) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This one-study pilot cannot establish
individual predictive performance.

## Eq. 7 training and checks

<!-- training:start -->
| Network | Epochs | Custom Rust final loss | NumPy final loss |
| --- | ---: | ---: | ---: |
| TAb | 1,000 | 17.131 | 16.656 |
| ADC | 1,000 | 29.521 | 31.161 |
| fMMAE | 1,000 | 3.687 | 3.665 |
| Joint | 6,000 | 6.284 | 9.122 |
<!-- training:end -->

Each row uses the same starting weights in both implementations. The Rust network uses
the pilot's smooth approximation to SELU folded into softplus layers. NumPy uses exact SELU.
The comparison therefore includes an activation change. Losses are evaluated **after**
the last update. The [original NumPy run](reports/neural_published_huang.json) logged the loss
before the last update.

- The [driver](../scripts/neural_huang_comparison.py) uses the [oracle's](../scripts/neural_published_huang.py)
  seeded normal weights (SD 0.01, seed 20261222 plus row index starting at zero) and zero biases.
  Both implementations use full-batch Adam in the unfolded coordinates, learning rate 0.0005,
  coupled weight decay $10^{-8}$ and a maximum RK4 step of 0.05 days.
- Huang et al., Eq. 7 weights squared residuals by 10 and squared changes in residuals by 1.
  Each term divides by the prediction at the start of the term, floored at 10% of the observed
  concentration as in the pilot. Each arm divides by its dose and the corresponding count over
  prefixes ending at $21/k$ days for $k=1,\ldots,10$. Training includes only times before day 7.
  This loss has no likelihood interpretation here. The custom trainer ignores the packages' additive-normal
  endpoint declarations. Only the CLI run scores an aggregate likelihood.
- One bolus on each of days 0, 7 and 14 adds to cumulative dose. Each physical state equals
  its continuous displacement plus its dose coefficient times cumulative dose. The joint
  coefficients for TAb, ADC and conjugated MMAE are in the ratio 1 to 1 to 4.
  Latent states reset before repeat doses. The pilot approximates the study's 30-minute
  infusions by instantaneous jumps.
- At the same smooth activation, the largest initial gradient discrepancy relative to the
  largest absolute NumPy component was below $7\times10^{-15}$. The two implementations'
  final losses at the same Rust weights agreed within $3\times10^{-14}$. Over both arms and
  all three doses, the largest absolute MANTRA prediction difference from a smooth DOP853
  solve divided by the maximum absolute reference value per custom Rust curve was below $3\times10^{-7}$.
  The driver also checks each CLI curve against DOP853 using the CLI's fitted weights.

## Reproduce the comparison

Run from the repository root with the pilot's Python environment. The optional work directory
keeps the inputs and results under `full/<architecture>/`. Each `fit.json` is raw CLI output,
`cli_fitted.json` is its model package and `fitted.json` is the custom trainer's package.

```sh
cargo build --release -p mantra-cli
cargo build --release -p mantra-fit --example huang_training
python3 validation/scripts/neural_huang_comparison.py --mode full --work target/huang
```

The [smoke check](reports/huang_training_smoke.json) runs two CLI iterations and 40 Adam
epochs with `--mode smoke` and writes a [separate figure](assets/huang_training-smoke.png).
Run `python3 validation/scripts/neural_published_huang.py render --check` to verify the tables.
