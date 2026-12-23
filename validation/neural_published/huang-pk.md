# A joint PK baseline for enfortumab vedotin

**A seven-parameter model was enough to improve the repeat-dose predictions in this pilot.**
With central release only and a fixed 1 nM working SD, its mean error across the six curves
was 25.6%. All 59 predictions at the later observations were positive. The lowest corresponding
error among the [neural runs](huang-training.md) was 56.8%. The main gain over separate
networks was in free MMAE. The separate CLI network still had lower errors for ADC in both arms.

**This comparison is exploratory.** We saw doses 2 and 3 before choosing the equations and
the comparison metric. The fitting data contain only the 46 first-dose means. The two arms
come from the same study. A blind comparison needs another study, with the model and scoring
rule fixed before looking at its outcomes.

![Eight-parameter model over three doses with two choices of observation error](assets/huang_pk.png)

Filled points are the training means from [Takahashi et al. (2020), Fig. 1](https://doi.org/10.1007/s10637-019-00844-x).
Open points are the subsequent doses. The [digitization](data/huang_takahashi2020_fig1.json)
is adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study used
30-minute infusions. Like the neural pilot, we approximate them with boluses on days 0, 7 and 14.

## Repeat-dose performance

For each curve, the table shows $100\sum_i |p_i-y_i|/\sum_i y_i$ over doses 2 and 3.
The mean gives each curve the same weight. Negative predictions count in full, including
when the original AUC error is undefined. The [report](reports/huang_pk.json) also retains
the original signed AUC error and the first-dose scores. A and B received 1 and 1.25 mg/kg,
respectively. Each PK fit and each joint neural fit used all three analytes in both arms.
The separate runs used one network per analyte.

<!-- errors:start -->
| Model | TAb/A | TAb/B | ADC/A | ADC/B | fMMAE/A | fMMAE/B | Mean | Nonpositive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PK, fixed | 10.4 | 22.8 | 36.2 | 40.8 | 19.1 | 24.2 | 25.6 | 0 of 59 |
| PK, combined | 7.2 | 27.6 | 36.6 | 43.5 | 28.0 | 21.7 | 27.4 | 0 of 59 |
| Central only, fixed | 10.4 | 22.8 | 36.2 | 40.8 | 19.1 | 24.2 | 25.6 | 0 of 59 |
| Central only, combined | 7.2 | 27.6 | 36.6 | 43.5 | 28.0 | 21.7 | 27.4 | 0 of 59 |
| Joint neural, CLI | 873.3 | 831.3 | 753.3 | 614.0 | 1596.9 | 887.9 | 926.1 | 33 of 59 |
| Joint neural, Rust Eq. 7 | 43.7 | 44.5 | 49.1 | 47.9 | 110.6 | 45.1 | 56.8 | 25 of 59 |
| Joint neural, NumPy | 40.4 | 55.7 | 72.6 | 61.7 | 63.7 | 67.7 | 60.3 | 17 of 59 |
| Separate neural, CLI | 11.1 | 23.9 | 31.7 | 35.0 | 162.2 | 146.2 | 68.4 | 17 of 59 |
| Separate neural, Rust Eq. 7 | 10.4 | 22.9 | 34.4 | 42.1 | 347.4 | 212.7 | 111.7 | 0 of 59 |
| Separate neural, NumPy | 10.6 | 22.7 | 34.6 | 42.5 | 364.2 | 229.8 | 117.4 | 0 of 59 |
<!-- errors:end -->

The five ADC observations within 0.05 days of day 14 account for 55% of total absolute ADC
error in the fixed-SD baseline. For instance, the arm A figure places 121.7 and 7.75 nM at
days 13.972 and 13.981. A few hundredths of a day can put a point on the other side of a
bolus. All observations retain their digitized times. The time band is a post-hoc diagnostic.
A [post hoc rescoring](huang-sample-times.md) assigns each near-dose sample to a side of its
dose from the article's sampling schedule.

The combined error model improved TAb in arm A and free MMAE in arm B but increased mean
error overall. That comparison changes the error assumption within the PK model. It does
not establish how the original neural network would respond to the same change.

## Model and fit

The [driver](../scripts/huang_pk.py) runs `mantra fit` with L-BFGS on the same first-dose
aggregate records. The population objective is `FixedEffectsLikelihood`, without random effects.
The CLI recognizes the constant-rate system and propagates it by matrix exponential.
The runs have a 500-iteration limit and retain unconverged results. The eight-parameter
fixed-SD fit improved by less than 0.000002 NLL units between steps 200 and 500.

<!-- fits:start -->
| PK model | Parameters | Iterations | Converged | Final NLL | Peripheral release per day |
| --- | ---: | ---: | --- | ---: | ---: |
| PK, fixed | 8 | 500 | no | 2172.8009 | 8.78e-26 |
| PK, combined | 8 | 66 | yes | 133.4148 | 6.97e-10 |
| Central only, fixed | 7 | 158 | yes | 2172.8009 | omitted |
| Central only, combined | 7 | 29 | yes | 133.4148 | omitted |
<!-- fits:end -->

The fixed working SD is 1 nM. The combined working SD is
$\sqrt{(0.1\,\mathrm{nM})^2+(0.2\mu)^2}$ at predicted concentration $\mu$.
These are sensitivity assumptions about the reported means. The additive component keeps
the variance positive at zero free MMAE immediately after dosing.

The eight structural parameters are the outward and return rates, central antibody
elimination, central and peripheral deconjugation, free MMAE elimination, and two apparent
volumes. All are positive. Conjugated and bare antibody have the same distribution and
clearance rates. In each location a deconjugation event transfers one antibody equivalent
from conjugated to bare and releases four payload equivalents to a single free pool.
Clearance of intact ADC removes its bound payload. This is an all-or-none release approximation.
Total antibody reads the sum of central conjugated and bare antibody. Doses add only to
central ADC. No state resets at later doses.

Only transfers and clearance remove material from a compartment, at rates proportional
to its own amount. This preserves nonnegativity. An independent DOP853 solve in total and
intact antibody coordinates superposes single-dose responses, checks antibody and payload
balances including eliminated material, and verifies all CLI trajectories. The driver
also reconstructs each Gaussian negative log likelihood from the training means.

Both eight-parameter fits placed peripheral release near zero. Removing that pathway and
refitting changed concentrations by less than 0.0005 nM anywhere on the prediction grid.
This provides little evidence for estimating the extra rate here. Neither the remaining
rates nor the apparent free volume are established as separately identifiable. Before adding
a neural rate multiplier, the most useful check is the timing of samples around the bolus.
A [post hoc trial](huang-positive-network.md) replaces rates of this model by positive network outputs.

## Reproduction

From the worktree root, use the pilot Python environment and a release CLI. The driver
checks the neural report against the source data digest. It saves inputs and raw CLI outputs
under `target/huang-pk/full`. Use `--mantra` to select another binary.

```sh
python3 validation/scripts/huang_pk.py --mode full
python3 validation/scripts/huang_pk.py --mode full --check
```

The [smoke report](reports/huang_pk_smoke.json) and [smoke plot](assets/huang_pk-smoke.png)
use two iterations per fit.
