# Full target-mediated drug disposition

A drug, typically a monoclonal antibody, binds its pharmacological target with high affinity, and
the binding itself eliminates drug: the complex is internalized and degraded. At low doses most drug
is bound and cleared through the target, so clearance is fast. At high doses the target saturates
and linear elimination dominates. Exposure therefore rises more than in proportion to dose, and
concentration-time curves bend. The full model of Mager & Jusko keeps free drug, free target and
the drug-target complex as separate states with explicit binding and dissociation. It is the
reference for the quasi-equilibrium (QE), quasi-steady-state (QSS) and Michaelis-Menten
approximations. Those approximations are different models with their own assumptions and would get
their own slugs; none is used here.

**Provenance:** adapted from Mager & Jusko (2001). The structure is theirs: free drug, free target,
complex, first-order synthesis and degradation of the target, binding (`kon`), dissociation
(`koff`) and internalization of the complex (`kint`). This example adds a peripheral distribution
compartment, states amounts in a central volume, and uses monoclonal-antibody-like values chosen for
illustration, not estimates from a publication. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation. A three-state version of the
same model is one of the mechanistic fixtures in
[`validation/global_start/fixtures/`](../../../validation/global_start/fixtures/README.md); the
`generic_ode` integrators are checked in [`validation/ode/`](../../../validation/ode/README.md).

## Model

States are amounts (nmol): drug in the central compartment `A`, drug in the peripheral compartment
`AP`, free target `R` and complex `RC`. Concentrations are amounts divided by the central volume
`V`. Time is in days.

    dA/dt  = -KEL·A - K12·A + K21·AP - KON·A·R/V + KOFF·RC
    dAP/dt =  K12·A - K21·AP
    dR/dt  =  KSYN·V - KDEG·R - KON·A·R/V + KOFF·RC
    dRC/dt =  KON·A·R/V - (KOFF + KINT)·RC

    R(0) = KSYN/KDEG · V           (target at its baseline before the first dose)
    free drug      CFREE = A / V
    total target   RTOT  = (R + RC) / V

| Parameter | Value | Unit | Meaning |
|---|---|---|---|
| V | 3.0 | L | central volume |
| KEL | 0.1 | 1/d | linear (non-target) elimination |
| K12, K21 | 0.2, 0.15 | 1/d | distribution to and from the peripheral compartment |
| KON | 80 | L/(nmol·d) | second-order binding rate |
| KOFF | 8 | 1/d | dissociation (`KD = KOFF/KON = 0.1 nmol/L`) |
| KINT | 0.5 | 1/d | internalization of the complex |
| KSYN | 1.5 | nmol/(L·d) | target synthesis (baseline target `KSYN/KDEG = 1 nmol/L`) |
| KDEG | 1.5 | 1/d | target degradation |
| PROP_C, PROP_RTOT | 0.15, 0.1 | 1 | proportional residual SDs |

`V`, `KEL` and `KSYN` are lognormal across subjects (`X_i = X·exp(ETA_X)`). They share one
subject-level block with variances 0.04, 0.09 and 0.09 and covariances of zero at the generating
values; the fit estimates the whole 3×3 covariance. The other constants are shared by all subjects.

The binding rate `KON·R(0) = 80 /d` is 800 times the linear elimination rate. The system is stiff:
binding equilibrates within minutes of a dose while disposition takes weeks. It runs on the
`generic_ode` integrator (BDF by default), not the matrix exponential, because the binding term is
not affine in the state. `mantra inspect-model` reports which backend compiled.

The package is authored with `mantra model` commands in [`build.sh`](build.sh). The check replays
the script and requires the committed model's semantic hash. The output ports are written with
`mantra model patch`, because the grammar has no text form for an output port.

## Data

The data are synthetic: 24 subjects in four IV arms of 6. Arms 1, 2 and 4 get a single bolus of 30,
300 or 3000 nmol. Arm 3 gets 300 nmol every 14 days, three times. Free drug (`FREE_DRUG`) and total
target (`TOTAL_TARGET`), both in nmol/L, are sampled at 0.04, 0.25, 1, 2, 4, 7, 10, 14, 21, 28, 35, 42 and
56 days. In arm 3 the samples at days 14 and 28 are troughs: they carry an explicit `order` that
puts them before the dose at the same time. The values were simulated from the model's own values
with `mantra simulate --seed 2361002`. No value is censored.

The low dose shows target-mediated elimination: the free drug falls quickly once it no longer
saturates the target. The high dose saturates the target, so its free-drug curve is linear. Total
target rises above baseline, because the complex is eliminated more slowly than free target.

## Likelihood and objective

Both endpoints use `proportional_normal`, each with its own residual parameter (`PROP_C`,
`PROP_RTOT`). Endpoints own disjoint residual parameters. The population objective is
`LaplaceContinuous`.

The checked fit holds the six binding and distribution constants (`K12`, `K21`, `KON`, `KOFF`,
`KINT`, `KDEG`) at their values through [`requests/held-binding-constants.json`](requests/held-binding-constants.json),
an analysis request. It estimates `V`, `KEL` and `KSYN`, their variances and the two residual SDs
with the default `rtr` optimizer. In practice the binding constants of such a model often come from
in vitro measurements. Here, holding them keeps the fit inside the example check's time budget: the
exact Laplace gradient of a stiff four-state system with fourteen free coordinates is expensive.
The fit skips the uncertainty step (`--no-uncertainty`).

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/tmdd-full
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 12
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json \
    --held-request $D/requests/held-binding-constants.json --no-uncertainty
```

The fit runs only in the full tier (`just examples-full`; about 3 minutes). It starts from `V = 4`,
`KEL = 0.07` and `KSYN = 1.0`, converges in 15 iterations, and returns `V ≈ 3.07 L`, `KEL ≈ 0.109 /d`
and `KSYN ≈ 1.41 nmol/(L·d)` against the generating 3.0, 0.1 and 1.5 (`expected/fit.json`).

## Predictive check

The `vpc-free-drug-*` and `vpc-total-target-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-free-drug-request.json` and `vpc-total-target-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The four arms are pooled and neither check is prediction-corrected: under target-mediated disposition the typical prediction of a low dose late in the profile is tiny, and dividing by it inflates the corrected values (as in the Michaelis-Menten example). Two observed percentiles of 39 fall just outside their intervals on each endpoint. On the linear axis the free-drug panel is dominated by the 3000 nmol arm and the lower arms lie flat near zero; a log axis is issue #395.

![Visual predictive check of free drug](figures/vpc-free-drug.svg)

![Visual predictive check of total target](figures/vpc-total-target.svg)

## Limitations

- No QE, QSS or Michaelis-Menten approximation, and no comparison with one.
- The binding constants are held in the checked fit. Estimating all of them from free drug and
  total target alone needs a richer design (more doses near the target's saturation point) and
  more time than the check allows.
- The values are illustrative and do not describe a particular antibody.

## References

- Mager DE, Jusko WJ. General pharmacokinetic model for drugs exhibiting target-mediated drug
  disposition. J Pharmacokinet Pharmacodyn. 2001;28(6):507-532.
  [doi:10.1023/A:1014414520282](https://doi.org/10.1023/A:1014414520282)
