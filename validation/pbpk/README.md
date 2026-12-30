# PBPK workflows against an independent reference (issue #342)

`validation/scripts/pbpk_evidence.py` (`just on-demand pbpk-evidence`) runs `mantra pbpk
compile`, `pbpk audit`, `pbpk trial` and `pbpk population` on the demonstrators under
`fixtures/pbpk/` (and variants of them written in the script) and compares every sampled
prediction, exposure metric, ratio, partition coefficient and scaled clearance with a reference
written in the script from the same documents: the organ table, flows, compositions and compound
properties are read from the JSON, the right-hand side is assembled in NumPy (flow-limited organs,
two-space organs, the well-stirred liver with its portal inflows, glomerular filtration and
saturable secretion, depot and compartmental-transit absorption, metabolite formation by the
molar-mass ratio, enzyme turnover under a perpetrator) and solved by scipy's Radau, and the
partition coefficients come from the published equations of Poulin and Theil (2002) and Rodgers
and Rowland (2005). The reference reads none of MANTRA's code or output, except that the
step-series check takes the perpetrator series MANTRA handed to the victim as its own input.

The demonstrators are illustrative: their physiology and compounds are not a reference individual
or a real drug, and nothing here is a claim of validated or qualified status for any model.

The cases:

- **iv bolus, iv infusion**: the intravenous demonstrator's venous and arterial plasma, liver,
  lumped tissue and urine at every sampled time; AUC (an integral state of the reference), Cmax
  and tmax (a bounded search on the dense reference solution), the urine amount at 24 h;
- **steady state**: a 400 h constant infusion against `R / (CL_H + CL_R)`, each organ's
  well-stirred blood clearance `Q fu_b CL / (Q + fu_b CL)` with `fu_b = fu_p / BP`, the liver's
  flow the hepatic artery plus the portal flow;
- **mass ledger iv, mass ledger oral**: `pbpk audit --protocol` on the IV demonstrator and the
  whole-body oral demonstrator (two-space muscle, metabolite, transit absorption): the largest
  relative residual of `dosed - body - sinks - metabolites` along each arm, and no failed grid row;
- **dose linearity**: 100 against 300 mg;
- **permeability limit**: the lumped tissue as a two-space organ at PS 20 L/h against the
  two-space reference; at PS 1e7 L/h against the perfusion-limited organ with
  `Kp' = BP f + Kp (1 - f)`; and the control that PS 20 L/h differs from that limit;
- **no dose**: an arm with no regimens gives every prediction and AUC zero;
- **oral oral, oral intravenous, transit fraction absorbed**: the whole-body oral demonstrator
  against the reference, and the feces at 48 h against `dose (kt / (ka + kt))^n`;
- **partitions**: Poulin-Theil (the oral demonstrator over the whole body) and Rodgers-Rowland
  (the strong-base perpetrator over the reduced body) against the equations in the script;
- **ivive**: the microsomal clearance scaled to the liver;
- **ddi alone, ddi with inhibitor**: the victim alone against the reference; under the perpetrator,
  MANTRA's samples against the reference driven by the same 0.25 h step series, and the exposure
  ratios against a reference that couples perpetrator and victim continuously, so the declared
  step's effect is what the tolerance allows;
- **threads**: the population ledger and the trial over its accepted candidates at 1 and 4
  threads, byte for byte (the trial report's thread count removed).

The tolerances are stated in the script before the first run (`TOLERANCES`).

<!-- generated:pbpk-evidence:begin -->
Recorded at `2c811c4405`, MANTRA under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-13`; the reference: right-hand sides assembled here from the documents, scipy Radau at rtol 1e-11 and atol 1e-14, an AUC state integrated with the system, Cmax by a bounded search on the dense solution, partitions from the published equations.

| case | quantity | largest deviation | tolerance | holds |
|---|---|---:|---:|---|
| iv bolus | prediction | 1.5e-12 | <= 1e-06 | yes |
| iv bolus | auc | 4.4e-08 | <= 1e-06 | yes |
| iv bolus | cmax | 0.0e+00 | <= 1e-05 | yes |
| iv bolus | tmax | 0.0e+00 h | <= 2e-02 h | yes |
| iv infusion | prediction | 1.2e-12 | <= 1e-06 | yes |
| iv infusion | auc | 5.0e-09 | <= 1e-06 | yes |
| iv infusion | cmax | 8.5e-09 | <= 1e-05 | yes |
| iv infusion | tmax | 1.2e-08 h | <= 2e-02 h | yes |
| steady state | steady state | 5.8e-14 | <= 1e-06 | yes |
| mass ledger iv | mass ledger | 2.7e-13 | <= 1e-06 | yes |
| mass ledger iv | failed ledger rows | 0 | 0 | yes |
| mass ledger oral | mass ledger | 5.9e-14 | <= 1e-06 | yes |
| mass ledger oral | failed ledger rows | 0 | 0 | yes |
| dose linearity | dose linearity | 6.1e-16 | <= 1e-09 | yes |
| permeability limit | prediction | 2.0e-11 | <= 1e-06 | yes |
| permeability limit | permeability limit | 6.9e-06 | <= 1e-04 | yes |
| permeability limit | control: PS 20 L/h against the limit | 5.6e+00 | >= 1e-02 | yes |
| no dose | zero dose | 0.0e+00 | <= 1e-12 | yes |
| oral oral | prediction | 3.4e-09 | <= 1e-06 | yes |
| oral oral | auc | 3.5e-09 | <= 1e-06 | yes |
| oral oral | cmax | 3.4e-10 | <= 1e-05 | yes |
| oral oral | tmax | 5.0e-07 h | <= 2e-02 h | yes |
| oral intravenous | prediction | 2.2e-09 | <= 1e-06 | yes |
| oral intravenous | auc | 3.1e-08 | <= 1e-06 | yes |
| oral intravenous | cmax | 0.0e+00 | <= 1e-05 | yes |
| oral intravenous | tmax | 0.0e+00 h | <= 2e-02 h | yes |
| transit fraction absorbed | cat fraction | 7.8e-16 | <= 1e-06 | yes |
| partitions | partitions | 1.8e-16 | <= 1e-10 | yes |
| ivive | ivive | 0.0e+00 | <= 1e-12 | yes |
| ddi alone | prediction | 1.7e-08 | <= 1e-06 | yes |
| ddi alone | auc | 1.1e-08 | <= 1e-06 | yes |
| ddi alone | cmax | 1.0e-10 | <= 1e-05 | yes |
| ddi with inhibitor | ddi series | 1.7e-09 | <= 1e-05 | yes |
| ddi with inhibitor | ddi ratio | 6.8e-03 | <= 2e-02 | yes |
| threads | population ledger at [1, 4] threads | identical | identical | yes |
| threads | trial report at [1, 4] threads | identical | identical | yes |

The exposure ratios of the DDI arm (MANTRA on the 0.25 h step series; the reference coupled continuously):

| ratio | mantra | reference |
|---|---:|---:|
| auc_ratio | 6.4304 | 6.4566 |
| cmax_ratio | 1.9794 | 1.9930 |
| auc_m1_ratio | 0.4263 | 0.4238 |

The population: 40 candidates requested, 38 accepted, rejected {"implausible": 1, "impossible_bounds": 1}, failed {"equilibrium_failed": 0, "output_failed": 0, "solver_failed": 0}.

![The intravenous demonstrator](assets/iv.svg)

![Mass ledgers](assets/mass_ledger.svg)

![The permeability limit](assets/permeability_limit.svg)

![The drug-drug interaction](assets/ddi.svg)
<!-- generated:pbpk-evidence:end -->
