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
<!-- generated:pbpk-evidence:end -->
