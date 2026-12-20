# QSP dynamics against an independent reference (issue #329)

`validation/scripts/qsp_dynamics.py` (`just on-demand qsp-dynamics`) runs the acceptance list of
#329's slice 3 through `mantra qsp simulate --states --fluxes` and `mantra explore-sensitivity`,
and compares every prediction, state, reaction flux and first-order sensitivity with a reference
written in the script from the same reactions: NumPy right-hand sides solved by scipy's DOP853,
derivatives by the complex step through the whole solve, an equilibrium by scipy's root finder
with Newton polish, and its sensitivities by the implicit function theorem. The reference reads
none of MANTRA's code or output.

The cases:

- **conservation**: `L + R <-> C` closed (`fixtures/reactions/binding.model.json`); the totals
  `L + C` and `R + C` stay at their starting values along the whole trace;
- **network fluxes**: an open receptor network (ligand input and elimination, receptor synthesis
  and degradation, internalization of the complex), with each of its six declared reactions' flux;
- **positive equilibrium**: that network started at its Newton root, which is nonsingular;
- **conserved equilibrium**: the closed binding started at its Newton root, conservation rows in
  place of the dependent ones, against the closed-form root and its derivatives;
- **reset**: the closed binding washed (a declared state assignment sets `L` to 0) at 2 h;
- **repeated doses**: three doses of ligand, 8 h apart.

The tolerances are stated in the script before the first run (`TOLERANCES`). Sensitivities are
compared column by column, relative to the largest reference value of their parameter's column, so a
sensitivity that crosses zero is not divided by itself; a column the reference holds at zero (the
complex concentration does not depend on the volume, since every amount scales with it) is compared
against the largest entry of the whole matrix. A reversible reaction's net flux is compared against
its gross rate, forward plus reverse: near equilibrium the net value is a cancellation of the two,
and its error scales with them, not with their difference.

<!-- generated:qsp-dynamics:begin -->
Recorded at a working tree based at `e55c25cca0` with uncommitted changes to the code, MANTRA under `--generic-ode-rtol 1e-11 --generic-ode-atol 1e-14`; the reference: NumPy right-hand sides, scipy DOP853 at rtol 1e-13 and atol 1e-16, complex-step derivatives (h = 1e-30), scipy root with Newton polish, implicit-function sensitivities.

| case | quantity | largest relative deviation | tolerance | holds |
|---|---|---:|---:|---|
| conservation | prediction | 3.0e-10 | 1e-07 | yes |
| conservation | states | 6.0e-10 | 1e-07 | yes |
| conservation | fluxes | 6.4e-10 | 1e-07 | yes |
| conservation | sensitivities | 2.7e-10 | 1e-06 | yes |
| conservation | conservation | 1.3e-14 | 1e-09 | yes |
| conserved equilibrium | prediction | 4.3e-16 | 1e-07 | yes |
| conserved equilibrium | root | 6.9e-16 | 1e-09 | yes |
| conserved equilibrium | root sensitivities | 8.9e-16 | 1e-07 | yes |
| conserved equilibrium | certificate (stable) | 0.0e+00 | its own test | yes |
| network fluxes | prediction | 3.1e-10 | 1e-07 | yes |
| network fluxes | states | 5.4e-10 | 1e-07 | yes |
| network fluxes | fluxes | 6.2e-10 | 1e-07 | yes |
| network fluxes | sensitivities | 2.6e-10 | 1e-06 | yes |
| positive equilibrium | prediction | 0.0e+00 | 1e-07 | yes |
| positive equilibrium | root | 1.3e-16 | 1e-09 | yes |
| positive equilibrium | root sensitivities | 7.1e-16 | 1e-07 | yes |
| positive equilibrium | certificate (stable) | 8.4e-17 | its own test | yes |
| reset | prediction | 3.0e-10 | 1e-07 | yes |
| reset | states | 6.4e-10 | 1e-07 | yes |
| reset | fluxes | 6.4e-10 | 1e-07 | yes |
| reset | sensitivities | 2.7e-10 | 1e-06 | yes |
| repeated doses | prediction | 1.9e-10 | 1e-07 | yes |
| repeated doses | states | 7.6e-10 | 1e-07 | yes |
| repeated doses | fluxes | 6.6e-10 | 1e-07 | yes |
| repeated doses | sensitivities | 2.9e-10 | 1e-06 | yes |

![Conserved totals](assets/conservation.svg)

![Every reaction's flux](assets/fluxes.svg)

![The approach to the root](assets/equilibrium.svg)
<!-- generated:qsp-dynamics:end -->
