# Structural identifiability against a symbolic oracle (issue #329, slice 5)

`mantra structural-identifiability` ([`docs/structural-identifiability.md`](../../docs/structural-identifiability.md))
takes the rank of the observed outputs' Taylor coefficients over a prime field at random points.
This study holds it to an oracle that shares none of that algorithm: SymPy's symbolic Lie
derivatives of the output along the vector field, the declared start substituted, differentiated
in the unknowns and evaluated at random rational points, with the rank taken over the rationals
(`validation/scripts/structural_identifiability.py`).

The cases are textbook models whose answers the literature states (the script's `EXPECTED`, written
before the first run), plus a target-mediated drug disposition model left to the oracle:

- one-compartment oral absorption, with and without a bioavailability;
- a two-compartment bolus model in micro-constants;
- Bellman and Åström's two compartments with elimination from both, under a bolus and an infusion;
- Michaelis–Menten elimination;
- first-order decay from an unknown start.

Every case must meet five conditions:

- the oracle reaches MANTRA's final rank within its orders;
- its rank after each order equals MANTRA's profile;
- every unknown's finding agrees with the oracle's;
- the finding agrees with the literature where the literature states one;
- MANTRA's error bound is below `1e-9`.

Run it on a clean tree with `just on-demand structural-identifiability` (about half a minute, most of it the oracle's TMDD case).

<!-- generated:structural-identifiability:begin -->
Recorded at a working tree based at `23c6bd3d21` with uncommitted changes to the code; the oracle: SymPy Lie derivatives of the output at the start, differentiated in the unknowns, rank over the rationals at 2 random rational points.

| case | input | rank | locally identifiable | oracle agrees | literature agrees | error bound | MANTRA s | oracle s |
|---|---|---:|---|---|---|---:|---:|---:|
| `oral` | bolus | 3 of 3 | KA, CL, V | yes | yes | 0.0e+00 | 0.01 | 0.05 |
| `oral_bioavailability` | bolus | 3 of 4 | KA | yes | yes | 3.6e-48 | 0.01 | 0.07 |
| `two_compartment` | bolus | 4 of 4 | K10, K12, K21, V | yes | yes | 0.0e+00 | 0.01 | 0.14 |
| `bellman_astrom_bolus` | bolus | 3 of 4 | none | yes | yes | 1.3e-49 | 0.01 | 0.17 |
| `bellman_astrom_infusion` | infusion | 3 of 4 | none | yes | yes | 1.3e-49 | 0.01 | 0.09 |
| `michaelis_menten` | bolus | 3 of 3 | VM, KM, V | yes | yes | 0.0e+00 | 0.01 | 0.04 |
| `unknown_initial_state` | none | 2 of 2 | K, A | yes | yes | 0.0e+00 | 0.01 | 0.01 |
| `tmdd` | bolus | 6 of 6 | KEL, KON, KOFF, KINT, KDEG, V | yes | n/a | 0.0e+00 | 0.01 | 601.11 |

"Oracle agrees" means the oracle reached MANTRA's final rank, its rank after each order equals MANTRA's profile over the same orders, and every unknown's finding is the same. The error bound is MANTRA's, zero when full column rank makes the finding certain.
<!-- generated:structural-identifiability:end -->
