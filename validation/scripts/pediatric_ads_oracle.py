#!/usr/bin/env python3
"""Independent reference for the pediatric ADS workflow (issue #66, stage 2).

Closed-form one-compartment first-order-absorption AUC(0-T) and this script's own generator of
individual random effects — no MANTRA code and no shared algorithm. Two comparisons:

* typical subjects (no random effects): every (group, dose) loss of `mantra design` against the
  closed form, candidate for candidate — exact up to the engine's quadrature tolerance;
* the virtual population with individual variability: an independent Monte Carlo (many draws per
  child) scores every candidate; MANTRA's single-draw-per-child selection is checked to be
  near-optimal under that reference, and the two loss curves are compared point by point.

`python3 validation/scripts/pediatric_ads_oracle.py . [--tier smoke|full]`; exits non-zero on any
disagreement outside the stated tolerance.
"""
import math
import random
from array import array
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pediatric_ads_common import *  # noqa: E402,F401,F403

QUAD_TOL = 2e-6
MC_DRAWS = 400
NEAR_OPTIMAL = 0.05  # MANTRA's selection may cost at most 5 % more than the reference optimum


def auc(dose, cl, v, ka=TRUTH["Ka"], horizon=AUC_HORIZON):
    ke = cl / v
    return dose * ka / (v * (ka - ke)) * ((1 - math.exp(-ke * horizon)) / ke - (1 - math.exp(-ka * horizon)) / ka)


def typical_params(wt):
    return TRUTH["CL"] * (wt / 70.0) ** ALLOMETRIC["CL"], TRUTH["V"] * (wt / 70.0)


def band_members(weights):
    members = [[] for _ in range(6)]
    for i, w in enumerate(weights):
        members[band_of(w)].append(i)
    return members


def typical_losses(weights, grid):
    members = band_members(weights)
    out = []
    for group in members:
        row = []
        for d in grid:
            errs = [math.log(auc(d, *typical_params(weights[i])) / TARGET_AUC) for i in group]
            row.append(math.sqrt(sum(e * e for e in errs) / len(errs)))
        out.append(row)
    return out


def population_losses(weights, grid, draws=MC_DRAWS, seed=7):
    rng = random.Random(seed)
    members = band_members(weights)
    out = []
    grid_arr = np.array(grid)
    sd_cl, sd_v = math.sqrt(OMEGA["CL"]), math.sqrt(OMEGA["V"])
    for group in members:
        # one shared set of random effects per (child, draw), reused across every dose. The draws come from
        # Python's `random` (same stream as before, so smoke numbers are unchanged); only the AUC
        # evaluation over the grid is vectorised.
        cl, v = array("d"), array("d")
        for i in group:
            cl0, v0 = typical_params(weights[i])
            for _ in range(draws):
                cl.append(cl0 * math.exp(rng.gauss(0, sd_cl)))
                v.append(v0 * math.exp(rng.gauss(0, sd_v)))
        cl, v = np.frombuffer(cl, dtype=float), np.frombuffer(v, dtype=float)
        ke = cl / v
        ka = TRUTH["Ka"]
        per_dose_unit = ka / (v * (ka - ke)) * ((1 - np.exp(-ke * AUC_HORIZON)) / ke - (1 - np.exp(-ka * AUC_HORIZON)) / ka)
        out.append([float(math.sqrt(np.mean(np.log(d * per_dose_unit / TARGET_AUC) ** 2))) for d in grid_arr])
    return out


def compare(root, tier):
    root = Path(root)
    weights = sample_weights({"smoke": 600, "full": 30000}[tier], 20260928)
    rp = tier_paths(root, tier)[1]
    typ = read_json(rp / "reference_typical.json")
    pop = read_json(rp / "reference.json")
    result = {"tier": tier}

    want = typical_losses(weights, GRID_5)
    worst = 0.0
    for b, table in enumerate(typ["group_tables"]):
        for got, exp in zip(table["loss"], want[b]):
            worst = max(worst, abs(got - exp) / max(exp, 1e-12))
    argmin = [GRID_5[min(range(len(GRID_5)), key=lambda k: row[k])] for row in want]
    result["typical"] = {"candidates_compared": 6 * len(GRID_5), "worst_relative_deviation": worst,
                         "engine_doses": [t["selected_value"] for t in typ["group_tables"]],
                         "oracle_doses": argmin,
                         "ok": worst < QUAD_TOL and argmin == [t["selected_value"] for t in typ["group_tables"]]}

    ref = population_losses(weights, GRID_5)
    engine_doses = [t["selected_value"] for t in pop["group_tables"]]
    rows = []
    for b, table in enumerate(pop["group_tables"]):
        best_k = min(range(len(GRID_5)), key=lambda k: ref[b][k])
        chosen_k = GRID_5.index(engine_doses[b])
        excess = ref[b][chosen_k] / ref[b][best_k] - 1.0
        curve = max(abs(g - r) / r for g, r in zip(table["loss"], ref[b]))
        rows.append({"band": BAND_LEVELS[b], "engine_dose": engine_doses[b], "reference_dose": GRID_5[best_k],
                     "engine_loss": table["loss"], "reference_loss": ref[b],
                     "excess_loss": excess, "max_curve_deviation": curve,
                     "ok": excess <= NEAR_OPTIMAL})
    result["population"] = {"reference_draws_per_child": MC_DRAWS, "rows": rows, "ok": all(r["ok"] for r in rows),
                            "note": f"MANTRA draws one random-effect vector per child; the reference draws {MC_DRAWS}. "
                                    f"A selection is accepted if it costs at most {NEAR_OPTIMAL:.0%} more than the "
                                    f"reference optimum; the curve deviation is Monte Carlo noise, not a tolerance."}
    write_json(rp / f"oracle_{tier}.json", result)
    return result


def main():
    tier = "full" if "--tier" in sys.argv and sys.argv[sys.argv.index("--tier") + 1] == "full" else "smoke"
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "."
    result = compare(root, tier)
    ok = result["typical"]["ok"] and result["population"]["ok"]
    print(f"pediatric ADS oracle [{tier}]: typical {result['typical']['candidates_compared']} candidates worst rel "
          f"deviation {result['typical']['worst_relative_deviation']:.2e}; population near-optimal: "
          f"{result['population']['ok']}")
    if not ok:
        print("DISAGREEMENT")
        sys.exit(1)


if __name__ == "__main__":
    main()
