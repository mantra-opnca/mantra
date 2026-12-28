#!/usr/bin/env python3
"""Issue #337, after the full run was seen: is the predictive score's own Monte Carlo error at work?

The protocol scores a held-out record by 1000 draws of the effects from the fit's own law. Where a new
subject lies in that law's tail no draw comes near, and the log of the mean is off by many nats. This
scores the same kept fits again, the effects drawn from an equal mixture of the fit's law and the same
law three times as wide and weighted back, twice with separate draws. It is post hoc: it changes no
recorded number and no decision, and is written to a report of its own.

Fits are taken from `target/gp_flow_geometry/fits`; any that is absent is made again.
"""

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import evidence_provenance
import gp_flow_geometry_evidence as study

DRAWS, WIDE, SEEDS = 8000, 3.0, (1, 2)
ref = study.ref
ASKED = {"zero": ("gp", "linear"), "saturable": ("gp", "linear", "spline"), "outside": ("gp", "linear", "spline")}
PAIRS = (("gp", "linear"), ("gp", "spline"))


def heldout(arm, found, new, seed):
    """`{regimen: mean over records of ln p(y | fit)}`, or None for a failed fit."""
    if found.get("failure"):
        return None
    rng = np.random.default_rng(seed)
    fit = found.get("laplace") or found["fit"]
    psi = study.estimates(fit["model"])
    field = w = None
    if "fit" in found and found["fit"]:
        field = ref.basis(study.P["bases"][arm])
        mean, lower = ref.factor(fit["posterior"]["global"], field.size)
        w = mean + rng.standard_normal((DRAWS, field.size)) @ lower.T
    curves = study.curves_of(arm, field, w, psi)
    scale = np.where(np.arange(DRAWS) % 2, WIDE, 1.0)
    z = rng.standard_normal((DRAWS, 2)) * scale[:, None]
    square = (z ** 2).sum(1)
    log_weight = -square / 2 - np.log(0.5 * np.exp(-square / 2) + 0.5 * np.exp(-square / (2 * WIDE ** 2)) / WIDE ** 2)
    eta = z @ np.array(psi["omega_factor"]).T
    out = {}
    for name in study.TRAINED:
        c, _ = ref.solve(np.full(DRAWS, psi["KA"]), psi["KREF"] * np.exp(eta[:, 0]), psi["V"] * np.exp(eta[:, 1]),
                         curves, study.P["regimens"][name], study.P["designs"]["rich"]["times"])
        log = -0.5 * ((new[name][:, None, :] - c[None]) / psi["sigma"]) ** 2 + log_weight[None, :, None]
        out[name] = float(np.mean(ref.log_mean_exp(log, axis=1)) - math.log(psi["sigma"] * math.sqrt(2 * math.pi)))
    return out


def one(job):
    scenario, r = job
    _, subjects, new = study.data_set("full", scenario, r)
    names = [a for a in study.arms_of("full", scenario, r) if a in ASKED[scenario]]
    evidence = scenario == "saturable" and r < study.P["studies"]["evidence"]["replicates"]
    found = study.run_program([study.task(a, subjects, evidence) for a in names],
                              study.ROOT / "target/gp_flow_geometry/tail" / f"{scenario}-{r}",
                              study.P["full"]["limit_seconds"])
    return {"scenario": scenario, "replicate": r, "score": {
        a: [heldout(a, f, new, [study.P["issue"], 7000 + s, r]) for s in SEEDS] for a, f in zip(names, found)}}


def main():
    begun, stamped = time.time(), evidence_provenance.provenance(study.ROOT)
    recorded = json.loads((study.STUDY / "reports/study.json").read_text())
    jobs = [(s, r) for s in ASKED for r in range(
        study.P["full"]["core_replicates" if study.P["scenarios"][s]["core"] else "replicates"])]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    out = {}
    for scenario in ASKED:
        own = [r for r in rows if r["scenario"] == scenario]
        for a, b in PAIRS:
            both = [r for r in own if a in r["score"] and b in r["score"]
                    and None not in r["score"][a] + r["score"][b]]
            if not both:
                continue
            gains = np.array([[np.mean([r["score"][a][k][g] - r["score"][b][k][g] for g in study.TRAINED])
                               for r in both] for k in range(len(SEEDS))])
            apart = np.abs(gains[0] - gains[1])
            out.setdefault(scenario, {})[f"{a} over {b}"] = {
                "recorded": recorded["summary"]["scenarios"][scenario]["gains"][f"{a} over {b}"]["trained"],
                "again": [study.paired(g) for g in gains],
                "median": [float(np.median(g)) for g in gains],
                "share_above_zero": [float(np.mean(g > 0)) for g in gains],
                "seeds_apart": {"median": float(np.median(apart)), "largest": float(apart.max())}}
    report = {"schema": "mantra.gp-flow-geometry-tail-check/v1", "issue": study.P["issue"], "post_hoc": True,
              "draws": DRAWS, "wide": WIDE, "gains": out, "wall_minutes": round((time.time() - begun) / 60, 1), **stamped}
    (study.STUDY / "reports/tail_check.json").write_bytes((json.dumps(report, indent=1, allow_nan=False) + "\n").encode())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
