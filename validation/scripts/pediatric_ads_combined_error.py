"""Issue #233: `mantra fit` with combined additive+proportional error on sparse 16-child trials.

On-demand (not part of `just validation`). Regenerates the pediatric ADS smoke trials (same seeds and population as
`pediatric_ads_workflow.py`) under two sampling designs, the paper-style 3 samples per child (which fails) and the 6 the
analogue now uses (which does not), simulating and fitting `combined_normal` residual error, then reports

1. convergence per design, optimizer and true additive SD (failures stay in every denominator), and
2. for the first 3-sample trial the default optimizer does not converge on: the eta-Hessian eigenvalues of every subject at
   the returned point, computed by an independent Python replica of the conditional objective (it must reproduce
   the engine's Hessian log-determinant), and the objective's slope against the finite-difference step.

Usage: python3 validation/scripts/pediatric_ads_combined_error.py . [--work DIR]   (needs target/release/mantra)
"""
import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pediatric_ads_common import *  # noqa: E402,F401,F403

REF_DOSES = [25, 35, 45, 65, 105, 180]  # reference doses of the smoke tier (validation/pediatric_ads/README.md)
SIGMA_PROP = 0.15
TRUE_ADD = [0.02, 0.1, 0.5]
OPTIMIZERS = ["rtr", "lbfgs", "fisher", "natural-gradient"]
TRIALS = 8
DESIGNS = {"3 samples": [1.0, 4.0, 24.0], "6 samples": SAMPLING}


def make_trial(index, sigma_add, sampling):
    rng = random.Random(10_000 + index)
    weights = sample_weights(16, 500_000 + index)
    obs = {}
    for i, wt in enumerate(weights):
        cl = TRUTH["CL"] * (wt / 70.0) ** 0.75 * math.exp(rng.gauss(0, math.sqrt(OMEGA["CL"])))
        v = TRUTH["V"] * (wt / 70.0) * math.exp(rng.gauss(0, math.sqrt(OMEGA["V"])))
        ka, ke, dose = TRUTH["Ka"], cl / v, REF_DOSES[band_of(wt)]
        rows = []
        for t in sampling:
            pred = dose * ka / (v * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
            rows.append((t, max(pred + rng.gauss(0, math.hypot(sigma_add, SIGMA_PROP * pred)), 1e-3)))
        obs[i] = rows
    start = {k: TRUTH[k] * rng.uniform(1.2, 1.4) ** rng.choice([-1, 1]) for k in TRUTH}
    start["SIGMA_ADD"] = sigma_add * rng.uniform(1.2, 1.4) ** rng.choice([-1, 1])
    start["SIGMA_PROP"] = SIGMA_PROP * rng.uniform(1.2, 1.4) ** rng.choice([-1, 1])
    return model_document(start), events_document(weights, REF_DOSES, obs)


def run(binary, root, verb, *args):
    return subprocess.run([binary, verb, *args], cwd=root, capture_output=True, text=True)


def fit_trial(binary, root, tdir, optimizer):
    r = run(binary, root, "fit", str(tdir / "m.json"), str(tdir / "e.json"), "--max-iterations", "150",
            "--no-uncertainty", "--optimizer", optimizer, "--output", str(tdir / f"fit_{optimizer}.json"), "--overwrite")
    if r.returncode:
        return {"converged": False, "error": r.stderr[-200:]}
    fit = read_json(tdir / f"fit_{optimizer}.json")
    last = fit["iterations"][-1]
    return {"converged": bool(fit["converged"]), "iterations": len(fit["iterations"]), "objective": fit["objective"],
            "gradient_norm": last["gradient_norm"], "trust_region_radius": last.get("trust_region_radius")}


class Replica:
    """Independent conditional objective of one subject: -log p(y | eta) + 0.5 eta' Omega^-1 eta."""

    def __init__(self, fit, events, subject):
        self.P = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
        self.omega_inv = np.linalg.inv(np.array(fit["model"]["random_effects"][0]["covariance"]))
        rows = [r for r in events["records"] if r["subject"] == subject]
        self.dose = next(r["amount"] for r in rows if r["kind"] == "dose")
        self.wt = next(r["value"] for r in rows if r["kind"] == "covariate_value")
        self.obs = [(r["time"], r["value"]) for r in rows if r["kind"] == "observation"]

    def objective(self, eta):
        P, s = self.P, 0.0
        cl = P["CL"] * (self.wt / 70) ** 0.75 * math.exp(eta[0])
        v = P["V"] * (self.wt / 70) * math.exp(eta[1])
        ke, ka = cl / v, P["Ka"]
        for t, y in self.obs:
            p = self.dose * ka / (v * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
            var = P["SIGMA_ADD"] ** 2 + (P["SIGMA_PROP"] * p) ** 2
            s += 0.5 * math.log(2 * math.pi * var) + 0.5 * (y - p) ** 2 / var
        return s + 0.5 * float(np.asarray(eta) @ self.omega_inv @ np.asarray(eta))

    def mode_and_hessian(self, h=1e-4):
        eta = minimize(self.objective, [0.0, 0.0], method="BFGS", options={"gtol": 1e-10}).x
        H = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                def g(a, b):
                    z = np.array(eta, float)
                    z[i] += a
                    z[j] += b
                    return self.objective(z)
                H[i, j] = (g(h, h) - g(h, -h) - g(-h, h) + g(-h, -h)) / (4 * h * h)
        return eta, np.linalg.eigvalsh(H)


def fold_evidence(binary, root, tdir):
    fit = read_json(tdir / "fit_rtr.json")
    model, events = read_json(tdir / "m.json"), read_json(tdir / "e.json")
    model["scientific_model"] = fit["model"]
    write_json(tdir / "final.json", model)
    ev = json.loads(run(binary, root, "evaluate-population", str(tdir / "final.json"), str(tdir / "e.json")).stdout)
    subjects = []
    for s in ev["subjects"]:
        _, eig = Replica(fit, events, s["subject"]).mode_and_hessian()
        subjects.append({"subject": s["subject"], "min_eigenvalue": float(eig[0]), "max_eigenvalue": float(eig[1]),
                         "engine_hessian_log_determinant": s["hessian_log_determinant"],
                         "replica_hessian_log_determinant": float(np.log(eig[0] * eig[1]))})
    worst = min(subjects, key=lambda s: s["min_eigenvalue"])
    base = {p["id"]: p["value"] for p in fit["model"]["parameters"]}

    def objective_at(cl):
        m = json.loads(json.dumps(model))
        for p in m["scientific_model"]["parameters"]:
            if p["id"] == "CL":
                p["value"] = cl
        write_json(tdir / "fd.json", m)
        return json.loads(run(binary, root, "evaluate-population", str(tdir / "fd.json"), str(tdir / "e.json")).stdout)["objective"]

    slopes = []
    for rel in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        h = rel * base["CL"]
        slopes.append({"relative_step": rel,
                       "dObjective_dCL": (objective_at(base["CL"] + h) - objective_at(base["CL"] - h)) / (2 * h)})
    return {"final_gradient_norm": fit["iterations"][-1]["gradient_norm"], "subjects": subjects,
            "least_curved_subject": worst["subject"], "cl_slope_by_step": slopes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--work")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = str(root / "target/release/mantra")
    work = Path(args.work or tempfile.mkdtemp(prefix="mantra-233-"))
    results, fold = [], None
    for design, sampling in DESIGNS.items():
        for sigma_add in TRUE_ADD:
            for index in range(TRIALS):
                tdir = work / design.replace(" ", "_") / f"add{sigma_add}" / f"trial-{index}"
                tdir.mkdir(parents=True, exist_ok=True)
                model, events = make_trial(index, sigma_add, sampling)
                write_json(tdir / "m.json", model)
                write_json(tdir / "e.json", events)
                for optimizer in OPTIMIZERS:
                    results.append({"design": design, "true_sigma_add": sigma_add, "trial": index, "optimizer": optimizer,
                                    **fit_trial(binary, root, tdir, optimizer)})
                rtr = next(r for r in results if (r["design"], r["true_sigma_add"], r["trial"], r["optimizer"])
                           == (design, sigma_add, index, "rtr"))
                if fold is None and design == "3 samples" and sigma_add == 0.1 and not rtr["converged"]:
                    fold = {"true_sigma_add": sigma_add, "trial": index, **fold_evidence(binary, root, tdir)}
    table = {}
    for r in results:
        c = table.setdefault((r["design"], r["true_sigma_add"], r["optimizer"]), [0, 0])
        c[0] += int(r["converged"])
        c[1] += 1
    summary = [{"design": k[0], "true_sigma_add": k[1], "optimizer": k[2], "converged": v[0], "trials": v[1]}
               for k, v in table.items()]
    write_json(root / "validation/pediatric_ads/reports/combined_error_repro.json",
               {"issue": 233, "trials": TRIALS, "sigma_prop": SIGMA_PROP, "summary": summary, "fold_evidence": fold,
                "per_trial": results})
    print("| design | true SIGMA_ADD | " + " | ".join(OPTIMIZERS) + " |\n|---|---|" + "---|" * len(OPTIMIZERS))
    for d in DESIGNS:
        for s in TRUE_ADD:
            print(f"| {d} | {s} | " + " | ".join(f"{table[(d, s, o)][0]}/{table[(d, s, o)][1]}" for o in OPTIMIZERS) + " |")
    if fold:
        print("fold evidence trial", fold["trial"], "least curved", fold["least_curved_subject"])


if __name__ == "__main__":
    main()
