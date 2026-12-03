#!/usr/bin/env python3
"""Segmented IOV against an established segmented mixed model (issue #293), on demand.

The special case where both apply: one change per subject in the slope of a continuous
piecewise-linear trajectory. MANTRA's `linear_slope` fixture (`segmented_iov_exact.py`) observes
`A` with `A' = R + eta + kappa`, one occasion effect per segment, so the slope before the change is
`R + eta + kappa_0` and the change is `kappa_1 - kappa_0`: a mean change of zero, a slope variance of
`omega^2 + pi^2`, a change variance of `2 pi^2` and their covariance `-pi^2`. The count law is fixed at
`p(K = 1) = 1` and the cut is uniform over the observation records that leave two records a side.

Muggeo et al.'s segmented mixed model (CRAN `segmented`, `segmented.lme`) fits
`y = b0 + (b1 + u) t + (delta + d)(t - psi_i)_+ + e` with `(u, d)` correlated and a normal random
changepoint `psi_i = psi + g`. The two models differ in the law of the changepoint only where the
truth is matched: discrete uniform on the record grid against continuous normal.

Each is fitted to data from both laws (`DGPS`): `segmented_iov`, MANTRA's own model, and
`random_changepoint`, Muggeo's with `delta = 0`, `psi ~ N(7.5, 2^2)` truncated to the observation
window and the same slope covariance. The comparison is of the population slope, the two variance
components, the residual standard deviation and each subject's changepoint (MANTRA's posterior mean
kink time, Muggeo's `psi + g`), against the truth. It claims no equivalence and nothing of PK models.

Needs R with `segmented` in MANTRA_SEGMENTED_LIB (default ~/.mantra-envs/segmented/R-lib; install with
`install.packages("segmented", lib = LIB)`). Writes `validation/segmented_iov/reports/segmented_lme.json`.

    python3 validation/scripts/segmented_iov_segmented_lme.py [ROOT]
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402
from segmented_iov_exact import model as exact_model  # noqa: E402

LAYER = "validation/segmented_iov"
TRUTH = {"R": 1.0, "omega2": 0.04, "pi2": 0.09, "sigma": 0.3}
START = {"R": 0.8, "omega2": 0.02, "pi2": 0.05, "sigma": 0.5}
TIMES = [float(t) for t in range(16)]
SUBJECTS = 40
REPLICATES = 10
DGPS = ["segmented_iov", "random_changepoint"]
REQUEST = {
    "schema_version": "mantra.segmentation-request/v1alpha1",
    "support": {"candidates": {"kind": "before_records", "kinds": ["observation"]},
                "min_records_per_segment": 2, "min_included_observations_per_segment": 1,
                "max_configurations": 100},
    "analysis": {"kind": "mixture"},
}


def mantra_model(values):
    package = exact_model("linear_slope", values["R"], values["omega2"], values["pi2"],
                          values["sigma"])
    process = package["scientific_model"]["random_effects"][1]["level"]["inferred_occasion"]
    process["max_breakpoints"] = 1
    process["count_law"] = {"kind": "fixed", "probabilities": [0.0, 1.0]}
    process["inadmissible_count"] = "error"
    package["scientific_model"]["id"] = "segmented-iov-segmented-lme"
    return package


def simulate(dgp, seed):
    """Per subject: the trajectory, its true kink time, and the observations."""
    rng = np.random.default_rng(seed)
    t = np.array(TIMES)
    rows, kinks = [], []
    # The slope before the change and the change: (eta + kappa_0, kappa_1 - kappa_0).
    covariance = np.array([[TRUTH["omega2"] + TRUTH["pi2"], -TRUTH["pi2"]],
                           [-TRUTH["pi2"], 2 * TRUTH["pi2"]]])
    for subject in range(SUBJECTS):
        if dgp == "segmented_iov":
            eta = rng.normal(0.0, math.sqrt(TRUTH["omega2"]))
            kappa = rng.normal(0.0, math.sqrt(TRUTH["pi2"]), size=2)
            # A cut before record c (2 <= c <= 14): the slope changes at t_c.
            c = int(rng.integers(2, len(TIMES) - 1))
            before, change, kink = eta + kappa[0], kappa[1] - kappa[0], t[c]
        else:
            before, change = rng.multivariate_normal([0.0, 0.0], covariance)
            while True:
                kink = rng.normal(7.5, 2.0)
                if 1.0 < kink < 14.0:
                    break
        mean = (TRUTH["R"] + before) * t + change * np.maximum(t - kink, 0.0)
        y = mean + TRUTH["sigma"] * rng.normal(size=len(t))
        kinks.append(float(kink))
        for time, value in zip(t, y):
            rows.append((f"s{subject:02d}", float(time), round(float(value), 8)))
    return rows, kinks


def events(rows):
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": [{"subject": s, "time": t, "order": 0, "source_row": i, "kind": "observation",
                         "value": y} for i, (s, t, y) in enumerate(rows)]}


def fit_mantra(root, directory, rows):
    paths = {k: directory / f"mantra.{k}.json" for k in ("model", "events", "request", "fit")}
    paths["model"].write_bytes(json.dumps(mantra_model(START)).encode())
    paths["events"].write_bytes(json.dumps(events(rows)).encode())
    paths["request"].write_bytes(json.dumps(REQUEST).encode())
    done = subprocess.run([str(root / "target/release/mantra"), "fit", str(paths["model"]),
                           str(paths["events"]), "--segmentation-request", str(paths["request"]),
                           "--max-iterations", "200", "--output", str(paths["fit"])],
                          capture_output=True, text=True, cwd=root)
    if done.returncode != 0:
        return {"converged": False, "error": done.stderr.strip().splitlines()[-1]}
    fit = json.loads(paths["fit"].read_text())
    model = fit["model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    blocks = {b["id"]: b["covariance"][0][0] for b in model["random_effects"]}
    kinks = [sum(c["time"] * c["posterior"] for c in s["inclusion"])
             for s in fit["report"]["subjects"]]
    omega2, pi2 = blocks["IIV"], blocks["IOV"]
    return {"converged": fit["converged"], "objective": fit["objective"], "slope": values["R"],
            "slope_variance": omega2 + pi2, "difference_variance": 2 * pi2,
            "slope_difference_covariance": -pi2, "slope_difference": 0.0,
            "sigma": values["SIGMA_ADD"], "kinks": kinks}


def fit_segmented_lme(root, directory, rows, library):
    data = directory / "lme.csv"
    data.write_bytes(("id,t,y\n" + "".join(f"{s},{t},{y}\n" for s, t, y in rows)).encode())
    out = directory / "lme.json"
    done = subprocess.run(["Rscript", str(root / "validation/scripts/segmented_iov_segmented_lme.R"),
                           library, str(data), str(out)], capture_output=True, text=True)
    if done.returncode != 0:
        return {"converged": False, "error": done.stderr.strip().splitlines()[-1]}
    result = json.loads(out.read_text())
    if result.get("converged"):
        subjects = sorted(result["subject_psi"])
        result["kinks"] = [result["subject_psi"][s] for s in subjects]
        result.pop("subject_psi")
    return result


def summarize(fits, kinks_true):
    """Means over replicates of each estimate's error, and the changepoint RMSE."""
    targets = {"slope": TRUTH["R"], "slope_variance": TRUTH["omega2"] + TRUTH["pi2"],
               "difference_variance": 2 * TRUTH["pi2"], "slope_difference_covariance": -TRUTH["pi2"],
               "slope_difference": 0.0, "sigma": TRUTH["sigma"]}
    good = [(f, k) for f, k in zip(fits, kinks_true) if f.get("converged")]
    out = {"fits": len(fits), "converged": len(good)}
    for key, true in targets.items():
        values = [f[key] for f, _ in good]
        if values:
            out[f"{key}_mean"] = float(np.mean(values))
            out[f"{key}_error"] = float(np.mean(values) - true)
    errors = [e for f, k in good for e in np.array(f["kinks"]) - np.array(k)]
    if errors:
        out["kink_rmse"] = float(np.sqrt(np.mean(np.square(errors))))
        out["kink_within_1"] = float(np.mean(np.abs(errors) <= 1.0))
    return out


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    library = os.environ.get("MANTRA_SEGMENTED_LIB",
                             str(Path.home() / ".mantra-envs/segmented/R-lib"))
    results = {}
    with tempfile.TemporaryDirectory(prefix="segmented-lme-") as scratch:
        directory = Path(scratch)
        version = None
        for index, dgp in enumerate(DGPS):
            mantra, lme, kinks_all = [], [], []
            for replicate in range(REPLICATES):
                rows, kinks = simulate(dgp, 20261206 + 100 * index + replicate)
                mantra.append(fit_mantra(root, directory, rows))
                lme.append(fit_segmented_lme(root, directory, rows, library))
                version = lme[-1].get("package_version", version)
                kinks_all.append(kinks)
                print(f"{dgp} {replicate}: mantra slope {mantra[-1].get('slope')}, "
                      f"segmented slope {lme[-1].get('slope')}", flush=True)
            results[dgp] = {"mantra": summarize(mantra, kinks_all),
                            "segmented_lme": summarize(lme, kinks_all),
                            "replicates": [{"mantra": m, "segmented_lme": l, "true_kinks": k}
                                           for m, l, k in zip(mantra, lme, kinks_all)]}
    report = {"schema": "mantra.validation.segmented-iov-segmented-lme/v1", "issue": 293,
              "truth": TRUTH, "start": START, "times": TIMES, "subjects": SUBJECTS,
              "replicates": REPLICATES, "segmented_version": version, "dgps": results}
    path = root / LAYER / "reports/segmented_lme.json"
    path.write_bytes((json.dumps(stamp(report, root), indent=2) + "\n").encode())
    print(json.dumps({d: {k: v for k, v in r.items() if k != "replicates"} for d, r in results.items()},
                     indent=1))


if __name__ == "__main__":
    main()
