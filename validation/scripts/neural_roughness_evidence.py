"""Issue #103: Stage B of the roughness-penalty question, run as
`validation/neural_roughness/predeclared.json` declares it.

The learned typical clearance's bias and spread over Stage A's 20 data sets under the
`network_roughness` population-prior factor (`docs/population-priors.md` section 15), by `tau` and
hidden width, beside the mechanistic model and Stage A's least biased weight penalty rerun at the
same revision. Writes `validation/neural_roughness/reports/neural_roughness.json` with every
gate's verdict computed from what ran. On demand (`just on-demand neural-roughness`): about an hour.
`--preview` runs three data sets of a reduced grid into `target/neural_roughness_preview.json`,
never the committed report.
"""

import argparse
import json
import math
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402
from network_eval import evaluate as network_eval  # noqa: E402
from neural_calibration_evidence import GRID, SLICES, truth_clearance  # noqa: E402
from neural_prediction_evidence import (  # noqa: E402
    COVARIATES, covariate_mechanistic, mantra, simulate_into, weight_prior, write)
from neural_scenarios_evidence import (  # noqa: E402
    Checkpoint, design, fit, network_model, own_stop, strip, truth_model)

STUDY = ROOT / "validation/neural_roughness"
POINTS = 21


def roughness_prior(path, tau, weight_sd):
    """The declared factor on `EFF.EFFECT`: one line per input over its training range."""
    factor = {"kind": "network_roughness", "network": "EFF", "output": "EFFECT",
              "lines": [{"input": name, "from": lo, "to": hi, "points": POINTS}
                        for name, _, lo, hi in COVARIATES],
              "tau": tau}
    if weight_sd is not None:
        factor["weight_sd"] = weight_sd
    write(path, {"schema_version": "mantra.population-prior/v1alpha1",
                 "description": "Issue #103 neural_roughness: Stage B",
                 "factors": [factor]})


def numpy_roughness(scientific_model, tau):
    """The roughness part of the factor, independently: NumPy's forward map, central second
    differences of the output in each input's coordinate `u` (Richardson-extrapolated), and
    composite Simpson in `u`."""
    network = next(n for n in scientific_model["networks"] if n["id"] == "EFF")
    centers = np.array([i["center"] for i in network["inputs"]])
    scales = np.array([i["scale"] for i in network["inputs"]])
    output = network["outputs"][0]
    h = 1e-3
    total = 0.0
    for k, (_, _, lo, hi) in enumerate(COVARIATES):
        a, b = (lo - centers[k]) / scales[k], (hi - centers[k]) / scales[k]
        u = np.linspace(a, b, POINTS)
        x = np.tile(centers, (POINTS, 1))

        def t(shift):
            moved = x.copy()
            moved[:, k] = centers[k] + scales[k] * (u + shift)
            return (network_eval(scientific_model, "EFF", moved)[:, 0]
                    - output.get("offset", 0.0)) / output["scale"]

        def difference(step):
            return (t(step) - 2.0 * t(0.0) + t(-step)) / (step * step)

        # Richardson's extrapolation of the central difference: error O(h^4).
        second = (4.0 * difference(h / 2.0) - difference(h)) / 3.0
        weights = np.array([1.0 if j in (0, POINTS - 1) else 4.0 if j % 2 else 2.0
                            for j in range(POINTS)]) * (u[1] - u[0]) / 3.0
        total += float(np.sum(weights * second ** 2))
    return total / (2.0 * tau * tau)


def arm_statistics(entries, truth):
    ok = [e for e in entries if e["status"] == "ok"]
    rel = np.array([np.array(e["grid"]) / truth - 1.0 for e in ok])
    n = len(ok)
    mean = rel.mean(axis=0) if n else np.full(len(truth), np.nan)
    sd = rel.std(axis=0, ddof=1) if n > 1 else np.full(len(truth), np.nan)
    return ok, mean, sd, sd / math.sqrt(n) if n > 1 else sd


def decide(report, declared):
    """Each arm's bias and spread by grid point, and its verdict by the declared rule."""
    truth = np.array(report["truth_grid"])
    arms = {}
    for entry in report["fits"]:
        arms.setdefault((entry["arm"], entry["width"], entry["tau"]), []).append(entry)
    _, _, mech_sd, _ = arm_statistics(arms[("mechanistic", None, None)], truth)
    out = []
    for (arm, width, tau), entries in arms.items():
        ok, mean, sd, se = arm_statistics(entries, truth)
        unbiased = bool(len(ok) == len(entries) and np.all(
            (np.abs(mean) <= 2 * se) | (np.abs(mean) <= 0.05)))
        steady = bool(len(ok) > 1 and np.all(sd <= 1.5 * mech_sd))
        out.append({"arm": arm, "width": width, "tau": tau, "fits": len(entries),
                    "ok": len(ok), "own_stops": sum(own_stop(e) for e in entries),
                    "mean_bias": mean.tolist(), "standard_error": se.tolist(),
                    "sd": sd.tolist(), "sd_ratio": (sd / mech_sd).tolist(),
                    "largest_bias": float(np.max(np.abs(mean))),
                    "largest_sd": float(np.max(sd)),
                    "largest_sd_ratio": float(np.max(sd / mech_sd)),
                    "unbiased": unbiased, "steady": steady,
                    "answers": arm == "roughness" and unbiased and steady})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true",
                        help="three data sets of a reduced grid, under target/")
    args = parser.parse_args()
    declared = json.loads((STUDY / "predeclared.json").read_text())
    fits = dict(declared["fits"])
    widths, taus, n = declared["widths"], declared["tau"], declared["data_sets"]
    weight_sd = declared["weight_sd"]
    if args.preview:
        widths, taus, n = [5], [0.1, 1.0], 3
        fits["max_iterations"] = 300
    stamp = provenance(ROOT)
    tag = "_preview" if args.preview else ""
    checkpoint = Checkpoint(ROOT / f"target/neural_roughness{tag}.checkpoint.jsonl",
                            {k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    tmp = Path(tempfile.mkdtemp(prefix="neural_roughness_"))
    pool = ThreadPoolExecutor(fits["concurrent_fits"])
    try:
        truth = tmp / "truth.model.json"
        truth_model(truth)
        mechanistic = tmp / "mechanistic.model.json"
        covariate_mechanistic(mechanistic)
        nets, priors = {}, {}
        for width in widths:
            nets[width] = tmp / f"net{width}.model.json"
            network_model(nets[width], width)
            priors[(width, None)] = tmp / f"net{width}_l2.prior.json"
            weight_prior(nets[width], priors[(width, None)], weight_sd, "EFF_")
            for tau in taus:
                priors[(width, tau)] = tmp / f"net{width}_tau{tau}.prior.json"
                roughness_prior(priors[(width, tau)], tau, weight_sd)

        def submit(key, compute):
            return pool.submit(lambda: checkpoint.get(key, compute))

        jobs = {}
        for r in range(1, n + 1):
            train = tmp / f"train{r}.events.json"
            simulate_into(truth, design(200), train, 5000 + r)
            jobs[("mechanistic", None, None, r)] = submit(
                f"mechanistic/{r}", lambda t=train, r=r: fit(
                    mechanistic, t, None, fits, tmp, f"mech{r}", uncertainty=False))
            for width in widths:
                jobs[("weight_penalty", width, None, r)] = submit(
                    f"weight_penalty/{width}/{r}", lambda t=train, w=width, r=r: fit(
                        nets[w], t, priors[(w, None)], fits, tmp, f"l2_{w}_{r}",
                        uncertainty=False))
                for tau in taus:
                    jobs[("roughness", width, tau, r)] = submit(
                        f"roughness/{width}/{tau}/{r}", lambda t=train, w=width, tau=tau, r=r: fit(
                            nets[w], t, priors[(w, tau)], fits, tmp, f"rough_{w}_{tau}_{r}",
                            uncertainty=False))
        report = {"schema": "mantra.neural-roughness-report/v1", "provenance": stamp,
                  "predeclared": declared, "preview": args.preview, "fits": []}
        r0 = []
        for (arm, width, tau, r), job in jobs.items():
            entry = job.result()
            if arm == "roughness" and r == 1 and entry["status"] == "ok":
                # R0: the factor's own value at the fitted weights against NumPy's.
                fitted = json.loads(Path(entry["fitted"]).read_text())
                unridged = tmp / f"check_{width}_{tau}.prior.json"
                roughness_prior(unridged, tau, None)
                check = json.loads(mantra("prior", "check", entry["fitted"], "--request", unridged))
                independent = numpy_roughness(fitted["scientific_model"], tau)
                r0.append({"width": width, "tau": tau, "mantra": check["value_at_model"],
                           "numpy": independent,
                           "relative": abs(check["value_at_model"] - independent)
                           / max(abs(independent), 1e-300)})
            report["fits"].append({"arm": arm, "width": width, "tau": tau, "data_set": r,
                                   **strip(entry)})
        report["truth_grid"] = truth_clearance(GRID).tolist()
        report["truth_crcl_slice"] = truth_clearance(SLICES["CRCL"]).tolist()
        report["predeclared_slice"] = SLICES["CRCL"]
        report["value_check"] = r0
        report["arms"] = decide(report, declared)
        report["gates"] = {
            "R0": bool(r0) and all(c["relative"] <= 1e-5 for c in r0),
            "R1": all(e["status"] == "ok" and math.isfinite(e["objective"])
                      for e in report["fits"]),
            "answers": [{"width": a["width"], "tau": a["tau"]}
                        for a in report["arms"] if a["answers"]]}
        out = (ROOT / "target/neural_roughness_preview.json" if args.preview
               else STUDY / "reports/neural_roughness.json")
        write(out, report)
        print("wrote", out, flush=True)
    finally:
        pool.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
