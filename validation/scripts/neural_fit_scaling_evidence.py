#!/usr/bin/env python3
"""Issue #103: the network-gradient scaling study, run as `validation/neural_fit_scaling/predeclared.json`
declares it.

Builds each tier's model through `mantra model add-network` and `set-expression`, simulates its
data with `mantra simulate`, times every gradient arm in its own process
(`crates/mantra-fit/examples/neural_gradient_scaling.rs`), runs the declared fits with
`mantra fit`, and writes `validation/neural_fit_scaling/reports/neural_fit_scaling.json` with each
gate's verdict computed from what ran. On demand (`just on-demand neural-fit-scaling`): about an hour.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402

MANTRA = ROOT / "target/release/mantra"
EXAMPLE = ROOT / "target/release/examples/neural_gradient_scaling"
STUDY = ROOT / "validation/neural_fit_scaling"
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
MAX_ITERATIONS = 3000
COVARIATES = (("WT", "kg", 45.0, 115.0), ("AGE", "a", 20.0, 85.0),
              ("CRCL", "mL/min", 30.0, 150.0), ("ALB", "g/L", 28.0, 50.0))


def run(argv, timeout=None):
    start = time.monotonic()
    try:
        done = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, time.monotonic() - start, "timeout"
    if done.returncode != 0:
        return None, time.monotonic() - start, done.stderr.strip().splitlines()[-1:]
    return done.stdout, time.monotonic() - start, None


def mantra(*args):
    out, _, error = run([MANTRA, *args])
    if error:
        sys.exit(f"mantra {' '.join(map(str, args))}: {error}")
    return out


def write(path, document):
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def build_model(path, hidden, q, declared):
    base = json.loads((ROOT / declared["model"]["base"]).read_text())
    model = base["scientific_model"]
    if q == 1:
        model["random_effects"] = [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}]
        for entry in model["individual_parameters"][1:]:
            entry["expression"] = entry["expression"]["args"][0]
    write(path, base)
    inputs = [f"{name}:{unit}:{(lo + hi) / 2}:{(hi - lo) / 4}" for name, unit, lo, hi in COVARIATES]
    args = ["model", "add-network", path, "EFF", "--network-output", "EFFECT:1:positive",
            "--seed", declared["model"]["initialization"]["seed"]]
    for spec in inputs:
        args += ["--input", spec]
    for width in hidden:
        args += ["--hidden", f"{width}:tanh"]
    mantra(*args)
    reads = ", ".join(f"covariate({name})" for name, *_ in COVARIATES)
    mantra("model", "set-expression", path, "CL_i", "--expression",
           f"CL * network(EFF, [{reads}], EFFECT) * exp(ETA_CL)")


def design(subjects):
    records, row = [], 0
    for i in range(subjects):
        subject = f"s{i + 1:03d}"
        for c, (name, _, lo, hi) in enumerate(COVARIATES):
            u = math.fmod(0.5 + (i + 1) * GOLDEN * (c + 1.37), 1.0)
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": name,
                            "value": round(lo + (hi - lo) * u, 2)})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": 100.0})
        row += 1
        for t in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
            "covariates": [{"id": name, "value": {"type": "numeric", "unit": unit, "lower": 0.0,
                                                  "upper": 1000.0},
                            "missingness": {"policy": "forbidden"}}
                           for name, unit, *_ in COVARIATES]}


def simulate(model, events_path, subjects, seed):
    document = design(subjects)
    write(events_path, document)
    report = json.loads(mantra("simulate", model, events_path, "--seed", seed))
    values = {(r["subject"], r["source_row"]): r["simulated_observation"] for r in report["records"]}
    for record in document["records"]:
        if record["kind"] == "observation":
            record["value"] = round(values[(record["subject"], record["source_row"])], 6)
    write(events_path, document)


def gradient_arm(model, events, arm, budget, threads):
    out, seconds, error = run([EXAMPLE, "--model", model, "--events", events, "--arm", arm,
                               "--repeats", budget["repeats"], "--threads", threads],
                              timeout=budget["timeout_seconds"])
    if error:
        return {"arm": arm, "status": "timeout" if error == "timeout" else "failed",
                "error": error, "elapsed_seconds": round(seconds, 1), "threads": threads}
    result = json.loads(out)
    result["status"] = "ok"
    result["threads"] = threads
    result["median_seconds"] = sorted(result["seconds"])[len(result["seconds"]) // 2]
    return result


def weight_prior(model, path, sd):
    """The declared L2 penalty: an independent normal(0, sd) on every network weight's chart."""
    parameters = json.loads(model.read_text())["scientific_model"]["parameters"]
    write(path, {"schema_version": "mantra.population-prior/v1alpha1",
                 "description": "Issue #103 neural_fit_scaling: the L2 weight penalty of the fits",
                 "factors": [{"kind": "scalar", "parameter": p["id"], "measure": "chart",
                              "chart": "identity_euclidean",
                              "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": sd}}}
                             for p in parameters if p["id"].startswith("EFF_")]})


def fit(model, events, extra, timeout, prior):
    out, seconds, error = run([MANTRA, "fit", model, events, "--optimizer", "lbfgs",
                               "--max-iterations", MAX_ITERATIONS, "--population-prior", prior,
                               *extra],
                              timeout=timeout)
    if error:
        return {"status": "timeout" if error == "timeout" else "failed", "error": error,
                "seconds": round(seconds, 1)}
    result = json.loads(out)
    return {"status": "ok", "seconds": round(seconds, 2), "objective": result["objective"],
            "converged": result["converged"], "iterations": len(result["iterations"]),
            "laplace_gradient_backend": result.get("laplace_gradient_backend"),
            "gradient_realization": result.get("gradient_realization")}


def worst(a, b):
    scale = max(1.0, max(abs(v) for v in b))
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def slope(points):
    xs = [math.log(w) for w, _ in points]
    ys = [math.log(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run one tier (a quick look; the report is not written)")
    args = parser.parse_args()
    declared = json.loads((STUDY / "predeclared.json").read_text())
    tiers = declared["tiers"]
    budget = declared["gradient_budget"]
    cases, fits = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for t_index, (tier, spec) in enumerate(tiers.items()):
            if args.only and tier != args.only:
                continue
            for q in declared["q"]:
                model = tmp / f"{tier}_q{q}.model.json"
                build_model(model, spec["hidden"], q, declared)
                for subjects in declared["subjects"]:
                    events = tmp / f"{tier}_q{q}_n{subjects}.events.json"
                    simulate(model, events, subjects, 1030 + t_index * 10 + q * 100 + subjects)
                    arms = []
                    for arm, arm_tiers in declared["gradient_arms"].items():
                        if tier not in arm_tiers:
                            continue
                        threads = (budget["threads_forward_jet_t1024"]
                                   if arm == "forward_jet" and tier == "t1024" else budget["threads"])
                        result = gradient_arm(model, events, arm, budget, threads)
                        print(tier, q, subjects, arm, result["status"],
                              result.get("median_seconds"), flush=True)
                        arms.append(result)
                    cases.append({"tier": tier, "weights": spec["weights"], "q": q,
                                  "subjects": subjects, "arms": arms})
                if q == 3 and tier in ("t32", "t64", "t256"):
                    events = tmp / f"{tier}_q3_n50.events.json"
                    timeout = declared["fits"]["timeout_seconds"]
                    prior = tmp / f"{tier}.prior.json"
                    weight_prior(model, prior, declared["fits"]["weight_prior_sd"])
                    entry = {"tier": tier, "weights": spec["weights"],
                             "network_reverse": fit(model, events, [], timeout, prior)}
                    if tier != "t256":
                        entry["full_closure"] = fit(model, events, [
                            "--laplace-gradient-backend", "full-implicit-closure"], timeout, prior)
                    print(tier, "fits", json.dumps(entry), flush=True)
                    fits.append(entry)
    if args.only:
        print(json.dumps({"cases": cases, "fits": fits}, indent=1)[:4000])
        return
    by = lambda case, arm: next((a for a in case["arms"] if a["arm"] == arm), None)  # noqa: E731
    g1 = []
    for case in cases:
        nr, fj, cl = by(case, "network_reverse"), by(case, "forward_jet"), by(case, "closure")
        if nr and nr["status"] == "ok":
            if fj and fj["status"] == "ok":
                g1.append({"case": f"{case['tier']} q{case['q']} n{case['subjects']}",
                           "against": "forward_jet", "worst": worst(nr["gradient"], fj["gradient"]),
                           "limit": 1e-9})
            if cl and cl["status"] == "ok":
                g1.append({"case": f"{case['tier']} q{case['q']} n{case['subjects']}",
                           "against": "closure", "worst": worst(nr["gradient"], cl["gradient"]),
                           "limit": 1e-8})
    g2 = []
    for case in cases:
        if case["tier"] != "t256":
            continue
        nr, fj = by(case, "network_reverse"), by(case, "forward_jet")
        entry = {"case": f"q{case['q']} n{case['subjects']}", "forward_jet": fj["status"]}
        if fj["status"] == "ok" and nr["status"] == "ok":
            entry["time_ratio"] = nr["median_seconds"] / fj["median_seconds"]
            entry["rss_ratio"] = nr["peak_rss_bytes"] / fj["peak_rss_bytes"]
            entry["passed"] = entry["time_ratio"] <= 0.25 and entry["rss_ratio"] <= 0.1
        else:
            entry["passed"] = nr["status"] == "ok" and fj["status"] == "timeout"
        g2.append(entry)
    g3 = []
    for q in declared["q"]:
        for subjects in declared["subjects"]:
            points = [(c["weights"], by(c, "network_reverse")["median_seconds"]) for c in cases
                      if c["q"] == q and c["subjects"] == subjects and c["tier"] != "t32"
                      and by(c, "network_reverse")["status"] == "ok"]
            value = slope(points) if len(points) == 3 else None
            g3.append({"case": f"q{q} n{subjects}", "slope": value,
                       "passed": value is not None and value <= 1.3})
    g4 = []
    for entry in fits:
        nr = entry["network_reverse"]
        if "full_closure" in entry:
            cl = entry["full_closure"]
            ok = (nr["status"] == "ok" and cl["status"] == "ok"
                  and nr["converged"] == cl["converged"]
                  and abs(nr["objective"] - cl["objective"]) <= 1e-6 * abs(cl["objective"]))
        else:
            ok = nr["status"] == "ok"
        g4.append({"tier": entry["tier"], "passed": ok})
    failures = sum(1 for c in cases for a in c["arms"] if a["status"] != "ok") + \
        sum(1 for f in fits for k in ("network_reverse", "full_closure")
            if k in f and f[k]["status"] != "ok")
    failed_subjects = sum(a.get("failed_subjects", 0) for c in cases for a in c["arms"])
    gates = {
        "G1_agreement": {"rows": g1, "passed": all(r["worst"] <= r["limit"] for r in g1)},
        "G2_cost_at_256": {"rows": g2, "passed": all(r["passed"] for r in g2)},
        "G3_scaling": {"rows": g3, "passed": all(r["passed"] for r in g3)},
        "G4_fits": {"rows": g4, "passed": all(r["passed"] for r in g4)},
    }
    for case in cases:
        for arm in case["arms"]:
            arm.pop("parameters", None)
            if "gradient" in arm:
                arm["gradient_norm"] = math.sqrt(sum(v * v for v in arm.pop("gradient")))
    report = {"schema": "mantra.neural-fit-scaling-report/v1", "provenance": provenance(ROOT),
              "predeclared": declared, "cases": cases, "fits": fits, "gates": gates,
              "failed_arms_and_fits": failures, "failed_subjects": failed_subjects}
    write(STUDY / "reports/neural_fit_scaling.json", report)
    print(json.dumps({k: v["passed"] for k, v in gates.items()}))


if __name__ == "__main__":
    main()
