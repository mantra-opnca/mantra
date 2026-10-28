#!/usr/bin/env python3
"""The preregistered comparison of the PriorMomentGaussianContinuous pilot (issue #222).

    prior_moment_pilot.py REPO_ROOT [--workers N] [--replicates N] [--scenarios a,b]

Follows `validation/prior_moment_gaussian/preregistration.json` exactly; read it first. Three steps:

1. generate: for every scenario and replicate, a fitted and a held-out cohort drawn independently of
   the engine (numpy's default_rng, the scenario's closed form, scipy's solve_ivp for the
   Michaelis-Menten scenario), the true and starting packages, and, from the generator's own model,
   each subject's curvature diagnostic kappa_i and (closed-form scenarios) its marginal NLL by a
   20-point tensor Gauss-Hermite integral;
2. run: `prior_moment_pilot` (the mantra-fit example) on every task, one thread each, in parallel;
3. summarize: the preregistered metrics, gates and G3 trigger, into
   `validation/prior_moment_gaussian/reports/prior_moment_pilot.json`.

Raw per-replicate output stays under `target/prior_moment_pilot/` and is not committed.
"""
import copy
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.stats import spearmanr

root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]
WORKERS = int(args[args.index("--workers") + 1]) if "--workers" in args else 8
PREREG = json.loads((root / "validation/prior_moment_gaussian/preregistration.json").read_text())
REPLICATES = int(args[args.index("--replicates") + 1]) if "--replicates" in args else PREREG["design"]["replicates_per_scenario"]
ONLY = args[args.index("--scenarios") + 1].split(",") if "--scenarios" in args else None
N_SUBJECTS = PREREG["design"]["subjects_per_replicate"]
N_HELD = PREREG["design"]["held_out_subjects_per_replicate"]
WORK = root / "target/prior_moment_pilot"
BINARY = root / "target/release/examples/prior_moment_pilot"
OUT = root / "validation/prior_moment_gaussian/reports/prior_moment_pilot.json"
METHODS = ["FO", "CFO", "PM3", "PM5", "LAP"]
SCENARIOS = {s["id"]: s for s in PREREG["scenarios"]}
ORDER = [s["id"] for s in PREREG["scenarios"]]


# ---------------------------------------------------------------- the scenarios' own model
def effects(sid):
    return {"iv_q1_nominal": ["ETA_CL"], "iv_q1_high": ["ETA_CL"], "oral_q2_nominal": ["ETA_CL", "ETA_V"],
            "oral_q2_high": ["ETA_CL", "ETA_V"], "oral_q3": ["ETA_CL", "ETA_V", "ETA_KA"],
            "mm_iv_q2": ["ETA_VMAX", "ETA_KM"]}[sid]


def predict(sid, theta, eta, times, dose):
    """The scenario's prediction at the observation `times` after one `dose`, eta of shape (..., q)."""
    t = np.asarray(times, dtype=float)
    eta = np.asarray(eta, dtype=float)
    if sid.startswith("iv"):
        cl = theta["CL"] * np.exp(eta[..., 0:1])
        return dose / theta["V"] * np.exp(-cl / theta["V"] * t)
    if sid.startswith("oral"):
        cl = theta["CL"] * np.exp(eta[..., 0:1])
        v = theta["V"] * np.exp(eta[..., 1:2])
        ka = theta["Ka"] * (np.exp(eta[..., 2:3]) if eta.shape[-1] > 2 else 1.0)
        k = cl / v
        return dose * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
    # Michaelis-Menten amount.
    flat = eta.reshape(-1, eta.shape[-1])
    out = np.empty((flat.shape[0], len(t)))
    for i, e in enumerate(flat):
        vmax, km = theta["VMAX"] * math.exp(e[0]), theta["KM"] * math.exp(e[1])
        sol = solve_ivp(lambda _, a: -vmax * a / (km + a), (0.0, float(t[-1])), [dose], t_eval=t,
                        rtol=1e-11, atol=1e-12, method="LSODA")
        out[i] = sol.y[0]
    return out.reshape(eta.shape[:-1] + (len(t),))


def hermite(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def tensor_nodes(q, n):
    x, w = hermite(n)
    grids = np.meshgrid(*([x] * q), indexing="ij")
    weights = np.meshgrid(*([w] * q), indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=-1), np.prod(np.stack([g.ravel() for g in weights]), axis=0)


def subject_reference(sid, theta, omega, sigma, times, dose, y, n=20):
    """-ln p(y) by the generator's own adaptive Gauss-Hermite integral: centred at the mode of the
    log joint density (scipy's minimize), scaled by its finite-difference Hessian, `n` points per
    dimension. Written here, independently of the engine's grid."""
    omega = np.asarray(omega, dtype=float)
    q = len(omega)
    inv = np.linalg.inv(omega)
    log_norm = -0.5 * (q * math.log(2 * math.pi) + math.log(np.linalg.det(omega)))

    def log_joint(eta):
        eta = np.atleast_2d(eta)
        f = predict(sid, theta, eta, times, dose)
        ll = -0.5 * np.sum((y - f) ** 2, axis=-1) / sigma ** 2 - len(times) * 0.5 * math.log(2 * math.pi * sigma ** 2)
        lp = -0.5 * np.einsum("ij,jk,ik->i", eta, inv, eta) + log_norm
        return ll + lp

    mode = minimize(lambda e: -log_joint(e)[0], np.zeros(q), method="BFGS", options={"gtol": 1e-10}).x
    h = 1e-4
    hess = np.zeros((q, q))
    for i in range(q):
        for j in range(q):
            ei, ej = np.eye(q)[i] * h, np.eye(q)[j] * h
            hess[i, j] = -(log_joint(mode + ei + ej)[0] - log_joint(mode + ei - ej)[0]
                           - log_joint(mode - ei + ej)[0] + log_joint(mode - ei - ej)[0]) / (4 * h * h)
    scale = np.linalg.cholesky(np.linalg.inv(hess))
    x, w = tensor_nodes(q, n)
    values = log_joint(mode + x @ scale.T) + 0.5 * np.sum(x * x, axis=-1)
    top = values.max()
    log_det = math.log(abs(np.linalg.det(scale)))
    return -(top + math.log(np.sum(w * np.exp(values - top))) + log_det + 0.5 * q * math.log(2 * math.pi))


def kappa(sid, theta, omega, sigma, times, dose):
    """The preregistered curvature diagnostic: the Mahalanobis distance between f(0) and the
    five-point prior mean in the five-point moment covariance."""
    lower = np.linalg.cholesky(np.asarray(omega))
    z, w = tensor_nodes(len(omega), 5)
    f = predict(sid, theta, z @ lower.T, times, dose)
    m = w @ f
    d = f - m
    v = (d * w[:, None]).T @ d + sigma ** 2 * np.eye(len(times))
    f0 = predict(sid, theta, np.zeros(len(omega)), times, dose)
    g = m - f0
    return float(math.sqrt(g @ np.linalg.solve(v, g)))


# ---------------------------------------------------------------- packages and events
def package(sid, theta, omega):
    sc = SCENARIOS[sid]
    effs = effects(sid)
    unit = {"CL": "L/h", "V": "L", "Ka": "1/h", "VMAX": "mg/h", "KM": "mg"}
    params = [{"id": k, "value": v, "unit": {"symbol": unit[k]}, "domain": "positive", "role": "structural"}
              for k, v in theta.items() if k != "SIGMA_ADD"]
    conc_unit = "mg" if sid.startswith("mm") else "mg/L"
    params.append({"id": "SIGMA_ADD", "value": theta["SIGMA_ADD"], "unit": {"symbol": conc_unit}, "domain": "positive", "role": "residual"})

    def with_eta(base, eta):
        expression = {"op": "fixed", "id": base}
        if eta in effs:
            expression = {"op": "multiply", "args": [expression, {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}
        return expression

    if sid.startswith("mm"):
        individual = [{"id": "Vmax_i", "unit": {"symbol": "mg/h"}, "expression": with_eta("VMAX", "ETA_VMAX")},
                      {"id": "Km_i", "unit": {"symbol": "mg"}, "expression": with_eta("KM", "ETA_KM")}]
        component = {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                     "derivatives": [{"op": "negate", "arg": {"op": "divide",
                                      "numerator": {"op": "multiply", "args": [{"op": "individual", "id": "Vmax_i"}, {"op": "state", "id": "Central"}]},
                                      "denominator": {"op": "add", "args": [{"op": "individual", "id": "Km_i"}, {"op": "state", "id": "Central"}]}}}],
                     "dosing": {"mode": "direct", "dose_compartment": "Central"}}
        prediction = {"compartment": {"id": "Central"}}
    else:
        individual = [{"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": with_eta("CL", "ETA_CL")},
                      {"id": "V_i", "unit": {"symbol": "L"}, "expression": with_eta("V", "ETA_V")}]
        component = {"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i"}
        if sid.startswith("oral"):
            individual.append({"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": with_eta("Ka", "ETA_KA")})
            component.update({"administration": "extravascular_first_order", "absorption_rate": "Ka_i"})
        else:
            component["administration"] = "iv_bolus"
        prediction = "central_concentration"
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
        "id": f"prior-moment-pilot-{sid}", "parameters": params,
        "random_effects": [{"id": "IIV", "effects": effs, "covariance": omega}],
        "individual_parameters": individual, "components": [component],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]}}


def events(sid, cohort, prefix):
    records = []
    for i, (dose, times, y) in enumerate(cohort):
        sub = f"{prefix}{i + 1}"
        route = "iv" if not sid.startswith("oral") else "extravascular"
        records.append({"subject": sub, "time": 0.0, "order": 0, "source_row": len(records), "kind": "dose",
                        "administration": route, "amount": dose})
        for t, v in zip(times, y):
            records.append({"subject": sub, "time": t, "order": None, "source_row": len(records),
                            "kind": "observation", "value": float(v)})
    units = {"time": "h", "amount": "mg", "concentration": "mg/L"}
    return {"schema_version": "mantra.events/v1alpha5", "units": units, "records": records}


def draw(sid, rng, n):
    """`n` subjects, each with its own design (preregistration `design.subject_designs`): a dose
    from {50, 100, 200} mg and a random subset of at least four of the scenario's times."""
    sc = SCENARIOS[sid]
    theta, omega, all_times = sc["truth"], np.asarray(sc["omega"]), sc["times_h"]
    cohort = []
    for _ in range(n):
        dose = float(rng.choice([50.0, 100.0, 200.0]))
        k = int(rng.integers(4, len(all_times) + 1))
        times = sorted(float(t) for t in rng.choice(all_times, size=k, replace=False))
        eta = rng.multivariate_normal(np.zeros(len(omega)), omega)
        f = predict(sid, theta, eta, times, dose)
        cohort.append((dose, times, (f + rng.normal(0.0, theta["SIGMA_ADD"], size=f.shape)).tolist()))
    return cohort


def generate(index, sid, replicate):
    sc = SCENARIOS[sid]
    rng = np.random.default_rng(20261028 + 1000 * index + replicate)
    held_rng = np.random.default_rng(20261028 + 1000 * index + replicate + 500)
    cohort, held = draw(sid, rng, N_SUBJECTS), draw(sid, held_rng, N_HELD)
    d = WORK / sid / f"r{replicate:02d}"
    d.mkdir(parents=True, exist_ok=True)
    truth = package(sid, sc["truth"], sc["omega"])
    start_theta = {k: v * 1.3 for k, v in sc["truth"].items()}
    omega = np.asarray(sc["omega"], dtype=float)
    scale = np.sqrt(1.5)
    start = package(sid, start_theta, (omega * scale * scale).tolist())
    (d / "truth.json").write_bytes((json.dumps(truth)).encode())
    (d / "start.json").write_bytes((json.dumps(start)).encode())
    (d / "events.json").write_bytes((json.dumps(events(sid, cohort, "s"))).encode())
    (d / "held_out.json").write_bytes((json.dumps(events(sid, held, "h"))).encode())
    q = len(sc["omega"])
    task = {"scenario": sid, "replicate": replicate, "truth_model": str(d / "truth.json"), "start_model": str(d / "start.json"),
            "events": str(d / "events.json"), "held_out_events": str(d / "held_out.json"), "n_ref": {1: 11, 2: 15, 3: 9}[q]}
    (d / "task.json").write_bytes((json.dumps(task)).encode())
    sigma = sc["truth"]["SIGMA_ADD"]
    # Each subject's curvature diagnostic and, closed-form scenarios only, the generator's own
    # marginal NLL, at the truth.
    own = {"kappa": [], "reference": []}
    for dose, times, y in cohort:
        own["kappa"].append(kappa(sid, sc["truth"], sc["omega"], sigma, times, dose))
        own["reference"].append(None if sid.startswith("mm") else
                                subject_reference(sid, sc["truth"], sc["omega"], sigma, times, dose, np.asarray(y)))
    (d / "generator.json").write_bytes((json.dumps(own)).encode())
    return d


def run(d):
    out = d / "result.json"
    if out.exists():
        return json.loads(out.read_text())
    res = subprocess.run([str(BINARY), str(d / "task.json")], capture_output=True, text=True,
                         env={"RAYON_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    if res.returncode != 0:
        doc = {"error": res.stderr.strip().splitlines()[-1:] or ["no output"]}
    else:
        doc = json.loads(res.stdout)
    out.write_bytes((json.dumps(doc)).encode())
    return doc


# ---------------------------------------------------------------- the summary
def terms(block):
    return {s: v for s, v in block.get("subjects", [])} if isinstance(block, dict) else {}


def estimates(fit, sid):
    sc = SCENARIOS[sid]
    values = dict(fit["values"])
    omega = fit["omega"]
    out = {k: values[k] for k in sc["truth"]}
    for i, eff in enumerate(effects(sid)):
        out[f"omega_{eff}"] = omega[i][i]
    return out


def truth_values(sid):
    sc = SCENARIOS[sid]
    out = dict(sc["truth"])
    for i, eff in enumerate(effects(sid)):
        out[f"omega_{eff}"] = sc["omega"][i][i]
    return out


def standard_errors(fit):
    return {p["parameter"]: (p["estimate"], p["standard_error"]) for p in (fit.get("parameters") or [])}


def summarize(results, generated):
    report = {"preregistration": "validation/prior_moment_gaussian/preregistration.json", "scenarios": {}}
    kappa_pool, error_pool = [], []
    for sid in ORDER:
        rs = results.get(sid, [])
        if not rs:
            continue
        truth = truth_values(sid)
        s = {"replicates": len(rs), "methods": {}}
        # Reference resolution.
        diffs = []
        for r in rs:
            a, b = terms(r.get("at_truth", {}).get("REF")), terms(r.get("at_truth", {}).get("REF_FINER"))
            diffs += [abs(a[k] - b[k]) for k in a if k in b]
        s["reference_resolution_max"] = max(diffs) if diffs else None
        resolved = bool(diffs) and max(diffs) < 1e-3
        s["reference_resolved"] = resolved
        # Cross-check against the generator's own integral.
        cross = []
        for r, g in zip(rs, generated[sid]):
            ref = terms(r.get("at_truth", {}).get("REF"))
            for i, v in enumerate(g["reference"]):
                if v is not None and f"s{i + 1}" in ref:
                    cross.append(abs(ref[f"s{i + 1}"] - v))
        s["reference_vs_generator_max"] = max(cross) if cross else None
        lap_held = []
        for r in rs:
            h = (r.get("fits", {}).get("LAP") or {}).get("held_out") or {}
            lap_held.append(h.get("objective"))
        for m in METHODS:
            mm = {}
            # M1 at the truth.
            errs = []
            for r, g in zip(rs, generated[sid]):
                ref = terms(r.get("at_truth", {}).get("REF"))
                own = terms(r.get("at_truth", {}).get(m))
                for i in range(N_SUBJECTS):
                    k = f"s{i + 1}"
                    if k in ref and own.get(k) is not None:
                        e = abs(own[k] - ref[k])
                        errs.append(e)
                        if m == "PM3" and resolved:
                            kappa_pool.append((sid, g["kappa"][i]))
                            error_pool.append(e)
            mm["M1_median"] = float(np.median(errs)) if errs else None
            mm["M1_p90"] = float(np.percentile(errs, 90)) if errs else None
            # M2, M4, M5, M6.
            fits = [r.get("fits", {}).get(m) for r in rs]
            ok = [f for f in fits if f and "error" not in f and f.get("converged")]
            mm["failed"] = sum(1 for f in fits if not f or "error" in f)
            mm["unconverged"] = sum(1 for f in fits if f and "error" not in f and not f.get("converged"))
            mm["fits"] = len(fits)
            rel = {k: [estimates(f, sid)[k] / truth[k] - 1.0 for f in ok] for k in truth}
            mm["M2_median_relative_error"] = {k: float(np.median(v)) if v else None for k, v in rel.items()}
            mm["M2_iqr"] = {k: [float(np.percentile(v, 25)), float(np.percentile(v, 75))] if v else None for k, v in rel.items()}
            cover = {}
            for k in sc_param_ids(sid):
                hits = n = 0
                for f in ok:
                    if not f.get("qualified"):
                        continue
                    est, se = standard_errors(f).get(k, (None, None))
                    if est is None or se is None or est <= 0:
                        continue
                    lo, hi = est * math.exp(-1.6449 * se / est), est * math.exp(1.6449 * se / est)
                    hits += lo <= truth_lookup(sid, k) <= hi
                    n += 1
                cover[k] = hits / n if n else None
            mm["M4_coverage_90"] = cover
            mm["M6_median_wall_seconds"] = float(np.median([f["wall_seconds"] for f in fits if f and "wall_seconds" in f])) if fits else None
            # M3 against LAP's estimates.
            diffs3 = []
            for r, base in zip(rs, lap_held):
                h = ((r.get("fits", {}).get(m) or {}).get("held_out") or {}).get("objective")
                if h is not None and base is not None:
                    diffs3.append((h - base) * 100.0 / N_HELD)
            mm["M3_held_out_vs_LAP_per_100"] = {"mean": float(np.mean(diffs3)) if diffs3 else None,
                                                "se": float(np.std(diffs3, ddof=1) / math.sqrt(len(diffs3))) if len(diffs3) > 1 else None,
                                                "n": len(diffs3)}
            s["methods"][m] = mm
        report["scenarios"][sid] = s
    report["gates"] = gates(report, kappa_pool, error_pool)
    return report


def sc_param_ids(sid):
    return list(SCENARIOS[sid]["truth"].keys())


def truth_lookup(sid, k):
    return SCENARIOS[sid]["truth"][k]


def median_abs(m, sid, report):
    r = report["scenarios"][sid]["methods"][m]["M2_median_relative_error"]
    keys = [k for k in r if not k.startswith("SIGMA")]
    vals = [abs(r[k]) for k in keys if r[k] is not None]
    return float(np.median(vals)) if vals else None


def gates(report, kappa_pool, error_pool):
    sc = report["scenarios"]
    g = {}
    a1 = []
    for sid in ["iv_q1_high", "oral_q2_high"]:
        if sid in sc:
            pm, fo = median_abs("PM3", sid, report), median_abs("FO", sid, report)
            a1.append({"scenario": sid, "PM3": pm, "FO": fo, "pass": pm is not None and fo is not None and pm <= 0.5 * fo})
    g["A1"] = {"rows": a1, "pass": bool(a1) and all(r["pass"] for r in a1)}
    a2 = []
    for sid, s in sc.items():
        if not s["reference_resolved"]:
            continue
        d = s["methods"]["PM3"]["M3_held_out_vs_LAP_per_100"]["mean"]
        a2.append({"scenario": sid, "PM3_minus_LAP": d, "pass": d is not None and d <= 1.0})
    g["A2"] = {"rows": a2, "pass": bool(a2) and all(r["pass"] for r in a2),
               "fails_by_more_than_1": any(r["PM3_minus_LAP"] is not None and r["PM3_minus_LAP"] > 2.0 for r in a2)}
    ok = 0
    for sid, s in sc.items():
        cov = s["methods"]["PM3"]["M4_coverage_90"]
        if cov and all(v is not None and 0.80 <= v <= 0.97 for v in cov.values()):
            ok += 1
    g["A3"] = {"scenarios_in_range": ok, "of": len(sc), "pass": ok >= min(5, len(sc))}
    a4 = []
    for sid, s in sc.items():
        rate = lambda m: (s["methods"][m]["failed"] + s["methods"][m]["unconverged"]) / max(1, s["methods"][m]["fits"])
        a4.append({"scenario": sid, "PM3": rate("PM3"), "FO": rate("FO"), "pass": rate("PM3") <= rate("FO") + 0.05})
    g["A4"] = {"rows": a4, "pass": all(r["pass"] for r in a4)}
    c1 = [{"scenario": sid, "PM3": s["methods"]["PM3"]["M6_median_wall_seconds"], "LAP": s["methods"]["LAP"]["M6_median_wall_seconds"]} for sid, s in sc.items()]
    for r in c1:
        r["pass"] = r["PM3"] is not None and r["LAP"] is not None and r["PM3"] <= r["LAP"]
    g["C1"] = {"rows": c1, "pass": all(r["pass"] for r in c1)}
    accuracy = all(g[k]["pass"] for k in ["A1", "A2", "A3", "A4"])
    g["decision"] = "promote" if accuracy and g["C1"]["pass"] else ("research_only" if g["A1"]["pass"] else "no_use")
    # G3 trigger.
    by = {}
    for (sid, k), e in zip(kappa_pool, error_pool):
        by.setdefault(sid, ([], []))
        by[sid][0].append(k)
        by[sid][1].append(e)
    pooled = spearmanr([k for _, k in kappa_pool], error_pool).statistic if len(error_pool) > 2 else None
    per = {sid: float(spearmanr(ks, es).statistic) for sid, (ks, es) in by.items() if len(es) > 2}
    predicts = pooled is not None and pooled >= 0.5 and all(v > 0 for v in per.values())
    trigger = g["A1"]["pass"] and (g["A2"]["fails_by_more_than_1"] or not g["C1"]["pass"]) and predicts
    g["G3"] = {"spearman_pooled": float(pooled) if pooled is not None else None, "spearman_by_scenario": per,
               "curvature_predicts": predicts, "recommend_issue": trigger}
    return g


def main():
    if not BINARY.exists():
        sys.exit(f"build {BINARY} first: cargo build --release -p mantra-fit --example prior_moment_pilot")
    scenarios = [s for s in ORDER if not ONLY or s in ONLY]
    dirs, generated = {}, {}
    for index, sid in enumerate(ORDER):
        if sid not in scenarios:
            continue
        dirs[sid] = [generate(index, sid, r) for r in range(REPLICATES)]
        generated[sid] = [json.loads((d / "generator.json").read_text()) for d in dirs[sid]]
        print(f"generated {sid}", flush=True)
    flat = [d for sid in scenarios for d in dirs[sid]]
    with ThreadPoolExecutor(WORKERS) as pool:
        outcomes = list(pool.map(run, flat))
    results, i = {}, 0
    for sid in scenarios:
        results[sid] = outcomes[i:i + len(dirs[sid])]
        i += len(dirs[sid])
    report = summarize(results, generated)
    sys.path.insert(0, str(root / "validation/scripts"))
    from evidence_provenance import stamp  # noqa: E402
    stamp(report, root)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(json.dumps(report["gates"], indent=1))


if __name__ == "__main__":
    main()
