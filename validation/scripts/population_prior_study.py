#!/usr/bin/env python3
"""The preregistered simulation study of population priors (issue #202; `PROTOCOL.md`).

    python3 validation/scripts/population_prior_study.py ROOT --phase smoke|pilot|held_out

Data are generated here, independently of the engine: a one-compartment oral model in closed form
with log-normal effects and proportional error, drawn by NumPy from a seed per scenario, replicate
and study. Every fit is the release `mantra` binary (`fit`, `prior from-fit`), one thread each,
several at a time. Each scenario fits the same data under its arms; every fit that fails, does not
converge or has no usable uncertainty stays in its arm's denominator. `smoke` and `pilot` use the
development seeds; `held_out` is refused unless `protocol.json` is frozen and its digest holds.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

MODEL = "validation/population_prior/fixtures/oral_study.model.json"
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "omega": [0.09, 0.04, 0.16], "sigma": 0.15}
EFFECTS = ["ETA_CL", "ETA_V", "ETA_KA"]
FIXED = ["CL", "V", "Ka"]
RICH = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
SPARSE = [1.0, 8.0]
LATE = [6.0, 8.0, 12.0, 24.0]
DOSE = 100.0
PRIOR_SD = 0.15
Z = 1.959963984540054


def protocol_digest(protocol):
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def concentration(cl, v, ka, t):
    k = cl / v
    return DOSE * ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def simulate(rng, subjects, times, theta, omega, sigma, first=0, ka_omega=None):
    """An events document of `subjects` subjects: their effects drawn from N(0, omega)."""
    records = []
    for i in range(subjects):
        eta = rng.normal(0.0, np.sqrt(omega))
        cl = theta["CL"] * math.exp(eta[0])
        v = theta["V"] * math.exp(eta[1])
        ka = theta["Ka"] * math.exp(eta[2])
        subject = f"s{first + i:04d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": len(records),
                        "kind": "dose", "administration": "extravascular", "amount": DOSE})
        for t in times:
            mean = concentration(cl, v, ka, t)
            value = mean * (1.0 + sigma * rng.normal())
            records.append({"subject": subject, "time": t, "order": None, "source_row": len(records),
                            "kind": "observation", "value": value})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def chart_prior(center, sd=PRIOR_SD, omega=None, sigma=None):
    """A chart-measure Gaussian on log CL, log V, log Ka, and optionally an inverse-Wishart per
    effect (`omega`: {effect: (mode, df)}) and a lognormal on sigma (`sigma`: (median, gsd))."""
    factors = [{"kind": "multivariate_normal", "parameters": FIXED, "measure": "chart",
                "charts": ["log_positive"] * 3, "mean": [math.log(center[p]) for p in FIXED],
                "covariance": [[sd * sd if i == j else 0.0 for j in range(3)] for i in range(3)]}]
    for effect, (mode, df) in (omega or {}).items():
        factors.append({"kind": "inverse_wishart", "effects": [effect],
                        "input": {"convention": "mode", "matrix": [[mode]], "df": df}})
    if sigma:
        factors.append({"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
                        "family": {"kind": "lognormal", "median": sigma[0], "gsd": sigma[1]}})
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


def held(center):
    model = json.loads(Path(MODEL).read_text())
    for parameter in model["scientific_model"]["parameters"]:
        if parameter["id"] in center:
            parameter["value"] = center[parameter["id"]]
    return model


class Runner:
    def __init__(self, root, work):
        self.root = root
        self.work = work
        self.binary = str(root / "target/release/mantra")

    def write(self, name, document):
        path = self.work / name
        path.write_bytes(json.dumps(document).encode())
        return str(path)

    def fit(self, name, model, events, prior=None, held_request=None, bundle=False):
        out = self.work / f"{name}.fit.json"
        args = [self.binary, "fit", model, events, "--output", str(out), "--threads", "1",
                "--max-iterations", "200"]
        if prior:
            args += ["--population-prior", prior]
        if held_request:
            args += ["--held-request", held_request]
        if bundle:
            args += ["--bundle", str(self.work / f"{name}.bundle")]
        started = time.perf_counter()
        run = subprocess.run(args, cwd=self.root, capture_output=True, text=True)
        seconds = time.perf_counter() - started
        if run.returncode != 0 or not out.exists():
            return {"status": "failed", "error": run.stderr.strip().splitlines()[-1:] or [""],
                    "seconds": seconds}
        fit = json.loads(out.read_text())
        return {"status": "ok", "fit": fit, "seconds": seconds}

    def prior_from(self, name, bundle, df_omega):
        out = self.work / f"{name}.prior.json"
        maps = ["--map", "CL=CL", "--map", "V=V", "--map", "Ka=Ka"]
        if df_omega.get("sigma"):
            maps += ["--map", "SIGMA_PROP=SIGMA_PROP"]
        args = [self.binary, "prior", "from-fit", bundle, "--model", MODEL, *maps,
                "--transport", df_omega["transport"],
                "--data-overlap", "disjoint-subjects", "--output", str(out)]
        for effect, df in df_omega.get("omega", {}).items():
            args += ["--omega", f"{effect}={effect}", "--omega-df", str(df)]
        if df_omega.get("center"):
            args += ["--omega-center", df_omega["center"]]
        run = subprocess.run(args, cwd=self.root, capture_output=True, text=True)
        if run.returncode != 0:
            return None, run.stderr.strip()
        return str(out), None


def estimates(fit):
    """Log fixed effects, the three variances, sigma; and the 95% interval of each log fixed
    effect from the report the arm qualifies by (posterior_local under a prior)."""
    model = fit["model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    covariance = model["random_effects"][0]["covariance"]
    row = {f"log_{p}": math.log(values[p]) for p in FIXED}
    row.update({f"omega_{e}": covariance[k][k] for k, e in enumerate(EFFECTS)})
    row["sigma"] = values["SIGMA_PROP"]
    row["converged"] = fit["converged"]
    uncertainty = fit.get("uncertainty")
    intervals = {}
    if uncertainty:
        block = uncertainty.get("posterior_local") or uncertainty
        summary = block["coordinate_matrix_summary"]
        names, cov = summary["parameters"], summary.get("covariance")
        if cov:
            for p in FIXED:
                label = f"log_{p}"
                if label in names:
                    i = names.index(label)
                    if cov[i][i] > 0:
                        se = math.sqrt(cov[i][i])
                        intervals[label] = [row[label] - Z * se, row[label] + Z * se]
        row["qualified"] = uncertainty["qualification"]["qualified"]
    elif fit.get("uncertainty_unavailable"):
        # The fit is kept and its uncertainty step ended in a named error (issue #323).
        row["uncertainty_unavailable"] = fit["uncertainty_unavailable"][:300]
    row["intervals"] = intervals
    return row


def scenario_cases(phase, protocol):
    reps = protocol["phases"][phase]["replicates"]
    base = protocol["phases"][phase]["seed_base"]
    return reps, base


def run_replicate(runner, scenario, replicate, seed):
    rng = np.random.default_rng([seed, replicate, scenario["index"]])
    tag = f"{scenario['id']}_{replicate}"
    theta = dict(TRUTH)
    omega = list(TRUTH["omega"])
    center = {p: TRUTH[p] for p in FIXED}
    if scenario["id"] == "S1_calibrated":
        draw = {p: math.exp(math.log(TRUTH[p]) + PRIOR_SD * rng.normal()) for p in FIXED}
        theta.update(draw)
    if scenario["id"] == "S2_conflicting":
        center["CL"] = math.exp(math.log(TRUTH["CL"]) + 3 * PRIOR_SD)
    if scenario["id"] == "S5_misspecified":
        theta["CL"] = math.exp(math.log(TRUTH["CL"]) + PRIOR_SD * rng.standard_t(3) / math.sqrt(3.0))
    if scenario["id"] == "S6_boundary":
        omega[2] = 0.001
    times = {"rich": RICH, "sparse": SPARSE, "late": LATE}[scenario["design"]]
    rows = {}
    if scenario["id"] == "S7_sequential":
        study_a = simulate(rng, scenario["subjects_a"], RICH, theta, omega, TRUTH["sigma"], first=0)
        study_b = simulate(rng, scenario["subjects"], SPARSE, theta, omega, TRUTH["sigma"], first=5000)
        pooled = {"schema_version": study_a["schema_version"], "units": study_a["units"],
                  "records": study_a["records"] + study_b["records"]}
        for k, r in enumerate(pooled["records"]):
            r["source_row"] = k
        a = runner.write(f"{tag}.a.events.json", study_a)
        b = runner.write(f"{tag}.b.events.json", study_b)
        both = runner.write(f"{tag}.pooled.events.json", pooled)
        fit_a = runner.fit(f"{tag}.a", MODEL, a, bundle=True)
        rows["pooled"] = runner.fit(f"{tag}.pooled", MODEL, both)
        rows["mle"] = runner.fit(f"{tag}.b", MODEL, b)
        if fit_a["status"] == "ok":
            n_a = scenario["subjects_a"]
            karlsson = {}
            report = fit_a["fit"].get("uncertainty") or {}
            natural = report.get("natural_matrix_summary", {})
            for k, effect in enumerate(EFFECTS):
                name = f"omega_variance[{effect}]"
                if name in natural.get("parameters", []) and natural.get("covariance"):
                    i = natural["parameters"].index(name)
                    variance = natural["covariance"][i][i]
                    estimate = fit_a["fit"]["model"]["random_effects"][0]["covariance"][k][k]
                    karlsson[effect] = max(2.0 * estimate * estimate / variance, 1.0) if variance > 0 else None
            arms = {
                "map_chart": {"transport": "chart"},
                "map_natural": {"transport": "natural"},
                "map_chart_omega_n": {"transport": "chart", "omega": {e: n_a for e in EFFECTS}, "center": "nwpri"},
                "map_full": {"transport": "chart", "omega": {e: n_a for e in EFFECTS}, "center": "nwpri",
                             "sigma": True},
            }
            if all(karlsson.get(e) for e in EFFECTS):
                arms["map_chart_omega_karlsson"] = {"transport": "chart", "center": "nwpri",
                                                    "omega": {e: round(karlsson[e], 6) for e in EFFECTS}}
            for arm, spec in arms.items():
                prior, error = runner.prior_from(f"{tag}.{arm}", str(runner.work / f"{tag}.a.bundle"), spec)
                rows[arm] = (runner.fit(f"{tag}.{arm}", MODEL, b, prior=prior) if prior
                             else {"status": "failed", "error": [error]})
        else:
            for arm in ["map_chart", "map_natural", "map_chart_omega_n", "map_chart_omega_karlsson",
                        "map_full"]:
                rows[arm] = {"status": "failed", "error": ["study A's fit failed"]}
    else:
        events = runner.write(f"{tag}.events.json", simulate(rng, scenario["subjects"], times, theta,
                                                              omega, TRUTH["sigma"]))
        omega_prior = {"ETA_KA": (0.05, 10.0)} if scenario["id"] == "S6_boundary" else None
        prior = runner.write(f"{tag}.prior.json", chart_prior(center, omega=omega_prior))
        rows["mle"] = runner.fit(f"{tag}.mle", MODEL, events)
        rows["map"] = runner.fit(f"{tag}.map", MODEL, events, prior=prior)
        if scenario.get("full_prior_arm"):
            full = runner.write(f"{tag}.full.prior.json", chart_prior(
                center, omega={e: (TRUTH["omega"][k], 10.0) for k, e in enumerate(EFFECTS)},
                sigma=(TRUTH["sigma"], 1.2)))
            rows["map_full"] = runner.fit(f"{tag}.map_full", MODEL, events, prior=full)
        held_model = runner.write(f"{tag}.held.model.json", held(center))
        held_request = runner.write(f"{tag}.held.json", {
            "schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": p} for p in FIXED]})
        rows["naive_held"] = runner.fit(f"{tag}.naive", held_model, events, held_request=held_request)
    truth = {f"log_{p}": math.log(theta[p]) for p in FIXED}
    truth.update({f"omega_{e}": omega[k] for k, e in enumerate(EFFECTS)})
    truth["sigma"] = TRUTH["sigma"]
    out = {"replicate": replicate, "truth": truth, "arms": {}}
    for arm, result in rows.items():
        if result["status"] != "ok":
            out["arms"][arm] = {"status": "failed", "error": result["error"][0][:300],
                                "seconds": result.get("seconds")}
            continue
        row = estimates(result["fit"])
        row["status"] = "ok" if row["converged"] else "not_converged"
        row["seconds"] = result["seconds"]
        out["arms"][arm] = row
    return scenario["id"], out


def summarize(scenario, replicates, arms):
    quantities = [f"log_{p}" for p in FIXED] + [f"omega_{e}" for e in EFFECTS] + ["sigma"]
    summary = {}
    for arm in arms:
        rows = [r for r in replicates if arm in r["arms"]]
        n = len(rows)
        ok = [r for r in rows if r["arms"][arm].get("status") == "ok"]
        entry = {"replicates": n, "converged": len(ok),
                 "failed": sum(1 for r in rows if r["arms"][arm].get("status") == "failed"),
                 "not_converged": sum(1 for r in rows if r["arms"][arm].get("status") == "not_converged"),
                 "quantities": {}}
        for q in quantities:
            errors = [r["arms"][arm][q] - r["truth"][q] for r in ok]
            if not errors:
                continue
            item = {"bias": float(np.mean(errors)), "rmse": float(np.sqrt(np.mean(np.square(errors))))}
            if q.startswith("log_"):
                covered = [r for r in ok if q in r["arms"][arm]["intervals"]]
                hits = sum(1 for r in covered
                           if r["arms"][arm]["intervals"][q][0] <= r["truth"][q] <= r["arms"][arm]["intervals"][q][1])
                # Every replicate in the denominator: a failed or unconverged fit, or one without an
                # interval, is a miss.
                item["coverage_all"] = hits / n if n else None
                item["coverage_converged"] = hits / len(covered) if covered else None
            entry["quantities"][q] = item
        if "pooled" in arms and arm != "pooled":
            differences = []
            for r in rows:
                a, p = r["arms"].get(arm, {}), r["arms"].get("pooled", {})
                if a.get("status") == "ok" and p.get("status") == "ok":
                    differences.append({q: a[q] - p[q] for q in quantities})
            if differences:
                entry["difference_from_pooled"] = {
                    q: {"mean_abs": float(np.mean([abs(d[q]) for d in differences])),
                        "mean": float(np.mean([d[q] for d in differences]))} for q in quantities}
        entry["seconds_median"] = float(np.median([r["arms"][arm]["seconds"] for r in rows
                                                   if r["arms"][arm].get("seconds") is not None] or [0.0]))
        summary[arm] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--phase", required=True, choices=["smoke", "pilot", "held_out"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    layer = root / "validation/population_prior"
    protocol = json.loads((layer / "protocol.json").read_text())
    if args.phase == "held_out":
        if not protocol.get("frozen") or protocol.get("frozen_digest") != protocol_digest(protocol):
            raise SystemExit("the held-out phase runs only under a frozen protocol whose digest holds")
    reps, base = scenario_cases(args.phase, protocol)
    scenarios = protocol["scenarios"]
    started = time.perf_counter()
    results = {s["id"]: [] for s in scenarios}
    with tempfile.TemporaryDirectory(prefix="mantra-prior-study-") as work:
        runner = Runner(root, Path(work))
        jobs = [(s, r) for s in scenarios for r in range(reps)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_replicate, runner, s, r, base) for s, r in jobs]
            for future in concurrent.futures.as_completed(futures):
                sid, row = future.result()
                results[sid].append(row)
    report = {
        "schema": "mantra.population-prior-study/v1alpha1",
        "issue": 202,
        "phase": args.phase,
        "protocol_digest": protocol_digest(protocol),
        "protocol_frozen": protocol.get("frozen", False),
        "replicates_per_scenario": reps,
        "seconds": round(time.perf_counter() - started, 1),
        "scenarios": [],
    }
    for s in scenarios:
        rows = sorted(results[s["id"]], key=lambda r: r["replicate"])
        arms = sorted({a for r in rows for a in r["arms"]})
        report["scenarios"].append({"id": s["id"], "description": s["description"],
                                    "summary": summarize(s, rows, arms), "replicates": rows})
    evidence_provenance.stamp(report, root)
    mode = "smoke" if args.phase == "smoke" else "full"
    name = "study_pilot" if args.phase == "pilot" else "study"
    path = evidence_tier.report_path(layer / "reports", name, mode) if mode == "smoke" else layer / "reports" / f"{name}.json"
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {path.relative_to(root)} in {report['seconds']} s")


if __name__ == "__main__":
    main()
