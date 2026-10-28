#!/usr/bin/env python3
"""Simulation-estimation calibration, MANTRA vs FeRx (issue #23). Usage:
    run_ferx_calibration.py REPO_ROOT [--scenarios a,b] [--replicates N] [--workers W] [--seed S] [--out-dir DIR]

Design (the issue's cross-generator rule): for each scenario, `N` datasets are simulated by MANTRA (`mantra simulate
--with-variability`, one keyed call) and `N` by FeRx (`ferx_simulate`, FeRx's own `simulate_with_seed`), both from the same
design (doses, times, covariates, occasions of the case's own data) at the same natural-scale truth, then every dataset is
fitted by BOTH tools from the same displaced start. Generator identity is a column, so a bias that depends on who generated
the data is visible. A scenario with a lower limit of quantification applies the same declared LLOQ to the raw simulated
values of both generators, so censoring is one shared step, not a property of either engine.

Truth is the case's `init_eta0` point; the start is its `perturbed_eta0` point. MANTRA arms run one thread; FeRx runs
`method = laplace, n_agq = 1, optimizer = nlopt_lbfgs`, one thread, with the case's own `iov_column`/`bloq_method` kept
(`FERX_KEEP_FIT_OPTIONS`), a dense Omega so both tools estimate the same covariance structure, and ODE tolerances matched to
MANTRA's. Each fit is re-scored by MANTRA's exact Laplace (`ferx_fixed_point`) on its own dataset so wrong-mode and
worse-optimum fits are classified in nats against the better of the two fits of that dataset.

Every replicate is one immutable row in `validation/ferx/reports/calibration/<scenario>.rows.jsonl`: failures, timeouts,
non-convergence and boundary fits stay rows (with their reason); nothing is filtered here. The summary is a separate script
and reports both unconditional and successful-only statistics. A rerun resumes: finished rows are kept.
"""
import concurrent.futures as cf
import copy
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]


def opt(name, default, cast=str):
    return cast(args[args.index(name) + 1]) if name in args else default


ferx = root / "validation/ferx"
MANTRA = root / "target/release/mantra"
POINT_BIN = root / "target/release/examples/ferx_fixed_point"
FERX_FIT = ferx / "harness/target/release/ferx_fit"
FERX_SIM = ferx / "harness/target/release/ferx_simulate"
N = opt("--replicates", 250, int)
WORKERS = opt("--workers", 12, int)
SEED = opt("--seed", 20261004, int)
OUT = Path(opt("--out-dir", str(ferx / "reports/calibration")))
TIMEOUT = opt("--timeout", 900, int)
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
FERX_OPTIMIZER = "nlopt_lbfgs"
WRONG_MODE_NATS = 0.1  # a fit whose re-scored objective exceeds the better fit of its dataset by more than this

# `se`: report standard errors (MANTRA's geometric uncertainty, FeRx's covariance step) for theta and sigma. `mantra_flags`: policy
# flags of the MANTRA arm. `lloq`: the declared limit applied to both generators' raw values.
SCENARIOS = {
    "warfarin_laplace": {"case": "warfarin_laplace", "se": True},
    "warfarin_block_omega_laplace": {"case": "warfarin_block_omega_laplace", "se": True},
    "warfarin_bloq_f25": {"case": "warfarin_bloq_f25", "se": True, "lloq": 3.7865},
    "mm_oral_ode": {"case": "mm_oral_ode", "se": False, "ode_tol": ["1e-8", "1e-10"],
                    "mantra_flags": ["--rtr-curvature", "adaptive", "--eta-predictor", "accepted-step"]},
    "warfarin_iov": {"case": "warfarin_iov", "se": True, "mantra_command": "fit-occasion", "ferx_keep_options": True},
}
BASE_SCENARIOS = list(SCENARIOS)

# Issue #222: the method axis. `<case>@<method>` fits each replicate with MANTRA's named lower-Laplace
# objective and FeRx's own method of that kind (no FeRx arm for FO: FeRx has none, so the FO arm is
# MANTRA's naive first-order control). Every fit is re-scored under its own objective at its final
# parameters (`rescore`, a key of the `ferx_fixed_point` example's `lower_laplace` block). The censored
# scenario is not on this axis: censored records are outside these objectives' declared scope, and every
# replicate would be a refusal by name; the occasion scenario neither (single-level objectives).
METHODS = {
    "focei": {"mantra_flags": ["--expected-curvature"], "ferx_env": {"FERX_METHOD": "focei"},
              "rescore": "expected_curvature"},
    "foce": {"mantra_optimizer": "full-fisher-rao-trust-region",
             "mantra_flags": ["--population-objective", "first-order-conditional-gaussian-continuous"],
             "ferx_env": {"FERX_METHOD": "foce"}, "rescore": "first_order_conditional_gaussian"},
    "fo": {"mantra_optimizer": "full-fisher-rao-trust-region",
           "mantra_flags": ["--population-objective", "first-order-gaussian-continuous"],
           "ferx": False, "rescore": "first_order_gaussian"},
}
for _base in ("warfarin_laplace", "warfarin_block_omega_laplace", "mm_oral_ode"):
    for _method, _extra in METHODS.items():
        _cfg = {k: v for k, v in SCENARIOS[_base].items() if k != "mantra_flags"}
        SCENARIOS[f"{_base}@{_method}"] = {**_cfg, **_extra, "method": _method}


def dense_omega(text):
    """MANTRA always estimates a full Omega, so the FeRx arm must too (same construction as bench_optimizers.dense_omega)."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if re.match(r"\s*omega\s+\w+\s*~\s*[\d.eE+-]+", l)]
    if not idx:
        return text
    names = [re.match(r"\s*omega\s+(\w+)", lines[i]).group(1) for i in idx]
    vals = [float(re.search(r"~\s*([\d.eE+-]+)", lines[i]).group(1)) for i in idx]
    rows = [", ".join(["0.0"] * j + [repr(vals[j])]) for j in range(len(vals))]
    block = f"  block_omega ({', '.join(names)}) = [\n" + ",\n".join("    " + r for r in rows) + "\n  ]"
    out = [l for k, l in enumerate(lines) if k not in idx[1:]]
    out[idx[0]] = block
    return "\n".join(out) + "\n"


class Scenario:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.case = ferx / "cases" / cfg["case"]
        self.mapping = json.loads((self.case / "mapping.json").read_text())
        self.template = json.loads((self.case / "mantra/model.template.json").read_text())
        points = {p["id"]: p for p in json.loads((self.case / "points.json").read_text())}
        self.truth, self.start = points["init_eta0"], points["perturbed_eta0"]
        self.events = json.loads((self.case / "mantra/events.json").read_text())
        with open(self.case / "ferx/data.csv") as f:
            self.csv = list(csv.reader(f))
        self.ode_solver = self.mapping.get("mantra_ode_solver")
        blocks = self.template["scientific_model"]["random_effects"]
        self.omega_effects = blocks[0]["effects"]
        self.iov_effects = blocks[1]["effects"] if len(blocks) > 1 else []
        self.obs_rows = [r["source_row"] for r in self.events["records"] if r["kind"] in ("observation", "censored_observation")]

    # -- names -------------------------------------------------------------------------------------------------------------
    def omega_names(self):
        e = self.omega_effects
        return [(f"omega[{e[i]},{e[j]}]", i, j) for i in range(len(e)) for j in range(i + 1)]

    def truth_values(self):
        out = {p["mantra"]: self.truth["mantra"]["parameters"][p["mantra"]] for p in self.mapping["parameters"] if p["mantra"] in self.truth["mantra"]["parameters"]}
        for name, i, j in self.omega_names():
            out[name] = self.truth["mantra"]["covariance"][i][j]
        for k, name in enumerate(self.iov_effects):
            out[f"omega_iov[{name},{name}]"] = self.truth["mantra"]["covariance_iov"][k][k]
        return out

    # -- models ------------------------------------------------------------------------------------------------------------
    def mantra_model(self, point, tmp, tag):
        model = copy.deepcopy(self.template)
        sm = model["scientific_model"]
        for p in sm["parameters"]:
            if p["id"] in point["mantra"]["parameters"]:
                p["value"] = point["mantra"]["parameters"][p["id"]]
        sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
        if "covariance_iov" in point["mantra"]:
            sm["random_effects"][1]["covariance"] = point["mantra"]["covariance_iov"]
        path = Path(tmp) / f"{tag}.model.json"
        path.write_bytes(json.dumps(model).encode())
        return path

    def ferx_point(self, point):
        f = point["ferx"]
        return {k: f[k] for k in ("theta", "omega", "sigma", "omega_iov") if k in f}


def run(cmd, env, timeout=TIMEOUT):
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, f"timeout after {timeout}s"
    return res, time.perf_counter() - t0, None


# ---------------------------------------------------------------------------------------------------------------------------
# Generators: raw simulated observation values per replicate, keyed by CSV/event row index.
# ---------------------------------------------------------------------------------------------------------------------------
def generate_mantra(sc, work):
    model = sc.mantra_model(sc.truth, work, "truth")
    out = work / "mantra_sim.json"
    cmd = [str(MANTRA), "simulate", str(model), str(sc.case / "mantra/events.json"), "--replicates", str(N), "--seed", str(SEED),
           "--with-variability", "--threads", "1", "--output", str(out)]
    if sc.ode_solver:
        cmd += ["--generic-ode-solver-value-only", sc.ode_solver]
    res, _, why = run(cmd, ONE_THREAD, timeout=3600)
    if why or res.returncode != 0:
        raise SystemExit(f"mantra simulate failed: {why or res.stderr[-300:]}")
    values = {}
    for r in json.loads(out.read_text())["records"]:
        values.setdefault(r["replicate"], {})[r["source_row"]] = r["simulated_observation"]
    return [values[k] for k in range(N)]


def generate_ferx(sc, work):
    truth = work / "ferx_truth.json"
    truth.write_bytes(json.dumps(sc.ferx_point(sc.truth)).encode())
    model = work / "ferx_sim.ferx"
    model.write_bytes((sc.case / "ferx/model.ferx").read_text().encode())
    res, _, why = run([str(FERX_SIM), str(model), str(sc.case / "ferx/data.csv"), str(truth), str(N), str(SEED)], ONE_THREAD, timeout=3600)
    if why or res.returncode != 0:
        raise SystemExit(f"ferx_simulate failed: {why or res.stderr[-300:]}")
    doc = json.loads(res.stdout[res.stdout.find("{"):])
    header = sc.csv[0]
    i_id, i_time = header.index("ID"), header.index("TIME")
    index = {}
    for k, row in enumerate(sc.csv[1:]):
        if row[header.index("EVID")] == "0" and row[header.index("MDV")] == "0":
            key = (row[i_id], float(row[i_time]))
            assert key not in index, f"duplicate observation time for {key}"
            index[key] = k
    out = []
    for rep in doc["replicates"]:
        values = {}
        for r in rep["rows"]:
            values[index[(str(r["id"]), float(r["time"]))]] = r["value"]
        assert len(values) == len(index), "FeRx simulation did not cover every observation row"
        out.append(values)
    return out


def write_dataset(sc, values, work, tag):
    """The replicate's events.json (MANTRA) and data.csv (FeRx), after the scenario's shared LLOQ step."""
    lloq = sc.cfg.get("lloq")
    records, n_cens = [], 0
    for r in sc.events["records"]:
        r = dict(r)
        if r["kind"] in ("observation", "censored_observation"):
            v = values[r["source_row"]]
            for key in ("value", "lloq"):
                r.pop(key, None)
            if lloq is not None and v < lloq:
                r["kind"], r["lloq"] = "censored_observation", lloq
                n_cens += 1
            else:
                r["kind"], r["value"] = "observation", v
        records.append(r)
    events = Path(work) / f"{tag}.events.json"
    events.write_bytes(json.dumps({**sc.events, "records": records}).encode())
    header = sc.csv[0]
    rows = [list(r) for r in sc.csv[1:]]
    i_dv, i_cens = header.index("DV"), (header.index("CENS") if "CENS" in header else None)
    for k, row in enumerate(rows):
        if k in values:
            if lloq is not None and values[k] < lloq:
                row[i_dv] = repr(lloq)
                if i_cens is not None:
                    row[i_cens] = "1"
            else:
                row[i_dv] = repr(values[k])
                if i_cens is not None:
                    row[i_cens] = "0"
    data = Path(work) / f"{tag}.data.csv"
    with open(data, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    return events, data, n_cens


# ---------------------------------------------------------------------------------------------------------------------------
# Fitters. Each returns a row fragment with `estimates` (unified names), optional `se`, and the parameters needed to re-score.
# ---------------------------------------------------------------------------------------------------------------------------
def unify_mantra(sc, fit):
    sm = fit["model"]
    est = {p["id"]: p["value"] for p in sm["parameters"]}
    cov = sm["random_effects"][0]["covariance"]
    for name, i, j in sc.omega_names():
        est[name] = cov[i][j]
    if sc.iov_effects:
        for k, name in enumerate(sc.iov_effects):
            est[f"omega_iov[{name},{name}]"] = sm["random_effects"][1]["covariance"][k][k]
    return est, cov, (sm["random_effects"][1]["covariance"] if sc.iov_effects else None)


def mantra_se(sc, fit):
    """MANTRA's natural-scale standard deviations and the report's own status. A `warning` report (a qualification condition
    not met) still carries its summaries, so the SEs are kept and the status is recorded: dropping them would hide the
    coverage of exactly the fits the report doubts. The summary reports both populations."""
    unc = fit.get("uncertainty")
    if not isinstance(unc, dict):
        return None, "missing"
    se = {}
    for s in unc.get("parameter_summaries", []):
        name = s["descriptor"]["parameter"]
        sd = s["natural"]["standard_deviation"]
        m = re.fullmatch(r"omega_variance\[(.+)\]", name)
        if m:
            name = f"omega[{m.group(1)},{m.group(1)}]"
        m = re.fullmatch(r"omega_covariance\[(.+),(.+)\]", name)
        if m:
            name = f"omega[{m.group(1)},{m.group(2)}]"
        m = re.fullmatch(r"pi_variance\[(.+)\]", name)
        if m:
            name = f"omega_iov[{m.group(1)},{m.group(1)}]"
        se[name] = sd
    return (se or None), unc.get("status", "ok")


def fit_mantra(sc, events, tmp, tag):
    model = sc.mantra_model(sc.start, tmp, tag)
    out = Path(tmp) / f"{tag}.fit.json"
    command = sc.cfg.get("mantra_command", "fit")
    cmd = [str(MANTRA), command, str(model), str(events), "--threads", "1", "--output", str(out)]
    if command == "fit":
        cmd += ["--optimizer", sc.cfg.get("mantra_optimizer", "rtr"), "--max-iterations", "300", *sc.cfg.get("mantra_flags", [])]
    else:
        cmd += ["--max-iterations", "300"]  # the same budget as `fit`; the default of 30 truncates a fit that needs ~30-60 iterations
    if not sc.cfg["se"]:
        cmd.append("--no-uncertainty")
    if sc.ode_solver:
        cmd += ["--generic-ode-solver-value-only", sc.ode_solver]
    res, wall, why = run(cmd, ONE_THREAD)
    if why or res.returncode != 0 or not out.exists():
        reason = why or (res.stderr.strip().splitlines() or ["no output"])[-1][:300]
        return {"status": "fit_error", "failure_reason": reason, "wall_seconds": wall}
    fit = json.loads(out.read_text())
    if fit.get("schema_version", "").startswith("mantra.stage-result"):
        # A first-order law's fit (issue #222): its estimate and the law's own uncertainty.
        fit = fit["payload"]["result"]
        if isinstance(fit.get("uncertainty"), dict):
            fit["uncertainty"]["status"] = "ok" if fit["uncertainty"].get("qualified") else "warning"
    est, cov, cov_iov = unify_mantra(sc, fit)
    se, se_status = mantra_se(sc, fit) if sc.cfg["se"] else (None, None)
    return {"status": "ok", "converged": bool(fit["converged"]), "iterations": len(fit["iterations"]), "wall_seconds": wall,
            "own_objective": fit["objective"], "estimates": est, "se": se, "uncertainty_status": se_status,
            "_params": {p["id"]: p["value"] for p in fit["model"]["parameters"]}, "_omega": cov, "_omega_iov": cov_iov}


def fit_ferx(sc, data, tmp, tag):
    model_path = Path(tmp) / f"{tag}.ferx"
    model_path.write_bytes(dense_omega((sc.case / "ferx/model.ferx").read_text()).encode())
    init = Path(tmp) / f"{tag}.init.json"
    init.write_bytes(json.dumps(sc.ferx_point(sc.start)).encode())
    env = {**ONE_THREAD, "FERX_INIT": str(init), "FERX_KEEP_FIT_OPTIONS": "1"}
    if sc.cfg["se"]:
        env["FERX_COVARIANCE"] = "1"
    env.update(sc.cfg.get("ferx_env", {}))
    res, wall, why = run([str(FERX_FIT), str(model_path), str(data), FERX_OPTIMIZER, *sc.cfg.get("ode_tol", [])], env)
    if why:
        return {"status": "fit_error", "failure_reason": why, "wall_seconds": wall}
    k = res.stdout.find("{")
    if res.returncode != 0 or k < 0:
        return {"status": "fit_error", "failure_reason": (res.stderr.strip().splitlines() or ["no JSON"])[-1][:300], "wall_seconds": wall}
    doc = json.loads(res.stdout[k:])
    if "error" in doc:
        return {"status": "fit_error", "failure_reason": str(doc["error"])[:300], "wall_seconds": wall}
    est, se = {}, {}
    for p in sc.mapping["parameters"]:
        f = p["ferx"]
        if "theta" in f:
            est[p["mantra"]] = doc["theta"][f["theta"]]
            if doc.get("se_theta"):
                se[p["mantra"]] = doc["se_theta"][f["theta"]]
        elif "sigma" in f:
            est[p["mantra"]] = doc["sigma"][f["sigma"]]
            if doc.get("se_sigma"):
                se[p["mantra"]] = doc["se_sigma"][f["sigma"]]
    for name, i, j in sc.omega_names():
        est[name] = doc["omega"][i][j]
    if sc.iov_effects:
        for kk, name in enumerate(sc.iov_effects):
            est[f"omega_iov[{name},{name}]"] = doc["omega_iov"][kk][kk]
    return {"status": "ok", "converged": bool(doc["converged"]), "iterations": doc["n_iterations"], "wall_seconds": wall,
            "own_objective": doc["ofv"], "estimates": est, "se": se or None,
            "_params": {p["mantra"]: est[p["mantra"]] for p in sc.mapping["parameters"]}, "_omega": doc["omega"], "_omega_iov": doc.get("omega_iov")}


def rescore(sc, fragment, events, tmp, tag):
    """MANTRA's exact Laplace at the fit's final parameters, on the replicate's own dataset (eta = 0 evaluation, all constants)."""
    model = copy.deepcopy(sc.template)
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in fragment["_params"]:
            p["value"] = fragment["_params"][p["id"]]
    sm["random_effects"][0]["covariance"] = fragment["_omega"]
    if fragment.get("_omega_iov") is not None:
        sm["random_effects"][1]["covariance"] = fragment["_omega_iov"]
    path = Path(tmp) / f"{tag}.rescore.json"
    path.write_bytes(json.dumps(model).encode())
    env = {**ONE_THREAD, "MANTRA_ODE_SOLVER": sc.ode_solver} if sc.ode_solver else ONE_THREAD
    res, _, why = run([str(POINT_BIN), str(path), str(events), "zero"], env, timeout=300)
    if why or res.returncode != 0:
        return None
    doc = json.loads(res.stdout[res.stdout.find("{"):])
    if sc.cfg.get("rescore"):
        # The method axis (issue #222): the fit's own objective, never Laplace.
        return (doc.get("lower_laplace") or {}).get(sc.cfg["rescore"], {}).get("objective")
    return doc["objective"]


def boundary_reasons(sc, est):
    out = []
    for name, i, j in sc.omega_names():
        if i == j and est[name] < 1e-8:
            out.append(f"{name} < 1e-8")
    for k, name in enumerate(sc.iov_effects):
        if est[f"omega_iov[{name},{name}]"] < 1e-8:
            out.append(f"omega_iov[{name}] < 1e-8")
    for p in sc.mapping["parameters"]:
        if p["mantra"] in est and est[p["mantra"]] < 1e-6 * abs(sc.truth_values().get(p["mantra"], 1.0)):
            out.append(f"{p['mantra']} collapsed")
    return out


def one_task(sc, generator, rep, fitter, values, tmp):
    tag = f"{sc.name}.{generator}.{rep}.{fitter}"
    # Each task writes its own copy of the replicate's dataset: the two fitters of one replicate run
    # concurrently, and a shared file let one read the other's half-written copy (a MANTRA fit then
    # failed with "EOF while parsing", counted as a fit error).
    events, data, n_cens = write_dataset(sc, values, tmp, f"{sc.name}.{generator}.{rep}.{fitter}")
    fragment = fit_mantra(sc, events, tmp, tag) if fitter == "mantra" else fit_ferx(sc, data, tmp, tag)
    row = {"scenario": sc.name, "generator": generator, "replicate": rep, "fitter": fitter, "n_censored": n_cens,
           "truth": sc.truth_values(), "start": "perturbed_eta0"}
    if fragment["status"] == "ok":
        fragment["rescored_objective"] = rescore(sc, fragment, events, tmp, tag)
        fragment["boundary"] = boundary_reasons(sc, fragment["estimates"])
    for k in [k for k in fragment if k.startswith("_")]:
        fragment.pop(k)
    row.update(fragment)
    return row


def main():
    names = opt("--scenarios", ",".join(BASE_SCENARIOS)).split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        sc = Scenario(name, SCENARIOS[name])
        rows_path = OUT / f"{name}.rows.jsonl"
        done = set()
        if rows_path.exists():
            done = {(r["generator"], r["replicate"], r["fitter"]) for r in map(json.loads, rows_path.read_text().splitlines())}
        with tempfile.TemporaryDirectory(prefix=f"calib_{name}_") as tmp:
            tmp = Path(tmp)
            t0 = time.time()
            values = {"mantra": generate_mantra(sc, tmp), "ferx": generate_ferx(sc, tmp)}
            print(f"[{name}] simulated {N} replicates per generator in {time.time() - t0:.1f}s", flush=True)
            fitters = ("mantra", "ferx") if sc.cfg.get("ferx", True) else ("mantra",)
            tasks = [(g, k, f) for g in values for k in range(N) for f in fitters if (g, k, f) not in done]
            with open(rows_path, "a", newline="\n") as sink, cf.ThreadPoolExecutor(WORKERS) as pool:
                futures = {pool.submit(one_task, sc, g, k, f, values[g][k], tmp): (g, k, f) for g, k, f in tasks}
                for n, fut in enumerate(cf.as_completed(futures), 1):
                    sink.write(json.dumps(fut.result()) + "\n")
                    sink.flush()
                    if n % 50 == 0 or n == len(tasks):
                        print(f"[{name}] {n}/{len(tasks)} fits ({time.time() - t0:.0f}s)", flush=True)
        # gap to the better fit of the same dataset (nats), computed once every row of the scenario exists
        rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
        best = {}
        for r in rows:
            if r.get("rescored_objective") is not None:
                key = (r["generator"], r["replicate"])
                best[key] = min(best.get(key, float("inf")), r["rescored_objective"])
        for r in rows:
            if r.get("rescored_objective") is not None:
                r["gap_to_best_nats"] = r["rescored_objective"] - best[(r["generator"], r["replicate"])]
                r["worse_mode"] = r["gap_to_best_nats"] > WRONG_MODE_NATS
        rows.sort(key=lambda r: (r["generator"], r["replicate"], r["fitter"]))
        rows_path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
        meta = {"scenario": name, "case": sc.cfg["case"], "method": sc.cfg.get("method", "laplace"),
                "mantra_optimizer": sc.cfg.get("mantra_optimizer", "rtr"), "mantra_flags": sc.cfg.get("mantra_flags", []),
                "ferx_method": sc.cfg.get("ferx_env", {}).get("FERX_METHOD", "laplace") if sc.cfg.get("ferx", True) else None,
                "replicates": N, "seed": SEED, "workers": WORKERS, "fitters": {"mantra": sc.cfg.get("mantra_command", "fit") + (" rtr " + " ".join(sc.cfg.get("mantra_flags", [])) if sc.cfg.get("mantra_command", "fit") == "fit" else ""),
                "ferx": FERX_OPTIMIZER}, "truth_point": "init_eta0", "start_point": "perturbed_eta0", "lloq": sc.cfg.get("lloq"),
                "standard_errors": sc.cfg["se"], "wrong_mode_threshold_nats": WRONG_MODE_NATS, "host": os.uname().machine + " " + os.uname().sysname}
        (OUT / f"{name}.meta.json").write_bytes((json.dumps(meta, indent=1) + "\n").encode())
        print(f"[{name}] done: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
