#!/usr/bin/env python3
"""Tier 7 scaling, MANTRA vs FeRx (issue #23). Usage:
    bench_ferx_scaling.py REPO_ROOT [--axes subjects,observations,doses,threads] [--repeats R] [--timeout S]

One seed case (`warfarin_laplace`: one-compartment oral, three etas, proportional error) is expanded along four axes. Each
configuration is a matched pair of inputs (the FeRx `data.csv` and the MANTRA `events.json`, identical doses, times and
simulated values): values are drawn once by `mantra simulate --with-variability` at the case's truth, so both tools fit the
same dataset and no generator effect enters (this is a cost study; recovery is the calibration study).

Axes (single-thread unless the axis is `threads`):
- `subjects`      N = 10, 30, 100, 300, 1000 (10 observations each, one dose);
- `observations`  n_obs = 5, 10, 20, 40, 80 per subject (N = 50, one dose);
- `doses`         dose records per subject = 1, 4, 16, 64, 256 at II = 12 h, explicit on both sides (N = 50, 10 observations
                  in the last interval); event density is the cost of the dose events, so FeRx gets explicit rows too, not ADDL;
- `threads`       N = 300, threads = 1, 2, 4, 8, 14, with the speed-up, parallel efficiency, and a bitwise invariance check
                  (MANTRA's fit document with timing keys stripped, hashed; FeRx's parameters compared exactly).

Arms: MANTRA `rtr` (`--no-uncertainty`) and FeRx `nlopt_lbfgs` (`method = laplace, n_agq = 1`, dense Omega), both from the
case's `perturbed_eta0` start. Recorded per run: process wall (median of repeats for runs under 20 s), peak resident set size
of the process from `/usr/bin/time -l` (macOS, bytes; null with a reason where the tool is not available), the tool's own
convergence flag and iteration count, and the final objective re-scored by MANTRA's exact one-node Laplace on that dataset
(gap to the better arm in nats). Failures, timeouts and non-convergence are rows. Only configurations where both tools converge
to within 0.1 nats enter the headline comparison; the rest stay listed. Axes not run against FeRx: states, etas and endpoints
(no matched FeRx generator exists; `validation/optimizer_scaling` and `crates/mantra-fit/examples/support/synthetic_generic_ode.rs`
cover them on the MANTRA side only). Writes validation/ferx/reports/scaling.json.
"""
import copy
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import run_ferx_calibration as rc  # noqa: E402  (case loading, dense Omega, re-scoring)

args = sys.argv[2:]


def opt(name, default, cast=str):
    return cast(args[args.index(name) + 1]) if name in args else default


AXES = opt("--axes", "subjects,observations,doses,threads").split(",")
REPEATS = opt("--repeats", 3, int)
TIMEOUT = opt("--timeout", 1800, int)
SEED = 20261004
TIME = ["/usr/bin/time", "-l"]
TIMING = ("wall", "seconds", "elapsed", "duration", "timing")
GAP_NATS = 0.1
II = 12.0


def strip_timing(x):
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if not any(t in k.lower() for t in TIMING)}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


def design(n_subjects, n_obs, n_doses):
    """(events records, csv rows, observation indices): `n_doses` explicit doses at II h, `n_obs` observations after the last."""
    if n_doses == 1:
        times = [round(0.5 * (120 / 0.5) ** (i / (n_obs - 1)), 4) for i in range(n_obs)]
    else:
        last = (n_doses - 1) * II
        times = [round(last + 0.5 + (II - 0.5) * i / (n_obs - 1), 4) for i in range(n_obs)]
    records, rows, obs_rows = [], [], []
    for s in range(1, n_subjects + 1):
        for d in range(n_doses):
            records.append({"subject": str(s), "time": d * II, "order": 0, "source_row": len(rows), "kind": "dose",
                            "administration": "extravascular", "amount": 100.0})
            rows.append([str(s), repr(d * II), ".", "1", "100", "1", "0", "1"])
        for t in times:
            records.append({"subject": str(s), "time": t, "order": None, "source_row": len(rows), "kind": "observation", "value": 1.0})
            rows.append([str(s), repr(t), ".", "0", ".", "1", "0", "0"])
            obs_rows.append(len(rows) - 1)
    return records, rows, obs_rows


def build(sc, n_subjects, n_obs, n_doses, tmp, tag):
    """Write the matched events/data for one configuration, with values simulated once at the truth."""
    records, rows, obs_rows = design(n_subjects, n_obs, n_doses)
    events = Path(tmp) / f"{tag}.events.json"
    events.write_bytes(json.dumps({"schema_version": sc.events["schema_version"], "records": records}).encode())
    model = sc.mantra_model(sc.truth, tmp, f"{tag}.truth")
    sim = Path(tmp) / f"{tag}.sim.json"
    res, _, why = rc.run([str(rc.MANTRA), "simulate", str(model), str(events), "--seed", str(SEED), "--with-variability", "--threads", "1", "--output", str(sim)],
                         rc.ONE_THREAD, timeout=3600)
    if why or res.returncode != 0:
        raise SystemExit(f"simulate failed for {tag}: {why or res.stderr[-300:]}")
    values = {r["source_row"]: r["simulated_observation"] for r in json.loads(sim.read_text())["records"]}
    for r in records:
        if r["kind"] == "observation":
            r["value"] = values[r["source_row"]]
    events.write_bytes(json.dumps({"schema_version": sc.events["schema_version"], "records": records}).encode())
    for k in obs_rows:
        rows[k][2] = repr(values[k])
    data = Path(tmp) / f"{tag}.data.csv"
    data.write_bytes(("\n".join([",".join(sc.csv[0])] + [",".join(r) for r in rows]) + "\n").encode())
    return events, data


def timed(cmd, env):
    """Run under `/usr/bin/time -l`; returns (result, wall, peak_rss_bytes or None, reason)."""
    t0 = time.perf_counter()
    try:
        res = subprocess.run([*TIME, *cmd], capture_output=True, text=True, env=env, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, None, f"timeout after {TIMEOUT}s"
    wall = time.perf_counter() - t0
    m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
    return res, wall, (int(m.group(1)) if m else None), None


def run_mantra(sc, events, threads, tmp, tag):
    model = sc.mantra_model(sc.start, tmp, tag)
    out = Path(tmp) / f"{tag}.fit.json"
    cmd = [str(rc.MANTRA), "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", "rtr", "--threads", str(threads), "--max-iterations", "300",
           "--no-uncertainty", "--output", str(out)]
    env = {**os.environ, "RAYON_NUM_THREADS": str(threads), "OMP_NUM_THREADS": "1"}
    res, wall, rss, why = timed(cmd, env)
    base = {"tool": "mantra", "optimizer": "rtr", "threads": threads, "wall_seconds": wall, "peak_rss_bytes": rss}
    if why or res.returncode != 0 or not out.exists():
        return {**base, "failed": True, "reason": why or (res.stderr.strip().splitlines() or ["no output"])[-1][:240]}
    fit = json.loads(out.read_text())
    frag = {"status": "ok", "_params": {p["id"]: p["value"] for p in fit["model"]["parameters"]}, "_omega": fit["model"]["random_effects"][0]["covariance"],
            "_omega_iov": None}
    return {**base, "failed": False, "converged": bool(fit["converged"]), "iterations": len(fit["iterations"]), "own_objective": fit["objective"],
            "digest": hashlib.sha256(json.dumps(strip_timing(fit), sort_keys=True).encode()).hexdigest(), "_frag": frag}


def run_ferx(sc, data, threads, tmp, tag):
    model = Path(tmp) / f"{tag}.ferx"
    model.write_bytes(rc.dense_omega((sc.case / "ferx/model.ferx").read_text()).encode())
    init = Path(tmp) / f"{tag}.init.json"
    init.write_bytes(json.dumps(sc.ferx_point(sc.start)).encode())
    env = {**os.environ, "RAYON_NUM_THREADS": str(threads), "OMP_NUM_THREADS": "1", "FERX_THREADS": str(threads), "FERX_INIT": str(init), "FERX_KEEP_FIT_OPTIONS": "1"}
    res, wall, rss, why = timed([str(rc.FERX_FIT), str(model), str(data), rc.FERX_OPTIMIZER], env)
    base = {"tool": "ferx", "optimizer": rc.FERX_OPTIMIZER, "threads": threads, "wall_seconds": wall, "peak_rss_bytes": rss}
    k = res.stdout.find("{") if res else -1
    if why or res.returncode != 0 or k < 0:
        return {**base, "failed": True, "reason": why or (res.stderr.strip().splitlines() or ["no JSON"])[-1][:240]}
    doc = json.loads(res.stdout[k:])
    if "error" in doc:
        return {**base, "failed": True, "reason": str(doc["error"])[:240]}
    params = {p["mantra"]: (doc["theta"][p["ferx"]["theta"]] if "theta" in p["ferx"] else doc["sigma"][p["ferx"]["sigma"]]) for p in sc.mapping["parameters"]}
    return {**base, "failed": False, "converged": bool(doc["converged"]), "iterations": doc["n_iterations"], "own_objective": doc["ofv"],
            "digest": hashlib.sha256(json.dumps({"theta": doc["theta"], "sigma": doc["sigma"], "omega": doc["omega"], "ofv": doc["ofv"]}).encode()).hexdigest(),
            "_frag": {"status": "ok", "_params": params, "_omega": doc["omega"], "_omega_iov": None}}


def measure(sc, tool, events, data, threads, tmp, tag):
    """Median wall of up to REPEATS runs (a run over 20 s is timed once), peak RSS of the median run, then re-score."""
    runs = []
    for i in range(REPEATS):
        runs.append(run_mantra(sc, events, threads, tmp, f"{tag}.{i}") if tool == "mantra" else run_ferx(sc, data, threads, tmp, f"{tag}.{i}"))
        if runs[-1]["failed"] or runs[-1]["wall_seconds"] > 20.0:
            break
    row = dict(runs[0])
    if not row["failed"]:
        walls = [r["wall_seconds"] for r in runs]
        row["wall_seconds"], row["wall_seconds_all"] = statistics.median(walls), walls
        row["peak_rss_bytes"] = max((r["peak_rss_bytes"] for r in runs if r["peak_rss_bytes"] is not None), default=None)
        row["digests_identical_across_repeats"] = len({r["digest"] for r in runs}) == 1
        row["rescored_objective"] = rc.rescore(sc, row.pop("_frag"), events, tmp, f"{tag}.rescore")
        row.pop("digest")
        row["digest"] = runs[0]["digest"]
    else:
        row.pop("_frag", None)
    if row.get("peak_rss_bytes") is None and not row["failed"]:
        row["peak_rss_reason"] = "/usr/bin/time -l reported no maximum resident set size"
    row["repeats"] = len(runs)
    return row


def main():
    sc = rc.Scenario("warfarin_laplace", {"case": "warfarin_laplace", "se": False})
    configs = []
    if "subjects" in AXES:
        configs += [("subjects", {"n_subjects": n, "n_obs": 10, "n_doses": 1}, 1) for n in (10, 30, 100, 300, 1000)]
    if "observations" in AXES:
        configs += [("observations", {"n_subjects": 50, "n_obs": n, "n_doses": 1}, 1) for n in (5, 10, 20, 40, 80)]
    if "doses" in AXES:
        configs += [("doses", {"n_subjects": 50, "n_obs": 10, "n_doses": n}, 1) for n in (1, 4, 16, 64, 256)]
    if "threads" in AXES:
        configs += [("threads", {"n_subjects": 300, "n_obs": 10, "n_doses": 1}, t) for t in (1, 2, 4, 8, 14)]
    rows = []
    with tempfile.TemporaryDirectory(prefix="ferx_scaling_") as tmp:
        built = {}
        for axis, cfg, threads in configs:
            key = tuple(sorted(cfg.items()))
            if key not in built:
                built[key] = build(sc, cfg["n_subjects"], cfg["n_obs"], cfg["n_doses"], tmp, f"cfg{len(built)}")
            events, data = built[key]
            cell = []
            for tool in ("mantra", "ferx"):  # interleaved across configurations; both single-process, one after the other
                row = measure(sc, tool, events, data, threads, tmp, f"{axis}.{cfg['n_subjects']}.{cfg['n_obs']}.{cfg['n_doses']}.{threads}.{tool}")
                row.update(axis=axis, **cfg)
                cell.append(row)
            ok = [r for r in cell if not r["failed"] and r.get("rescored_objective") is not None]
            best = min((r["rescored_objective"] for r in ok), default=None)
            for r in cell:
                r["gap_to_best_nats"] = (r["rescored_objective"] - best) if (best is not None and r.get("rescored_objective") is not None) else None
            for r in cell:  # second pass: the headline rule reads both arms' gaps
                r["headline"] = bool(len(ok) == 2 and all(x["converged"] and x["gap_to_best_nats"] is not None and x["gap_to_best_nats"] <= GAP_NATS for x in cell if not x["failed"]))
                print(axis, cfg, f"t={threads}", r["tool"], "FAILED " + r["reason"][:60] if r["failed"] else
                      f"conv={r['converged']} it={r['iterations']} wall={r['wall_seconds']:.2f}s rss={(r['peak_rss_bytes'] or 0) / 1e6:.0f}MB gap={r['gap_to_best_nats']}", flush=True)
            rows += cell
    # speed-up and efficiency on the thread axis, and invariance
    for tool in ("mantra", "ferx"):
        t = {r["threads"]: r for r in rows if r["axis"] == "threads" and r["tool"] == tool and not r["failed"]}
        if 1 in t:
            for th, r in t.items():
                r["speedup"] = t[1]["wall_seconds"] / r["wall_seconds"]
                r["efficiency"] = r["speedup"] / th
                r["bitwise_identical_to_1_thread"] = r["digest"] == t[1]["digest"]
    report = {"schema": "mantra.ferx-scaling/v1",
              "protocol": {"seed_case": "warfarin_laplace", "values": "one mantra simulate draw at the case truth, shared by both tools", "start": "perturbed_eta0",
                           "repeats": REPEATS, "timeout_seconds": TIMEOUT, "headline_rule": f"both converged and within {GAP_NATS} nats on MANTRA's re-scored objective",
                           "peak_rss": "ru_maxrss of the process via /usr/bin/time -l (bytes, macOS)", "interval_hours": II,
                           "not_run_against_ferx": ["states", "etas", "endpoints"], "host": os.uname().machine + " " + os.uname().sysname,
                           "cpu_count": os.cpu_count()},
              "rows": rows}
    (rc.ferx / "reports/scaling.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print("wrote validation/ferx/reports/scaling.json")


if __name__ == "__main__":
    main()
