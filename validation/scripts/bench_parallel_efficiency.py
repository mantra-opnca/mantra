#!/usr/bin/env python3
"""Parallel-efficiency comparison, MANTRA vs FeRx (issue #23, thread/scaling scope; hand-off from #256). Usage:
    bench_parallel_efficiency.py REPO_ROOT [--cases a,b] [--threads 1,2,4,8,14] [--repeats N] [--timeout S]

Each (arm, thread count) fits one case from the file's initial values, the same way bench_optimizers.py does
(`mantra fit --optimizer O --threads T ...`, FeRx `fit` with `threads = T` through FERX_THREADS), and is timed as a
process wall clock. Repeats are interleaved across arms and thread counts, so slow drift (thermal, background load)
is spread over every arm instead of landing on one. Per row it records the median wall, speedup against the same
arm at one thread, parallel efficiency, and the Karp-Flatt serial fraction implied by that speedup.

Imbalance: the cohort is only 10-20 subjects, so subject-level parallelism has a hard ceiling that is not Amdahl's.
Each subject is fitted alone for one outer iteration (1 thread; MANTRA `rtr --max-iterations 1`, FeRx `FERX_MAXITER=1`;
the subject is replicated 12 times because MANTRA refuses fewer subjects than Omega has free parameters, and the cost is the wall / 12)
and those costs are scheduled onto T workers by longest-processing-time-first: the resulting makespan bounds the speedup
a perfect per-subject work-stealing scheduler could reach on one parallel phase. A one-iteration cost is a proxy for
the whole fit (mode-search effort varies across iterations); it is reported as such.

Invariance: MANTRA's fit document (timing fields removed) is compared across thread counts bit for bit. FeRx's
final objective and parameters are compared as observed; nothing is assumed about them.

Writes validation/ferx/reports/parallel_efficiency.json (on-demand layer, like the optimizer benchmark).
"""
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


repeats = int(opt("--repeats", 3))
only = opt("--cases", "warfarin_ode_laplace,mm_oral_ode").split(",")
threads_list = [int(t) for t in opt("--threads", "1,2,4,8,14").split(",")]
TIMEOUT = int(opt("--timeout", 300))
assert threads_list[0] == 1, "the first thread count must be 1 (the speedup baseline)"
ferx = root / "validation/ferx"
MANTRA = root / "target/release/mantra"
FERX_FIT = ferx / "harness/target/release/ferx_fit"

# Arms mirror bench_optimizers.py: the default rtr, the opt-in policy row of issue #256, the cheapest MANTRA optimizer,
# and FeRx's L-BFGS (the fastest FeRx arm, so the least favourable baseline for MANTRA).
ARMS = [("mantra", "rtr", "rtr", []),
        ("mantra", "rtr@adaptive+predictor", "rtr", ["--rtr-curvature", "adaptive", "--eta-predictor", "accepted-step"]),
        ("mantra", "lbfgs", "lbfgs", []),
        ("ferx", "nlopt_lbfgs", "nlopt_lbfgs", [])]
# Fields of a MANTRA fit document that are measurements, not results. Anything else must be bit-identical across threads.
TIMING = ("wall", "seconds", "elapsed", "duration", "timing")


def env_for(threads, **extra):
    return {**os.environ, "RAYON_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads), **extra}


def strip_timing(x):
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if not any(t in k.lower() for t in TIMING)}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


def dense_omega(text):
    """MANTRA always estimates a full Omega, so FeRx must too (same construction as bench_optimizers.py)."""
    import re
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


def mantra_run(case_dir, template, mapping, events_path, base_opt, flags, threads, tmp, tag, max_iter=300):
    point = json.loads((case_dir / "points.json").read_text())[0]
    model = copy.deepcopy(template)
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    mpath, opath = Path(tmp) / f"{tag}.model.json", Path(tmp) / f"{tag}.fit.json"
    mpath.write_bytes(json.dumps(model).encode())
    cmd = [str(MANTRA), "fit", "--generic-ode-backend", "integrator", str(mpath), str(events_path), "--optimizer", base_opt, "--threads", str(threads),
           "--max-iterations", str(max_iter), "--output", str(opath), "--no-uncertainty", *flags]
    if mapping.get("mantra_ode_solver"):
        cmd += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env_for(threads), timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    if res.returncode != 0 or not opath.exists():
        return {"failed": True, "reason": (res.stderr.strip().splitlines() or ["no output"])[-1][:240], "wall_seconds": wall}
    fit = json.loads(opath.read_text())
    digest = hashlib.sha256(json.dumps(strip_timing(fit), sort_keys=True).encode()).hexdigest()
    return {"failed": False, "wall_seconds": wall, "converged": fit["converged"], "iterations": len(fit["iterations"]),
            "objective": fit["objective"], "digest": digest}


def ferx_run(case_dir, mapping, data_path, base_opt, threads, tmp, max_iter=300):
    model_path = Path(tmp) / f"{case_dir.name}.dense.ferx"
    model_path.write_bytes(dense_omega((case_dir / "ferx/model.ferx").read_text()).encode())
    ode = ["1e-8", "1e-10"] if mapping["tolerance_class"].startswith("ode") else []
    t0 = time.perf_counter()
    try:
        res = subprocess.run([str(FERX_FIT), str(model_path), str(data_path), base_opt, *ode], capture_output=True, text=True,
                             env=env_for(threads, FERX_THREADS=str(threads), FERX_MAXITER=str(max_iter)), timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    k = res.stdout.find("{")
    if res.returncode != 0 or k < 0:
        return {"failed": True, "reason": (res.stderr.strip().splitlines() or ["no JSON"])[-1][:240], "wall_seconds": wall}
    doc = json.loads(res.stdout[k:])
    if "error" in doc:
        return {"failed": True, "reason": str(doc["error"])[:240], "wall_seconds": wall}
    flat = [doc["ofv"], *doc["theta"], *doc["sigma"], *[v for row in doc["omega"] for v in row]]
    return {"failed": False, "wall_seconds": wall, "converged": doc["converged"], "iterations": doc["n_iterations"],
            "objective": doc["ofv"], "n_threads_used": doc.get("n_threads_used"), "values": flat}


def lpt_makespan(weights, workers):
    loads = [0.0] * workers
    for w in sorted(weights, reverse=True):
        loads[loads.index(min(loads))] += w
    return max(loads)


COPIES = 12  # MANTRA refuses a population with fewer subjects than Omega has free parameters (6 for 3 etas), so one subject is replicated


def split_subjects(case_dir, tmp, copies=COPIES):
    """Per-subject files, keyed by subject id in data-file order: the subject replicated `copies` times under new ids (events for
    MANTRA, data for FeRx). The cost of one subject is the one-iteration wall of its file divided by `copies`."""
    events = json.loads((case_dir / "mantra/events.json").read_text())
    lines = (case_dir / "ferx/data.csv").read_text().splitlines()
    ids = list(dict.fromkeys(l.split(",")[0] for l in lines[1:] if l.strip()))
    out = {}
    for sid in ids:
        recs, rows = [], []
        for k in range(copies):
            new = str(int(sid) * 100 + k)
            recs += [{**r, "subject": new} for r in events["records"] if str(r["subject"]) == sid]
            rows += [",".join([new] + l.split(",")[1:]) for l in lines[1:] if l.split(",")[0] == sid]
        ep, dp = Path(tmp) / f"{case_dir.name}.s{sid}.events.json", Path(tmp) / f"{case_dir.name}.s{sid}.data.csv"
        ep.write_bytes(json.dumps({**events, "records": recs}).encode())
        dp.write_bytes(("\n".join([lines[0]] + rows) + "\n").encode())
        out[sid] = (ep, dp)
    return out


rows, invariance, subject_rows = [], [], []
with tempfile.TemporaryDirectory() as tmp:
    for name in only:
        case_dir = ferx / "cases" / name
        mapping = json.loads((case_dir / "mapping.json").read_text())
        template = json.loads((case_dir / "mantra/model.template.json").read_text())
        events_path, data_path = case_dir / "mantra/events.json", case_dir / "ferx/data.csv"
        runs = {(tool, label, t): [] for tool, label, _, _ in ARMS for t in threads_list}
        for rep in range(repeats):
            for tool, label, base_opt, flags in ARMS:
                for t in threads_list:
                    tag = f"{name}.{label}.{t}.{rep}"
                    r = (mantra_run(case_dir, template, mapping, events_path, base_opt, flags, t, tmp, tag) if tool == "mantra"
                         else ferx_run(case_dir, mapping, data_path, base_opt, t, tmp))
                    runs[(tool, label, t)].append(r)
                    print(name, tool, label, f"T={t}", "FAILED " + r["reason"][:80] if r["failed"] else
                          f"conv={r['converged']} it={r['iterations']} wall={r['wall_seconds']:.2f}s", flush=True)

        # Per-subject one-iteration cost (1 thread), the input to the imbalance ceiling.
        subj = split_subjects(case_dir, tmp)
        weights = {}
        for tool, label, base_opt, flags in ARMS:
            if label not in ("rtr", "nlopt_lbfgs"):
                continue
            ws = {}
            for sid, (ep, dp) in subj.items():
                walls = []
                for _ in range(repeats):
                    r = (mantra_run(case_dir, template, mapping, ep, base_opt, flags, 1, tmp, f"{name}.s{sid}.{label}", max_iter=1) if tool == "mantra"
                         else ferx_run(case_dir, mapping, dp, base_opt, 1, tmp, max_iter=1))
                    if r["failed"]:
                        break
                    walls.append(r["wall_seconds"])
                ws[sid] = statistics.median(walls) / COPIES if walls else None
                subject_rows.append({"case": name, "tool": tool, "optimizer": label, "subject": sid, "wall_seconds": ws[sid]})
            weights[tool] = ws
            print(name, tool, "per-subject one-iteration wall (s):", {k: (round(v, 3) if v else v) for k, v in ws.items()}, flush=True)

        for (tool, label, t), rs in runs.items():
            ok = [r for r in rs if not r["failed"]]
            base_ok = [r for r in runs[(tool, label, 1)] if not r["failed"]]
            row = {"case": name, "tool": tool, "optimizer": label, "threads": t, "repeats": len(rs), "failed": not ok}
            if not ok:
                row["reason"] = rs[0]["reason"]
                rows.append(row)
                continue
            wall = statistics.median(r["wall_seconds"] for r in ok)
            row.update(wall_seconds=wall, wall_seconds_all=[r["wall_seconds"] for r in ok], converged=all(r["converged"] for r in ok),
                       iterations=ok[0]["iterations"], objective=ok[0]["objective"])
            if base_ok:
                w1 = statistics.median(r["wall_seconds"] for r in base_ok)
                s = w1 / wall
                row.update(speedup=s, efficiency=s / t)
                row["karp_flatt_serial_fraction"] = (1 / s - 1 / t) / (1 - 1 / t) if t > 1 else None
            vals = [v for v in weights.get(tool, {}).values() if v]  # per-tool costs: rtr for MANTRA arms, nlopt_lbfgs for FeRx
            if vals and len(vals) == len(subj):
                row["lpt_speedup_ceiling"] = sum(vals) / lpt_makespan(vals, t)
                row["heaviest_subject_share"] = max(vals) / sum(vals)
            rows.append(row)

        for tool, label, _, _ in ARMS:
            cell = {t: [r for r in runs[(tool, label, t)] if not r["failed"]] for t in threads_list}
            if not all(cell.values()):
                invariance.append({"case": name, "tool": tool, "optimizer": label, "threads": threads_list, "comparable": False})
                continue
            if tool == "mantra":
                digests = {t: sorted({r["digest"] for r in rs}) for t, rs in cell.items()}
                every = {d for ds in digests.values() for d in ds}
                invariance.append({"case": name, "tool": tool, "optimizer": label, "threads": threads_list, "comparable": True,
                                   "bitwise_identical": len(every) == 1, "distinct_fit_documents": len(every)})
            else:
                ref = cell[1][0]["values"]
                worst = max((abs(a - b) for rs in cell.values() for r in rs for a, b in zip(ref, r["values"])), default=0.0)
                same = all(r["values"] == ref for rs in cell.values() for r in rs)
                invariance.append({"case": name, "tool": tool, "optimizer": label, "threads": threads_list, "comparable": True,
                                   "bitwise_identical": same, "max_abs_difference": worst,
                                   "iterations_by_threads": {t: sorted({r["iterations"] for r in rs}) for t, rs in cell.items()}})
        (ferx / "reports/parallel_efficiency.json").write_bytes((json.dumps({
            "schema": "mantra.ferx-parallel-efficiency/v1",
            "protocol": {"threads": threads_list, "repeats": repeats, "timeout_seconds": TIMEOUT, "cases": only,
                         "wall_time": "process wall clock (MANTRA includes startup, evaluation and report writing; FeRx raw), median of interleaved repeats",
                         "imbalance": "per-subject one-iteration fit at 1 thread (MANTRA rtr, FeRx nlopt_lbfgs), scheduled longest-processing-time-first onto T workers; the ceiling is sum(cost)/makespan",
                         "karp_flatt": "serial fraction implied by the observed speedup: (1/S - 1/T) / (1 - 1/T)",
                         "host": os.uname().machine + " " + os.uname().sysname + f", {os.cpu_count()} logical cores",
                         "subjects": {n: len(split_subjects(ferx / 'cases' / n, tmp)) for n in only}},
            "rows": rows, "invariance": invariance, "per_subject": subject_rows}, indent=1) + "\n").encode())
print("wrote reports/parallel_efficiency.json", len(rows), "rows")
