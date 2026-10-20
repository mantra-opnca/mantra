#!/usr/bin/env python3
"""Efficiency breakdown beyond elapsed fit time, MANTRA vs FeRx (issue #23). Usage: bench_efficiency.py REPO_ROOT [--repeats R]

For the analytic (`warfarin_laplace`), occasion-free nonlinear (`two_cpt_iv`) and ODE (`mm_oral_ode`) cases, at the case's `init_eta0` parameters
(one thread each, ODE tolerance matched at 1e-8 / 1e-10), reports in-process timings that the one-number fit wall hides:

- setup: parse, compile and (MANTRA) event compilation;
- the population objective, once cold and three times warm (MANTRA: conditional modes of every subject plus the Laplace log-determinants in one
  call; FeRx: its cold-start mode solves and, separately, the exact-anchor n = 1 objective given those modes);
- MANTRA's exact implicit-adjoint gradient and its observed Hessian (FeRx exposes neither);
- process wall, CPU time (user + system) and peak resident set size of each whole process doing that objective work (setup, one cold and three warm
  calls), from `/usr/bin/time -l`; the 10 ms resolution of `time` makes the sub-0.1 s analytic rows coarse, the in-process timings are the precise ones;
- simulation throughput: 250 replicates of the design by `mantra simulate --with-variability` and by FeRx's `simulate_with_seed`, as whole-process wall, CPU
  and peak RSS.

Each measurement is repeated and the median reported. Counters a tool does not expose are null with the reason. Writes validation/ferx/reports/efficiency.json.
"""
import json
import os
import re
import statistics
import subprocess
import time
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
args = sys.argv[2:]
sys.argv = [sys.argv[0], str(root)]
import run_ferx_calibration as rc  # noqa: E402

REPEATS = int(args[args.index("--repeats") + 1]) if "--repeats" in args else 5
CASES = ["warfarin_laplace", "two_cpt_iv", "mm_oral_ode"]
TIME = ["/usr/bin/time", "-l"]
ENV = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "FERX_TIMING": "1"}


def timed(cmd, env=ENV):
    # `time -l` prints real/user/sys to 10 ms, which reads 0.00 for a process that runs in a few ms, so the
    # wall time is the parent's own clock around the run (it includes starting `time`, a millisecond or so).
    started = time.perf_counter()
    res = subprocess.run([*TIME, *map(str, cmd)], capture_output=True, text=True, env=env, timeout=1800)
    wall = time.perf_counter() - started
    rss = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
    cpu = re.search(r"([\d.]+)\s+real\s+([\d.]+)\s+user\s+([\d.]+)\s+sys", res.stderr)
    return res, {"wall_seconds": wall if cpu else None, "cpu_seconds": (float(cpu.group(2)) + float(cpu.group(3))) if cpu else None,
                 "peak_rss_bytes": int(rss.group(1)) if rss else None}


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


rows = []
with tempfile.TemporaryDirectory(prefix="ferx_eff_") as tmp:
    tmp = Path(tmp)
    for name in CASES:
        sc = rc.Scenario(name, {"case": name, "se": False})
        ode = sc.mapping.get("tolerance_class", "").startswith("ode")
        tol = ["1e-8", "1e-10"] if ode else []
        # MANTRA
        model = sc.mantra_model(sc.truth, tmp, f"{name}.truth")
        env = {**ENV, **({"MANTRA_ODE_SOLVER": sc.ode_solver, "MANTRA_ODE_RTOL": "1e-8"} if sc.ode_solver else {})}
        runs = []
        for _ in range(REPEATS):
            # Process-level cost of the objective work alone (setup + one cold + three warm objective calls), the same work as FeRx's timing binary;
            # the derivative timings come from a second run that also times the gradient and the observed Hessian.
            _, proc = timed([rc.POINT_BIN, model, sc.case / "mantra/events.json", "zero"], {**env, "FERX_TIMING": "objective"})
            res, _ = timed([rc.POINT_BIN, model, sc.case / "mantra/events.json", "zero"], {**env, "FERX_TIMING": "all"})
            doc = json.loads(res.stdout[res.stdout.find("{"):])
            runs.append({**proc, **doc["timing"]})
        rows.append({"case": name, "tool": "mantra", "measure": "objective", "repeats": REPEATS,
                     "setup_seconds": med(r["setup_seconds"] for r in runs), "objective_cold_seconds": med(r["objective_cold_seconds"] for r in runs),
                     "objective_warm_seconds": med(w for r in runs for w in r["objective_warm_seconds"]),
                     "mode_solve_cold_seconds": None, "mode_solve_warm_seconds": None,
                     "gradient_seconds": med(r["gradient_seconds"] for r in runs), "observed_hessian_seconds": med(r["observed_hessian_seconds"] for r in runs),
                     "process_wall_seconds": med(r["wall_seconds"] for r in runs), "process_cpu_seconds": med(r["cpu_seconds"] for r in runs),
                     "peak_rss_bytes": max(r["peak_rss_bytes"] for r in runs),
                     "null_reasons": {"mode_solve_*": "the conditional-mode solves are inside one public population call; no separate entry point"}})
        # FeRx
        text = rc.dense_omega((sc.case / "ferx/model.ferx").read_text())
        (tmp / f"{name}.ferx").write_bytes(text.encode())
        init = tmp / f"{name}.init.json"
        init.write_bytes(json.dumps(sc.ferx_point(sc.truth)).encode())
        runs = []
        for _ in range(REPEATS):
            res, proc = timed([rc.ferx / "harness/target/release/ferx_timing", tmp / f"{name}.ferx", sc.case / "ferx/data.csv", init, *tol])
            doc = json.loads(res.stdout[res.stdout.find("{"):])
            runs.append({**proc, **doc})
        rows.append({"case": name, "tool": "ferx", "measure": "objective", "repeats": REPEATS,
                     "setup_seconds": med(r["setup_seconds"] for r in runs),
                     "objective_cold_seconds": med(r["mode_solve_cold_seconds"] + r["objective_given_modes_cold_seconds"] for r in runs),
                     "objective_warm_seconds": med(a + b for r in runs for a, b in zip(r["mode_solve_warm_seconds"], r["objective_given_modes_warm_seconds"])),
                     "mode_solve_cold_seconds": med(r["mode_solve_cold_seconds"] for r in runs), "mode_solve_warm_seconds": med(w for r in runs for w in r["mode_solve_warm_seconds"]),
                     "gradient_seconds": None, "observed_hessian_seconds": None,
                     "process_wall_seconds": med(r["wall_seconds"] for r in runs), "process_cpu_seconds": med(r["cpu_seconds"] for r in runs),
                     "peak_rss_bytes": max(r["peak_rss_bytes"] for r in runs),
                     "null_reasons": {"gradient_seconds": "FeRx exposes no public population gradient", "observed_hessian_seconds": "FeRx exposes no public observed Hessian"}})
        # Simulation throughput, 250 replicates of the design.
        sim_runs = []
        for _ in range(REPEATS):
            res, proc = timed([rc.MANTRA, "simulate", model, sc.case / "mantra/events.json", "--replicates", "250", "--seed", "1", "--with-variability", "--threads", "1",
                               "--output", tmp / "sim.json", *(["--generic-ode-solver-value-only", sc.ode_solver] if sc.ode_solver else [])])
            sim_runs.append(proc)
        rows.append({"case": name, "tool": "mantra", "measure": "simulate_250_replicates", "repeats": REPEATS, "process_wall_seconds": med(r["wall_seconds"] for r in sim_runs),
                     "process_cpu_seconds": med(r["cpu_seconds"] for r in sim_runs), "peak_rss_bytes": max(r["peak_rss_bytes"] for r in sim_runs)})
        truth = tmp / f"{name}.truth.json"
        truth.write_bytes(json.dumps(sc.ferx_point(sc.truth)).encode())
        sim_runs = []
        for _ in range(REPEATS):
            res, proc = timed([rc.FERX_SIM, tmp / f"{name}.ferx", sc.case / "ferx/data.csv", truth, "250", "1"])
            sim_runs.append(proc)
        rows.append({"case": name, "tool": "ferx", "measure": "simulate_250_replicates", "repeats": REPEATS, "process_wall_seconds": med(r["wall_seconds"] for r in sim_runs),
                     "process_cpu_seconds": med(r["cpu_seconds"] for r in sim_runs), "peak_rss_bytes": max(r["peak_rss_bytes"] for r in sim_runs)})
        for r in rows[-4:]:
            print(name, r["tool"], r["measure"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k.endswith("seconds") and v is not None}, flush=True)

report = {"schema": "mantra.ferx-efficiency/v1",
          "protocol": {"threads": 1, "repeats": REPEATS, "point": "init_eta0 (natural-scale parameters of the case)", "ode_tolerance": "1e-8 / 1e-10 on both sides",
                       "process_measure": "/usr/bin/time -l (macOS): wall, user + system CPU, maximum resident set size", "host": os.uname().machine + " " + os.uname().sysname,
                       "mantra_objective": "evaluate_population: conditional modes + Laplace log-determinants of every subject in one call",
                       "ferx_objective": "find_ebe (cold start) for every subject, then agq_population_nll n = 1 with the exact anchor, summed"},
          "rows": rows}
(rc.ferx / "reports/efficiency.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
print("wrote reports/efficiency.json")
