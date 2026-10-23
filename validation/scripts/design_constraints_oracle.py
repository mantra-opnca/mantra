#!/usr/bin/env python3
"""Independent oracle for the design space's constraints (issue #49).

The D-criterion on the first-order Fisher-Rao information of the oral combined-error model
(`design_criteria_oracle.py`'s information, sympy-exact), one template subject at group size 24,
optimized under each scenario's constraints with no code shared with mantra:

* windows and minimum spacing: scipy SLSQP over the plain times with the windows as *closed* bounds
  and the spacing as linear inequalities (mantra's windows are open, so where the oracle's optimum is
  on a window edge mantra's is a supremum approached from inside);
* a fixed sample: held in the information, not optimized;
* an optional sample under a budget, a sample count limit and a disjoint pair of windows: every
  admissible discrete choice enumerated, each optimized, the best kept;
* a clinical grid: every ordered selection of grid times enumerated exhaustively.

Writes `validation/design_constraints/reports/oracle.json`.
"""
import itertools
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_criteria_oracle as crit  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_constraints/reports"
OUT.mkdir(parents=True, exist_ok=True)
D_FULL = {"chart": "operator", "treatment": "full", "interest": None, "base": "d"}
SCENARIOS = json.loads((HERE / "design_constraints_scenarios.json").read_text())


def value(times, fast=True):
    F, _ = crit.information(sorted(times), fast=fast)
    eig = np.linalg.eigvalsh(0.5 * (F + F.T))
    if eig[0] <= 1e-10 * eig[-1]:
        return -np.inf
    return crit.criterion(D_FULL, F, [])[0]


def optimize(samples, spacing, fixed_times, seeds=6):
    """SLSQP over the movable samples' times: closed windows, ordered with `spacing`."""
    movable = [s for s in samples if s["role"] != "fixed"]
    bounds = [tuple(s["window"]) for s in movable]
    order = sorted(range(len(samples)), key=lambda i: samples[i]["time"])
    index = {id(s): k for k, s in enumerate(movable)}

    def all_times(x):
        times = []
        for s in samples:
            times.append(s["time"] if s["role"] == "fixed" else x[index[id(s)]])
        return times

    cons = []
    for a, b in zip(order, order[1:]):
        sa, sb = samples[a], samples[b]
        if sa["role"] == "fixed" and sb["role"] == "fixed":
            continue
        cons.append({"type": "ineq", "fun": (lambda x, a=a, b=b: all_times(x)[b] - all_times(x)[a] - spacing)})
    rng = np.random.default_rng(11)
    best = None
    for k in range(seeds):
        # The declared (baseline) times, then sorted random times clipped to each window.
        if k == 0:
            x0 = np.array([s["time"] for s in movable])
        else:
            draw = np.sort(rng.uniform(0.0, 24.0, len(movable)))
            x0 = np.array([min(max(t, lo + 1e-3), hi - 1e-3) for t, (lo, hi) in zip(draw, bounds)])
        def objective(x):
            times = all_times(x)
            order_now = np.argsort(times)
            F, dFs = crit.information([times[i] for i in order_now], fast=True)
            eig = np.linalg.eigvalsh(0.5 * (F + F.T))
            if eig[0] <= 1e-10 * eig[-1]:
                return 1e6, np.zeros(len(x))
            v, g_sorted = crit.criterion(D_FULL, F, dFs)
            g = np.zeros(len(times))
            for rank, i in enumerate(order_now):
                g[i] = g_sorted[rank]
            return -v, -np.array([g[samples.index(next(s for s in samples if id(s) == key))] for key in index])

        result = minimize(objective, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                          options={"ftol": 1e-15, "maxiter": 500})
        ok = all(c["fun"](result.x) >= -1e-9 for c in cons)
        if ok and (best is None or -result.fun > best[0]):
            best = (-result.fun, all_times(result.x))
    v, times = best
    return {"value": float(value(times, fast=False)), "times": [float(t) for t in times]}


def scenario(spec):
    samples = spec["samples"]
    h = spec["horizon"]
    spacing = spec.get("min_spacing", 0.0)
    for s in samples:
        s.setdefault("role", "movable")
        ws = s.get("windows") or [h]
        s["_windows"] = [[max(w[0], h[0]), min(w[1], h[1])] for w in ws]
    optional = [i for i, s in enumerate(samples) if s["role"] == "optional"]
    best = None
    choices = []
    for take in itertools.product([True, False], repeat=len(optional)):
        kept = [s for i, s in enumerate(samples) if i not in optional or take[optional.index(i)]]
        count = len(kept)
        limits = spec.get("sample_count")
        if limits and not (limits["min"] <= count <= limits["max"]):
            continue
        cost = spec.get("size", 24) * (spec.get("subject_cost", 0.0) + sum(s.get("cost", 0.0) for s in kept))
        if spec.get("budget") is not None and cost > spec["budget"]:
            choices.append({"taken": [s["id"] for s in kept], "cost": cost, "admissible": False})
            continue
        for window_choice in itertools.product(*[range(len(s["_windows"])) for s in kept]):
            chosen = []
            for s, w in zip(kept, window_choice):
                c = dict(s)
                c["window"] = s["_windows"][w]
                chosen.append(c)
            try:
                result = optimize(chosen, spacing, None)
            except (TypeError, ValueError):
                continue
            result["taken"] = [s["id"] for s in kept]
            result["windows"] = list(window_choice)
            result["cost"] = cost
            choices.append({**result, "admissible": True})
            if best is None or result["value"] > best["value"]:
                best = result
    return {"best": best, "choices": choices}


def grid_scenario(spec):
    grid = spec["grid"]
    best = None
    count = 0
    for times in itertools.combinations(grid, len(spec["samples"])):
        count += 1
        v = value(list(times))
        if np.isfinite(v) and (best is None or v > best[0]):
            best = (v, list(times))
    return {"best": {"value": float(value(best[1], fast=False)), "times": best[1]}, "combinations": count}


def main():
    out = {}
    for name, spec in SCENARIOS.items():
        out[name] = grid_scenario(spec) if "grid" in spec else scenario(spec)
    (OUT / "oracle.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print("wrote", OUT / "oracle.json")


if __name__ == "__main__":
    main()
