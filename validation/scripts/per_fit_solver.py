#!/usr/bin/env python3
"""One ODE solver chosen per fit, against today's declared default (issue #476, slice 2).

    uv run python3 validation/scripts/per_fit_solver.py --mode smoke|full [ROOT] [--redraw] [--only NAME ...]

The go rule, its limits, the models and the optimizers are read from
`validation/ode_solver_cost/per_fit_go_rule.json`, committed before anything was measured. Every
model is run under each optimizer twice, `today` (the defaults, the solver declared) and `per_fit`
(the same flags with `--ode-solver per_fit`), the two alternating on one thread, stiff models
first, every run under the rule's time limit; a run that errs or runs out of time is a row with its
message, never dropped. `per_fit` is run again at each other thread count and its result compared
as a whole. Each fit's estimates are evaluated afresh at rtol 1e-11 and atol 1e-13 on `bdf`.

The inputs are built here, deterministically: the FeRx case `mm_oral_ode` and
`warfarin_ode_laplace` and the stiff fixtures of issue #270 as committed, and data simulated by
`mantra simulate` under a fixed seed for the rest (`MODELS`).

Smoke: one repeat, `lbfgs` alone, 2 threads for the thread check, no tight evaluation left out.
Writes `reports/per_fit_solver[_smoke].json` and `assets/per_fit_solver[-smoke].{png,svg}`; the
page is `render_per_fit_solver.py`'s.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capped_run  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
from ode_solver_cost import start_model, strip_lanes  # noqa: E402

LAYER = "validation/ode_solver_cost"
STEM = "per_fit_solver"
FIXTURES = "validation/execution/fixtures"
SEED = 20261227
QUICK_SECONDS = 3.0
# One fit runs at a time.
LIMIT_GIB = 8
# mg/L. Without it the slow tails hold values down to 1e-12 under a proportional error alone, where the
# solvers' absolute tolerance decides a record's weight (`amendments` of the rule).
QUANTIFIABLE = 0.01
REPEATS = {"smoke": (1, 1), "full": (5, 3)}
TIGHT = ["--generic-ode-rtol", "1e-11", "--generic-ode-atol", "1e-13", "--generic-ode-step-budget", "500000",
         *[flag for order in ("value-only", "first-order", "second-order", "higher-order")
           for flag in (f"--generic-ode-solver-{order}", "bdf")]]
ARMS = {"today": ["--ode-solver", "declared"], "per_fit": ["--ode-solver", "per_fit"]}


def values(model, **changes):
    """`model` with the named parameters set: a number, or a factor given as a string `x4`."""
    model = copy.deepcopy(model)
    parameters = {p["id"]: p for p in model["scientific_model"]["parameters"]}
    for name, change in changes.items():
        parameters[name]["value"] = (parameters[name]["value"] * float(change[1:])
                                     if isinstance(change, str) else change)
    return model


def mm_stiff_model():
    """Issue #149's `mm_stiff` (`conditional_mode_hessian_spike.rs`) as a package, with a residual
    SD of 0.1 in place of 1 so that a population informs KM."""
    parameter = lambda name, value, unit, role: {"id": name, "value": value, "unit": {"symbol": unit},
                                                 "domain": "positive", "role": role}
    individual = lambda name: {"op": "individual", "id": name}
    state = {"op": "state", "id": "Central"}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mm_stiff",
            "parameters": [parameter("VMAX", 50.0, "ng/h", "structural"),
                           parameter("KM", 0.5, "ng/mL", "structural"),
                           parameter("SIGMA_ADD", 0.1, "ng/mL", "residual")],
            "random_effects": [{"id": "OMEGA", "effects": ["ETA_VMAX"], "covariance": [[0.04]]}],
            "individual_parameters": [
                {"id": "VMAX_i", "unit": {"symbol": "ng/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "VMAX"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VMAX"}}]}},
                {"id": "KM_i", "unit": {"symbol": "ng/mL"}, "expression": {"op": "fixed", "id": "KM"}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                            "derivatives": [{"op": "negate", "arg": {
                                "op": "divide",
                                "numerator": {"op": "multiply", "args": [individual("VMAX_i"), state]},
                                "denominator": {"op": "add", "args": [individual("KM_i"), state]}}}],
                            "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}}


def design(subjects, doses, dose_times, sample_times, endpoint=None):
    records = []
    for k in range(subjects):
        rows = [("dose", t) for t in dose_times] + [("observation", t) for t in sample_times]
        rows.sort(key=lambda row: (row[1], row[0]))
        for index, (kind, at) in enumerate(rows):
            record = {"subject": f"s{k:02d}", "time": at, "order": None, "source_row": index, "kind": kind}
            if kind == "dose":
                record |= {"administration": "iv", "amount": doses[k % len(doses)]}
            else:
                record |= {"value": 1.0} | ({"endpoint": endpoint} if endpoint else {})
            records.append(record)
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


def write(path, document):
    path.write_bytes(json.dumps(document).encode())
    return path


def simulated(binary, truth, planned, out, name, quantifiable=None):
    """`planned` with one data set of `truth` in place of its placeholder observations. A value below
    `quantifiable`, where one is given, is left out as an assay would leave it."""
    model, events, drawn = (out / f"{name}.{part}.json" for part in ("truth", "planned", "drawn"))
    write(model, truth), write(events, planned)
    subprocess.run([str(binary), "simulate", str(model), str(events), "--with-variability", "--seed", str(SEED),
                    "--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12", "--output", str(drawn)],
                   check=True, capture_output=True)
    value = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(drawn.read_text())["records"]}
    planned = copy.deepcopy(planned)
    for record in planned["records"]:
        if record["kind"] == "observation":
            record["value"] = value[(record["subject"], record["source_row"])]
    if quantifiable is not None:
        planned["records"] = [r for r in planned["records"]
                              if r["kind"] != "observation" or r["value"] >= quantifiable]
    return write(out / f"{name}.events.json", planned)


def inputs(root, binary, out):
    """Each model's package at its start, its events and any extra flags."""
    read = lambda path: json.loads((root / path).read_text())
    mm = json.loads(start_model(root, "mm_oral_ode", out).read_text())
    mm_events = root / "validation/ferx/cases/mm_oral_ode/mantra/events.json"
    binding = read(f"{FIXTURES}/stiff_binding.model.json")
    fast = read(f"{FIXTURES}/stiff_binding_64x.model.json")
    events_64 = root / FIXTURES / "stiff_binding_64x.events.json"
    models = {
        "stiff_binding_64x": (fast, events_64),
        "stiff_binding": (binding, root / FIXTURES / "stiff_binding.events.json"),
        "stiff_binding_poor_start": (read(f"{FIXTURES}/stiff_binding_start.model.json"),
                                     root / FIXTURES / "stiff_binding.events.json"),
        "easy_start_stiff_optimum": (values(fast, KON="x0.0015625", KOFF="x0.0015625"), events_64),
        "mm_oral_ode": (mm, mm_events),
        "mm_oral_poor_start": (values(mm, TVVMAX="x0.3", TVKM="x3", TVV="x3", TVKA="x0.25"), mm_events),
    }
    stiff = mm_stiff_model()
    times = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]
    models["mm_stiff"] = (stiff, simulated(binary, stiff, design(24, [50.0, 100.0, 200.0], [0.0], times), out,
                                           "mm_stiff"))
    # The binding fixture's own design, its dynamics slowed until nothing in them is fast.
    slow = values(binding, KON="x0.002", KOFF="x0.05")
    planned = read(f"{FIXTURES}/stiff_binding.events.json")
    models["stiff_start_easy_optimum"] = (values(slow, KON="x500", KOFF="x20"),
                                          simulated(binary, slow, planned, out, "slow_binding"))
    daily = [24.0 * day for day in range(28)]
    around = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.0]
    models["mm_oral_many_doses"] = (
        values(mm, TVVMAX="x1.2", TVV="x0.85"),
        simulated(binary, mm, design(24, [100.0, 200.0, 300.0], daily,
                                     [24.0 * day + t for day in (0, 13, 27) for t in around], "DV"),
                  out, "mm_oral_many_doses", QUANTIFIABLE))
    # Twelve weeks after one dose there is something left to measure only where elimination is slow.
    lasting = values(mm, TVVMAX=0.03)
    models["mm_oral_long_follow_up"] = (
        values(lasting, TVVMAX="x1.2", TVV="x0.85"),
        simulated(binary, lasting, design(24, [100.0, 200.0, 300.0], [0.0],
                                          [1.0, 4.0, 12.0, 24.0, 72.0, 168.0, 336.0, 672.0, 1008.0, 1512.0, 2016.0],
                                          "DV"), out, "mm_oral_long_follow_up", QUANTIFIABLE))
    built = {name: (write(out / f"{name}.model.json", model), events, []) for name, (model, events) in models.items()}
    built["warfarin_ode"] = (start_model(root, "warfarin_ode_laplace", out),
                             root / "validation/ferx/cases/warfarin_ode_laplace/mantra/events.json",
                             ["--generic-ode-backend", "integrator"])
    return built


def run(command, root, threads, limit):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    start = time.perf_counter()
    try:
        done, _ = capped_run.run(command, cwd=root, env=env, limit=limit, gib=LIMIT_GIB)
    except subprocess.TimeoutExpired:
        return {"failed": f"no result in {limit} s", "wall_seconds": float(limit)}
    except capped_run.OverMemory as stopped:
        return {"failed": str(stopped), "wall_seconds": time.perf_counter() - start}
    wall = time.perf_counter() - start
    if done.returncode != 0:
        return {"failed": (done.stderr.strip().splitlines() or ["no output"])[-1][:300], "wall_seconds": wall}
    return {"wall_seconds": wall}


def fit(binary, root, case, optimizer, arm, out, rule, threads=1):
    model, events, extra = case
    output = out / f"fit.{arm}.json"
    output.unlink(missing_ok=True)
    row = run([str(binary), "fit", str(model), str(events), "--optimizer", optimizer, *ARMS[arm], *extra,
               "--threads", str(threads), "--max-iterations", str(rule["max_iterations"]), "--no-uncertainty",
               "--output", str(output)], root, threads, rule["time_limit_seconds"])
    if "failed" in row:
        return row, None
    result = json.loads(output.read_bytes())
    row |= {"iterations": len(result["iterations"]), "converged": result["converged"],
            "objective": result["objective"], "choice": result.get("ode_solver"),
            "execution": result.get("execution"),
            "result_sha256": hashlib.sha256(json.dumps(strip_lanes(result), sort_keys=True).encode()).hexdigest()}
    return row, result


def tight_objective(binary, root, case, result, out, rule):
    """The objective at a fit's estimates on the tight solver, or why there is none."""
    model, events, extra = case
    package = json.loads(model.read_text())
    package["scientific_model"] = result["model"]
    path, output = write(out / "estimates.model.json", package), out / "tight.json"
    output.unlink(missing_ok=True)
    row = run([str(binary), "evaluate-population", str(path), str(events), *TIGHT, *extra, "--output", str(output)],
              root, 8, rule["time_limit_seconds"])
    if "failed" in row:
        return {"failed": row["failed"]}
    return {"objective": json.loads(output.read_text())["objective"]}


def measure(root, binary, case, optimizer, out, rule, mode):
    quick, slow = REPEATS[mode]
    rows, results = {arm: [] for arm in ARMS}, {}
    while True:
        # The arm that goes first alternates.
        order = list(ARMS) if len(rows["today"]) % 2 == 0 else list(ARMS)[::-1]
        for arm in order:
            row, result = fit(binary, root, case, optimizer, arm, out, rule)
            rows[arm].append(row)
            results.setdefault(arm, result)
        longest = max(rows[arm][0]["wall_seconds"] for arm in ARMS)
        if len(rows["today"]) >= (quick if longest < QUICK_SECONDS else slow):
            break
    entry = {}
    for arm, runs in rows.items():
        first = runs[0]
        if any(r.get("result_sha256") != first.get("result_sha256") for r in runs):
            raise SystemExit(f"{arm} {optimizer}: repeats gave different results")
        entry[arm] = first | {"wall_seconds": statistics.median(r["wall_seconds"] for r in runs),
                              "walls": [r["wall_seconds"] for r in runs]}
        if results[arm]:
            entry[arm]["tight"] = tight_objective(binary, root, case, results[arm], out, rule)
    entry["ratio"] = entry["per_fit"]["wall_seconds"] / entry["today"]["wall_seconds"]
    counts = rule["thread_counts"][1:] if mode == "full" else rule["thread_counts"][1:2]
    entry["threads"] = {}
    for count in counts:
        row, _ = fit(binary, root, case, optimizer, "per_fit", out, rule, count)
        entry["threads"][str(count)] = {
            "choice": row.get("choice"), "failed": row.get("failed"),
            "same_result": row.get("result_sha256") == entry["per_fit"].get("result_sha256")}
    return entry


def verdict(rows, rule):
    """Each part of the go rule over the rows: whether it passes, and the arms that decide it."""
    parts = rule["parts"]
    name = lambda r: f"{r['model']} {r['optimizer']}"
    worse = [name(r) for r in rows
             if ("failed" not in r["today"] and "failed" in r["per_fit"])
             or (r["today"].get("converged") and not r["per_fit"].get("converged"))]
    a = {"passes": len(worse) <= parts["a_no_new_failure"]["new_failures_allowed"], "new_failures": worse,
         "today_failures": [name(r) for r in rows if not r["today"].get("converged")],
         "per_fit_failures": [name(r) for r in rows if not r["per_fit"].get("converged")]}
    over, worst = [], {"kept": 0.0, "restarted": 0.0}
    for r in (r for r in rows if r["kind"] == "stiff"):
        restarted = bool((r["per_fit"].get("choice") or {}).get("restart"))
        key = "restarted" if restarted else "kept"
        limit = parts["b_stiff_cost"]["restarted_limit" if restarted else "kept_today_solver_limit"]
        worst[key] = max(worst[key], r["ratio"])
        if r["ratio"] > limit:
            over.append(f"{name(r)} {r['ratio']:.2f} (limit {limit})")
    b = {"passes": not over, "over": over, "worst_ratio": worst}
    c_rule, errors, excess, wrong, unread = parts["c_objective"], 0.0, -math.inf, [], []
    for r in rows:
        tight = {arm: r[arm].get("tight", {}).get("objective") for arm in ARMS}
        if tight["per_fit"] is None:
            if "failed" not in r["per_fit"]:
                unread.append(name(r))
            continue
        scale = max(1.0, abs(tight["per_fit"]))
        error = abs(r["per_fit"]["objective"] - tight["per_fit"]) / scale
        own = (abs(r["today"]["objective"] - tight["today"]) / scale if tight["today"] is not None else 0.0)
        errors = max(errors, error)
        if error > max(c_rule["solver_error_relative"], own):
            wrong.append(f"{name(r)}: solver error {error:.1e}")
        if r["today"].get("converged") and r["per_fit"].get("converged") and tight["today"] is not None:
            excess = max(excess, tight["per_fit"] - tight["today"])
            if tight["per_fit"] - tight["today"] > c_rule["estimate_excess_nats"]:
                wrong.append(f"{name(r)}: {tight['per_fit'] - tight['today']:.2e} nats above")
    c = {"passes": not wrong and not unread, "failing": wrong, "without_a_reference": unread,
         "largest_solver_error": errors, "largest_excess_nats": excess if math.isfinite(excess) else None}
    ordinary = [r for r in rows if r["kind"] == "ordinary"]
    gain = math.exp(statistics.fmean(-math.log(r["ratio"]) for r in ordinary)) if ordinary else None
    slowest = max(ordinary, key=lambda r: r["ratio"], default=None)
    d = {"passes": bool(ordinary) and gain >= parts["d_ordinary_gain"]["geometric_mean_gain"]
         and slowest["ratio"] <= parts["d_ordinary_gain"]["worst_ratio"],
         "geometric_mean_gain": gain,
         "worst": slowest and {"arm": name(slowest), "ratio": slowest["ratio"]}}
    threads = [name(r) for r in rows if not all(t["same_result"] for t in r["threads"].values())]
    return {"a_no_new_failure": a, "b_stiff_cost": b, "c_objective": c, "d_ordinary_gain": d,
            "threads": {"passes": not threads, "differing": threads},
            "all_pass": all(p["passes"] for p in (a, b, c, d)) and not threads}


def label_of(row):
    """What the fit did, for the figure and the tables."""
    choice = row["per_fit"].get("choice")
    if "failed" in row["per_fit"]:
        return "failed"
    if not choice:
        return "no choice"
    if choice.get("restart"):
        return "restarted"
    return "kept today's" if choice["solver"] == "declared" else choice["solver"]


def figure(report, layer, mode):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import dashboard_style as style

    style.use()
    parts = report["rule"]["parts"]
    colours = {"vern7_jet": style.TEAL, "tsit45_jet": style.BLUE, "kept today's": style.PURPLE,
               "restarted": style.ORANGE, "no choice": style.PURPLE, "failed": style.PINK}
    markers = {"rtr": "o", "lbfgs": "s"}
    kinds = ["ordinary", "stiff"]
    names = {kind: list(dict.fromkeys(r["model"] for r in report["rows"] if r["kind"] == kind)) for kind in kinds}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharex=True)
    ratios = [r["ratio"] for r in report["rows"]]
    low, high = min(ratios + [0.5]) / 1.25, max(ratios + [parts["b_stiff_cost"]["restarted_limit"]]) * 1.25
    seen = set()
    for ax, kind in zip(axes, kinds):
        for r in (r for r in report["rows"] if r["kind"] == kind):
            what = label_of(r)
            seen.add(what)
            y = names[kind].index(r["model"]) + (0.16 if r["optimizer"] == "lbfgs" else -0.16)
            ax.plot([1.0, r["ratio"]], [y, y], color=colours[what], linewidth=1.6)
            ax.plot(r["ratio"], y, markers[r["optimizer"]], color=colours[what], markersize=8,
                    markerfacecolor=colours[what] if r["per_fit"].get("converged") else style.BG_CARD)
        ax.axvline(1.0, color=style.TEXT_MUTED, linewidth=1)
        if kind == "stiff":
            ax.axvline(parts["b_stiff_cost"]["kept_today_solver_limit"], color=style.PURPLE, linestyle="--",
                       linewidth=1.2)
            ax.axvline(parts["b_stiff_cost"]["restarted_limit"], color=style.ORANGE, linestyle="--", linewidth=1.2)
        else:
            ax.axvline(parts["d_ordinary_gain"]["worst_ratio"], color=style.PURPLE, linestyle=":", linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.25, 1.5, 2, 3, 5, 10) if low <= t <= high]
        ax.minorticks_off()
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks], fontsize=8)
        ax.set_yticks(range(len(names[kind])), names[kind], fontsize=9)
        ax.set_ylim(len(names[kind]) - 0.5, -0.5)
        ax.set_xlabel("wall time, per-fit choice / today's default")
        ax.set_title({"ordinary": "ordinary models", "stiff": "stiff models"}[kind], fontsize=10)
    handles = [Patch(color=colours[w], label={"kept today's": "kept today's solver",
                                              "restarted": "started explicit, restarted on today's"}.get(w, f"ran on `{w}`"))
               for w in colours if w in seen]
    handles += [Line2D([], [], color=style.TEXT_LIGHT, marker=m, linestyle="",
                       label=o) for o, m in markers.items() if any(r["optimizer"] == o for r in report["rows"])]
    if any(not r["per_fit"].get("converged") for r in report["rows"]):
        handles.append(Line2D([], [], color=style.TEXT_LIGHT, marker="o", markerfacecolor=style.BG_CARD, linestyle="",
                              label="open: not converged"))
    handles += [Line2D([], [], color=style.PURPLE, linestyle="--", label="limit where today's solver is kept"),
                Line2D([], [], color=style.ORANGE, linestyle="--", label="limit after a restart"),
                Line2D([], [], color=style.PURPLE, linestyle=":", label="limit on any ordinary arm")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(evidence_tier.asset_path(layer / "assets", STEM, ext, mode), dpi=150 if ext == "png" else None,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--redraw", action="store_true", help="redraw the figure from the report, running nothing")
    parser.add_argument("--only", nargs="*", help="these models alone, printed and not written")
    parser.add_argument("--optimizers", nargs="*", help="with --only, these optimizers")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    path = evidence_tier.report_path(layer / "reports", STEM, args.mode)
    if args.redraw:
        figure(json.loads(path.read_text()), layer, args.mode)
        return
    rule = json.loads((layer / "per_fit_go_rule.json").read_text())
    binary = root / "target/release/mantra"
    kinds = {name: kind for kind in ("stiff", "ordinary") for name in rule[kind]}
    optimizers = args.optimizers or (["lbfgs"] if args.mode == "smoke" else rule["optimizers"])
    rows, load, started = [], os.getloadavg(), time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="per_fit_solver_") as tmp:
        built = inputs(root, binary, Path(tmp))
        for name, kind in kinds.items():
            if args.only and name not in args.only:
                continue
            for optimizer in optimizers:
                row = {"model": name, "kind": kind, "optimizer": optimizer,
                       "development": name in rule["development_models"],
                       **measure(root, binary, built[name], optimizer, Path(tmp), rule, args.mode)}
                rows.append(row)
                cell = lambda arm: (f"{arm} {row[arm]['wall_seconds']:.2f}s " + (
                    row[arm]["failed"][:80] if "failed" in row[arm] else
                    f"{row[arm]['iterations']}it conv={row[arm]['converged']} obj={row[arm]['objective']:.6f} "
                    f"tight={row[arm]['tight'].get('objective', row[arm]['tight'])}"))
                print(f"[{time.perf_counter() - started:6.0f}s] {name} {optimizer}: ratio {row['ratio']:.2f} "
                      f"{label_of(row)} same={[t['same_result'] for t in row['threads'].values()]}\n    "
                      f"{cell('today')}\n    {cell('per_fit')}\n    {json.dumps(row['per_fit'].get('choice'))}",
                      file=sys.stderr, flush=True)
    report = {"schema": "mantra.per-fit-solver-study/v1alpha1", "issue": 476, "mode": args.mode, "rule": rule,
              "host": os.uname().machine + " " + os.uname().sysname, "load_average_at_start": load,
              "total_seconds": time.perf_counter() - started, "rows": rows, "verdict": verdict(rows, rule)}
    print(json.dumps(report["verdict"], indent=1), file=sys.stderr)
    if args.only:
        return
    evidence_provenance.stamp(report, root)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer, args.mode)
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
