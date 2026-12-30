#!/usr/bin/env python3
"""Recovery and discrimination study of the shortest-distance analyses (issue #501).

Every dataset is generated here from closed forms, never by the engine, and every analysis of a cell
reads the same dataset. `validation/geometric_residuals/protocol.json` fixes the cells, scales,
seeds, replicates and criteria. A failed or unconverged fit is a row of its cell, never left out.

    python3 validation/scripts/geometric_residuals_study.py . --mode smoke|full [--workers N]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

import capped_run
import evidence_provenance
from evidence_tier import add_mode_argument, asset_path, report_path
from geometric_oracle import Law, oral

LAYER = "validation/geometric_residuals"
STRUCTURAL = ("CL", "V", "Ka")
# Of each worker's process: a dozen run at once.
LIMIT_GIB = 3
# The same law and data as `geometric`, fitted by quadrature instead of the Laplace approximation.
QUADRATURE = "geometric_quadrature"


def quadrature(p):
    """The flags of the protocol's quadrature rule."""
    return ["--agq-nodes", str(p["quadrature"]["nodes"]), "--agq-anchor", p["quadrature"]["anchor"]]


def optimizer(p, analysis):
    """The flags that choose how a law is fitted; every choice minimizes the same objective."""
    own = p["fit"]["geometric" if analysis in ("geometric", QUADRATURE) else "conventional"]
    return ["--optimizer", own["optimizer"], "--max-iterations", str(own["max_iterations"])]


def scales(p):
    unit = {"time_scale": {"value": p["analysis_scales"]["time_h"], "unit": {"symbol": "h"}},
            "response_scale": {"value": p["analysis_scales"]["response_mg_per_l"],
                               "unit": {"symbol": "mg/L"}}}
    start, end = p["interval"]
    return {**unit, "interval": {"start": start, "end": end, "unit": {"symbol": "h"}}}


def package(p, truth, variances, analysis):
    """The model an analysis starts from: away from the truth, the same start for each analysis."""
    start = p["start"]
    units = {"CL": "L/h", "V": "L", "Ka": "1/h"}
    parameters = [{"id": k, "value": truth[k] * start["structural_factor"],
                   "unit": {"symbol": units[k]}, "domain": "positive", "role": "structural"}
                  for k in STRUCTURAL]

    def residual(name, value, unit):
        parameters.append({"id": name, "value": value, "unit": {"symbol": unit},
                           "domain": "positive", "role": "residual"})
        return name

    if analysis in ("geometric", QUADRATURE):
        likelihood = {"kind": "geometric_distance", **scales(p),
                      "dispersion": residual("S_DIST", start["dispersion"], "1")}
    else:
        likelihood = {"kind": "additive_normal",
                      "sigma_add": residual("SD", start["additive_sd"], "mg/L")}
        if analysis == "combined":
            likelihood["kind"] = "combined_normal"
            likelihood["sigma_prop"] = residual("CV", start["proportional_cv"], "1")
    individual = []
    for k in STRUCTURAL:
        own = {"op": "fixed", "id": k}
        if k in variances:
            effect = {"op": "exp", "arg": {"op": "random_effect", "id": f"ETA_{k}"}}
            own = {"op": "multiply", "args": [own, effect]}
        individual.append({"id": f"{k}_i", "unit": {"symbol": units[k]}, "expression": own})
    effects = [k for k in STRUCTURAL if k in variances]
    blocks = [{"id": "IIV", "effects": [f"ETA_{k}" for k in effects],
               "covariance": (np.eye(len(effects)) * start["variance"]).tolist(),
               "structure": {"kind": "block_diagonal", "blocks": [[f"ETA_{k}"] for k in effects]}}]
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
        "id": f"oral-{analysis}", "parameters": parameters,
        "random_effects": blocks if effects else [], "individual_parameters": individual,
        "components": [{"kind": "one_compartment_linear", "id": "PK",
                        "administration": "extravascular_first_order", "clearance": "CL_i",
                        "volume": "V_i", "absorption_rate": "Ka_i"}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                       "unit": {"symbol": "mg/L"}, "likelihood": likelihood}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}}


def generate(p, truth, variances, generator, times, subjects, rng):
    """One dataset, and each record's own curve is the subject's."""
    law, records = p["generators"][generator], []
    times = np.asarray(times, float)
    for i in range(subjects):
        own = {k: truth[k] * math.exp(rng.normal(scale=math.sqrt(variances.get(k, 0.0))))
               for k in STRUCTURAL}
        curve = oral(own["CL"], own["V"], own["Ka"], p["dose"], law.get("lag_h", 0.0))
        z, w = rng.normal(size=len(times)), rng.normal(size=len(times))
        if generator == "geometric":
            s = p["analysis_scales"]
            about = Law(curve, *p["interval"], s["time_h"], s["response_mg_per_l"], pieces=1600)
            y = [about.draw(t, law["dispersion"], u) for t, u in zip(times, rng.uniform(size=len(times)))]
        elif generator == "combined":
            f = curve(times)
            y = f + np.hypot(law["sd"], law["cv"] * f) * z
        else:
            y = curve(np.maximum(times + law.get("time_sd_h", 0.0) * w, 0.0)) + law["sd"] * z
        subject = f"{i + 1:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": len(records),
                        "kind": "dose", "administration": "extravascular", "amount": p["dose"]})
        for t, value in zip(times, y):
            records.append({"subject": subject, "time": float(t), "order": None,
                            "source_row": len(records), "kind": "observation",
                            "value": float(value)})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def mantra(binary, limit, *args):
    """The command's JSON, or why there is none."""
    try:
        done, _ = capped_run.run([binary, *args], limit=limit, gib=LIMIT_GIB,
                                 env={**os.environ, "RAYON_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired:
        return None, f"no result within {limit} s"
    except capped_run.OverMemory as stopped:
        return None, str(stopped)
    if done.returncode:
        lines = [line for line in done.stderr.splitlines() if line.strip()]
        named = [line for line in lines if line.startswith("Error") or "panicked" in line]
        return None, ((named or lines or [f"exit {done.returncode}"])[-1])[:300]
    return json.loads(done.stdout), None


def fitted(p, binary, folder, model, data, held_out, analysis, truth):
    """One analysis of one dataset."""
    limit = p["fit"]["time_limit_s"]
    began = time.monotonic()
    row = {"analysis": analysis}
    if analysis == "minimum_distance":
        request = folder / "request.json"
        request.write_bytes(json.dumps({
            "schema_version": "mantra.geometric-residual-request/v1alpha1", "endpoint": "DV",
            "geometry": {"kind": "declared", **scales(p)}, "random_effects": "zero",
            "minimum_distance_fit": {"estimate": list(STRUCTURAL),
                                     "max_iterations": p["fit"]["geometric"]["max_iterations"],
                                     "gradient_tolerance": 1e-5}}).encode())
        out, why = mantra(binary, limit, "geometric-residuals", str(model), str(data), str(request))
        row["seconds"] = time.monotonic() - began
        if why:
            return {**row, "failure": why}
        fit = out["fit"]
        value = {e["parameter"]: e["estimate"] for e in fit["estimates"]}
        return {**row, "converged": fit["converged"],
                "log_error": {k: math.log(value[k] / truth[k]) for k in STRUCTURAL}}
    path = folder / f"{analysis}.fit.json"
    rule = quadrature(p) if analysis == QUADRATURE else []
    if rule:
        limit = p["quadrature"]["time_limit_s"]
    out, why = mantra(binary, limit, "fit", str(model), str(data),
                      *optimizer(p, analysis), *rule)
    row["seconds"] = time.monotonic() - began
    if why:
        return {**row, "failure": why}
    path.write_bytes(json.dumps(out).encode())
    value = {q["id"]: q["value"] for q in out["model"]["parameters"]}
    row["converged"] = out["converged"]
    row["log_error"] = {k: math.log(value[k] / truth[k]) for k in STRUCTURAL}
    row["residual"] = {k: v for k, v in value.items() if k not in STRUCTURAL}
    blocks = out["model"]["random_effects"]
    if blocks:
        cov = blocks[0].get("covariance") or []
        row["variances"] = [cov[i][i] for i in range(len(cov))]
    row["objective"] = out["objective"]
    report = out.get("uncertainty") or {}
    if (report.get("qualification") or {}).get("qualified"):
        row["standard_error"] = {
            s["descriptor"]["parameter"]: s["coordinate"]["standard_deviation"]
            for s in report["parameter_summaries"] if s["descriptor"]["parameter"] in STRUCTURAL}
        if analysis in ("geometric", QUADRATURE):
            # The matrix has a row per free coordinate, under its own labels: the summaries also
            # list the covariances the package fixes at zero.
            matrix = report["coordinate_matrix_summary"]
            names = [n.removeprefix("log_") for n in matrix["parameters"]]
            of = matrix["correlation"][names.index("S_DIST")]
            row["dispersion_correlation"] = {n: c for n, c in zip(names, of, strict=True)
                                             if n != "S_DIST"}
    model = folder / f"{analysis}.fitted.json"
    source = package(p, truth, {}, analysis)
    model.write_bytes(json.dumps({**source, "scientific_model": out["model"]}).encode())
    # One rule scores every law's new subjects, so an approximation's error favours none.
    out, why = mantra(binary, limit, "evaluate-population", str(model), str(held_out),
                      *(quadrature(p) if blocks else []))
    if why:
        row["held_out_failure"] = why
    else:
        row["held_out_nll"] = out["objective"]
        row["held_out_unconverged"] = sum(not s["converged"] for s in out["subjects"])
    if analysis == "geometric" and not blocks:
        s = p["analysis_scales"]
        law = Law(oral(value["CL"], value["V"], value["Ka"], p["dose"]), *p["interval"],
                  s["time_h"], s["response_mg_per_l"], pieces=1600)
        pit = []
        observed = [r for r in json.loads(held_out.read_text())["records"]
                    if r["kind"] == "observation"]
        for t in sorted({r["time"] for r in observed}):
            y = [r["value"] for r in observed if r["time"] == t]
            pit.extend(law.cdf(t, y, value["S_DIST"]).tolist())
        row["held_out_pit"] = pit
    return row


def by_quadrature(p, design, index):
    """Whether the replicate is also fitted by quadrature: its cost allows a few, in one design."""
    return design == p["quadrature"]["design"] and index < p["quadrature"]["replicates"]


def replicate(job):
    p, binary, seed, tier, truth_name, generator, design, index = job
    spec = p["tiers"][tier]
    truth, times = p["truths"][truth_name], p["designs"][design]
    key = [seed, list(p["tiers"]).index(tier), list(p["truths"]).index(truth_name),
           list(p["generators"]).index(generator), list(p["designs"]).index(design), index]
    with tempfile.TemporaryDirectory(prefix="mantra-geometric-") as folder:
        folder = Path(folder)
        for name, stream in (("data", 0), ("held_out", 1)):
            made = generate(p, truth, spec["variances"], generator, times, spec["subjects"],
                            np.random.default_rng([*key, stream]))
            (folder / f"{name}.json").write_bytes(json.dumps(made).encode())
        rows = []
        for analysis in spec["analyses"]:
            if analysis == QUADRATURE and not by_quadrature(p, design, index):
                continue
            model = folder / f"{analysis}.json"
            kind = "additive" if analysis == "minimum_distance" else analysis
            model.write_bytes(json.dumps(package(p, truth, spec["variances"], kind)).encode())
            rows.append(fitted(p, binary, folder, model, folder / "data.json",
                               folder / "held_out.json", analysis, truth))
    return {"cell": [tier, truth_name, generator, design], "replicate": index, "rows": rows}


def cost(p, binary, seed):
    """What one evaluation and one fit of each law take on one thread, on one dataset, and how many
    nearest-point searches a record's normalizer takes."""
    spec, truth, times = p["tiers"]["population"], p["truths"]["steep"], p["designs"]["rich"]
    rng = np.random.default_rng([seed, 99])
    out = {"dataset": "population tier, steep truth, geometric data, rich design", "rows": []}
    with tempfile.TemporaryDirectory(prefix="mantra-geometric-") as folder:
        folder = Path(folder)
        data = folder / "data.json"
        data.write_bytes(json.dumps(generate(p, truth, spec["variances"], "geometric", times,
                                            spec["subjects"], rng)).encode())
        for analysis in spec["analyses"]:
            model = folder / f"{analysis}.json"
            model.write_bytes(json.dumps(package(p, truth, spec["variances"], analysis)).encode())
            row, took = {"analysis": analysis}, []
            for _ in range(3):
                began = time.monotonic()
                rule = quadrature(p) if analysis == QUADRATURE else []
                _, why = mantra(binary, 300, "evaluate-population", str(model), str(data), *rule)
                took.append(time.monotonic() - began)
            row["evaluation_seconds"] = float(np.median(took))
            began = time.monotonic()
            fit, failed = mantra(binary, p["quadrature"]["time_limit_s"], "fit", str(model),
                                 str(data), *optimizer(p, analysis), *rule)
            row["fit_seconds"] = time.monotonic() - began
            if why or failed:
                row["failure"] = why or failed
            else:
                row["iterations"], row["converged"] = len(fit["iterations"]), fit["converged"]
            out["rows"].append(row)
        request = folder / "request.json"
        request.write_bytes(json.dumps({
            "schema_version": "mantra.geometric-residual-request/v1alpha1", "endpoint": "DV",
            "geometry": {"kind": "model"}, "random_effects": "zero"}).encode())
        report, why = mantra(binary, 300, "geometric-residuals", str(folder / "geometric.json"),
                             str(data), str(request))
        searches = [] if why else [r["law"]["searches"] for r in report["records"]]
        out["searches"] = {"failure": why} if why else {
            "records": len(searches), "median": float(np.median(searches)), "largest": max(searches)}
    return out


def mean_and_error(values):
    values = np.asarray(values, float)
    error = values.std(ddof=1) / math.sqrt(len(values)) if len(values) > 1 else None
    return {"mean": float(values.mean()), "standard_error": None if error is None else float(error)}


def summarize(p, cell, replicates):
    """A cell's table. Every rate is over the replicates that were asked for."""
    tier, _, _, design = cell
    spec = p["tiers"][tier]
    records = spec["subjects"] * len(p["designs"][design])
    analyses = {}
    for analysis in spec["analyses"]:
        rows = [r for one in replicates for r in one["rows"] if r["analysis"] == analysis]
        if not rows:
            continue
        asked = len(rows)
        good = [r for r in rows if "failure" not in r and r["converged"]]
        failures = {}
        for r in rows:
            if "failure" in r:
                failures[r["failure"]] = failures.get(r["failure"], 0) + 1
        out = {"asked": asked, "converged": len(good),
               "unconverged": sum("failure" not in r and not r["converged"] for r in rows),
               "failures": failures, "median_seconds": float(np.median([r["seconds"] for r in rows]))}
        if good:
            errors = {k: [r["log_error"][k] for r in good] for k in STRUCTURAL}
            out["log_bias"] = {k: mean_and_error(v) for k, v in errors.items()}
            out["log_rmse"] = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in errors.items()}
            covered = {k: [abs(r["log_error"][k]) <= 1.959964 * r["standard_error"][k]
                           for r in good if k in r.get("standard_error", {})] for k in STRUCTURAL}
            if any(covered.values()):
                out["intervals"] = {k: {"covered": int(sum(v)), "qualified": len(v)}
                                    for k, v in covered.items()}
            read = [r["dispersion_correlation"] for r in good if "dispersion_correlation" in r]
            if read:
                out["dispersion_correlation"] = {k: float(np.median([r[k] for r in read]))
                                                 for k in read[0]}
            scored = [r["held_out_nll"] / records for r in good if "held_out_nll" in r]
            if scored:
                out["held_out_nll_per_record"] = mean_and_error(scored)
            pit = [u for r in good for u in r.get("held_out_pit", [])]
            if pit:
                out["held_out_pit"] = {"records": len(pit), "mean": float(np.mean(pit)),
                                       "variance": float(np.var(pit))}
        analyses[analysis] = out
    pairs, best = {}, {}
    for one in replicates:
        scores = {r["analysis"]: r["held_out_nll"] / records for r in one["rows"]
                  if r.get("converged") and "held_out_nll" in r}
        scores.pop(QUADRATURE, None)
        if len(scores) == sum(a not in ("minimum_distance", QUADRATURE) for a in spec["analyses"]):
            least = min(scores, key=scores.get)
            best[least] = best.get(least, 0) + 1
        for other in ("additive", "combined"):
            if other in scores and "geometric" in scores:
                pairs.setdefault(other, []).append(scores[other] - scores["geometric"])
    return {"tier": tier, "truth": cell[1], "generator": cell[2], "design": design,
            "analyses": analyses, "best_held_out": best,
            "geometric_advantage_per_record": {k: mean_and_error(v) for k, v in pairs.items()}}


def judge(cells):
    """The protocol's criteria, each with what it was read from."""
    own = [c for c in cells if c["generator"] == "geometric" and c["design"] == "rich"]
    law = lambda c: c["analyses"]["geometric"]  # noqa: E731
    rich = [c for c in cells if c["design"] == "rich"]
    shortfall = {"/".join((c["tier"], c["truth"], c["generator"])): 1 - law(c)["converged"] / law(c)["asked"]
                 for c in rich}
    bias = {f"{c['tier']}/{c['truth']}/{k}": law(c).get("log_bias", {}).get(k, {}).get("mean", math.inf)
            for c in own for k in STRUCTURAL}
    coverage = {}
    for c in own:
        for v in law(c).get("intervals", {}).values():
            hit = coverage.setdefault(c["tier"], [0, 0])
            hit[0], hit[1] = hit[0] + v["covered"], hit[1] + v["qualified"]
    rate = {k: a / n for k, (a, n) in coverage.items() if n}
    pit = {c["truth"]: law(c)["held_out_pit"] for c in own if "held_out_pit" in law(c)}
    steep = {c["generator"]: c["geometric_advantage_per_record"].get("additive", {}).get("mean")
             for c in rich if c["tier"] == "population" and c["truth"] == "steep"}
    return {
        "failures": {"passed": max(shortfall.values()) <= 0.05,
                     "largest": max(shortfall.values()), "cell": max(shortfall, key=shortfall.get)},
        "recovery": {"passed": all(abs(v) <= (0.10 if k.endswith("Ka") else 0.05)
                                   for k, v in bias.items()), "mean_log_error": bias},
        "coverage": {"passed": len(rate) == 2 and all(0.88 <= v <= 0.99 for v in rate.values()),
                     "rate": rate, "intervals": {k: v[1] for k, v in coverage.items()}},
        "calibration": {"passed": len(pit) == 3 and all(
            abs(v["mean"] - 0.5) <= 0.03 and abs(v["variance"] - 1 / 12) <= 0.01
            for v in pit.values()), "transforms": pit},
        "discrimination": {"passed": (steep.get("geometric") or -1) > 0 > (steep.get("additive") or 1),
                           "geometric_advantage_per_record": steep},
    }


def figure(p, report, root, mode):
    """The absorption rate's error by fitted law: the parameter a steep limb informs."""
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    colours = dict(zip(("additive", "combined", "geometric", "minimum_distance", QUADRATURE),
                       style.SERIES))
    marks = dict(zip(colours, "osD^v"))
    generators, truths = list(p["generators"]), list(p["truths"])
    fig, axes = plt.subplots(2, len(truths), figsize=(13.5, 7.6), sharex=True, sharey=True)
    for row, tier in zip(axes, p["tiers"]):
        for ax, truth in zip(row, truths):
            for c in report["cells"]:
                if (c["tier"], c["truth"], c["design"]) != (tier, truth, "rich"):
                    continue
                at = generators.index(c["generator"])
                for name, a in c["analyses"].items():
                    k = list(colours).index(name)
                    if "log_rmse" in a:
                        ax.plot(a["log_rmse"]["Ka"], at + 0.19 * (k - 2), marks[name],
                                color=colours[name], markersize=8, markeredgecolor=style.BG_CARD)
            ax.set_yticks(range(len(generators)), [f"{g} data" for g in generators], fontsize=9)
            ax.set_ylim(len(generators) - 0.5, -0.5)
            for line in range(1, len(generators)):
                ax.axhline(line - 0.5, color=style.GRID_COLOR, linewidth=1)
            ax.set_xscale("log")
            ax.set_title(f"{tier} tier, {truth} curve", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("root mean squared log error of Ka")
    handles = [plt.Line2D([], [], color=colours[n], marker=marks[n], linestyle="", markersize=8,
                          label="geometric, by quadrature" if n == QUADRATURE
                          else f"fitted as {n.replace('_', ' ')}") for n in colours]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    folder = root / LAYER / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(asset_path(folder, "study", ext, mode), dpi=150 if ext == "png" else None,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    add_mode_argument(parser)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--mantra", default="target/release/mantra")
    parser.add_argument("--checkpoint", type=Path, help="finished replicates, one a line, resumed")
    args = parser.parse_args()
    root, started = args.root.resolve(), time.monotonic()
    p = json.loads((root / LAYER / "protocol.json").read_text())
    binary, seed = str((root / args.mantra).resolve()), p["seeds"][args.mode]
    jobs = [(p, binary, seed, *cell, i)
            for cell in product(p["tiers"], p["truths"], p["generators"], p["designs"])
            for i in range(p["replicates"][args.mode][cell[0]])]
    # The slowest first: a rich population dataset.
    jobs.sort(key=lambda j: (j[3] != "population", j[6] != "rich"))
    done = {}
    if args.checkpoint and args.checkpoint.exists():
        for line in args.checkpoint.read_text().splitlines():
            one = json.loads(line)
            done[(*one["cell"], one["replicate"])] = one
    left = [j for j in jobs if tuple(j[3:]) not in done]
    # Timed alone, before the pool fills the machine.
    spent = cost(p, binary, seed)
    began = time.monotonic()
    keep = args.checkpoint.open("a", newline="\n") if args.checkpoint else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        waiting = [pool.submit(replicate, j) for j in left]
        for n, future in enumerate(as_completed(waiting), 1):
            one = future.result()
            done[(*one["cell"], one["replicate"])] = one
            if keep:
                keep.write(json.dumps(one) + "\n")
                keep.flush()
            if n % 25 == 0 or n == len(left):
                print(f"{n}/{len(left)} replicates, {time.monotonic() - began:.0f} s",
                      file=sys.stderr, flush=True)
    cells = []
    for cell in product(p["tiers"], p["truths"], p["generators"], p["designs"]):
        n = p["replicates"][args.mode][cell[0]]
        cells.append(summarize(p, cell, [done[(*cell, i)] for i in range(n)]))
    report = {"schema_version": "mantra.geometric-residuals-study/v1alpha1", "mode": args.mode,
              "replicates": p["replicates"][args.mode], "total_seconds": time.monotonic() - started,
              "criteria": judge(cells), "cost": spent, "cells": cells}
    evidence_provenance.stamp(report, root)
    path = report_path(root / LAYER / "reports", "study", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(p, report, root, args.mode)
    print(json.dumps(report["criteria"], indent=1))


if __name__ == "__main__":
    main()
