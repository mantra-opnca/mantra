#!/usr/bin/env python3
"""Designs chosen with and without an assay's lower limit, under simulation (issue #51).

One-compartment intravenous bolus, random effects on CL and V, proportional error. For a sparse and
a rich schedule, and limits that put about 0, 10, 30 and 60% of the conventional design's records
below them:

1. the search is run on `laplace_expected`, which knows no limit (`ignoring`);
2. the search is run on `adaptive_gauss_hermite_expected_under_declared_limits` (`aware`), with the
   conventional design as its baseline and the first search's design as a reference;
3. the three designs are simulated on common keys, each study's records reported under the limit, and
   refitted; every failure stays in its denominator;
4. one large data set from each sparse design at the 10 and 30% limits is fitted by
   `LaplaceContinuous` and by adaptive Gauss-Hermite quadrature, which tells the bias of the
   objective from the design's own error (`--estimators` runs this part alone).

The limits are fixed before any search: the quantile of the conventional design's simulated records.

Usage: censored_design.py ROOT --mode smoke|full [--binary PATH] [--output DIR] [--check] [--estimators]
"""

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
from request_targets import covariance, parameter

NODES = 9
CL, V, SIGMA, DOSE = 4.0, 20.0, 0.15, 100.0
OMEGA = [0.09, 0.04]
RECIPE = "on-demand censored-design"
SCHEDULES = {"sparse": ([1.0, 8.0, 20.0], 40), "rich": ([0.5, 2.0, 6.0, 12.0, 18.0, 24.0], 24)}
FRACTIONS = [0.0, 0.1, 0.3, 0.6]
NAMES = {"baseline": "conventional", "ignoring": "limit ignored", "selected": "limit declared"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


def model():
    def positive(name, value, unit, role):
        return {"id": name, "value": value, "unit": {"symbol": unit}, "domain": "positive", "role": role}

    def individual(name, unit):
        return {"id": f"{name}_i", "unit": {"symbol": unit}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": name}, {"op": "exp", "arg": {"op": "random_effect", "id": f"ETA_{name}"}}]}}

    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "censored-design-iv",
            "parameters": [positive("CL", CL, "L/h", "structural"), positive("V", V, "L", "structural"),
                           positive("SIGMA_PROP", SIGMA, "1", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[OMEGA[0], 0.0], [0.0, OMEGA[1]]]}],
            "individual_parameters": [individual("CL", "L/h"), individual("V", "L")],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "administration": "iv_bolus"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


def events(times):
    records = [{"subject": "g", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                "administration": "iv", "amount": DOSE}]
    records += [{"subject": "g", "time": t, "order": None, "source_row": i + 1, "kind": "observation",
                 "value": 1.0} for i, t in enumerate(times)]
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def limit(times, fraction):
    """The conventional design's quantile, from this script's own simulation of the model."""
    if fraction == 0.0:
        return None
    rng = np.random.default_rng(51)
    n = 200_000
    cl, v = (x * np.exp(math.sqrt(w) * rng.standard_normal(n)) for x, w in zip((CL, V), OMEGA))
    t = np.asarray(times)[:, None]
    c = DOSE / v * np.exp(-cl / v * t)
    return float(f"{np.quantile(c * (1 + SIGMA * rng.standard_normal(c.shape)), fraction):.3g}")


def request(schedule, lloq, settings, reference=None):
    times, size = SCHEDULES[schedule]
    samples = [{"id": f"s{i + 1}", "time": t, "role": "movable"} for i, t in enumerate(times)]
    if lloq is not None:
        for sample in samples:
            sample["lloq"] = {"value": lloq, "unit": "mg/L"}
    draws = {"virtual_subjects": settings["draws"], "seed": 51, "run_id": "censored-design"}
    operator = ({"kind": "laplace_expected"} if lloq is None else
                {"kind": "adaptive_gauss_hermite_expected_under_declared_limits", "nodes_per_dimension": NODES})
    effects = ("ETA_CL", "ETA_V")
    point = [(parameter("CL"), CL), (parameter("V"), V), (parameter("SIGMA_PROP"), SIGMA),
             (covariance(effects, 0, 0), OMEGA[0]), (covariance(effects, 1, 0), 0.0),
             (covariance(effects, 1, 1), OMEGA[1])]
    out = {
        "schema_version": "mantra.experimental-design-request/v1alpha3",
        "information": {
            "operator": dict(operator, form="score_outer_product", draws=draws,
                             fresh_draws=dict(draws, seed=52)),
            "local_point": {"coordinates": [{"target": k, "natural_value": x} for k, x in point]}},
        "design": {"horizon": {"start": 0.1, "end": 24.1}, "min_spacing": 0.5,
                   "groups": [{"id": "g", "subjects": ["g"], "size": size, "samples": samples}]},
        "search": {"starts": settings["starts"], "seed": 51, "max_iterations": 60,
                   "gradient_tolerance": 1e-3, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }
    if reference is not None or lloq is None:
        out["simulation_estimation"] = {
            "replicates": settings["replicates"], "seed": 5151, "run_id": "censored-design",
            "start_multiplier": 1.2, "max_iterations": 200, "level": 0.95, "parameters": "all"}
    if reference is not None:
        out["references"] = [{"kind": "analytical", "source": "the search on laplace_expected, which knows no limit",
                              "design": dict(reference, id="ignoring")}]
    return out


def run(binary, folder, name, schedule, body):
    write(folder / "model.json", model())
    write(folder / f"{schedule}.events.json", events(SCHEDULES[schedule][0]))
    write(folder / f"{name}.request.json", body)
    out = folder / f"{name}.report.json"
    subprocess.run([str(binary), "design-sampling", str(folder / "model.json"),
                    str(folder / f"{schedule}.events.json"), str(folder / f"{name}.request.json"),
                    "--output", str(out)], check=True, timeout=5400)
    return json.loads(out.read_text())


def times(design):
    return sorted(design["groups"][0]["times"].values())


def score(report):
    """What a run says of each design: its criterion, denominators and recovery."""
    fractions = {d["design"]: d for d in (report.get("reporting_limits") or {}).get("designs", [])}
    shifts = {d["design"]: d for d in (report.get("reporting_limits") or {}).get("score_shifts", [])}
    out = {}
    for d in report["simulation_estimation"]["designs"]:
        label = d["label"].removeprefix("reference:")
        below = fractions.get(d["label"], fractions.get(label))
        rows = {}
        for s in d["summaries"]:
            done = s["converged_only"]
            rows[s["parameter"]] = {
                "bias": done["bias"], "rmse": done["rmse"], "sd": done["sd"], "count": done["count"],
                "predicted_se": s["predicted_se"], "sd_over_predicted_se": s["sd_over_predicted_se"],
                "coverage_all_requested": s["fit_coverage_all_requested"],
                "coverage_given_covariance": s["fit_coverage_given_covariance"]}
        out[label] = {
            "times": times(d["design"]), "criterion": d["criterion"], "denominators": d["denominators"],
            "expected_below_limit": None if below is None else below["below_limit"][-1]["expected_fraction"],
            "score_shift": shifts.get(d["label"], shifts.get(label)),
            "criterion_loss": None if below is None else below["criterion_loss"], "parameters": rows}
    return out


def study(binary, folder, settings, only=None):
    """Worst case first: the rich schedule at the highest limit has the most censored solves."""
    ignoring, cells = {}, []
    for schedule in ("rich", "sparse"):
        report = run(binary, folder, f"{schedule}_0", schedule, request(schedule, None, settings))
        ignoring[schedule] = report["selected"]["design"]
        cells.append({"schedule": schedule, "target_fraction": 0.0, "lloq": None, "designs": score(report),
                      "seconds": report["runtime"].get("wall_seconds")})
        print(f"{schedule} 0%", flush=True)
        for fraction in sorted(FRACTIONS[1:], reverse=True):
            lloq = limit(SCHEDULES[schedule][0], fraction)
            report = run(binary, folder, f"{schedule}_{round(100 * fraction)}", schedule,
                         request(schedule, lloq, settings, ignoring[schedule]))
            cells.append({"schedule": schedule, "target_fraction": fraction, "lloq": lloq,
                          "designs": score(report), "fresh_draws": report.get("fresh_draws")})
            print(f"{schedule} {round(100 * fraction)}%", flush=True)
    cells.sort(key=lambda c: (c["schedule"] != "sparse", c["target_fraction"]))
    return cells


LABELS = {"log_CL": "CL", "log_V": "V", "log_SIGMA_PROP": "sigma"}


def reported(times, lloq, subjects, seed):
    """One data set of `subjects`, from this script's own simulation, reported under the limit."""
    rng = np.random.default_rng(seed)
    records, below = [], 0
    for i in range(subjects):
        cl, v = (x * math.exp(math.sqrt(w) * rng.standard_normal()) for x, w in zip((CL, V), OMEGA))
        common = {"subject": f"s{i:05d}"}
        records.append(dict(common, time=0.0, order=0, source_row=len(records), kind="dose",
                            administration="iv", amount=DOSE))
        for t in times:
            y = DOSE / v * math.exp(-cl / v * t) * (1 + SIGMA * rng.standard_normal())
            record = dict(common, time=t, order=None, source_row=len(records))
            below += y < lloq
            records.append(dict(record, kind="censored_observation", lloq=lloq) if y < lloq
                           else dict(record, kind="observation", value=y))
    return dict(events([]), records=records), below / (subjects * len(times))


def estimators(binary, folder, cells, subjects):
    """The same large data sets fitted by the Laplace objective and by quadrature."""
    write(folder / "model.json", model())
    found = []
    for cell in cells:
        if cell["schedule"] != "sparse" or cell["target_fraction"] not in (0.1, 0.3):
            continue
        for key in order(cell):
            at = cell["designs"][key]["times"]
            data, below = reported(at, cell["lloq"], subjects, 7)
            write(folder / "reported.json", data)
            for nodes in (1, 15, 25):
                command = [binary, "fit", folder / "model.json", folder / "reported.json",
                           "--no-uncertainty", "--max-iterations", "200"]
                done = subprocess.run(command + (["--agq-nodes", str(nodes)] if nodes > 1 else []),
                                      capture_output=True, text=True)
                row = {"target_fraction": cell["target_fraction"], "design": key, "times": at,
                       "below_limit": below, "subjects": subjects, "nodes": nodes}
                if done.returncode:
                    row["error"] = done.stderr.strip()[-300:]
                else:
                    fit = json.loads(done.stdout)
                    values = {x["id"]: x["value"] for x in fit["model"]["parameters"]}
                    omega = fit["model"]["random_effects"][0]["covariance"]
                    row.update(converged=fit["converged"], CL=values["CL"], V=values["V"],
                               sigma=values["SIGMA_PROP"], omega_cl=omega[0][0], omega_v=omega[1][1])
                found.append(row)
            print(f"estimators {cell['target_fraction']:.0%} {key}", flush=True)
    return found


def number(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def shift(found):
    largest = (found or {}).get("largest")
    if largest is None:
        return "–"
    text = f"{abs(largest['standard_errors']):.2f} ± {largest['monte_carlo_error']:.2f}"
    return text + (" (material)" if found["material"] else "")


def order(cell):
    return [k for k in ("baseline", "ignoring", "selected") if k in cell["designs"]]


def estimator_table(rows, head):
    truth = f"{CL:g} | {V:g} | {SIGMA:g} | {OMEGA[0]:g} | {OMEGA[1]:g}"
    lines = ["", "## The objective's own bias", "",
             f"One data set of {rows[0]['subjects']} subjects from each sparse design, fitted by "
             "`LaplaceContinuous` and by `AdaptiveGaussHermiteContinuous`. With this many subjects the "
             "design's error is small, so what is left is the objective's. A subject whose late record is "
             "below the limit has a one-sided conditional law, which a Gaussian at its mode fits badly.", "",
             *head(["aimed below", "design", "found below", "objective", "converged", "CL", "V", "sigma",
                    "Var(ETA_CL)", "Var(ETA_V)"]),
             f"| – | *truth* | – | – | – | {truth} |"]
    for row in rows:
        objective = "Laplace" if row["nodes"] == 1 else f"quadrature, {row['nodes']} nodes"
        cells = [f"{row['target_fraction']:.0%}", NAMES[row["design"]], f"{row['below_limit']:.0%}", objective]
        cells += ["failed"] + ["–"] * 5 if "error" in row else [
            "yes" if row["converged"] else "no",
            *(f"{row[k]:.3g}" for k in ("CL", "V", "sigma", "omega_cl", "omega_v"))]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(report, rows=None):
    head = lambda names: ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]  # noqa: E731
    n = report["settings"]["replicates"]
    smoke = report["mode"] == "smoke"
    figure = "assets/efficiency-smoke.png" if smoke else "assets/efficiency.png"
    lines = [
        "# Designs under a limit of quantification (issue #51)", "",
        "<!-- Rendered by validation/scripts/censored_design.py from its report. Do not edit by hand. -->", "",
        "One-compartment intravenous bolus with random effects on CL and V and proportional error. The "
        "sparse schedule has three samples in 40 subjects, the rich one six in 24. Three designs are "
        "compared at each limit: the conventional one, the one a search picks when it does not know the "
        "limit (`laplace_expected`), and the one it picks when the limit is declared "
        "(`adaptive_gauss_hermite_expected_under_declared_limits`, "
        f"{NODES} nodes for each random effect). Each limit was fixed before any search, as the "
        f"quantile of the conventional design's records. Every design is simulated {n} times on common "
        "keys, reported under the limit and refitted.", ""]
    if smoke:
        lines += ["**Smoke run.** It shows that every arm runs. Its numbers are not evidence.", ""]
    lines += [f"![Predicted and realized precision of each design]({figure})", "",
              "## Criterion and denominators", "",
              "The criterion is the log-determinant of the reported records' expected information, so "
              "larger is better. The score shift is how far the mean of the operator's scores moves the "
              "estimate it moves most; it is zero where the operator scores the records' own law "
              "([docs/observation-limits.md](../../docs/observation-limits.md)). It is printed with its Monte "
              "Carlo error and marked material above a quarter of a standard error and four of those "
              "errors. Fits that did not converge stay in the count.", "",
              *head(["schedule", "aimed below", "limit (mg/L)", "design", "times (h)", "expected below",
                     "criterion", "score shift (SE)", "converged", "covariance", "ran away"])]
    for cell in report["cells"]:
        for key in order(cell):
            d = cell["designs"][key]
            c = d["denominators"]
            lines.append("| " + " | ".join([
                cell["schedule"], f"{cell['target_fraction']:.0%}",
                "none" if cell["lloq"] is None else f"{cell['lloq']:g}",
                NAMES[key] if cell["lloq"] is not None or key == "baseline" else "searched",
                ", ".join(f"{t:.1f}" for t in d["times"]),
                "–" if d["expected_below_limit"] is None else f"{d['expected_below_limit']:.0%}",
                number(d["criterion"]), shift(d["score_shift"]), f"{c['converged']}/{c['requested']}",
                f"{c['covariance_succeeded']}/{c['requested']}", str(c["boundary_or_runaway"])]) + " |")
    lines += ["", "## Precision and coverage", "",
              "Bias is the mean error of the converged estimates on the log scale and SD their spread, "
              "beside the standard error the design's own information predicted. The refits are by "
              "`LaplaceContinuous`. Coverage is of the fits' 95% Wald intervals (observed "
              "Hessian), over the fits that have one. A binomial standard error at 95% is "
              f"{100 * math.sqrt(0.05 * 0.95 / n):.1f} points.", "",
              *head(["schedule", "aimed below", "design"] + [f"{p}: {x}" for p in LABELS.values()
                                                              for x in ("bias", "SD", "predicted", "coverage")])]
    for cell in report["cells"]:
        for key in order(cell):
            row = [cell["schedule"], f"{cell['target_fraction']:.0%}",
                   NAMES[key] if cell["lloq"] is not None or key == "baseline" else "searched"]
            for p in LABELS:
                s = cell["designs"][key]["parameters"][p]
                cover = s["coverage_given_covariance"]
                bias = s["bias"] if s["sd"] is not None else None
                row += ["–" if bias is None else f"{bias:+.3f}", number(s["sd"], 3), number(s["predicted_se"], 3), "–" if cover is None else f"{cover:.1%}"]
            lines.append("| " + " | ".join(row) + " |")
    if rows:
        lines += estimator_table(rows, head)
    lines += ["", "Run it with `just on-demand censored-design`.", ""]
    return "\n".join(lines)


def plot(report, path):
    """SD of log CL: realized (points) and predicted (lines), by design, against the aimed fraction."""
    import matplotlib.pyplot as plt

    style.use()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0), sharex=True)
    keys = ("baseline", "ignoring", "selected")
    for column, schedule in enumerate(("sparse", "rich")):
        cells = [c for c in report["cells"] if c["schedule"] == schedule]
        for row, parameter in enumerate(("log_CL", "log_V")):
            ax = axes[row][column]
            for i, key in enumerate(keys):
                points = []
                for c in cells:
                    # With no limit the search that ignores it is the search.
                    d = c["designs"].get(key) or (c["designs"].get("selected") if key == "ignoring" else None)
                    if d and d["parameters"][parameter]["sd"] is not None:
                        s = d["parameters"][parameter]
                        points.append((100 * c["target_fraction"], s["sd"], s["predicted_se"], s["count"]))
                if not points:
                    continue
                x, sd, predicted, count = (np.array(v, dtype=float) for v in zip(*points))
                ax.plot(x, predicted, color=f"C{i}", lw=1.4)
                error = sd / np.sqrt(2 * np.maximum(count - 1, 1))
                ax.errorbar(x + 1.2 * (i - 1), sd, yerr=1.96 * error, color=f"C{i}", fmt="o", ms=5, lw=1, label=NAMES[key])
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(f"{schedule} schedule")
            else:
                ax.set_xlabel("conventional records below the limit (%)")
            if column == 0:
                ax.set_ylabel(f"SD of ln {LABELS[parameter]}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="0.75", marker="o", ls="", label="realized, 95% interval"),
                plt.Line2D([], [], color="0.75", lw=1.4, label="predicted by the declared-limit information")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, title=None)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".", type=pathlib.Path)
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--estimators", action="store_true",
                        help="refit the large data sets alone, at the designs of the full report")
    options = parser.parse_args()
    root = options.root.resolve()
    folder = options.output or root / "validation/censored_design"
    if options.check:
        report = json.loads((folder / "reports/censored_design.json").read_text())
        rows = json.loads((folder / "reports/estimators.json").read_text())["rows"]
        if (folder / "README.md").read_text() != evidence_tier._stamped(render(report, rows), "full"):
            sys.exit("validation/censored_design/README.md is not what its report renders")
        return
    smoke = options.mode == "smoke"
    settings = {"draws": 48, "starts": 2, "replicates": 4} if smoke else {"draws": 256, "starts": 4, "replicates": 200}
    binary = (options.binary or root / "target/release/mantra").resolve()
    path = evidence_tier.report_path(folder / "reports", "censored_design", options.mode)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        if options.estimators:
            report = json.loads(path.read_text())
        else:
            report = evidence_provenance.stamp(
                {"mode": options.mode, "settings": settings, "cells": study(binary, scratch, settings)}, root)
            write(path, report)
        rows = estimators(binary, scratch, report["cells"], 60 if smoke else 1000)
    write(evidence_tier.report_path(folder / "reports", "estimators", options.mode),
          evidence_provenance.stamp({"mode": options.mode, "rows": rows}, root))
    plot(report, evidence_tier.asset_path(folder / "assets", "efficiency", "png", options.mode))
    evidence_tier.write_readme(folder, options.mode, render(report, rows), RECIPE)


if __name__ == "__main__":
    main()
