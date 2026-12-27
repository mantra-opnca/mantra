#!/usr/bin/env python3
"""Issue #378: does scoring a support at declared design points as well (the complexity rule
`teacher_discrepancy_at_design`) choose better effect expressions than the subjects' rows alone?

Both rules read the same typed samples of the same cross-fitted teacher; every rule's LASSO
selection is refitted under `LaplaceContinuous`, with held-out folds. Two parts:

- simulated populations of issue #227's study (its seeds, simulator and teacher), one cell added
  whose inputs are nearly tied, where the function is known;
- the propofol example, the case the issue reports, where only the teacher can be compared with.

The factors are 1.5 in both places, issue #227's own, fixed before any run. Fits are counted
apart by stage: the teacher on every subject, its folds, the refits and their folds.

    sindy_effect_design_rule.py ROOT --mode smoke|full [--output DIR] [--check]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import sindy_effect_population as population  # noqa: E402
import sindy_effect_propofol as propofol  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    FIT_STAGES, LAYER, REFIT_REQUEST_SCHEMA, ROOT, class_support, count_refit, fit_counts,
    function_error, proposal_request, proposal_values, read_json, run, write_json)

SEED = 227
AT_DESIGN = "teacher_discrepancy_at_design"
RULES = ("teacher_discrepancy", AT_DESIGN)
LABEL = {"teacher_discrepancy": "rows alone", AT_DESIGN: "rows and design points"}
CELLS = {
    "base": {}, "null": {"truth": "null"}, "few_subjects": {"n": 40},
    "sparse_sampling": {"times": "sparse"}, "narrow_coverage": {"crcl_range": (60.0, 100.0)},
    "correlated_inputs": {"correlation": 0.7}, "tied_inputs": {"correlation": 0.95},
}
SETTINGS = {
    "smoke": {"cells": ["null", "tied_inputs"], "replicates": 1, "workers": 2, "threads": 4,
              "folds": 5, "resamples": 10, "network_iterations": 0, "propofol": "smoke"},
    "full": {"cells": list(CELLS), "replicates": 20, "workers": 3, "threads": 4, "folds": 5,
             "resamples": 100, "network_iterations": 0, "propofol": "full"},
}


def selected_item(document):
    return next(p for p in document["proposals"]
                if any(s["solver"] == "lasso" and s["selected"] for s in p["sources"]))


def refitted(entry):
    """The refitted function's terms and coefficients; the constant is the clearance's own."""
    values = {p["id"]: p["value"] for p in entry["parameters"]}
    return {"constant": 0.0, "coefficients": [
        {"term": p["term"], "value": values[p["id"]]}
        for p in entry["lowered"] if p["role"] == "coefficient"]}


def propose_and_refit(work, rule, library, model, seed, settings, folds, fold_flags, counts):
    """One rule's proposal document, its LASSO selection's refit entry, and the request."""
    request = proposal_request(library, resamples=settings["resamples"], seed=seed, rule=rule)
    stem = work / f"compare.{rule}"
    write_json(f"{stem}.request.json", request)
    result, _ = run(["propose-effect", "propose", work / "samples.json", f"{stem}.request.json",
                     "--threads", settings["threads"], "--output", f"{stem}.json"])
    if result.returncode != 0:
        return None, None, request, f"propose: {result.stderr.strip()[-300:]}"
    document = read_json(f"{stem}.json")
    write_json(f"{stem}.refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA, "proposals": [selected_item(document)["index"]],
        "shape": "held", "max_iterations": 600, "comparators": [], "held_out": folds,
        "uncertainty": True})
    result, _ = run(["propose-effect", "refit", model, work / "events.json", f"{stem}.json",
                     f"{stem}.refit.request.json", "--fit", work / "teacher.fit.json", *fold_flags,
                     "--threads", settings["threads"], "--output", f"{stem}.refits.json"])
    if result.returncode != 0:
        return document, None, request, f"refit: {result.stderr.strip()[-300:]}"
    entry = read_json(f"{stem}.refits.json")["entries"][0]
    count_refit(counts, entry)
    return document, entry, request, None


def arm_row(document, entry, failure):
    row = {"status": "completed" if failure is None else "failed", "failure": failure}
    if document is not None:
        solver = next(s for s in document["solvers"] if s["solver"] == "lasso")
        chosen = solver["path"][solver["chosen"]]
        row.update(selected=solver["selected"], rule_met=solver["rule_met"],
                   criterion=chosen["criterion"], design_criterion=chosen.get("design_criterion"),
                   design_score=document.get("design_score"))
    if entry is not None:
        row.update(refit_status=entry["status"], held_out_score=entry["held_out"]["score"])
    return row


def simulated(name, index, settings, work):
    cell = {**population.BASE_CELL, **CELLS[name]}
    seed = SEED + 17 * len(name)
    work.mkdir()
    base = population.replicate(cell, index, settings, work, seed)
    row = {"cell": name, "replicate": index, "status": base["status"], "failure": base["failure"],
           "fits": base["fits"], "arms": {}}
    if base["status"] != "completed":
        return row
    counts = fit_counts()
    samples = read_json(work / "samples.json")
    truth = population.TRUTHS[cell["truth"]]
    subjects = [r for r in samples["rows"] if r["context"]["kind"] == "subject_baseline"]
    at = {n: np.array([r["inputs"][k]["value"] for r in subjects]) for k, n in enumerate(("WT", "CRCL"))}
    design = [r for r in samples["rows"] if r["context"]["kind"] == "design_point"]
    points = {n: np.array([r["inputs"][k]["value"] for r in design]) for k, n in enumerate(("WT", "CRCL"))}
    inside = np.all([(points[n] >= at[n].min()) & (points[n] <= at[n].max()) for n in at], axis=0)
    points = {n: v[inside] for n, v in points.items()}
    flags = [x for k in range(settings["folds"]) if (work / "folds" / f"fit_{k}.json").exists()
             for x in ("--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}")]
    for rule in RULES:
        document, entry, request, failure = propose_and_refit(
            work, rule, population.LIBRARIES[cell["library"]], work / "teacher.model.json",
            seed + index, settings, {"folds": settings["folds"], "seed": seed + index}, flags, counts)
        arm = arm_row(document, entry, failure)
        if document is not None:
            arm["class_support_recovered"] = (
                class_support(document, arm["selected"]) == class_support(document, truth["terms"]))
        if entry is not None and entry["status"] != "failed":
            item = refitted(entry)
            arm["error_at_subjects"] = function_error(
                proposal_values(samples, request, item, at), truth["f"](at))
            arm["error_at_design"] = function_error(
                proposal_values(samples, request, item, points), truth["f"](points))
        row["arms"][rule] = arm
    row["fits_compared"] = counts
    return row


def propofol_part(settings, work):
    """The published data: the example's own driver makes the teacher, its folds and samples."""
    work.mkdir()
    started = time.perf_counter()
    done = subprocess.run([sys.executable, str(Path(propofol.__file__)), str(ROOT), "--mode",
                           settings["propofol"], "--work", str(work), "--arms", "standard"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        return {"status": "failed", "failure": done.stderr.strip()[-400:]}
    base = read_json(work / "report.json")
    out = {"status": base["status"], "failure": base["failure"], "source": base["source"],
           "subjects": base["data"]["subjects"], "fits": base["fits"], "libraries": {}}
    if base["status"] != "completed":
        return out
    own = {**settings, **{k: propofol.SETTINGS[settings["propofol"]][k] for k in ("resamples", "threads")}}
    folds = propofol.SETTINGS[settings["propofol"]]["folds"]
    flags = [x for k in range(folds) if (work / "folds" / f"fit_{k}.json").exists()
             for x in ("--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}")]
    samples, curves, counts = read_json(work / "samples.json"), base["teacher"]["curves"], fit_counts()
    out["teacher_curves"] = curves
    slices = {
        "weight": ({"WT": np.array(curves["WT"]["grid"]),
                    "AGE": np.full(len(curves["WT"]["grid"]), propofol.AGE_REF)}, curves["WT"]["teacher"]),
        "age": ({"WT": np.full(len(curves["AGE"]["grid"]), propofol.WT_REF),
                 "AGE": np.array(curves["AGE"]["grid"])}, curves["AGE"]["teacher"]),
        "bands": ({"WT": np.array([p[0] for p in curves["bands"]["points"]]),
                   "AGE": np.array([p[1] for p in curves["bands"]["points"]])},
                  curves["bands"]["teacher"])}
    for library in ("standard", "maturation"):
        out["libraries"][library] = {}
        for rule in RULES:
            document, entry, request, failure = propose_and_refit(
                work, rule, propofol.LIBRARIES[library], work / "teacher.model.json", 2273, own,
                {"folds": folds, "seed": 2272}, flags, counts)
            arm = arm_row(document, entry, failure)
            for label, item in (("proposal", document and selected_item(document)),
                                ("refit", entry and entry["status"] != "failed" and refitted(entry))):
                if item:
                    values = {k: proposal_values(samples, request, item, at) for k, (at, _) in slices.items()}
                    arm[f"{label}_curves"] = {k: v.tolist() for k, v in values.items()}
                    arm[f"{label}_rms_from_teacher"] = {
                        k: float(np.sqrt(np.mean((v - np.array(slices[k][1])) ** 2)))
                        for k, v in values.items()}
            out["libraries"][library][rule] = arm
    out["fits_compared"] = counts
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def study(mode):
    settings = SETTINGS[mode]
    report = {"schema_version": "mantra.effect-discovery-design-rule-study/v1", "mode": mode,
              "factor": 1.5, "design_factor": 1.5, "settings": settings}
    with tempfile.TemporaryDirectory(prefix="sindy_design_rule_") as scratch:
        scratch = Path(scratch)
        # The one long part first, so a failure there shows early.
        report["propofol"] = propofol_part(settings, scratch / "propofol")
        print(f"propofol: {report['propofol']['status']} {report['propofol']['failure'] or ''}", flush=True)

        def one(job):
            name, index = job
            try:
                row = simulated(name, index, settings, scratch / f"{name}_{index}")
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                row = {"cell": name, "replicate": index, "status": "failed", "arms": {},
                       "failure": f"{type(error).__name__}: {error}", "fits": fit_counts()}
            print(f"{name} replicate {index}: {row['status']} {row['failure'] or ''}", flush=True)
            return row
        jobs = [(n, k) for n in settings["cells"] for k in range(settings["replicates"])]
        with ThreadPoolExecutor(settings["workers"]) as pool:
            report["rows"] = list(pool.map(one, jobs))
    evidence_provenance.stamp(report, ROOT)
    return report


def median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summary(report):
    """Per cell and rule; a replicate that failed, or an arm that did, counts against its share."""
    out = {}
    for name in report["settings"]["cells"]:
        rows = [r for r in report["rows"] if r["cell"] == name]
        out[name] = {"planned": len(rows)}
        for rule in RULES:
            arms = [r["arms"].get(rule, {}) for r in rows]
            share = lambda key: sum(bool(a.get(key)) for a in arms) / len(arms)  # noqa: E731
            out[name][rule] = {
                "refitted": sum(a.get("refit_status") == "converged" for a in arms) / len(arms),
                "rule_met": share("rule_met"), "recovered": share("class_support_recovered"),
                "constant": sum(a.get("selected") == [] for a in arms) / len(arms),
                "terms": median([len(a["selected"]) if "selected" in a else None for a in arms]),
                "error_at_subjects": median([a.get("error_at_subjects") for a in arms]),
                "error_at_design": median([a.get("error_at_design") for a in arms])}
        pairs = [(r["arms"][RULES[0]], r["arms"][RULES[1]]) for r in rows if len(r["arms"]) == 2]
        out[name]["changed"] = sum(a.get("selected") != b.get("selected") for a, b in pairs) / len(rows)
        out[name]["held_out_difference"] = median(
            [b["held_out_score"] - a["held_out_score"] for a, b in pairs
             if a.get("held_out_score") is not None and b.get("held_out_score") is not None])
    return out


def number(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render(report):
    mode = report["mode"]
    lines = [
        "# A complexity rule that also reads design points (#378)", "",
        "<!-- Rendered by `validation/scripts/sindy_effect_design_rule.py`. Do not edit by hand. -->", "",
        "`teacher_discrepancy` admits an expression that agrees with the teacher on the subjects' rows.",
        "Where two inputs move together, it can load one input's effect onto the other.",
        "`teacher_discrepancy_at_design` also asks that the expression, still fitted on the subjects",
        "alone, stays close to the teacher at declared points where the inputs vary apart. Points",
        "outside the fitted ranges are counted and never scored. Contract: `docs/effect-discovery.md`,",
        "section 6. Both factors are 1.5, fixed before any run.", "",
        "## Known functions", "",
        f"{report['settings']['replicates']} simulated populations a cell, from issue #227's simulator; "
        "`tied_inputs` (correlation 0.95) is new here. Shares are over every planned replicate. The",
        "error is the refitted function's distance from the truth over the truth's own spread (in 0.1",
        "chart units for the null).", "",
        "| Cell | Rule | Refit converged | Right terms | Rule met | Median terms | Error at subjects | Error at design points |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|"]
    table = summary(report)
    for name, cell in table.items():
        for rule in RULES:
            a = cell[rule]
            lines.append(f"| `{name}` | {LABEL[rule]} | {number(a['refitted'], 2)} | {number(a['recovered'], 2)} | {number(a['rule_met'], 2)} "
                         f"| {number(a['terms'], 1)} | {number(a['error_at_subjects'])} | {number(a['error_at_design'])} |")
    lines += ["", "| Cell | Selections the new rule changed | Median held-out difference (new minus old, nats per subject) |",
              "|:---|---:|---:|"]
    lines += [f"| `{n}` | {number(c['changed'], 2)} | {number(c['held_out_difference'], 4)} |" for n, c in table.items()]
    part = report["propofol"]
    lines += ["", "## Propofol", ""]
    if part["status"] != "completed":
        lines.append(f"The propofol part failed and is counted so: {part['failure']}")
    else:
        lines += [
            f"{part['subjects']} subjects, the example of `README.md`. The truth is not known: the distances are from",
            "the teacher, in log clearance, along each covariate with the other at its reference, and at the",
            "median weight and age of each age band.", "",
            "| Library | Rule | Selected | Rule met | Along weight | Along age | At the age bands | Refit along weight | Refit along age | Held out |",
            "|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|"]
        for library, arms in part["libraries"].items():
            for rule, a in arms.items():
                p, r = a.get("proposal_rms_from_teacher") or {}, a.get("refit_rms_from_teacher") or {}
                lines.append(
                    f"| {library} | {LABEL[rule]} | {', '.join(f'`{t}`' for t in a.get('selected') or []) or 'constant'} "
                    f"| {'yes' if a.get('rule_met') else 'no'} | {number(p.get('weight'))} | {number(p.get('age'))} "
                    f"| {number(p.get('bands'))} | {number(r.get('weight'))} | {number(r.get('age'))} "
                    f"| {number(a.get('held_out_score'), 4)} |")
        lines += ["", f"![The propofol effect along each covariate](assets/design-rule{'' if mode == 'full' else '-smoke'}.png)"]
    lines += ["", "## Where fits are lost", "",
              "Issue #227 counted every fit in one pair of numbers. Apart by stage:", "",
              "| Stage | Planned | Failed | Not converged |", "|:---|---:|---:|---:|"]
    total = fit_counts()["by_stage"]
    for row in [*report["rows"], part]:
        for counts in (row.get("fits"), row.get("fits_compared")):
            for stage in FIT_STAGES if counts else ():
                for key in total[stage]:
                    total[stage][key] += counts["by_stage"][stage][key]
    words = {"teacher_full": "teacher, every subject", "teacher_fold": "teacher, cross-fitting folds",
             "refit_full": "refits, every subject", "refit_fold": "refits, held-out folds"}
    lines += [f"| {words[s]} | {t['planned']} | {t['failed']} | {t['unconverged']} |" for s, t in total.items()]
    lost = [r for r in report["rows"] if r["status"] != "completed"]
    lines += ["", f"{len(lost)} of {len(report['rows'])} replicates did not complete."]
    lines += [f"- `{r['cell']}` {r['replicate']}: {r['failure']}" for r in lost]
    return "\n".join(lines) + "\n"


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style
    dashboard_style.use()
    part = report["propofol"]
    if part["status"] != "completed":
        return
    curves = part["teacher_curves"]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="row", constrained_layout=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for r, (library, arms) in enumerate(part["libraries"].items()):
        for c, (key, name, label) in enumerate((("WT", "weight", "Weight (kg), at the reference age"),
                                                ("AGE", "age", "Age (years), at the reference weight"))):
            axis = axes[r][c]
            axis.plot(curves[key]["grid"], curves[key]["teacher"], "o", color="0.85", ms=5, label="teacher")
            for k, rule in enumerate(RULES):
                shown = arms[rule].get("proposal_curves")
                if shown:
                    axis.plot(curves[key]["grid"], shown[name], color=colors[k], lw=2,
                              ls=("--", "-")[k], label=LABEL[rule])
            axis.set_xscale("log")
            axis.set_title(f"{library.capitalize()} library", loc="left")
            if r == 1:
                axis.set_xlabel(label)
            if c == 0:
                axis.set_ylabel("Effect on log clearance")
    axes[0][0].legend(loc="best")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", choices=list(SETTINGS), default="full")
    parser.add_argument("--output", type=Path, help="write here; the smoke mode's only place")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--render", action="store_true", help="page and figure from the report")
    args = parser.parse_args()
    if args.mode == "smoke" and args.output is None:
        parser.error("--mode smoke writes no evidence; give --output")
    folder = args.output or LAYER
    source, page = folder / "reports" / "design_rule.json", folder / "DESIGN_RULE.md"
    if args.check:
        if page.read_text() != render(json.loads(source.read_text())):
            sys.exit(f"{page} is not what its report renders")
        return
    if not args.render:
        source.parent.mkdir(parents=True, exist_ok=True)
        write_json(source, study(args.mode))
    report = json.loads(source.read_text())
    page.write_bytes(render(report).encode())
    plot(report, folder / "assets" / f"design-rule{'' if report['mode'] == 'full' else '-smoke'}.png")


if __name__ == "__main__":
    main()
