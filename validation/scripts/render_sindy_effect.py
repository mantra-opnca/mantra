#!/usr/bin/env python3
"""Render the tables of `validation/sindy_effect_functions/README.md` (full tier) or
`README.smoke.md` (smoke tier) from the study's reports (issue #227).

The gate table and the decision are computed here from the reports and the preregistered
`protocol.json` (`sindy_effect_gates.py`); the protocol's digest is checked first, so a limit
edited after it was frozen fails the render. `--check` writes nothing and fails where the page
differs from what the reports render.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, asset_name, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from sindy_effect_gates import (  # noqa: E402
    CONVENTIONAL, PRIMARY_SOLVER, best_conventional, engine_rows, entry_of, evaluate, fraction,
    held_out_difference, median, population_primary, solver_of)

TITLE = "Sparse-library proposals for empirical effect functions (issue #227)"
FULL_RECIPE = "on-demand sindy-effect-study"
EXPERIMENTS = ("engine", "population", "dosing", "series")


def fail(message):
    sys.exit(f"render_sindy_effect.py: {message}")


def number(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}" if abs(value) < 1e-3 and value != 0 else f"{value:.{digits}f}"


def share(flags):
    value, n = fraction(flags)
    return "n/a" if value is None else f"{round(value * n)}/{n}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(":---" if k == 0 else "---:" for k in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def load(layer, mode):
    reports = {}
    for name in EXPERIMENTS:
        path = report_path(layer / "reports", name, mode)
        if path.exists():
            reports[name] = json.loads(path.read_text())
    return reports


def check_protocol(layer):
    protocol = json.loads((layer / "protocol.json").read_text())
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    if protocol["frozen_digest"] != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest():
        fail("protocol.json was edited after it was frozen: record the change as an amendment "
             "and its new digest")
    return protocol


def stamp_block(reports, mode):
    lines = []
    for name, report in reports.items():
        dirty = " (working tree dirty)" if report.get("working_tree_dirty") else ""
        lines.append(f"- `{name}`: `{str(report.get('head'))[:8]}`{dirty}")
    heads = {r.get("head") for r in reports.values()}
    if mode == "full" and (len(heads) > 1 or any(r.get("working_tree_dirty") for r in reports.values())):
        fail("the full-tier reports must be stamped at one clean revision")
    return "Reports and the revision each was made at:\n\n" + "\n".join(lines)


def outcome_block(result, mode):
    if mode == "smoke":
        return ("The smoke tier runs every experiment at a size that gates nothing. The limits "
                "below are the full tier's, applied to it only to show the table.")
    lines = [f"**Decision: `{result['decision']}`**"]
    if result["no_go"]:
        lines.append("No-go conditions met: " + "; ".join(result["no_go"]) + ".")
    if result["not_met"]:
        lines.append("Limits not met: " + ", ".join(f"`{g}`" for g in result["not_met"]) + ".")
    met, n = result["rule_met"]
    if met is not None:
        lines.append(f"The discrepancy rule was met (a support within 1.5 times the teacher's "
                     f"variance was on the path) in {round(met * n)} of {n} primary runs with an "
                     "uncertain teacher; this gates nothing.")
    stage = result["stage_c"]
    lines.append(
        f"Stage C (the alternating method): {'triggered' if stage['triggered'] else 'not triggered'}"
        f" ({len(stage['cells_exceeding'])} of {stage['cells']} well-specified cells exceed the "
        "preregistered held-out gap, and the trigger also requires every limit to be met).")
    return "\n\n".join(lines)


def gates_block(result):
    rows = [[g["group"], f"`{g['gate']}`", g["declared"], number(g["value"]), g["verdict"],
             "" if g["n"] is None else g["n"], g["note"] or ""] for g in result["gates"]]
    return table(["Group", "Gate", "Declared", "Value", "Verdict", "n", "Note"], rows)


def engine_block(engine):
    """Per fixture and teacher noise: what each solver recovered under each rule."""
    rows = []
    fixtures = list(engine["fixtures"])
    arms = [("lasso", None), ("stlsq", None), ("lasso", "one_se")]
    for name in fixtures:
        kind = engine["fixtures"][name]["kind"]
        for noise in engine["noise"]:
            cells = []
            for solver, rule in arms:
                if rule == "one_se" and noise == 0:
                    cells += ["", ""]
                    continue
                picked = engine_rows(engine, kinds=(kind,), noisy=noise > 0, solver=solver, rule=rule)
                picked = [(r, s) for r, s in picked if r["fixture"] == name and r["noise"] == noise]
                flags = [s["class_support_recovered"] if s else False for _, s in picked]
                if engine["fixtures"][name]["terms"] is None:
                    recovered = "truth absent"
                else:
                    recovered = share(flags)
                cells += [recovered, number(median([s["error_vs_truth"] for _, s in picked if s]))]
            rows.append([name, kind, noise, *cells])
    headers = ["Fixture", "Kind", "Teacher noise",
               "LASSO: class support recovered", "LASSO: error vs truth",
               "Thresholding: recovered", "Thresholding: error vs truth",
               "LASSO, one-SE rule: recovered", "LASSO, one-SE: error vs truth"]
    return table(headers, rows)


def invariance_block(engine):
    done = [r for r in engine["rows"] if r["status"] == "completed"]
    failed = len(engine["rows"]) - len(done)
    compared = sum(r["oracle"]["path_settings_compared"] for r in done)
    rows = [
        ["Engine runs (completed / planned)", f"{len(done)}/{len(engine['rows'])}"],
        ["Largest coefficient difference from the oracle (well-conditioned supports)",
         number(max((r["oracle"]["coefficient_rel"] for r in done), default=None))],
        ["Largest fitted-value difference from the oracle",
         number(max((r["oracle"]["fitted_rel"] for r in done), default=None))],
        ["Proposals on a support with condition number above 1e4",
         sum(r["oracle"]["ill_conditioned_supports"] for r in done)],
        ["Path settings whose support differs from the oracle's",
         f"{sum(len(r['oracle']['path_mismatches']) for r in done)}/{compared}"],
        ["Path settings undecided (within rounding of a threshold)",
         sum(r["oracle"]["path_undecided"] for r in done)],
        ["LASSO path settings the oracle's coordinate descent did not settle on (not compared)",
         sum(r["oracle"]["path_oracle_unsettled"] for r in done)],
        ["Documents identical at 1, 2 and 8 threads",
         number(engine["thread_invariance"]["bitwise_identical"])],
    ]
    for solver in ("lasso", "stlsq"):
        units = [next(s for s in r["solvers"] if s["solver"] == solver) for r in engine["units_change"]]
        rows.append([f"Change of units, {solver}: identical support",
                     share([u["identical_support"] for u in units])])
        rows.append([f"Change of units, {solver}: largest coefficient difference",
                     number(max((u["coefficient_rel"] for u in units), default=None))])
    chart = engine["chart_change"]
    rows.append(["Change of an input's chart: another library, another search (terms differ)",
                 share([c["identity"]["terms"] != c["log"]["terms"] for c in chart])])
    assert failed == sum(r["status"] != "completed" for r in engine["rows"])
    return table(["Quantity", "Value"], rows)


def population_block(population):
    rows = []
    for name, cell in population["cells"].items():
        done = [r for r in cell["rows"] if r["status"] == "completed"]
        primary = [population_primary(r) for r in done]
        form = best_conventional(cell)
        is_null = cell["cell"]["truth"] == "null"
        rows.append([
            name, f"{len(done)}/{cell['planned']}",
            number(median([r["teacher"]["error_vs_truth"] for r in done])),
            share([s["nonconstant"] for s, _ in primary]) if is_null
            else share([s["class_support_recovered"] for s, _ in primary]),
            number(median([s["selected_class_support_frequency"] for s, _ in primary])),
            number(median([e["error_vs_truth"] for _, e in primary if e])),
            number(median([held_out_difference(r, "true_form") for r in done])),
            f"{number(median([held_out_difference(r, form) for r in done]))} ({form})" if form else "n/a",
            number(median([held_out_difference(r, "teacher") for r in done])),
            number(median([held_out_difference(r, "null") for r in done])),
        ])
    headers = ["Cell", "Replicates completed", "Teacher error vs truth",
               "Class support recovered (null: nonconstant)", "Selected class-support frequency",
               "Refit error vs truth", "Held-out vs true form", "Held-out vs best conventional",
               "Held-out vs teacher", "Held-out vs null"]
    return table(headers, rows)


def sensitivity_block(population):
    rows = []
    for name, cell in population["cells"].items():
        done = [r for r in cell["rows"] if r["status"] == "completed"]
        cells = [name]
        for key in ("proposal", "sensitivity_one_se"):
            for solver in ("lasso", "stlsq"):
                summaries = [next(s for s in r[key]["solvers"] if s["solver"] == solver) for r in done]
                flags = [s["nonconstant"] if cell["cell"]["truth"] == "null"
                         else s["class_support_recovered"] for s in summaries]
                cells.append(f"{share(flags)}; {number(median([len(s['selected']) for s in summaries]), 2)}")
        rows.append(cells)
    headers = ["Cell", "LASSO, teacher's uncertainty", "Thresholding, teacher's uncertainty",
               "LASSO, one-SE", "Thresholding, one-SE"]
    return ("Each entry: class support recovered (in the null cell, nonconstant proposals) over "
            "completed replicates; median number of terms.\n\n" + table(headers, rows))


def entries_block(population):
    cell = population["cells"].get("base")
    if cell is None:
        return "The base cell is not in this tier."
    done = [r for r in cell["rows"] if r["status"] == "completed"]
    names = ["proposal (primary)", "teacher", "null", *CONVENTIONAL, "true_form"]
    rows = []
    for name in names:
        entries = [population_primary(r)[1] if name == "proposal (primary)" else entry_of(r, name)
                   for r in done]
        entries = [e for e in entries if e]
        rows.append([
            name, share([e["status"] == "converged" for e in entries]),
            number(median([e["objective"] for e in entries])),
            number(median([e["held_out_score"] for e in entries]), 4),
            number(median([e["error_vs_truth"] for e in entries])),
            share([e["uncertainty_qualified"] for e in entries])])
    return table(["Entry (base cell)", "Converged", "Median objective", "Median held-out score",
                  "Median error vs truth", "Uncertainty qualified"], rows)


def control_block(population):
    rows = []
    for name, control in population["ebe_regression_control"].items():
        done = [r for r in control if r["status"] == "completed"]
        cell = population["cells"][name]
        primary = [population_primary(r)[1] for r in cell["rows"] if r["status"] == "completed"]
        rows.append([name, f"{len(done)}/{len(control)}",
                     share([r["class_support_recovered"] for r in done]),
                     number(median([r["error_vs_truth"] for r in done])),
                     number(median([e["error_vs_truth"] for e in primary if e]))])
    return table(["Cell", "Completed", "EBE regression: class support recovered",
                  "EBE regression: error vs truth", "Refitted proposal: error vs truth"], rows)


def cost_block(population):
    enumeration, base = population["enumeration"], population["cells"].get("base")
    if not enumeration or enumeration["status"] != "completed" or base is None:
        return "The enumeration cost was not measured in this tier."
    done = [r for r in base["rows"] if r["status"] == "completed"]
    stage = lambda key: number(median([r["seconds"].get(key) for r in done]), 3)  # noqa: E731
    discovery = median([sum(v for k, v in r["seconds"].items() if k != "total") for r in done])
    fits = median([r["fits"]["planned"] for r in done])
    rows = [
        ["Teacher fits (every subject and each fold), s", stage("teacher_fits")],
        ["Sampling, s", stage("sample")],
        ["Proposal search under both rules, with resamples, s", stage("propose")],
        ["Refits and held-out training fits, s", stage("refit")],
        ["Discovery, total, s", number(discovery, 3)],
        ["Population fits per replicate", number(fits)],
        ["Library terms", enumeration["library_terms"]],
        ["Supports up to the largest retained proposal's size", enumeration["supports"]],
        ["Supports refitted directly (a keyed sample)", enumeration["sampled"]],
        ["Seconds per direct refit", number(enumeration["seconds_per_refit"], 3)],
        ["Enumeration, s" + (" (extrapolated)" if enumeration["extrapolated"] else ""),
         number(enumeration["enumeration_seconds"], 3)],
        ["Discovery over enumeration", number(discovery / enumeration["enumeration_seconds"], 3)],
        ["Threads", enumeration["threads"]],
    ]
    return ("Wall time on a machine that was not quiet; the fit counts are beside it. The "
            "enumeration refits carry no held-out folds or uncertainty step, which favours it.\n\n"
            + table(["Quantity (base cell, medians)", "Value"], rows))


def dosing_block(dosing):
    rows = []
    for truth in ("falling", "constant"):
        picked = [r for r in dosing["rows"] if r["truth"] == truth]
        done = [r for r in picked if r["status"] == "completed"]
        primary = [solver_of(r) for r in done]
        proposal = [entry_of(r, f"proposal_{solver_of(r)['proposal']}") for r in done]
        difference = lambda name: number(median([  # noqa: E731
            e["held_out_score"] - entry_of(r, name)["held_out_score"]
            for r, e in zip(done, proposal)
            if e and e["held_out_score"] is not None and entry_of(r, name)
            and entry_of(r, name)["held_out_score"] is not None]))
        rows.append([
            truth, f"{len(done)}/{len(picked)}",
            number(max((r["oracle"].get("largest_relative") or 0.0 for r in picked), default=None)),
            share([r.get("circular_proposal_refused") for r in picked]),
            share([s["nonconstant"] for s in primary]) if truth == "constant"
            else share([s["class_support_recovered"] for s in primary]),
            number(median([e["error_vs_truth"] for e in proposal if e])),
            difference("true_form"), difference("emax"), difference("teacher"), difference("null")])
    headers = ["Truth", "Completed", "Engine vs recursion (largest relative)",
               "Circular request refused", "Class support recovered (constant: nonconstant)",
               "Refit error vs truth", "Held-out vs true form", "Held-out vs Emax form",
               "Held-out vs teacher", "Held-out vs constant F"]
    return table(headers, rows)


def series_block(series):
    done = [r for r in series["rows"] if r["status"] == "completed"]
    primary = [solver_of(r) for r in done]
    best = []
    for r in done:
        proposals = [e for e in r["entries"] if e["kind"] == "proposal" and e["held_out_score"] is not None]
        truth = entry_of(r, "true_form")
        if proposals and truth and truth["held_out_score"] is not None:
            best.append(proposals[0]["held_out_score"] - truth["held_out_score"])
    rows = [[
        f"{len(done)}/{len(series['rows'])}",
        number(max((r.get("oracle_largest_relative") or 0.0 for r in series["rows"]), default=None)),
        share([r["rows"]["inputs_are_the_declared_series_values"] for r in done]),
        share([s["class_support_recovered"] for s in primary]),
        number(median([s["error_vs_truth"] for s in primary])),
        number(median(best))]]
    return table(["Completed", "Engine vs closed form (largest relative)",
                  "Sampled inputs are the declared series values", "Class support recovered",
                  "Proposal error vs truth", "Held-out vs true form"], rows)


def optional(layer, stem):
    path = layer / "reports" / f"{stem}.json"
    return json.loads(path.read_text()) if path.exists() else None


def revision(report):
    dirty = " (working tree dirty)" if report.get("working_tree_dirty") else ""
    return f"Run at `{str(report.get('head'))[:8]}`{dirty}."


def pysindy_block(report):
    if report is None:
        return "Not run (`just on-demand sindy-effect-pysindy`)."
    versions = report["versions"]
    lines = [revision(report), "", table(["Quantity", "Value"], [
        ["PySINDy / scikit-learn / NumPy",
         f"{versions['pysindy']} / {versions['scikit_learn']} / {versions['numpy']}"],
        ["Fixtures compared", ", ".join(report["fixtures"])],
        ["Fixtures left out (interactions or repeated columns)", ", ".join(report["left_out"]) or "none"],
        ["Path settings giving the same support", f"{report['same_support']}/{report['compared']}"]])]
    return "\n".join(lines)


def srnet_block(report):
    if report is None:
        return "Not run (`just on-demand sindy-effect-srnet`)."
    rows = []
    for row in report["rows"]:
        if row.get("status") != "completed":
            rows.append([row["replicate"], row.get("status"), "", "", "", "", "",
                         (row.get("failure") or "")[:80]])
            continue
        refit, study = row.get("refit", {}), row.get("study", {})
        primary = study.get(study.get("primary"), {})
        rows.append([row["replicate"], row["status"], row.get("parameters_left", ""),
                     number(row.get("error_vs_truth")), refit.get("status", ""),
                     number(refit.get("held_out_score"), 4), number(primary.get("held_out_score"), 4),
                     number(study.get("true_form", {}).get("held_out_score"), 4)])
    done = sum(r.get("status") == "completed" for r in report["rows"])
    return "\n".join([
        revision(report) + f" {report['method'][0].upper()}{report['method'][1:]}. "
        f"Replicates completed: {done}/{len(report['rows'])}.", "",
        table(["Replicate", "Status", "Parameters kept", "Network error vs truth", "Refit",
               "Refitted network: held-out", "Primary proposal: held-out", "True form: held-out"], rows)])


def yes_no(flag):
    return "n/a" if flag is None else ("yes" if flag else "no")


def propofol_log_multiplier(entry, wt, age):
    """An entry's log clearance relative to its own value at 70 kg and 35 years, from the
    report's expression text at its estimates."""
    names = {"exp": math.exp, "log": math.log, "abs": abs, "covariate": lambda x: x,
             **entry["parameters"]}
    text = entry["expression"].replace("^", "**")
    value = lambda w, a: eval(text, {"__builtins__": {}}, {**names, "WT": w, "AGE": a})  # noqa: E731,S307
    return math.log(value(wt, age) / value(70.0, 35.0))


def propofol_teacher_distance(report):
    """Root mean square difference in log clearance between each refitted entry and the teacher,
    at the teacher's design points: along each input, and at the age bands' medians."""
    curves = report.get("teacher", {}).get("curves", {})
    if "bands" not in curves:
        return {}
    slices = [(w, 35.0) for w in curves["WT"]["grid"]] + [(70.0, a) for a in curves["AGE"]["grid"]]
    at_slices = curves["WT"]["teacher"] + curves["AGE"]["teacher"]
    rms = lambda entry, points, values: math.sqrt(sum(  # noqa: E731
        (propofol_log_multiplier(entry, *p) - v) ** 2 for p, v in zip(points, values)) / len(values))
    return {e["name"]: {"slices": rms(e, slices, at_slices),
                        "bands": rms(e, curves["bands"]["points"], curves["bands"]["teacher"])}
            for e in report.get("entries", []) if e["expression"] and e["status"] != "failed"}


def propofol_block(report):
    if report is None:
        return "Not run (`just on-demand sindy-effect-propofol`)."
    source, data, fits = report["source"], report.get("data", {}), report["fits"]
    lines = [revision(report), "", table(["Quantity", "Value"], [
        ["Source", f"`{source['repository']}` at `{source['commit'][:8]}`, `{source['file']}` "
                   f"({source['licence']}); fetched, never committed"],
        ["Subjects used / in the file", f"{data.get('subjects', 'n/a')}/{source['subjects_in_file']}"],
        ["Observations / doses", f"{data.get('observations', 'n/a')} / {data.get('doses', 'n/a')}"],
        ["Weight range (kg); age range (y)",
         f"{data.get('weight_range', 'n/a')}; {data.get('age_range', 'n/a')}"],
        ["Status", report["status"] + (f": {report['failure']}" if report["failure"] else "")],
        ["Fits planned / failed / not converged",
         f"{fits['planned']} / {fits['failed']} / {fits['unconverged']}"],
        ["Teacher (spline on weight and age) converged", yes_no(report.get("teacher", {}).get("converged"))]])]
    bands = [b for b in report.get("age_bands", []) if b["subjects"]]
    if bands:
        lines += ["", "Subjects by age band:", "", table(
            ["Age band", "Subjects", "Median age (y)", "Median weight (kg)"],
            [[b["band"], b["subjects"], number(b["median_age"], 2), number(b["median_weight"], 1)]
             for b in bands])]
    if report.get("arms"):
        lines += ["", "The arms. Each proposal is the LASSO path's under the teacher's uncertainty; "
                      "`shape` is what the refit does with a saturating term's half-value.", "",
                  table(["Arm", "Age terms offered beyond the standard ones", "Shape", "Selected (LASSO)",
                         "Selected (thresholding)"],
                        [[name, ", ".join(t.split(":", 1)[1] for t in arm["library_terms"]
                                          if "log_saturating" in t) or "none", arm["shape"],
                          *[", ".join(next((s["selected"] for s in arm["proposals"]["teacher_discrepancy"]
                                            if s["solver"] == solver), [])) or "constant"
                            for solver in ("lasso", "stlsq")]]
                         for name, arm in report["arms"].items()])]
    if report.get("entries"):
        names = [b["band"] for b in bands]
        lines += ["", "Held-out scores are nats per held-out subject, lower better, over all subjects "
                      "and within each age band.", "",
                  table(["Entry", "Terms", "Status", "Objective", "Held-out", *names,
                         "Uncertainty qualified"],
                        [[e["name"], ", ".join(e["terms"] or []) or "", e["status"],
                          number(e["objective"], 3), number(e["held_out_score"], 4),
                          *[number((e.get("held_out_by_age_band") or {}).get(n), 3) for n in names],
                          yes_no(e["uncertainty_qualified"])]
                         for e in report["entries"]])]
        distance = propofol_teacher_distance(report)
        if distance:
            before = {f"{arm}.proposal_{p['index']}": p["error_vs_teacher"]
                      for arm, body in report["arms"].items() for p in body["proposal_expressions"]}
            lines += ["", "Distance from the teacher. The first column is the proposal's relative "
                          "error on the subjects' own rows before the refit; the others are the "
                          "refitted entry's root mean square difference in log clearance at the "
                          "teacher's design points.", "",
                      table(["Entry", "Subjects' rows, before refit", "Along weight and along age",
                             "At the age bands' medians"],
                            [[name, number(before.get(name), 3), number(d["slices"], 3),
                              number(d["bands"], 3)] for name, d in distance.items()])]
        shapes = [(e["name"], k, v) for e in report["entries"] for k, v in e["parameters"].items()
                  if k.startswith(("XI_K", "K_"))]
        if shapes:
            lines += ["", "Estimated half-values (an age term's in units of the 35-year reference, a "
                          "weight term's of 70 kg):", "",
                      table(["Entry", "Parameter", "Estimate"],
                            [[name, f"`{k}`", number(v, 4)] for name, k, v in shapes])]
    return "\n".join(lines)


def figures_block(mode, layer):
    captions = [
        ("recovery", "Class-support recovery on analytic functions by teacher noise, for each "
                     "solver and complexity rule."),
        ("functions", "The base cell's first replicate: the truth, the teacher fitted on every "
                      "subject and the refitted proposal along each input."),
        ("held_out", "Held-out score of the refitted proposal against the true form, the best "
                     "conventional form and the teacher, by cell (nats per subject; below zero "
                     "favours the proposal)."),
        ("dosing", "Bioavailability against the pre-dose concentration: truth, teacher samples "
                   "and the refitted proposal."),
        ("propofol", "Propofol clearance relative to its own value at 70 kg and 35 years: along "
                     "weight and along age with the other input at its reference, and at each age "
                     "band's median weight and age, for the spline teacher at its design points "
                     "and four refitted forms."),
    ]
    lines = []
    for stem, caption in captions:
        name = asset_name(stem, "png", mode)
        if (layer / "assets" / name).exists():
            lines.append(f"![{caption}](assets/{name})\n\n{caption}")
    return "\n\n".join(lines) if lines else "No figure was drawn for this tier."


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "sindy_effect_functions"
    protocol = check_protocol(layer)
    reports = load(layer, args.mode)
    missing = [name for name in EXPERIMENTS if name not in reports]
    if missing:
        fail(f"no {args.mode} report for {', '.join(missing)}")
    result = evaluate(reports, protocol)
    blocks = {
        "stamp": stamp_block(reports, args.mode),
        "outcome": outcome_block(result, args.mode),
        "gates": gates_block(result),
        "engine": engine_block(reports["engine"]),
        "invariance": invariance_block(reports["engine"]),
        "population": population_block(reports["population"]),
        "sensitivity": sensitivity_block(reports["population"]),
        "entries": entries_block(reports["population"]),
        "control": control_block(reports["population"]),
        "cost": cost_block(reports["population"]),
        "dosing": dosing_block(reports["dosing"]),
        "series": series_block(reports["series"]),
        "figures": figures_block(args.mode, layer),
    }
    if args.mode == "full":
        blocks["pysindy"] = pysindy_block(optional(layer, "pysindy"))
        blocks["srnet"] = srnet_block(optional(layer, "srnet"))
        blocks["propofol"] = propofol_block(optional(layer, "propofol"))
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_sindy_effect.py")
    else:
        print("wrote", splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
