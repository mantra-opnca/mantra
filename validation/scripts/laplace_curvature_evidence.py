#!/usr/bin/env python3
"""Issue #271: the tables and figures of `validation/laplace_curvature/README.md`.

Reads `validation/laplace_curvature/reports/study.json` (written by `laplace_curvature_study.py`,
on demand) and the reports beside it, and rewrites the README's generated blocks and the figures
under `assets/`. It measures nothing. `--check` writes nothing and fails if the README is not what
the reports render to; `just validation` runs that, so a rerun of a study cannot leave the page
describing an older one.

Usage: laplace_curvature_evidence.py ROOT [--check]
"""

import fnmatch
import json
import re
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".").resolve()
CHECK = "--check" in sys.argv[1:]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from render_parallel_readmes import replace_block, table  # noqa: E402

HERE = ROOT / "validation/laplace_curvature"
REPORT = HERE / "reports/study.json"
ASSETS = HERE / "assets"
README = HERE / "README.md"
THRESHOLDS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
BANDS = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, math.inf)]
CORPORA = {
    "stiff": "stiff binding screens and rungs (`generic_ode`, 2 random effects)",
    "ravine": "issue #268's parent-metabolite fit (`matrix_exponential`, 3 random effects)",
    "calibration": "issue #252's calibration data sets (1 random effect)",
    "recipe": "the fit lines of `just validation` and the invariance gate",
    "structured": "occasion, group, group-occasion and mixture fixtures",
}
SCENARIOS = {"weak_sparse": "weak/sparse", "near_gaussian_control": "near-Gaussian control"}


def sig(value, digits=3):
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-3 or magnitude >= 1e5:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{max(0, digits - 1 - math.floor(math.log10(magnitude)))}f}"


def eigenvalues(fit):
    if "blocks" in fit:
        return [b["eigenvalue"] for b in fit["blocks"]]
    return fit.get("eigenvalues", [])


def least(fit):
    """The fit's most nearly singular block: (eigenvalue, name)."""
    if "blocks" in fit:
        if not fit["blocks"]:
            return None
        block = min(fit["blocks"], key=lambda b: b["eigenvalue"])
    else:
        block = fit.get("smallest")
        if not block:
            return None
    name = block["block"] + (f" (class {block['class']})" if block.get("class") else "")
    return block["eigenvalue"], name


def group_of(fit):
    """A corpus, with the calibration scenarios told apart."""
    if fit["corpus"] == "calibration":
        return f"calibration, {SCENARIOS[fit['scenario']]}"
    return fit["corpus"]


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def spearman(xs, ys):
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out, i = [0.0] * len(values), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = 0.5 * (i + j) + 1
            i = j + 1
        return out
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def oracle_rows(fits):
    """Every subject with an independent integral: (group, fit, row)."""
    rows = []
    for fit in fits:
        oracle = fit.get("oracle")
        if not oracle:
            continue
        for values in oracle["rows"]:
            row = dict(zip(oracle["columns"], values))
            if row.get("eigenvalue") is not None:
                rows.append((group_of(fit), fit, row))
    return rows


DESCENT = "the issue's subject along its descent"


def descent_rows(fits):
    """The issue's subject at every iteration cap: (fit, {iteration, eigenvalue, ...})."""
    rows = []
    for fit in fits:
        descent = fit.get("oracle_descent")
        if descent:
            rows += [(fit, dict(zip(descent["columns"], values))) for values in descent["rows"]]
    return rows


# ---- blocks ------------------------------------------------------------------------------------

def corpus_block(fits):
    rows = []
    for corpus, what in CORPORA.items():
        members = [f for f in fits if f["corpus"] == corpus]
        if not members:
            continue
        finished = [f for f in members if f.get("finished")]
        rows.append([
            corpus, what, len(members), len(finished), sum(f["converged"] for f in finished),
            sum(f["audited_blocks"] or 0 for f in finished),
            sum(len(f["not_audited"]) for f in finished),
            sum(f["not_positive_definite"] for f in finished),
            sum(f["blocks_without_evaluation"] or 0 for f in finished)])
    total = ["all", "", *[sum(r[i] for r in rows) for i in range(2, 9)]]
    return table(
        ["Corpus", "What it is", "Fits", "Finished", "Converged", "Blocks audited",
         "Blocks not audited", "Not positive definite", "Blocks with no evaluation"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows + [total])


def error_block(fits):
    rows = oracle_rows(fits)
    if not rows:
        return "_Not measured._"
    lines = []
    banded = []
    # The fitted points of the corpus leave the middle bands empty; the descent fills them with
    # one subject at the iterates between.
    everything = [r for _, _, r in rows] + [r for _, r in descent_rows(fits)]
    for low, high in BANDS:
        members = [abs(r["laplace_term_error"]) for r in everything if low <= r["eigenvalue"] < high]
        label = f"{low:g} to {high:g}" if math.isfinite(high) else f"{low:g} and above"
        if not members:
            banded.append([label, 0, "", "", ""])
            continue
        banded.append([label, len(members), sig(statistics.median(members)),
                       sig(quantile(members, 0.95)), sig(max(members))])
    lines.append(table(
        ["Smallest prior-whitened eigenvalue", "Subjects", "Median error (nats)",
         "95th percentile", "Largest"], ["---", "---:", "---:", "---:", "---:"], banded))
    worst = max(r["oracle_error"] for r in everything)
    lines.append(f"\nThe integral's own error (its value at half the panels against the full "
                 f"count) is at most {sig(worst)} nats over these {len(everything)} evaluations: "
                 f"{len(rows)} subjects at fitted points and {len(everything) - len(rows)} "
                 f"iterates of one subject (the next table).\n")
    candidates = [("smallest prior-whitened eigenvalue", "eigenvalue", -1),
                  ("prior-whitened log-determinant", "whitened_log_determinant", -1),
                  ("log-determinant below the population's median, in median absolute deviations",
                   "log_determinant_mads_below_median", 1)]
    groups = list(dict.fromkeys(g for g, _, _ in rows))
    ranked = []
    for label, key, sign in candidates:
        cells = [label]
        for group in [None, *groups]:
            pairs = [(sign * r[key], abs(r["laplace_term_error"])) for g, _, r in rows
                     if (group is None or g == group) and r.get(key) is not None]
            rho = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 2 else None
            cells.append("n/a" if rho is None else f"{rho:+.2f}")
        ranked.append(cells)
    lines.append(table(
        ["Statistic (oriented so that larger means more suspect)", "All subjects",
         *[f"{g} ({sum(1 for x, _, _ in rows if x == g)})" for g in groups]],
        ["---", "---:", *["---:"] * len(groups)], ranked))
    return "\n".join(lines)


def descent_block(fits):
    rows = []
    for fit, row in descent_rows(fits):
        rows.append([row["iteration"], sig(row["eigenvalue"]), f"{row['laplace_term_error']:+.3f}",
                     f"{0.5 * math.log(row['eigenvalue']):+.3f}", sig(row["oracle_error"], 2)])
    if not rows:
        return "_Not measured._"
    fit = descent_rows(fits)[0][0]
    return (f"Subject `{fit['oracle_descent']['subject']}` of {fit['label']}:\n\n" + table(
        ["Fit stopped at iteration", "Smallest prior-whitened eigenvalue",
         "Laplace term minus the integral (nats)", "Half the logarithm of the eigenvalue",
         "The integral's own error"], ["---:", "---:", "---:", "---:", "---:"], rows))


def estimates_block(report):
    """What each stopping point of the issue's data set would have reported, against the values
    the data were simulated from."""
    by_tag = {f["tag"]: f for f in report["fits"]}
    quadrature = by_tag.get("stiff.screen_6_64_11.n5")
    long = by_tag.get("stiff.screen_6_64_11.i100")
    truth = report["corpus"].get("stiff_truth_64x")
    if not quadrature or not long or "replay" not in long or not truth:
        return "_Not measured._"
    names = list(truth["parameters"])

    def row(label, iteration, objective, parameters, covariances):
        cells = [label, iteration, sig(objective, 7)]
        for name in names:
            cells.append(f"{100 * (parameters[name] / truth['parameters'][name] - 1):+.1f}%")
        for matrix in covariances.values():
            for index in range(len(matrix)):
                cells.append(f"{100 * (matrix[index][index] / truth['variance'] - 1):+.0f}%")
        return cells

    rows = []
    for threshold in (0.5, 0.3, 0.1):
        stop = first_below(long, threshold)
        if stop and not stop.get("final"):
            rows.append(row(f"Laplace, stopped below {threshold:g}", stop["cap"],
                            stop["objective"], stop["parameters"], stop["covariances"]))
    for cap in long["replay"]["caps"]:
        if cap["cap"] == 30:
            rows.append(row("Laplace, the default 30 iterations", 30, cap["objective"],
                            cap["parameters"], cap["covariances"]))
    rows.append(row("Laplace, 100 iterations", long["iterations"], long["objective"],
                    long["parameters"], long["covariances"]))
    rows.append(row(f"{quadrature['nodes']} nodes per dimension, converged",
                    quadrature["iterations"], quadrature["objective"], quadrature["parameters"],
                    quadrature["covariances"]))
    variances = [f"variance of effect {index + 1}" for matrix in quadrature["covariances"].values()
                 for index in range(len(matrix))]
    header = ["Fit of the issue's data set", "Iterations", "Objective", *names, *variances]
    return table(header, ["---", "---:", "---:", *["---:"] * (len(header) - 3)], rows)


def separation_block(fits):
    rows = []
    groups = list(dict.fromkeys(group_of(f) for f in fits))
    for group in groups:
        members = [f for f in fits if group_of(f) == group and f.get("finished") and least(f)]
        for converged in (True, False):
            part = [least(f)[0] for f in members if f["converged"] == converged]
            if not part:
                continue
            rows.append([group, "converged" if converged else "not converged", len(part),
                         sig(min(part)), sig(quantile(part, 0.01)), sig(quantile(part, 0.05)),
                         sig(statistics.median(part))])
    return table(
        ["Corpus", "Fit ended", "Fits", "Smallest", "1st percentile", "5th percentile", "Median"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"], rows)


def unconverged_block(fits):
    rows = []
    for fit in fits:
        if not fit.get("finished"):
            rows.append([fit["corpus"], fit["label"], "did not finish", "", "", "", ""])
            continue
        if fit["converged"] or fit["corpus"] == "calibration":
            continue
        smallest = least(fit)
        rows.append([fit["corpus"], fit["label"], fit["iterations"], sig(fit["gradient_norm"]),
                     sig(smallest[0]) if smallest else "n/a", f"`{smallest[1]}`" if smallest else "",
                     fit["boundary_diagnostics"]])
    return table(
        ["Corpus", "Fit", "Iterations", "Final gradient norm", "Smallest eigenvalue", "Block",
         "Other diagnostics in the report"],
        ["---", "---", "---:", "---:", "---:", "---", "---:"], rows)


def threshold_block(fits):
    finished = [f for f in fits if f.get("finished") and least(f)]
    converged = [f for f in finished if f["converged"]]
    unconverged = [f for f in finished if not f["converged"]]
    blocks = [value for f in finished for value in eigenvalues(f)]
    rows = []
    for threshold in THRESHOLDS:
        rows.append([
            f"{threshold:g}",
            f"{sum(least(f)[0] < threshold for f in converged)} of {len(converged)}",
            f"{sum(least(f)[0] < threshold for f in unconverged)} of {len(unconverged)}",
            f"{sum(v < threshold for v in blocks)} of {len(blocks)}"])
    return table(["Flag below", "Converged fits flagged", "Fits not converged flagged",
                  "Blocks flagged"], ["---:", "---:", "---:", "---:"], rows)


def threshold_by_corpus_block(fits):
    finished = [f for f in fits if f.get("finished") and least(f)]
    groups = list(dict.fromkeys(group_of(f) for f in finished))
    rows = []
    for threshold in THRESHOLDS:
        cells = [f"{threshold:g}"]
        for group in groups:
            members = [f for f in finished if group_of(f) == group]
            good = [f for f in members if f["converged"]]
            bad = [f for f in members if not f["converged"]]
            cells.append(f"{sum(least(f)[0] < threshold for f in good)}/{len(good)}, "
                         f"{sum(least(f)[0] < threshold for f in bad)}/{len(bad)}")
        rows.append(cells)
    return table(["Flag below", *groups], ["---:", *["---:"] * len(groups)], rows)


def first_below(fit, threshold):
    """The first iteration cap at which the fit's smallest eigenvalue is under `threshold`, the
    full fit counting as the last cap."""
    for cap in fit["replay"]["caps"]:
        if cap.get("finished") and cap["eigenvalue"] is not None and cap["eigenvalue"] < threshold:
            return cap
    smallest = least(fit)
    if smallest and smallest[0] < threshold:
        return {"cap": fit["iterations"], "objective": fit["objective"], "final": True}
    return None


def early_stop_block(fits):
    replayed = [f for f in fits if f.get("finished") and "replay" in f and least(f)]
    converged = [f for f in replayed if f["converged"]]
    unconverged = [f for f in replayed if not f["converged"]]
    rows = []
    for threshold in THRESHOLDS:
        false_stops = [f for f in converged
                       if (stop := first_below(f, threshold)) and not stop.get("final")]
        flagged_at_end = sum(least(f)[0] < threshold for f in converged)
        stops = [(f, first_below(f, threshold)) for f in unconverged]
        stops = [(f, stop) for f, stop in stops if stop]
        saved = [f["iterations"] - stop["cap"] for f, stop in stops]
        rows.append([
            f"{threshold:g}", f"{len(false_stops)} of {len(converged)}",
            f"{flagged_at_end} of {len(converged)}", f"{len(stops)} of {len(unconverged)}",
            f"{statistics.median(saved):g}" if saved else "n/a"])
    prefixes = sum(f["replay"]["capped_fits_are_prefixes"] for f in replayed)
    text = table(
        ["Stop below", "Fits that go on to converge, stopped before they did",
         "Fits that converge with a block below it at the end", "Fits that never converge, stopped",
         "Median iterations saved"], ["---:", "---:", "---:", "---:", "---:"], rows)
    return (f"{text}\n\n{prefixes} of {len(replayed)} replayed fits have every capped fit equal "
            "to the full fit's first iterations, so a capped fit is the full fit stopped there.")


def trajectory_block(fits):
    rows = []
    for fit in fits:
        if "replay" not in fit or fit["corpus"] not in ("stiff", "ravine", "structured"):
            continue
        if fit["converged"] and (least(fit) or (1, ""))[0] >= 0.5:
            continue
        for threshold in (0.5, 0.3, 0.1, 0.05):
            stop = first_below(fit, threshold)
            if not stop:
                rows.append([fit["label"], f"{threshold:g}", "never", "", sig(fit["objective"], 7),
                             fit["iterations"]])
                continue
            rows.append([fit["label"], f"{threshold:g}", stop["cap"], sig(stop["objective"], 7),
                         sig(fit["objective"], 7), fit["iterations"]])
    return table(["Fit", "Stop below", "Stops at iteration", "Objective there",
                  "Objective at the end", "Iterations run"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def scope_block(fits):
    rows = []
    for fit in fits:
        special = (fit["corpus"] in ("structured", "ravine")
                   or (fit["corpus"] == "stiff" and fit.get("seed") == 11 and fit.get("speed") == 64
                       and fit.get("design", "").startswith("six")))
        if not special:
            continue
        if not fit.get("finished"):
            rows.append([fit["label"], f"`{fit['command']}`", "did not finish", "", "", "", "", ""])
            continue
        smallest = least(fit)
        objective = fit["objective_name"] or ""
        if fit.get("nodes"):
            objective += f", {fit['nodes']} nodes"
        rows.append([
            fit["label"], f"`{fit['command']}`", objective, (fit["block_kind"] or "").replace("_", " "),
            "yes" if fit["converged"] else "no", fit["iterations"],
            f"{fit['audited_blocks']} of {fit['total_blocks']}",
            f"{sig(smallest[0])} at `{smallest[1]}`" if smallest else "n/a"])
    return table(["Fit", "Command", "Objective", "Block", "Converged", "Iterations",
                  "Blocks audited", "Smallest eigenvalue"],
                 ["---", "---", "---", "---", "---", "---:", "---:", "---"], rows)


def cost_block(report):
    fits = {f["tag"]: f for f in report["fits"]}
    rows = []
    for row in report["audit_cost"]:
        fit = fits.get(row["tag"], {})
        rows.append([row["fit"], row["subjects"], f"{row['evaluation_seconds'] * 1e3:.3g}",
                     f"{row['audit_seconds'] * 1e3:.3g}",
                     f"{row['audit_seconds'] / row['evaluation_seconds']:.2f}",
                     fit.get("iterations", "")])
    return table(["Model and data", "Subjects", "One population evaluation (ms)",
                  "The audit's pass (ms)", "Ratio", "Iterations of its fit"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def mutations_block(issue=271):
    """The wrong implementations of one issue; a row with no issue of its own is #271's."""
    path = HERE / "reports/mutations.json"
    if not path.exists():
        return "_Not measured yet: run `just laplace-curvature-mutations`._"
    rows = [row for row in json.loads(path.read_text())["mutations"]
            if row.get("issue", 271) == issue]
    if not rows:
        return "_Not measured yet: run `just laplace-curvature-mutations`._"
    body = table(
        ["Wrong implementation", "Tests it was run against", "Caught"],
        ["---", "---", "---"],
        [[row["mutation"],
          ", ".join(f"{o['tests']} ({'fail' if o['failed'] else 'pass'})" for o in row["outcomes"]),
          "yes" if row["caught"] else "**no**"] for row in rows])
    caught = sum(row["caught"] for row in rows)
    return f"{caught} of {len(rows)} wrong implementations fail at least one of their tests.\n\n{body}"


# ---- issue #276: a block with no Laplace term, and what a fit says of its evaluations ----------

CENSUS = HERE / "reports/block_evaluations.json"
# The byte-level gate across the whole change, kept under the baseline it was run against.
GATE = HERE / "reports/invariance_c9e10c4d.json"
FITTERS = {"occasion": "occasion", "group": "group", "group_occasion": "group-occasion",
           "group_chain": "group-chain"}
NOT_COUNTED = "_Not measured yet: run `just block-evaluation-census`._"


def census():
    """The census, checked against what section 11 says of it. A rerun that no longer supports
    the prose fails here, so the page cannot describe an older run."""
    if not CENSUS.exists():
        return None
    report = json.loads(CENSUS.read_text())
    for fit in report["fits"]:
        said = f"{fit['case']}: section 11 says "
        if fit["estimates_as_before"] is not True:
            raise SystemExit(said + "every fit estimates what it did before the rule; rewrite it")
        if fit["reported"]:
            raise SystemExit(said + "no fit of the corpus carries a record; rewrite it")
        if fit["refused_trials"] and (fit["fitter"] != "occasion" or fit["blocks"] != 3
                                      or fit["converged"]):
            raise SystemExit(said + "the fits that refuse a trial are the unconverged ones of "
                                    "the three-subject occasion fixture; rewrite it")
    cold = [fit for fit in report["fits"] if fit["case"] == "occasion/cold-start"]
    if len(cold) != 1 or cold[0]["refused_trials"] or cold[0]["blocks"] != 3:
        raise SystemExit("section 11 says the three-subject fixture's cold-started fit refuses "
                         "no trial; rewrite it")
    return report


def block_evaluation_finding():
    report = census()
    if report is None:
        return NOT_COUNTED
    fits = report["fits"]
    refusing = [fit for fit in fits if fit["refused_trials"]]
    return ("10. **No evaluation reads a Laplace term from a shifted factor (issue #276, section "
            "11).** A block whose Hessian has no Cholesky factor where its mode search ended "
            "has no Laplace term and fails by name, on the occasion and group carriers as on "
            f"the single-level one. Of the {len(fits)} committed structured fits the invariance "
            f"gates run, {len(refusing)} meet a trial that lands on such a block and refuse it; "
            f"all {len(refusing)} are fits of the three-subject occasion fixture that do not "
            f"converge. Every one of the {len(fits)} has the model, the objective and the "
            "objective at every iteration that it had before the rule, to the bit: the shifted "
            "values those trials used to return were never good enough to be accepted.")


def block_evaluations_block():
    report = census()
    if report is None:
        return NOT_COUNTED
    fits = report["fits"]
    rows = []
    for key, name in FITTERS.items():
        of = [fit for fit in fits if fit["fitter"] == key]
        rows.append([name, len(of), sum(fit["converged"] for fit in of),
                     sum(fit["blocks"] for fit in of),
                     sum(bool(fit["refused_trials"]) for fit in of),
                     sum(fit["reported"] for fit in of),
                     sum(fit["estimates_as_before"] for fit in of)])
    rows.append(["all", *(sum(row[k] for row in rows) for k in range(1, 7))])
    stamp = f"`{report['head'][:8]}`" + (" (dirty tree)" if report["working_tree_dirty"] else "")
    summary = table(
        ["Fitter", "Fits", "Converged", "Blocks",
         "Fits that refused a trial for a block with no Laplace term",
         "Fits with a record (a search stopped short, or a shifted elimination)",
         f"Fits with the estimates of `{report['before'][:8]}`"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    refusing = [fit for fit in fits if fit["refused_trials"]]
    detail = table(
        ["Case", "Blocks", "Outer iterations", "Trials refused for a block with no Laplace term",
         "Block evaluations the fit used", "Model, objective and trace as before the rule"],
        ["---", "---:", "---:", "---:", "---:", "---"],
        [[f"`{fit['case']}`", fit["blocks"], fit["iterations"], fit["refused_trials"],
          fit["block_evaluations"], "identical"] for fit in refusing])
    return (f"{len(fits)} structured fits in the {report['cases']} cases of the two invariance "
            f"gates, at {stamp}:\n\n{summary}\n\n"
            f"The {len(refusing)} fits that refuse a trial:\n\n{detail}")


def block_evaluation_gate_block():
    report = census()
    if report is None or not GATE.exists():
        return "_Not measured yet: run `just consolidation-invariance c9e10c4d` and keep its report._"
    gate = json.loads(GATE.read_text())
    differing = sorted(gate["expected_differences"] + gate["unexpected_differences"])
    if gate["unexpected_differences"] or not gate["passed"]:
        raise SystemExit("the kept invariance run did not pass")
    refusing = {fit["case"] for fit in report["fits"] if fit["refused_trials"]}
    moved = [entry for entry in report["uncertainty_reports"]
             if entry["failed"] != entry["failed_before"]]
    fits_of = sorted(name for name in differing if not name.startswith("uncertainty/"))
    if set(fits_of) != refusing & set(gate["sha256"]):
        raise SystemExit(f"the gate's changed fits {fits_of} are not the census's refusing "
                         f"fits {sorted(refusing & set(gate['sha256']))}; rewrite section 11")
    if sorted(entry["case"] for entry in moved) != sorted(set(differing) - set(fits_of)):
        raise SystemExit("the gate's changed uncertainty reports are not the ones whose failed "
                         "draws the census counts differently; rewrite section 11")
    if any(not entry["case"].startswith("uncertainty/occasion/")
           or entry["failed"] <= entry["failed_before"] for entry in moved):
        raise SystemExit("section 11 says the uncertainty reports that differ are the occasion "
                         "fixture's, with more failed draws; rewrite it")
    draws = "; ".join(f"`{entry['case']}`: {entry['failed']} of {entry['draws']} draws failed, "
                      f"{entry['failed_before']} before" for entry in moved)
    return (f"`just consolidation-invariance {gate['baseline'][:8]}` against "
            f"`{gate['head'][:8]}`: {gate['identical']} of {gate['cases']} cases byte-identical. "
            f"The {len(differing)} that differ are the {len(fits_of)} fits of the table above "
            f"that the gate runs ({', '.join(f'`{name}`' for name in fits_of)}), which differ in "
            "their traces alone (the refused trials carry `candidate-evaluation-error` and the "
            "subject, where they carried `poor-model-agreement`), and the "
            f"{len(moved)} uncertainty reports computed at one of them. Those evaluate the "
            "objective at drawn parameter vectors, and a draw at which a block has no Laplace "
            "term is now a failed draw in the report's denominator where it was counted "
            f"successful on a shifted value ({draws}). Both reports were unqualified before, for "
            "the audit's finding on the fit, and are still.")


def block_evaluation_units_block():
    """The every-commit unit-scaling study's occasion fits (`validation/positive_definiteness`),
    which are outside the gates' corpus and the only committed fits with a record."""
    path = ROOT / "validation/positive_definiteness/reports/unit_scaling.json"
    study = json.loads(path.read_text())["collapse_report"]
    stopped = "had at least one unconverged conditional-mode search"
    rows = []
    for fit in study["rows"]:
        lines = fit["boundary_diagnostics"]
        if any("required damping to keep the joint latent Hessian" in line for line in lines):
            raise SystemExit("section 11 says no unit-scaling fit eliminated through a shifted "
                             "factor; rewrite it")
        found = [line for line in lines if stopped in line]
        if found:
            counted = re.search(r"; (\d+) of (\d+) block evaluations in all", found[0])
            rows.append((fit, int(counted.group(1)), int(counted.group(2))))
    smallest = min(study["exponents_of_two"])
    if not rows or any(fit["exponent_of_two"] != smallest or not fit["converged"]
                       for fit, _, _ in rows):
        raise SystemExit("section 11 says the unit-scaling fits with a record are the converged "
                         "ones at the smallest unit; rewrite it")
    objectives = {round(fit["objective"], 6) for fit in study["rows"]
                  if fit["cohort"] == rows[0][0]["cohort"]}
    if len(objectives) != 1:
        raise SystemExit("section 11 says the fit is the same in every unit; rewrite it")
    counts = " and ".join(f"{stopped_short} of {total}" for _, stopped_short, total in rows)
    return (f"Of that study's {len(study['rows'])} occasion fits ({study['subjects']} subjects, "
            f"the occasion effect written in units from `2^{smallest}` to "
            f"`2^{max(study['exponents_of_two'])}` of its own), the {len(rows)} at "
            f"`2^{smallest}` report a search that stopped short in {counts} block evaluations. "
            "Both converge, to the objective the same cohort reaches in every other unit.")


# ---- issue #283: every reader of a Laplace evaluation ------------------------------------------

# The two gates, run on the clean tree that finished the issue. The consolidation gate's baseline
# is the tree before it, so every case it finds different is the issue's. The execution gate keeps
# its own baseline; the issue's cases there are the ones whose documents differ from the run the
# gate made against that baseline before the issue, which is kept too.
READER_BEFORE = "638ec9ef"
READER_CONSOLIDATION = HERE / f"reports/invariance_{READER_BEFORE}.json"
READER_EXECUTION_BEFORE = HERE / "reports/execution_invariance_0b853a1d.json"
READER_EXECUTION = HERE / "reports/execution_invariance_ecc348d4.json"


def reader_gate_block():
    paths = [READER_CONSOLIDATION, READER_EXECUTION_BEFORE, READER_EXECUTION]
    if not all(path.exists() for path in paths):
        return (f"_Not measured yet: run both invariance gates against `{READER_BEFORE}` and keep "
                "their reports._")
    consolidation, before, execution = (json.loads(path.read_text()) for path in paths)
    for path, gate in zip(paths, (consolidation, before, execution)):
        if not gate["passed"] or gate["unexpected_differences"] or gate["working_tree_dirty"]:
            raise SystemExit(f"{path.name}: the kept gate run did not pass on a clean tree")
    if not consolidation["baseline"].startswith(READER_BEFORE):
        raise SystemExit("the consolidation gate was not run against the tree before the issue")
    if before["baseline"] != execution["baseline"] or set(before["sha256"]) != set(execution["sha256"]):
        raise SystemExit("the two execution gate runs are not of the same cases and baseline")
    ours = sorted(consolidation["expected_differences"])
    moved = sorted(case for case, digest in execution["sha256"].items()
                   if before["sha256"][case] != digest)
    if not set(moved) <= set(ours):
        raise SystemExit(f"the execution gate's changed cases {moved} are not among the "
                         f"consolidation gate's {ours}; rewrite section 12")
    def named(cases):
        return ", ".join(f"`{case}`" for case in cases)
    return (f"`just consolidation-invariance {consolidation['baseline'][:8]}` at "
            f"`{consolidation['head'][:8]}`: {consolidation['identical']} of "
            f"{consolidation['cases']} cases byte-identical; "
            + (f"the one that differs, declared, is {named(ours)}.\n\n" if len(ours) == 1 else
               f"the {len(ours)} that differ, declared, are {named(ours)}.\n\n")
            +
            f"`just execution-invariance {execution['baseline'][:8]}` at "
            f"`{execution['head'][:8]}`, its own baseline: {execution['identical']} of "
            f"{execution['cases']} cases byte-identical, as at `{before['head'][:8]}` before the "
            f"issue. Of its cases, every CLI line of `just validation` at one and four threads, "
            f"the {len(moved)} whose document is not the one it was before the issue "
            f"{'is' if len(moved) == 1 else 'are'} {named(moved)}, under the declaration its "
            "earlier difference already had, now naming this issue too.")


# ---- figures -----------------------------------------------------------------------------------

def figures(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    ASSETS.mkdir(parents=True, exist_ok=True)
    fits = report["fits"]
    colours = dict(zip(
        ["calibration, weak/sparse", "calibration, near-Gaussian control", "stiff", "ravine",
         "recipe", "structured"],
        [style.BLUE, style.PURPLE, style.ORANGE, style.PINK, style.TEAL, style.TEXT_MUTED]))

    # 1. The Laplace term's error against each candidate statistic.
    rows = oracle_rows(fits)
    if rows:
        figure, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
        panels = [("eigenvalue", "smallest prior-whitened eigenvalue", True),
                  ("whitened_log_determinant", "prior-whitened log-determinant", False),
                  ("log_determinant_mads_below_median",
                   "log-determinant below the population median (MADs)", False)]
        for axis, (key, label, log) in zip(axes, panels):
            for group in dict.fromkeys(g for g, _, _ in rows):
                points = [(r[key], max(abs(r["laplace_term_error"]), 1e-9)) for g, _, r in rows
                          if g == group and r.get(key) is not None]
                axis.scatter([p[0] for p in points], [p[1] for p in points], s=7, alpha=0.55,
                             color=colours.get(group, style.TEAL), label=group, linewidths=0)
            if key == "eigenvalue":
                descent = sorted((r["eigenvalue"], abs(r["laplace_term_error"]))
                                 for _, r in descent_rows(fits))
                axis.plot([p[0] for p in descent], [max(p[1], 1e-9) for p in descent],
                          color=style.TEXT_LIGHT, linewidth=1.4, marker="o", markersize=3,
                          label=DESCENT)
                curve = [10 ** (-3 + 3 * k / 100) for k in range(100)]
                axis.plot(curve, [-0.5 * math.log(v) for v in curve], color=style.TEXT_MUTED,
                          linewidth=1.0, linestyle="--", label="half the log of the eigenvalue")
            axis.set_yscale("log")
            axis.set_ylim(1e-6, 10)
            if log:
                axis.set_xscale("log")
            axis.set_xlabel(label)
            axis.grid(True)
        axes[0].set_ylabel("|Laplace term - Simpson integral| (nats)")
        axes[0].legend(fontsize=8, markerscale=2)
        figure.suptitle("What tracks the error of a subject's Laplace term")
        figure.tight_layout()
        figure.savefig(ASSETS / "laplace_curvature_error.png", dpi=140)
        plt.close(figure)

    # 2. Each fit's most nearly singular block, by corpus and by how the fit ended.
    finished = [f for f in fits if f.get("finished") and least(f)]
    groups = list(dict.fromkeys(group_of(f) for f in finished))
    figure, axis = plt.subplots(figsize=(11, 0.9 * len(groups) + 2.2))
    for index, group in enumerate(groups):
        for converged, colour, offset in ((True, style.TEAL, 0.16), (False, style.ORANGE, -0.16)):
            values = sorted(max(least(f)[0], 1e-4) for f in finished
                            if group_of(f) == group and f["converged"] == converged)
            jitter = [index + offset + 0.11 * math.sin(7.3 * k) for k in range(len(values))]
            axis.scatter(values, jitter, s=14, alpha=0.7, color=colour, linewidths=0,
                         label=("converged" if converged else "not converged") if index == 0 else None)
    axis.set_xscale("log")
    axis.set_yticks(range(len(groups)))
    axis.set_yticklabels(groups)
    axis.axvline(1.0, color=style.TEXT_MUTED, linewidth=0.8, linestyle=":")
    axis.set_xlabel("the fit's smallest prior-whitened eigenvalue (values below 1e-4 drawn at 1e-4)")
    axis.set_title("Every fit's most nearly singular block")
    axis.legend(fontsize=9, loc="upper left")
    axis.grid(True, axis="x")
    figure.tight_layout()
    figure.savefig(ASSETS / "laplace_curvature_fits.png", dpi=140)
    plt.close(figure)

    # 3. What a threshold flags.
    converged = [least(f)[0] for f in finished if f["converged"]]
    unconverged = [least(f)[0] for f in finished if not f["converged"]]
    blocks = [value for f in finished for value in eigenvalues(f)]
    grid = [10 ** (-3 + 3.3 * k / 200) for k in range(201)]
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    for values, label, colour in ((unconverged, f"fits not converged ({len(unconverged)})", style.ORANGE),
                                  (converged, f"converged fits ({len(converged)})", style.TEAL),
                                  (blocks, f"blocks ({len(blocks)})", style.PURPLE)):
        if values:
            axis.plot(grid, [sum(v < t for v in values) / len(values) for t in grid], color=colour,
                      label=label, linewidth=1.8)
    axis.set_xscale("log")
    axis.set_yscale("symlog", linthresh=1e-3)
    axis.set_ylim(0, 1)
    axis.set_xlabel("flag below (smallest prior-whitened eigenvalue)")
    axis.set_ylabel("fraction flagged")
    axis.set_title("What a threshold flags")
    axis.legend(fontsize=9)
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(ASSETS / "laplace_curvature_thresholds.png", dpi=140)
    plt.close(figure)

    # 4. The smallest eigenvalue along each replayed fit.
    figure, axis = plt.subplots(figsize=(11, 5.6))
    labelled = set()
    for fit in fits:
        if not fit.get("finished") or "replay" not in fit or not least(fit):
            continue
        if fit["corpus"] == "calibration":
            continue
        points = [(c["cap"], c["eigenvalue"]) for c in fit["replay"]["caps"]
                  if c.get("finished") and c["eigenvalue"] is not None]
        points.append((fit["iterations"], least(fit)[0]))
        if fit["converged"]:
            colour, label, width, alpha = style.TEAL, "fits that converge", 0.9, 0.55
        elif fit["corpus"] == "stiff" and fit.get("seed") == 11:
            colour, label, width, alpha = style.ORANGE, "the issue's data set (64x, seed 11)", 2.0, 1.0
        elif fit["corpus"] == "ravine":
            colour, label, width, alpha = style.PINK, "issue #268's fit", 2.0, 1.0
        else:
            colour, label, width, alpha = style.PURPLE, "other fits that do not converge", 1.3, 0.9
        axis.plot([p[0] for p in points], [max(p[1], 1e-4) for p in points], color=colour,
                  linewidth=width, alpha=alpha, label=None if label in labelled else label)
        labelled.add(label)
    axis.set_yscale("log")
    axis.set_xscale("log")
    axis.set_xlim(0.9, 110)
    axis.set_xticks([1, 2, 5, 10, 20, 50, 100])
    axis.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    axis.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8, linestyle=":")
    axis.set_xlabel("iteration the fit is stopped at")
    axis.set_ylabel("smallest prior-whitened eigenvalue")
    axis.set_title("The most nearly singular block along each fit")
    axis.legend(fontsize=9)
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(ASSETS / "laplace_curvature_trajectories.png", dpi=140)
    plt.close(figure)


def main():
    report = json.loads(REPORT.read_text())
    fits = report["fits"]
    blocks = {
        "corpus": corpus_block(fits), "error": error_block(fits),
        "descent": descent_block(fits), "estimates": estimates_block(report),
        "separation": separation_block(fits), "unconverged": unconverged_block(fits),
        "thresholds": threshold_block(fits), "thresholds-by-corpus": threshold_by_corpus_block(fits),
        "early-stop": early_stop_block(fits), "trajectories": trajectory_block(fits),
        "scope": scope_block(fits), "cost": cost_block(report),
        "mutations": mutations_block(),
        "block-evaluation-finding": block_evaluation_finding(),
        "block-evaluations": block_evaluations_block(),
        "block-evaluation-gate": block_evaluation_gate_block(),
        "block-evaluation-units": block_evaluation_units_block(),
        "block-evaluation-mutations": mutations_block(276),
        "reader-gate": reader_gate_block(),
        "reader-mutations": mutations_block(283),
    }
    original = README.read_text()
    text = original
    for name, body in blocks.items():
        text = replace_block(text, name, body, README)
    if CHECK:
        if text != original:
            raise SystemExit(f"{README.relative_to(ROOT)} is not what its reports render to; "
                             "run validation/scripts/laplace_curvature_evidence.py and commit it")
        return
    README.write_text(text)
    figures(report)


if __name__ == "__main__":
    main()
