#!/usr/bin/env python3
"""Render `validation/mie_bioequivalence/README.smoke.md` (or, for the full tier, the calibration
section of `README.md`) from the study report (issue #237). `--check` writes nothing and fails when
the page is out of date.

    python3 validation/scripts/render_mie_bioequivalence.py ROOT --mode smoke|full [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def page(study, mode):
    gmr = evidence_tier.asset_name("gmr-draws", "png", mode)
    rates = evidence_tier.asset_name("design-rates", "png", mode)
    fit = study["fit"]
    parts = []
    parts.append(f"""# MIE bioequivalence: analysis kernel and design evaluator (issue #237)

The real `mantra` binary on the crossover analogue's fixtures (`fixtures/`, written by
`validation/scripts/generate_mie_bioequivalence_fixtures.py`). The analogue is an independently
authored reconstruction of Chen et al. (2024)'s single-model scenario from its main text: one
compartment with oral absorption, IIV on CL, V and ka, IOV on F, and treatment, period and sequence
effects on F and ka. Each result below is checked against an independent NumPy reading of the same
draws. The method and contracts are in `docs/mie-bioequivalence.md`.

## The fit

The observed study has 24 subjects with 10 samples per period, true GMR 0.9, simulated by NumPy.
`mantra fit` with the independent-IIV held request gives an `{fit['latent_structure']}`-level fit
(converged: {fit['converged']}, objective {fit['objective']:.4f}). The fitted treatment effect on F
is `LF_TRT` = {fit['estimates']['LF_TRT']:.4f} (GMR {2.718281828459045 ** fit['estimates']['LF_TRT']:.4f}).
Its geometric uncertainty report has {fit['draws']} draws and is qualified:
{fit['uncertainty_qualified']}. SIR on the same fit ({len(study['sir']['stages'])} iterations of
{study['sir']['stages'][0]['candidates']} candidates) is qualified: {study['sir']['qualified']}.
""")
    rows = []
    for label, oracle in study["oracle"].items():
        for interval in oracle["intervals"]:
            rows.append([label, interval["metric"], oracle["draws"],
                         f"{oracle['max_relative_gmr_difference']:.1e}",
                         f"[{interval['mantra'][0]:.5f}, {interval['mantra'][1]:.5f}]",
                         f"{interval['max_relative_difference']:.1e}", interval["verdict"]])
    parts.append("## Every draw against the closed form\n\n"
                 "For the typical-subject target, each draw's GMR is replayed by NumPy from the "
                 "draw's natural values with the one-compartment closed forms: Cmax at the Bateman "
                 "`tmax`, AUC over [0, 24] and `F D / CL`. The interval is replayed with NumPy's "
                 "type-7 quantiles.\n\n"
                 + table(["arm", "metric", "draws", "max rel. GMR diff.", "MANTRA 90% interval",
                          "rel. interval diff.", "verdict"], rows) + "\n")
    rows = []
    for label, analysis in study["analyses"].items():
        for metric in analysis["metrics"]:
            mc = metric["lower_monte_carlo"]
            rows.append([label, analysis["target"], analysis.get("iov_pairing") or "",
                         metric["metric"],
                         f"[{metric['lower']:.4f}, {metric['upper']:.4f}]",
                         f"[{mc['lower']:.4f}, {mc['upper']:.4f}]" if mc["lower"] is not None
                         and mc["upper"] is not None else "open",
                         metric["verdict"], analysis["decision"]])
    parts.append(f"""## The analyses

![per-draw typical GMRs under both arms with each arm's interval](assets/{gmr})

The 90% interval of each metric's GMR across draws is shown with the Monte Carlo interval of its
lower endpoint (95%, distribution-free order statistics). A shared or zero occasion pairing gives the
typical-subject ratios here because the effect is on F alone. Independent occasion effects widen
the interval.

""" + table(["analysis", "target", "IOV pairing", "metric", "90% interval",
             "lower endpoint MC 95%", "metric verdict", "decision"], rows) + "\n")
    rows = [[row["wrong_implementation"], "caught" if row["caught"] else "**not caught**",
             row["detail"].replace("|", "/")] for row in study["adversarial"]]
    parts.append("## Plausible wrong implementations\n\n"
                 "Each wrong reduction or pairing the issue lists is either computed and shown to "
                 "differ from what MANTRA reports, or attempted through the binary and refused by "
                 "name.\n\n" + table(["wrong implementation", "outcome", "evidence"], rows) + "\n")
    design = study["design"]
    rows = []
    for c in design["characteristics"]:
        interval = c["be_interval"]
        rows.append([c["arm"], c["candidate"], c["truth"], c["role"].replace("_", " "),
                     c["studies"], ", ".join(f"{k} {v}" for k, v in c["status_counts"].items()),
                     f"{c['be_rate']:.3f}", f"[{interval['lower']:.3f}, {interval['upper']:.3f}]"])
    assessments = [[a["arm"], a["candidate"], a["verdict"], "; ".join(a["reasons"]) or "every gate met"]
                   for a in design["assessments"]]
    parts.append(f"""## The design evaluator

![BE rate of each candidate and truth](assets/{rates})

The design request is `fixtures/design_smoke.request.json`: two candidates, a null truth (GMR 0.80)
and a bioequivalent one (GMR 0.90), the geometric arm. It produced {design['outcomes']} study
outcomes. The same report came out on one and four threads ({design['thread_invariant']}), and a run
resumed from a checkpoint cut to {design['checkpoint_lines_kept']} outcomes reported exactly what a
fresh run did ({design['resumed_equals_fresh']}). With three studies a cell, no gate can be resolved:
the evaluator says so and selects nothing.

""" + table(["arm", "candidate", "truth", "role", "studies", "statuses", "BE rate",
             "Clopper-Pearson 95%"], rows) + "\n\n"
                 + table(["arm", "candidate", "verdict", "reasons"], assessments) + "\n")
    if "kernel_scaling" in study:
        rows = [[row["threads"], row["seconds"], row["identical"]] for row in study["kernel_scaling"]]
        parts.append("## Kernel scaling\n\nThe population analysis (1000 draws, 50 virtual subjects, "
                     "both formulations) on each thread count; its report is bitwise the same "
                     "throughout (the recorded thread count aside). Timings are this machine's.\n\n"
                     + table(["threads", "seconds", "report identical"], rows) + "\n")
    cost = study["cost"]
    parts.append(f"""## Cost of the full calibration

Measured here on one machine, these numbers are its timing fields and not evidence:

- fit plus geometric uncertainty: {cost['seconds_fit_and_geometric_uncertainty']:.2f} s;
- typical analysis: {cost['seconds_mie_typical']:.2f} s;
- SIR at this tier's schedule: {cost['seconds_sir']:.2f} s;
- the design smoke ({cost['design_smoke_studies']} studies): {cost['seconds_design_smoke']:.2f} s.

Each calibration arm runs on its own (`just mie-be-calibration-<arm>`, the paper's grid at 500
studies a cell, or `-<arm>-reduced`: two designs at 100), resumable from its checkpoint, and is not
started without a measured estimate approved first; `just mie-be-calibration` renders what has run.
""")
    return "\n".join(parts)


ARMS = ("geometric", "sir", "population")


def calibration_report(layer, arm):
    """An arm's full report (`calibration_<arm>.json`), else its reduced one, else None; and whether
    the one returned is the reduced run."""
    for reduced in (False, True):
        path = layer / "reports" / f"calibration_{arm}{'_reduced' if reduced else ''}.json"
        if path.exists():
            return json.loads(path.read_text()), reduced
    return None, False


def calibration_section(layer):
    """The calibration tables of every arm that has run: its full grid, or until that has run its
    reduced one, labelled as such."""
    parts = []
    for arm in ARMS:
        report, reduced = calibration_report(layer, arm)
        if report is None:
            parts.append(f"### Arm `{arm}`\n\nNot yet run (`just mie-be-calibration-{arm}`, or "
                         f"`-{arm}-reduced`).\n")
            continue
        cells = {(c["candidate"], c["truth"]): c for c in report["characteristics"]}
        candidates = [c["id"] for c in report["request"]["candidates"]]
        rows = []
        for candidate in candidates:
            for variability in ("low", "high"):
                cell = lambda label: cells.get((candidate, f"{variability}_{label}"))  # noqa: E731
                lower, upper, alternative = cell("080"), cell("125"), cell("090")
                if not (lower and upper and alternative):
                    continue
                region = next(a for a in report["assessments"] if a["candidate"] == candidate)
                region = region["type_one_error"][0]["region"] if region["type_one_error"] else [0, 1]

                def rate(c):
                    i = c["be_interval"]
                    return f"{c['be_rate']:.3f} [{i['lower']:.3f}, {i['upper']:.3f}]"

                def mark(c):
                    return "" if region[0] <= c["be_rate"] <= region[1] else (
                        " (inflated)" if c["be_rate"] > region[1] else " (deflated)")

                failures = sum(
                    c["status_counts"].get(k, 0) for c in (lower, upper, alternative)
                    for k in ("fit_failed", "fit_not_converged", "simulation_failed",
                              "uncertainty_failed", "uncertainty_unqualified", "analysis_failed"))
                studies = sum(c["studies"] for c in (lower, upper, alternative))
                auc = next((m for m in alternative["metrics"] if m["metric"] == "auc_0_inf"), None)
                rows.append([candidate, variability, rate(lower) + mark(lower),
                             rate(upper) + mark(upper), rate(alternative),
                             f"{failures}/{studies}",
                             f"{auc['coverage']:.3f}" if auc and auc["coverage"] is not None else "",
                             f"{auc['mean_log_width']:.3f}" if auc and auc["mean_log_width"] is not None
                             else ""])
        region_text = ""
        first = report["assessments"][0]["type_one_error"] if report["assessments"] else []
        if first:
            region_text = f" The type-I acceptance region is [{first[0]['region'][0]:.3f}, " \
                          f"{first[0]['region'][1]:.3f}]."
        selections = "; ".join(
            f"`{s['arm']}`: selected {s.get('selected') or 'none'} (adequate "
            f"{', '.join(s['adequate']) or 'none'}; indeterminate "
            f"{', '.join(s['indeterminate']) or 'none'})" for s in report["selections"])
        scope = (f"**Reduced run** (`just mie-be-calibration-{arm}-reduced`): "
                 f"{len(candidates)} designs at {report['request']['replicates']} studies a cell, "
                 "which shows the method end to end but is too few studies to calibrate it; the "
                 f"full grid is `just mie-be-calibration-{arm}`. " if reduced else
                 f"{report['request']['replicates']} studies a cell. ")
        # `seconds` times the invocation that wrote the report, so a resumed run counts only its part.
        hours = (f" The invocation that wrote the report took {report['seconds'] / 3600:.1f} h (a run "
                 "resumed from its checkpoint counts only that part).") if report.get("seconds") else ""
        parts.append(
            f"### Arm `{arm}`\n\n{scope}Every failed study is in its denominator.{region_text} "
            f"Selection: {selections}.{hours}\n\n"
            + table(["design", "variability", "type-I at 0.80", "type-I at 1.25", "power at 0.90",
                     "failed studies", "AUC0-inf coverage (0.90)", "AUC0-inf mean log width"], rows)
            + "\n")
    return "## Repeated-study calibration\n\n" + \
        f"![type-I error and power by design and arm](assets/{evidence_tier.asset_name('calibration', 'png', 'full')})\n\n" + \
        "\n".join(parts)


SIR_BEFORE = "calibration_sir_reduced_d20396d0.json"
FAILED_FRACTION_STEPS = (0.001, 0.005, 0.01, 0.025)


def unqualified_reason(qualification):
    """Which of SIR's qualification conditions an unqualified study's record says failed. A record
    written before the ensemble carried SIR's stopping record (`sir_stopping`) cannot show the one
    condition the resample's own record does not hold, the final proposal's dispersion: a study
    that met every recorded condition failed that one, by elimination."""
    draws, d_ofv, fit = qualification["draws"], qualification["d_ofv"], qualification["fit"]
    reasons = []
    if not draws["failure_fraction_adequate"]:
        reasons.append("failed evaluations")
    if fit["boundary_diagnostics"] or not fit["converged"] or qualification["metric"] != \
            "positive_definite":
        reasons.append("fit at a boundary")
    if not d_ofv["cdf_adequate"] or d_ofv["below_fitted_objective"]:
        reasons.append("dOFV test")
    if d_ofv.get("unconverged_draws", 0):
        reasons.append("unconverged mode search in a draw")
    stopping = qualification.get("sir_stopping")
    if stopping is not None and stopping["final_proposal_under_dispersed"]:
        reasons.append("proposal under-dispersed")
    if not reasons:
        reasons.append("proposal under-dispersed (by elimination)")
    return " + ".join(reasons)


def sir_diagnosis(layer):
    """The reduced SIR arm against its run before the per-study seeds and against the geometric arm
    on the same studies, its unqualified studies by reason, and its rates with them left out of
    the denominator; None until the reduced SIR and full geometric runs exist."""
    reports = layer / "reports"
    paths = [reports / name for name in
             ("calibration_sir_reduced.json", SIR_BEFORE, "calibration_geometric.json")]
    if not all(path.exists() for path in paths):
        return None
    after, before, geometric = (json.loads(path.read_text()) for path in paths)
    keyed = lambda report: {(o["candidate"], o["truth"], o["replicate"]): o  # noqa: E731
                            for o in report["outcomes"]}
    sir, old, geo = keyed(after), keyed(before), keyed(geometric)
    cells = sorted({k[:2] for k in sir})
    rows = {}
    for cell in cells:
        keys = [k for k in sir if k[:2] == cell]
        passes = lambda table: sum(table[k].get("verdict") == "pass" for k in keys)  # noqa: E731
        unqualified = lambda table: sum(  # noqa: E731
            table[k]["status"] == "uncertainty_unqualified" for k in keys)
        shifts, widths, same_data = [], [], True
        for k in keys:
            a, g = sir[k], geo[k]
            same_data &= a.get("estimates") == g.get("estimates")
            if a["status"] == g["status"] == "analysed":
                ma = next(m for m in a["metrics"] if m["metric"] == "auc_0_inf")
                mg = next(m for m in g["metrics"] if m["metric"] == "auc_0_inf")
                shifts.append(math.log(ma["median"]) - math.log(mg["median"]))
                widths.append(math.log(ma["upper"] / ma["lower"]) /
                              math.log(mg["upper"] / mg["lower"]))
        rows[cell] = dict(
            studies=len(keys), sir=passes(sir), before=passes(old), geometric=passes(geo),
            unqualified=unqualified(sir), unqualified_before=unqualified(old),
            same_data=same_data, shift=sum(shifts) / len(shifts),
            width_ratio=sum(widths) / len(widths),
            reasons={}, fractions=[])
        for k in keys:
            o = sir[k]
            if o["status"] != "uncertainty_unqualified":
                continue
            reason = unqualified_reason(o["qualification"])
            rows[cell]["reasons"][reason] = rows[cell]["reasons"].get(reason, 0) + 1
            if reason == "failed evaluations":
                rows[cell]["fractions"].append(o["qualification"]["draws"]["failure_fraction"])
    return rows


def sir_section(layer):
    """What the reduced SIR run shows once its per-study seeds are fixed, and why its unqualified
    studies were unqualified."""
    rows = sir_diagnosis(layer)
    if rows is None:
        return ""
    truths = {"080": "type-I at 0.80", "125": "type-I at 1.25", "090": "power at 0.90"}
    designs = sorted({c[0] for c in rows})
    first = []
    for design in designs:
        for variability in ("low", "high"):
            for code, label in truths.items():
                r = rows[(design, f"{variability}_{code}")]
                n = r["studies"]
                first.append([design, variability, label, f"{r['before'] / n:.2f}",
                              f"{r['sir'] / n:.2f}", f"{r['geometric'] / n:.2f}",
                              f"{r['unqualified_before']} / {r['unqualified']}",
                              f"{r['shift']:+.4f}", f"{r['width_ratio']:.3f}"])
    order = ["failed evaluations", "failed evaluations + dOFV test",
             "failed evaluations + unconverged mode search in a draw", "dOFV test",
             "unconverged mode search in a draw", "fit at a boundary", "proposal under-dispersed",
             "proposal under-dispersed (by elimination)"]
    found = {reason for r in rows.values() for reason in r["reasons"]}
    reasons = [r for r in order if r in found] + sorted(found - set(order))
    second = []
    for design in designs:
        for variability in ("low", "high"):
            cell = [rows[(design, f"{variability}_{code}")] for code in truths]
            counts = [sum(r["reasons"].get(reason, 0) for r in cell) for reason in reasons]
            second.append([design, variability, str(sum(r["studies"] for r in cell))]
                          + [str(c) for c in counts])
    fractions = sorted(f for r in rows.values() for f in r["fractions"])
    steps = ", ".join(f"{sum(f <= step for f in fractions)} at {step:.1%} or less"
                      for step in FAILED_FRACTION_STEPS)
    third = []
    for design in designs:
        for variability in ("low", "high"):
            line = [design, variability]
            for code in truths:
                r = rows[(design, f"{variability}_{code}")]
                kept = r["studies"] - r["unqualified"]
                line.append(f"{r['sir'] / r['studies']:.2f} ({r['studies']})")
                line.append(f"{r['sir'] / kept:.2f} ({kept})" if kept else "")
            third.append(line)
    same = all(r["same_data"] for r in rows.values())
    rich = rows[("n24_rich", "high_080")]
    sparse_lower = rows[("n40_very_sparse", "high_080")]
    sparse_upper = rows[("n40_very_sparse", "high_125")]
    return f"""### SIR, reduced run: the per-study seeds, and its unqualified studies

**Before and after the per-study seeds.** The run before the fix (`reports/{SIR_BEFORE}`) reused
the declared seeds in every study, so every study drew the same SIR candidates. The run after it
draws each study's own. The geometric column is the full geometric arm on the same studies, its
first {next(iter(rows.values()))['studies']} replicates{' (the fitted effects agree study by study, so the data are the same)' if same else ''}.
The last two columns compare SIR with geometric study by study on AUC0-inf: the mean of
`ln median(SIR) - ln median(geometric)`, and the mean ratio of their interval widths on the log
scale.

""" + table(["design", "variability", "rate", "SIR before", "SIR after", "geometric, same studies",
             "unqualified before / after", "SIR - geometric median (log)", "width ratio"],
            first) + f"""

The shared Monte Carlo error is gone. SIR's type-I error at each limit is now within a few points
of the geometric arm's on the same studies. What asymmetry is left, such as {sparse_lower['sir'] / sparse_lower['studies']:.2f} against
{sparse_upper['sir'] / sparse_upper['studies']:.2f} in the high-variability very sparse design (geometric:
{sparse_lower['geometric'] / sparse_lower['studies']:.2f} against {sparse_upper['geometric'] / sparse_upper['studies']:.2f}), the geometric arm shows on the same studies too, so
it belongs to this sample of {sparse_lower['studies']} studies. Study by study, SIR's median sits a little above the geometric arm's and
its interval is a few percent wider. SIR's power is lower where many of its studies were
unqualified.

**Why a study's SIR was unqualified.** Each unqualified study's record holds the conditions SIR's
qualification tested, except one in this run: whether the final proposal was under-dispersed,
which the record has carried since (`sir_stopping`). A study that met every condition its record
holds failed that one, by elimination. This run was made with the strictest rule on failed
candidate evaluations: none allowed (`maximum_failure_fraction` 0) and the failures tested. SIR's
default is now 1%.

""" + table(["design", "variability", "studies"] + reasons, second) + f"""

Among the studies unqualified only for failed evaluations, the failed fraction of SIR's 12,000
candidates is small: {steps} (of {len(fractions)}). Each failed candidate has no weight and stays in
SIR's candidate counts either way.

**With the unqualified studies left out of the denominator.** Under the default every study is in
its cell's denominator and an unqualified one counts as not bioequivalent. A design request may
declare `gates.unqualified_studies: excluded` instead. That changes only the denominator, so these
rates are exact for this run. Each cell shows the rate and, in brackets, its denominator. Leaving
them out is not neutral: the studies SIR could not qualify are not a random sample of the cell. In
the high-variability rich design the type-I error at 0.80 rises from {rich['sir'] / rich['studies']:.2f} to
{rich['sir'] / (rich['studies'] - rich['unqualified']):.2f} on the {rich['studies'] - rich['unqualified']} studies left.

""" + table(["design", "variability"] + [f"{label}, {which}" for label in truths.values()
                                         for which in ("all studies", "qualified studies")],
            third) + "\n"


CODES = {"080": "type-I at 0.80", "125": "type-I at 1.25", "090": "power at 0.90"}


def study_key(outcome):
    return outcome["candidate"], outcome["truth"], outcome["replicate"]


def full_diagnosis(layer):
    """Each full arm that has a reduced run, against that run on the studies they share and against
    the full geometric arm on the same studies; None until all of those reports exist."""
    reports = layer / "reports"
    arms = ("sir", "population")
    names = ["calibration_geometric"] + [f"calibration_{a}{s}" for a in arms for s in ("", "_reduced")]
    if not all((reports / f"{name}.json").exists() for name in names):
        return None
    loaded = {name: json.loads((reports / f"{name}.json").read_text()) for name in names}
    keyed = {name: {study_key(o): o for o in r["outcomes"]} for name, r in loaded.items()}
    geometric = keyed["calibration_geometric"]
    result = {}
    for arm in arms:
        full, reduced = keyed[f"calibration_{arm}"], keyed[f"calibration_{arm}_reduced"]
        record = lambda o: (o["status"], o.get("verdict"), o.get("estimates"))  # noqa: E731
        cells = {}
        for cell in sorted({k[:2] for k in full}):
            keys = [k for k in full if k[:2] == cell]
            shared = [k for k in keys if k in reduced]
            qualified = [k for k in keys if full[k]["status"] != "uncertainty_unqualified"]
            passes = lambda table, ks: sum(table[k].get("verdict") == "pass" for k in ks)  # noqa: E731
            reasons, fractions = {}, []
            for k in keys:
                if arm != "sir" or full[k]["status"] != "uncertainty_unqualified":
                    continue
                reason = unqualified_reason(full[k]["qualification"])
                reasons[reason] = reasons.get(reason, 0) + 1
                if reason == "failed evaluations":
                    fractions.append(full[k]["qualification"]["draws"]["failure_fraction"])
            cells[cell] = dict(
                studies=len(keys), passes=passes(full, keys),
                qualified=len(qualified), qualified_passes=passes(full, qualified),
                geometric=passes(geometric, keys), geometric_qualified=passes(geometric, qualified),
                shared=len(shared), shared_passes=passes(reduced, shared),
                reasons=reasons, fractions=fractions)
        result[arm] = dict(
            cells=cells, reduced_studies=len(reduced),
            reproduced=sum(k in full and record(full[k]) == record(o) for k, o in reduced.items()),
            studies=len(full),
            same_estimates=sum(o.get("estimates") == geometric.get(k, {}).get("estimates")
                               for k, o in full.items()))
    return result


def full_section(layer):
    """What the full SIR and population grids show against their reduced runs (issue #354)."""
    diagnosis = full_diagnosis(layer)
    if diagnosis is None:
        return ""
    parts = ["""### SIR and population: the full grids against the reduced runs

Each reduced run is the first replicates of two of the full grid's designs. The table gives how many
of its studies the full run reproduced (status, verdict and fitted effects, all equal), and how many
of the full run's studies have the same fitted effects as the geometric arm's study of that replicate.
""", table(["arm", "reduced studies reproduced", "full studies with the geometric arm's fitted effects"],
           [[f"`{arm}`", f"{d['reproduced']}/{d['reduced_studies']}",
             f"{d['same_estimates']}/{d['studies']}"] for arm, d in diagnosis.items()])]
    rows = []
    for arm, d in diagnosis.items():
        for design, variability in sorted({(c[0], c[1].split("_")[0]) for c, v in d["cells"].items()
                                           if v["shared"]}):
            for code, label in CODES.items():
                c = d["cells"][(design, f"{variability}_{code}")]
                rows.append([f"`{arm}`", design, variability, label,
                             f"{c['shared_passes'] / c['shared']:.3f}",
                             f"{c['passes'] / c['studies']:.3f}",
                             f"{c['geometric'] / c['studies']:.3f}"])
    parts += [f"""
**Rates on the designs the reduced runs covered.** The two runs differ only in the number of studies.
The geometric column is the full geometric arm on the full run's studies; the population arm's target
differs from its typical-subject target.
""", table(["arm", "design", "variability", "rate", "reduced", "full", "geometric, full"], rows)]
    sir = diagnosis["sir"]["cells"]
    found = {reason for c in sir.values() for reason in c["reasons"]}
    totals = {r: sum(c["reasons"].get(r, 0) for c in sir.values()) for r in found}
    reasons = sorted(found, key=lambda r: (-totals[r], r))
    counts = [[f"{reason}"] + [str(sum(c["reasons"].get(reason, 0) for k, c in sir.items()
                                       if k[1].startswith(v))) for v in ("low", "high")]
              + [str(totals[reason])] for reason in reasons]
    fractions = sorted(f for c in sir.values() for f in c["fractions"])
    steps = ", ".join(f"{sum(f <= step for f in fractions)} at {step:.1%} or less"
                      for step in FAILED_FRACTION_STEPS)
    parts += [f"""
**Why the full SIR run's studies were unqualified** ({sum(totals.values())} of {diagnosis['sir']['studies']}).
""", table(["condition failed", "low variability", "high variability", "all"], counts), f"""
Among the {len(fractions)} studies unqualified only for failed evaluations, the failed fraction of SIR's
candidates is small: {steps}. The run allows none (`maximum_failure_fraction` 0). A study within SIR's
default of 1% and meeting every other condition would have been qualified under it; what it would have
concluded is not recorded, so no rate under that rule is given here.

**The SIR rates with the unqualified studies left out of the denominator**, beside the geometric arm
on all of a cell's studies and on the same qualified ones.
""", table(["design", "variability", "rate", "SIR, all studies", "SIR, qualified studies",
             "geometric, all studies", "geometric, SIR's qualified studies"],
            [[design, truth.split("_")[0], CODES[truth.split("_")[1]],
              f"{c['passes'] / c['studies']:.3f} ({c['studies']})",
              f"{c['qualified_passes'] / c['qualified']:.3f} ({c['qualified']})",
              f"{c['geometric'] / c['studies']:.3f}",
              f"{c['geometric_qualified'] / c['qualified']:.3f}"]
             for (design, truth), c in sir.items()])]
    return "\n".join(parts) + "\n"


def nca_section(layer):
    """MIE against the NCA comparator (`nca_comparison.json`, `just mie-be-nca`)."""
    path = layer / "reports" / "nca_comparison.json"
    if not path.exists():
        return "## Against an established NCA comparator\n\nNot yet run (`just mie-be-nca`).\n"
    report = json.loads(path.read_text())

    def rate(r):
        return f"{r['rate']:.2f} [{r['interval'][0]:.2f}, {r['interval'][1]:.2f}]"

    rows = []
    for c in report["cells"]:
        t = c["concordance"]
        auc = c["log_gmr_agreement"].get("auclast")
        rows.append([c["candidate"], c["truth"], f"{c['true_gmr']:.2f}", rate(c["mie"]),
                     rate(c["nca"]), f"{t['both']}/{t['mie_only']}/{t['nca_only']}/{t['neither']}",
                     str(c["nca_failed"]),
                     f"{auc['correlation']:.3f}" if auc and auc["correlation"] is not None else ""])
    worst = report["pknca_against_numpy"]
    comparator = report["comparator"]
    return f"""## Against an established NCA comparator

`just mie-be-nca` analyses the same simulated studies twice: by MIE (the design evaluator, geometric
arm, typical subject; it writes each study it simulates with `--studies`) and by observed-sample NCA
with average bioequivalence: PKNCA {comparator['pknca']} for Cmax and AUClast (linear-up/log-down, a
pre-dose zero), then nlme {comparator['nlme']}'s `{comparator['abe']}`, both metrics inside
0.80-1.25. {report['replicates']} studies a cell. The two are not required to agree: MIE reads the
model's continuous trajectory and NCA the observed samples.

The comparator's own data handling is checked first. PKNCA and an independent NumPy implementation of
the same two definitions agree on all {worst['profiles']} profiles to a relative
{max(worst['max_relative_difference'].values()):.1e}.

![MIE against NCA on the same studies](assets/{evidence_tier.asset_name('nca-comparison', 'png', 'full')})

""" + table(["design", "truth", "true GMR", "MIE BE rate", "NCA BE rate",
             "both / MIE only / NCA only / neither", "NCA not evaluable",
             "log GMR correlation (AUC)"], rows) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/mie_bioequivalence"
    report = evidence_tier.report_path(layer / "reports", "study", args.mode)
    if not report.exists():
        print(f"render_mie_bioequivalence: no {report.name}; nothing to render")
        return
    study = json.loads(report.read_text())
    text = page(study, args.mode)
    if args.mode == "full":
        text += "\n" + calibration_section(layer) + "\n" + full_section(layer) + "\n" + \
            sir_section(layer) + "\n" + nca_section(layer)
    target = evidence_tier.readme_path(layer, args.mode)
    if args.check:
        # What `evidence_tier.write_readme` writes: the smoke notice under the heading, the stamp.
        expected = text
        if args.mode == "smoke":
            heading, _, body = text.partition("\n")
            expected = f"{heading}\n\n{evidence_tier.smoke_notice('mie-be-calibration')}{body}"
        expected = evidence_tier._stamped(expected, args.mode)
        current = target.read_text() if target.exists() else ""
        if current != expected:
            raise SystemExit(f"{target} is out of date; run render_mie_bioequivalence.py")
        print(f"render_mie_bioequivalence: {target.name} up to date")
        return
    path = evidence_tier.write_readme(layer, args.mode, text, "mie-be-calibration")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
