#!/usr/bin/env python3
"""Render the curve-trajectory evidence pages (issue #216) from their reports, failing when a
statement of a page no longer holds.

    python3 validation/scripts/render_covariate_trajectories.py [ROOT] --page exactness [--check]
    python3 validation/scripts/render_covariate_trajectories.py [ROOT] --page recovery --mode smoke|full [--check]

The exactness page (`validation/covariate_trajectories/exactness/README.md`, every commit) states:
every subject's Laplace term of the linear curve within `1e-10` of the independent oracle and of the
state trajectory it replaces; every form the macro writes compiling and evaluated to a finite
objective; every refusal named; the full-coordinate operator finding four, one, no and no nulls in
the one-time, two-time, repeated and three-time designs, while the Omega and residual blocks find
none at two times; and the flat trajectory's pathways a null, the sloped one's separable.

The recovery page (`README.md`, full; `README.smoke.md`, smoke) renders each scenario's pre-fit
verdict with its weakest direction, each arm's recovery, where the fits left the weight measurement
error, each failure with its kind and where it went (a fit kept with its uncertainty unavailable,
issue #323, at its own estimates; a failed command at its rerun without uncertainty; a report made
before issue #323 names no kind and reran every failure), and in the full tier the joint
arm's verdicts against the tolerances declared before the run and the findings, each computed from
the report.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    MODES,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import render as render_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Curve trajectories: a covariate measured with error along a fitted curve (issue #216)"
FULL_RECIPE = "covariate-trajectories-recovery"
ARM_LABELS = {"joint": "joint", "plug_in": "frozen plug-in", "interpolation": "interpolation"}
SCENARIO_LABELS = {"m1": "1 weight (birth)", "m2": "2 weights", "m3": "3 weights",
                   "m5": "5 weights", "associated": "3 weights, associated",
                   "population": "3 weights, population curve"}


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"render_covariate_trajectories: {message}")


def g(value, spec=".3g"):
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, spec)


def code(text):
    return "`" + text.replace("|", "\\|") + "`"


# --- Exactness ---------------------------------------------------------------------------------

def exactness_blocks(report):
    blocks = {}
    linear = report["linear"]["subjects"]
    worst_oracle = max(r["curve_vs_oracle"] for r in linear)
    worst_state = max(r["curve_vs_state"] for r in linear)
    if worst_oracle > 1e-10 or worst_state > 1e-10:
        fail(f"the linear curve is {worst_oracle:.1e} from the oracle, {worst_state:.1e} from the state")
    blocks["linear"] = table(
        ["subject", "oracle (NumPy)", "curve", "state", "curve − oracle", "curve − state"],
        [[r["subject"], f"{r['oracle']:.12g}", f"{r['curve']:.12g}", f"{r['state']:.12g}",
          f"{r['curve_vs_oracle']:.1e}", f"{r['curve_vs_state']:.1e}"] for r in linear])
    for form in report["forms"]:
        if not form.get("compiles") or form.get("error") or not math.isfinite(form["objective"]):
            fail(f"form {form['form']} did not compile and evaluate: {form}")
    def shown(form):
        text = form["curve"].split(" = ", 1)[1].rsplit("  [", 1)[0]
        if form["form"] == "rcs":
            # Two truncated-cubic terms of three cubes each: the head says what the form is.
            head = text.split(" + WS1 * ")[0]
            return code(head + " + WS1 * g1(time(h)) + WS2 * g2(time(h))") + \
                " (`g_j`: the spline's truncated cubics, written out in the model)"
        return code(text)
    blocks["forms"] = table(
        ["form", "the curve `add-trajectory` wrote", "objective"],
        [[f["form"], shown(f), f"{f['objective']:.6g}"] for f in report["forms"]], left=2)
    for r in report["refusals"]:
        if not r["refused"]:
            fail(f"not refused by name: {r['case']}: {r['message']}")
    blocks["refusals"] = table(
        ["case", "stage", "refusal"],
        [[r["case"], r["stage"], r["message"].removeprefix("Error: ").replace("|", "\\|")]
         for r in report["refusals"]], left=3)
    expected = [4, 1, 0, 0]
    rows = []
    for design, nulls in zip(report["identification"], expected):
        full = design["laplace_expected_score_information"]
        omega = design["omega_expected_information"]
        residual = design["residual_expected_information"]
        if full.get("null_dimension") != nulls:
            fail(f"{design['design']}: {full.get('null_dimension')} nulls, expected {nulls}")
        combinations = "; ".join(
            " ".join(f"{t['loading']:+.2f} {t['coordinate']}" for t in combination)
            for combination in full["null_combinations"]) or "none"
        rows.append([design["design"], ", ".join(g(t) for t in design["times"]),
                     str(full["null_dimension"]), str(omega["null_dimension"]),
                     str(residual["null_dimension"]), combinations])
    two = report["identification"][1]
    if two["omega_expected_information"]["null_dimension"] != 0 or \
            two["residual_expected_information"]["null_dimension"] != 0:
        fail("the separate blocks were expected to miss the two-times null")
    blocks["identification"] = table(
        ["design", "times", "nulls, every coordinate", "nulls, Omega block", "nulls, residual block",
         "null directions (every coordinate)"], rows, left=2)
    outcomes = {o["model"]: o["pathway_overlap"][0] for o in report["overlap"]}
    if outcomes["flat_trajectory"]["outcome"] != "null" or \
            outcomes["linear_trajectory"]["outcome"] != "separable":
        fail(f"overlap outcomes {outcomes}")
    blocks["overlap"] = table(
        ["trajectory", "report state", "pathway overlap", "relative eigenvalue"],
        [[o["model"].replace("_", " "), o["state"], o["pathway_overlap"][0]["outcome"],
          f"{o['pathway_overlap'][0]['relative_eigenvalue']:.2e}"] for o in report["overlap"]])
    return blocks


# --- Recovery ----------------------------------------------------------------------------------

def identification_block(report):
    rows = []
    for scenario in report["scenarios"]:
        name = scenario["scenario"]
        verdict = report["identification"][name]
        if "error" in verdict:
            rows.append([SCENARIO_LABELS[name], "—", "—", "—", verdict["error"]])
            continue
        values = verdict["eigenvalues"] or []
        weakest = (verdict.get("weakest") or [None])[0]
        direction = " ".join(f"{t['loading']:+.2f} {code(t['coordinate'])}"
                             for t in weakest["loadings"] if abs(t["loading"]) >= 0.2) \
            if weakest else "—"
        rows.append([SCENARIO_LABELS[name], verdict["state"].replace("_", " "),
                     str(verdict["null_dimension"]), str(verdict["weak_dimension"]),
                     g(min(values) if values else None, ".2e"), direction])
    return table(["scenario", "pre-fit verdict", "nulls", "weak", "smallest efficiency",
                  "weakest direction (loadings of at least 0.2)"], rows)


def boundary_block(report):
    bounds = report["descriptive_bounds"]
    rows = []
    for scenario in report["scenarios"]:
        for arm, stages in scenario["boundary"].items():
            for stage, entry in stages.items():
                if "sigma_w_collapsed" not in entry and not entry["at_start"]:
                    continue
                label = ARM_LABELS[arm] + (", measurement-only fit" if stage == "measurement" else "")
                rows.append([SCENARIO_LABELS[scenario["scenario"]], label, str(entry["recorded"]),
                             str(entry.get("sigma_w_collapsed", "—")),
                             str(entry.get("sigma_w_inflated", "—")),
                             ", ".join(f"{k} {n}" for k, n in entry["at_start"].items()) or "none"])
    return (f"Fits per scenario and arm, a failed fit counted where it went: at its own estimates "
            f"where it was kept with its uncertainty unavailable (issue #323), else at its rerun "
            f"without uncertainty. "
            f"SIGMA_W is collapsed below {g(bounds['sigma_w_collapsed_below'])} of its truth and "
            f"inflated above {g(bounds['sigma_w_inflated_above'])} times it; *at start* counts fits "
            "that left a parameter at its starting value, which is its truth, to the rounding of its "
            "chart.\n\n"
            + table(["scenario", "arm", "fits recorded", "SIGMA_W collapsed", "SIGMA_W inflated",
                     "at start"], rows, left=2))


def row_of(report, scenario, arm, estimand):
    for s in report["scenarios"]:
        if s["scenario"] == scenario:
            for r in s["rows"]:
                if r["arm"] == arm and r["estimand"] == estimand:
                    return r
    fail(f"no row {scenario}/{arm}/{estimand}")


def scenario_of(report, name):
    return next(s for s in report["scenarios"] if s["scenario"] == name)


def pct(value):
    return f"{100 * value:+.1f}%"


def verdicts_of(scenario):
    rows = [r for r in scenario["rows"] if "verdict" in r]
    misses = [r for r in rows if not (r["verdict"]["relative_bias_ok"] and r["verdict"]["coverage_ok"])]
    return rows, misses


def collapse_counts(scenario, arm, stage="fit"):
    entry = scenario["boundary"][arm][stage]
    return entry.get("sigma_w_collapsed", 0), entry.get("sigma_w_inflated", 0), entry["recorded"]


def findings(report):
    """The full tier's findings, each computed from the report."""
    out = []
    names = [s["scenario"] for s in report["scenarios"]]
    # A scenario recovers when every bias is within its tolerance and every coverage within 0.05
    # of the declared interval.
    def recovers(name):
        rows, _ = verdicts_of(scenario_of(report, name))
        return all(r["verdict"]["relative_bias_ok"] and 0.80 <= r["coverage"] <= 1.0 for r in rows)
    recovered = [n for n in names if recovers(n)]
    if set(recovered) != {"m3", "m5", "associated", "population"}:
        fail(f"the findings state that m3, m5, associated and population recover; the report "
             f"says {recovered}")
    detail = []
    for n in ["m3", "m5", "associated", "population"]:
        rows, misses = verdicts_of(scenario_of(report, n))
        text = f"{SCENARIO_LABELS[n]}: {len(rows) - len(misses)} of {len(rows)}"
        if misses:
            text += " (" + ", ".join(f"{r['estimand']} coverage {r['coverage']:.2f}"
                                     for r in misses) + ")"
        detail.append(text)
    out.append(
        "- **Three weights per subject recover the curve and the clearance exponent; one or two do "
        "not.** Every joint-arm bias is within its tolerance at three and five weights, with the "
        "associated covariance and with the population curve, and the verdicts that miss there miss "
        "on coverage just outside `[0.85, 0.99]`. The verdicts held: " + "; ".join(detail) + ".")

    m1, m2 = scenario_of(report, "m1"), scenario_of(report, "m2")
    c1, i1, n1 = collapse_counts(m1, "joint")
    c2, i2, n2 = collapse_counts(m2, "joint")
    dense = [collapse_counts(scenario_of(report, n), "joint") for n in ["m3", "m5", "associated",
                                                                         "population"]]
    if any(c or i for c, i, _ in dense) or c1 == 0 or c2 == 0:
        fail("the findings state that only the one- and two-weight joint fits leave SIGMA_W")
    failures = [f for s in (m1, m2) for f in s["failures"]]
    collapsed_failures = [f for f in failures
                          if (f.get("without_uncertainty") or {}).get("values", {}).get("SIGMA_W",
                                                                                        1.0)
                          < report["descriptive_bounds"]["sigma_w_collapsed_below"]
                          * report["truth"]["SIGMA_W"]]
    if len(collapsed_failures) != len(failures) or not failures:
        fail("the findings state that every sparse-design failure is a collapsed SIGMA_W")
    # A report made before issue #323 names no kind: there every failure was the command, and the
    # uncertainty step's is told by its rerun without uncertainty succeeding.
    kept = all("failure" in f for f in failures)
    if any(f.get("failure", "uncertainty_unavailable") != "uncertainty_unavailable"
           or f["without_uncertainty"]["status"] != "ok" for f in failures):
        fail("the findings state that every sparse-design failure is its uncertainty step's")
    largest = max(f["without_uncertainty"]["values"]["SIGMA_W"] for f in failures)
    where = (f"each is kept with its uncertainty unavailable (issue #323) and ends with SIGMA_W "
             f"at or below {largest:.1e}" if kept else
             f"rerun without uncertainty, each ends with SIGMA_W at or below {largest:.1e}; this "
             "report predates issue #323, since which `mantra fit` keeps such a fit with its "
             "uncertainty named unavailable")
    b1, w1 = row_of(report, "m1", "joint", "BWCL"), row_of(report, "m1", "joint", "WMAX")
    out.append(
        f"- **The sparse designs fail at a boundary: the weight measurement error collapses.** "
        f"With one weight, {c1} of {n1} joint fits end with SIGMA_W below a tenth of its truth and "
        f"{i1} above twice it; with two, {c2} of {n2} below and {i2} above. No fit at three or more "
        "weights does either. With no more weights per subject than curve effects acting at those "
        "times (at time zero only the birth-weight effect acts), a subject's curve can pass "
        "through its weights, and the likelihood stays finite as the measurement error goes to "
        f"zero. Every one of the {len(failures)} failed fits in these designs is the default "
        "uncertainty step failing after it (a subject's Laplace log-determinant has no factor "
        f"there; {where}). "
        f"{row_of(report, 'm1', 'joint', 'CL0')['unconverged']} of the one-weight joint fits stop at the 30-iteration "
        f"budget, and the clearance exponent is biased {pct(b1['relative_bias'])} "
        f"(WMAX {pct(w1['relative_bias'])}).")

    ident = report["identification"]

    def top(name, which, count=2):
        loadings = sorted(ident[name]["weakest"][which]["loadings"],
                          key=lambda t: -abs(t["loading"]))[:count]
        return {t["coordinate"] for t in loadings}
    if top("m1", 0) != {"log_WMAX", "BWCL"} or top("m2", 0) != {"log_WMAX", "log_T50"} \
            or top("population", 0) != {"log_WMAX", "log_T50"} \
            or top("m1", 1, 1) != {"log_SIGMA_W"} or top("m2", 1, 1) != {"log_SIGMA_W"}:
        fail("the findings state the weakest directions of the one-, two-weight and population "
             "designs")
    eff = {n: sorted(ident[n]["eigenvalues"]) for n in names}
    wmax1 = row_of(report, "m1", "joint", "WMAX")
    out.append(
        "- **The pre-fit operator names the one-weight design's bias, not the collapse.** Every "
        "design is locally identified at the truth under the default weak cutoff (`1e-4` of the "
        "largest eigenvalue). With one weight the weakest direction, at efficiency "
        f"{eff['m1'][0]:.3f}, is WMAX against the clearance exponent: the growth is seen only "
        f"through clearance, and those are the two estimates that go wrong "
        f"({pct(wmax1['relative_bias'])} and {pct(b1['relative_bias'])}). With two weights the "
        f"weakest, at {eff['m2'][0]:.3f}, is WMAX against T50 (the growth's size against its "
        f"timing), which the population curve shares at {eff['population'][0]:.3f} and recovers "
        "along. In both sparse designs SIGMA_W against a curve variance is only the next direction "
        f"({eff['m1'][1]:.2f} and {eff['m2'][1]:.2f}; the designs that recover have smallest "
        f"efficiencies {', '.join(f'{eff[n][0]:.2f}' for n in ['m3', 'm5', 'associated'])}). The "
        "collapse is a property of the likelihood away from the truth, where the curve passes "
        "through the weights, not of the information at it. Counting weights against the curve "
        "effects that act at them is the check this study supports.")

    pm1 = scenario_of(report, "m1")["boundary"]["plug_in"]["measurement"]
    held_at_start = {k: n for k, n in pm1["at_start"].items() if k in ("WMAX", "T50")}
    if set(held_at_start) != {"WMAX", "T50"}:
        fail("the findings state that the one-weight measurement-only fit leaves WMAX and T50 at "
             "their start values")
    bp1 = row_of(report, "m1", "plug_in", "BWCL")
    bj3, bp3, bi3 = (row_of(report, "m3", a, "BWCL") for a in ("joint", "plug_in", "interpolation"))
    ci1, si1 = row_of(report, "m1", "interpolation", "CL0"), row_of(report, "m1", "interpolation",
                                                                      "SIGMA_PROP")
    out.append(
        f"- **The controls.** With one weight, the plug-in's measurement-only fit leaves WMAX and "
        f"T50 at their start values in {min(held_at_start.values()) if held_at_start else 0}"
        f" of {pm1['recorded']} replicates (the birth weight does not inform them, and the study "
        f"starts at the truth), so its clearance exponent ({pct(bp1['relative_bias'])}, coverage "
        f"{bp1['coverage']:.2f}) reads the true growth curve; it is no evidence for freezing. At "
        f"three weights the plug-in matches the joint fit (clearance exponent "
        f"{pct(bp3['relative_bias'])} against {pct(bj3['relative_bias'])}, coverage "
        f"{bp3['coverage']:.2f} against {bj3['coverage']:.2f}): where the curve is determined by its "
        f"own measurements, freezing it costs little here. Interpolation estimates no curve, so "
        f"nothing collapses, but it biases: {pct(bi3['relative_bias'])} on the clearance exponent "
        f"at three weights, and with one weight {pct(ci1['relative_bias'])} on CL0 with the "
        f"proportional error's coverage {si1['coverage']:.2f}.")

    cov = row_of(report, "associated", "joint", "omega_covariance[ETA_W0,ETA_CL]")
    overlap = ident["associated"]["pathway_overlap"][0]
    out.append(
        f"- **Both pathways at once.** With the birth-weight effect correlated with clearance's, "
        f"the overlap check passes ({overlap['outcome']}, relative eigenvalue "
        f"{overlap['relative_eigenvalue']:.2f}) and the covariance is recovered "
        f"({pct(cov['relative_bias'])}, coverage {cov['coverage']:.2f}) beside the structural "
        "exponent.")
    seconds = {n: scenario_of(report, n)["median_seconds"] for n in names}
    out.append(
        f"- **Cost.** A joint fit takes a median {seconds['m3']['joint']:.0f} s at three weights "
        f"against {seconds['m3']['plug_in']:.0f} s for the plug-in's two fits, and "
        f"{seconds['m1']['joint']:.0f} s with one weight, where most fits run to the budget.")
    return "\n".join(out)


def recovery_blocks(report, mode):
    blocks = {"identification": identification_block(report), "boundary": boundary_block(report)}
    out = []
    for scenario in report["scenarios"]:
        out.append(f"**{SCENARIO_LABELS[scenario['scenario']]}** ({report['replicates']} replicates "
                   f"of {report['subjects']} subjects; weights at "
                   f"{', '.join(g(t) for t in scenario['weight_times'])} h)\n")
        out.append(table(
            ["arm", "estimand", "truth", "mean", "relative bias", "RMSE", "SE / SD", "95% coverage",
             "failed / unconverged"],
            [[ARM_LABELS[r["arm"]], r["estimand"], g(r["truth"], ".4g"), g(r.get("mean"), ".4g"),
              f"{100 * r['relative_bias']:+.1f}%" if "relative_bias" in r else "—",
              g(r.get("rmse"), ".3g"),
              g((r.get("mean_standard_error") or float("nan")) / r["empirical_sd"], ".2f")
              if r.get("empirical_sd") else "—",
              g(r.get("coverage"), ".2f"), f"{r['failed']} / {r['unconverged']}"]
             for r in scenario["rows"]], left=2))
        out.append("")
    blocks["recovery"] = "\n".join(out)
    rows = [[SCENARIO_LABELS[s["scenario"]], *[g(s["median_seconds"].get(a), ".1f")
                                               for a in ARM_LABELS]] for s in report["scenarios"]]
    blocks["runtime"] = table(["scenario", *[f"{ARM_LABELS[a]} (s)" for a in ARM_LABELS]], rows)
    def rerun(f):
        point = f.get("without_uncertainty")
        if not point:
            return ""
        # A fit kept with its uncertainty unavailable (issue #323) went to its own estimates.
        label = ("Kept, uncertainty unavailable" if f.get("failure") == "uncertainty_unavailable"
                 else "Without uncertainty")
        if point["status"] != "ok":
            return f" {label}: {point['error']}"
        state = "converged" if point["converged"] else "unconverged"
        sigma = point["values"].get("SIGMA_W")
        return f" {label}: {state}" + (f", SIGMA_W {sigma:.2e}." if sigma is not None else ".")
    failures = [f"- {SCENARIO_LABELS[s['scenario']]} replicate {f['replicate']}, "
                f"{ARM_LABELS[f['arm']]}: {f['error']}{rerun(f)}"
                for s in report["scenarios"] for f in s["failures"]]
    blocks["failures"] = "\n".join(failures) if failures else "No fit failed."
    if mode == "full":
        verdicts = [(s["scenario"], r) for s in report["scenarios"] for r in s["rows"] if "verdict" in r]
        held = sum(r["verdict"]["relative_bias_ok"] and r["verdict"]["coverage_ok"] for _, r in verdicts)
        rows = [[SCENARIO_LABELS[s], r["estimand"],
                 f"{100 * r['relative_bias']:+.1f}%" if "relative_bias" in r else "—",
                 f"±{100 * r['verdict']['relative_bias_within']:.0f}%", g(r.get("coverage"), ".2f"),
                 f"[{r['verdict']['coverage_within'][0]:.2f}, {r['verdict']['coverage_within'][1]:.2f}]",
                 "holds" if r["verdict"]["relative_bias_ok"] and r["verdict"]["coverage_ok"]
                 else "**misses**"] for s, r in verdicts]
        blocks["verdicts"] = f"{held} of {len(verdicts)} joint-arm verdicts hold.\n\n" + table(
            ["scenario", "estimand", "relative bias", "tolerance", "coverage", "tolerance", "verdict"],
            rows, left=2)
        blocks["findings"] = findings(report)
    else:
        blocks["verdicts"] = "The smoke tier declares no verdicts."
        blocks["findings"] = "The smoke tier states no findings."
    root = Path(report["_root"])
    assets = root / "validation/covariate_trajectories/assets"
    figures = []
    name = asset_name("density", "svg", mode)
    if (assets / name).exists():
        figures.append(f"![The clearance exponent by design and arm](assets/{name})\n\n*The "
                       "clearance exponent's relative bias and 95% interval coverage by weights per "
                       "subject and arm.*")
    name = asset_name("sigma_w", "svg", mode)
    if (assets / name).exists():
        figures.append(f"![The weight measurement error by design](assets/{name})\n\n*The weight "
                       "measurement error each joint fit and each plug-in measurement-only fit ended "
                       "at, on a log scale; a failed fit is drawn hollow where it went: at its own "
                       "estimates where it was kept with its uncertainty unavailable (issue #323), "
                       "else at its rerun without uncertainty.*")
    if not figures:
        fail("the recovery figures are missing")
    blocks["figures"] = "\n\n".join(figures)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--page", required=True, choices=["exactness", "recovery"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/covariate_trajectories"
    if args.page == "exactness":
        report = json.loads((layer / "exactness/reports/exactness.json").read_text())
        render_blocks(layer / "exactness/README.md", exactness_blocks(report), args.check,
                      "python3 validation/scripts/render_covariate_trajectories.py . --page exactness")
        return
    if args.mode is None:
        fail("--page recovery needs --mode")
    report = json.loads(report_path(layer / "reports", "recovery", args.mode).read_text())
    report["_root"] = str(root)
    blocks = recovery_blocks(report, args.mode)
    renderer = f"render_covariate_trajectories.py . --page recovery --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


main()
