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
verdict, each arm's recovery, and in the full tier the joint arm's verdicts against the tolerances
declared before the run.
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
        rows.append([SCENARIO_LABELS[name], verdict["state"].replace("_", " "),
                     str(verdict["null_dimension"]), str(verdict["weak_dimension"]),
                     g(min(values) if values else None, ".2e")])
    return table(["scenario", "pre-fit verdict", "nulls", "weak", "smallest efficiency"], rows)


def findings(report):
    """The full tier's findings, each computed from the report (written after the first full run)."""
    return "Findings are written from the first full run."


def recovery_blocks(report, mode):
    blocks = {"identification": identification_block(report)}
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
    failures = [f"- {SCENARIO_LABELS[s['scenario']]} replicate {f['replicate']}, "
                f"{ARM_LABELS[f['arm']]}: {f['error']}"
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
    name = asset_name("density", "svg", mode)
    root = Path(report["_root"])
    blocks["figures"] = (f"![The clearance exponent by design and arm](assets/{name})\n\n*The clearance "
                         "exponent's relative bias and 95% interval coverage by weights per subject "
                         "and arm.*") if (root / "validation/covariate_trajectories/assets" / name).exists() \
        else "The smoke tier draws no density figure."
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
