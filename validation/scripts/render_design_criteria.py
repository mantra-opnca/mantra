#!/usr/bin/env python3
"""Render the tables of `validation/design_criteria/README.md` from `reports/comparison.json`
(issue #49), failing when a statement of the page no longer holds: every criterion's baseline value
within 1e-10 and exact time gradient within 1e-10 (relative) of the oracle (the AUC estimand, whose
contrast is a central difference, within 1e-5), every optimum's times within 1e-3 h and its value
no worse than the oracle's by more than 1e-9, the D-criterion's optimum chart-invariant and its offset
`2 ln |det J|`, the A-criterion moved by an untransformed weight and not by a transformed one, and the
singularity policies as stated. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_criteria.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    if value is None:
        return "-"
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_criteria: {message}")


LABELS = {
    "d_full": "D, full",
    "ds_fixed": "Ds (Schur over the variances)",
    "d_principal_fixed": "D, principal fixed-effect block",
    "a_fixed": "A, identity weight (Schur)",
    "c_log_cl": "c, log CL (Schur)",
    "c_auc": "c, typical AUC over [0, 24] (estimand)",
    "d_full_natural": "D, natural chart",
    "a_fixed_natural_identity": "A, natural chart, identity weight",
    "a_fixed_natural_transformed": "A, natural chart, transformed weight",
    "c_sum_operator": "c, log CL + log Ka (Schur)",
    "c_sum_natural_identity": "c, natural chart, the same contrast untransformed (CL + Ka)",
    "c_sum_natural_transformed": "c, natural chart, the contrast transformed (J^-T c)",
    "c_auc_natural": "c, typical AUC, natural chart (estimand)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_criteria"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows = []
    for name, e in c["cases"].items():
        bound = 1e-5 if name.startswith("c_auc") else 1e-10
        scale = max(1.0, abs(e["oracle_baseline_value"]))
        if e["baseline_value_difference"] > bound * scale or e["baseline_gradient_max_relative_difference"] > bound:
            fail(f"{name} baseline differs: value {e['baseline_value_difference']:.2e}, gradient {e['baseline_gradient_max_relative_difference']:.2e}")
        if "selected_times" in e:
            if e["max_abs_time_difference"] > 1e-3 or e["selected_minus_oracle"] < -1e-9:
                fail(f"{name} optimum differs: times {e['max_abs_time_difference']:.2e}, value {e['selected_minus_oracle']:.2e}")
        rows.append([LABELS[name], sci(e["baseline_value_difference"]), sci(e["baseline_gradient_max_relative_difference"]),
                     ", ".join(f"{t:.4f}" for t in e["selected_times"]) if "selected_times" in e else "(evaluated only)",
                     sci(e.get("max_abs_time_difference")), sci(e.get("selected_minus_oracle")),
                     f"{e['agreeing_starts']} of {e['starts']}" if "agreeing_starts" in e else "-"])
    criteria = table(["criterion", "baseline value: abs. difference", "baseline time gradient: max rel. difference",
                      "selected times (h)", "times: max abs. difference to the oracle", "value: mantra - oracle",
                      "starts agreeing"],
                     ["---", "---:", "---:", "---", "---:", "---:", "---:"], rows)
    auc = c["cases"]["c_auc"]
    if auc["contrast_max_relative_difference"] > 1e-5:
        fail(f"the AUC contrast differs by {auc['contrast_max_relative_difference']:.2e}")
    estimand = table(["coordinate", "mantra (central difference)", "oracle (closed form)"], ["---", "---:", "---:"],
                     [[f"`{lab}`", f"{a:.8g}", f"{b:.8g}"] for lab, a, b in zip(["log_CL", "log_V", "log_Ka"], auc["contrast"], auc["oracle_contrast"])]
                     + [["max rel. difference", sci(auc["contrast_max_relative_difference"]), ""]])
    ci = c["chart_invariance"]
    if ci["d_times_operator_vs_natural"] > 1e-6 or abs(ci["d_value_offset"] - ci["two_log_abs_det_jacobian"]) > 1e-9:
        fail("the D-optimum is not chart-invariant")
    if ci["a_times_operator_vs_natural_transformed"] > 1e-5 or ci["a_times_operator_vs_natural_identity"] < 0.1:
        fail("the A-criterion's chart behaviour is not as stated")
    if (ci["c_times_operator_vs_natural_transformed"] > 1e-5 or ci["c_times_operator_vs_natural_identity"] < 0.1
            or ci["c_auc_times_operator_vs_natural"] > 1e-4):
        fail("the c-criterion's chart behaviour is not as stated")
    if c["cases"]["c_auc_natural"]["contrast_max_relative_difference"] > 1e-5:
        fail("the natural-chart AUC contrast differs from the oracle's chain rule")
    charts = table(["comparison", "value"], ["---", "---:"], [
        ["D-optimal times, operator vs natural chart: max abs. difference (h)", sci(ci["d_times_operator_vs_natural"])],
        ["D value, natural minus operator chart, at the optimum", f"{ci['d_value_offset']:.12f}"],
        ["the same at the baseline", f"{ci['d_baseline_value_offset']:.12f}"],
        ["`2 ln abs(det J)` (oracle)", f"{ci['two_log_abs_det_jacobian']:.12f}"],
        ["A-optimal times, operator chart vs natural chart with the transformed weight (h)", sci(ci["a_times_operator_vs_natural_transformed"])],
        ["A-optimal times, operator chart vs natural chart with the identity weight (h)", f"{ci['a_times_operator_vs_natural_identity']:.3f}"],
        ["c-optimal times (log CL + log Ka), operator chart vs natural chart with the contrast transformed (h)", sci(ci["c_times_operator_vs_natural_transformed"])],
        ["c-optimal times (log CL + log Ka), operator chart vs natural chart with the contrast untransformed (h)", f"{ci['c_times_operator_vs_natural_identity']:.3f}"],
        ["c-optimal times for the AUC estimand, operator vs natural chart (h)", sci(ci["c_auc_times_operator_vs_natural"])],
    ])
    s = c["singularity"]
    if s["non_evaluable"]["status"] != "not_evaluable" or s["pseudo_inverse"]["rank"] != s["oracle_rank"] or s["ridge"]["status"] != "evaluable":
        fail("the singularity policies are not as stated")
    singularity = table(["policy", "status", "rank", "value", "what it says"], ["---", "---", "---:", "---:", "---"], [
        [f"`{k}`", s[k]["status"], str(s[k]["rank"] or "-"), "-" if s[k]["value"] is None else f"{s[k]['value']:.6f}",
         (s[k]["regularization"] or s[k]["message"] or "").replace("|", "/")]
        for k in ["non_evaluable", "pseudo_inverse", "ridge"]
    ] + [["oracle numerical rank (eigenvalues above 1e-10 of the largest)", "", str(s["oracle_rank"]), "", ""]])
    render(layer / "README.md", {"criteria": criteria, "estimand": estimand, "charts": charts, "singularity": singularity},
           args.check, "python3 validation/scripts/render_design_criteria.py")


if __name__ == "__main__":
    main()
