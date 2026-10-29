#!/usr/bin/env python3
"""Render `validation/population_prior/README.md`'s tables from its report (issue #202). `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_population_prior.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def study_table(study):
    """One row per scenario and arm: completions, bias, RMSE and coverage of the log fixed effects."""
    rows = []
    for scenario in study["scenarios"]:
        for arm, entry in sorted(scenario["summary"].items()):
            q = entry["quantities"]

            def cell(name, field, fmt):
                value = q.get(name, {}).get(field)
                return "-" if value is None else format(value, fmt)
            difference = entry.get("difference_from_pooled")
            rows.append([
                scenario["id"], f"`{arm}`",
                f"{entry['converged']}/{entry['replicates']} ({entry['failed']} failed, "
                f"{entry['not_converged']} unconverged)",
                *[f"{cell(p, 'bias', '+.3f')} / {cell(p, 'rmse', '.3f')} / {cell(p, 'coverage_all', '.2f')}"
                  for p in ("log_CL", "log_V", "log_Ka")],
                f"{cell('omega_ETA_KA', 'bias', '+.4f')} / {cell('omega_ETA_KA', 'rmse', '.4f')}",
                "-" if not difference else
                " ".join(f"{difference[k]['mean_abs']:.3f}" for k in
                         ("log_CL", "log_V", "log_Ka", "omega_ETA_CL", "omega_ETA_V", "omega_ETA_KA")),
            ])
    header = (f"{study['phase']} phase, {study['replicates_per_scenario']} replicates per scenario, "
              f"protocol {'frozen' if study['protocol_frozen'] else 'not frozen'} "
              f"(sha256 {study['protocol_digest'][:12]}), {study['seconds']} s.")
    return header + "\n\n" + table(
        ["scenario", "arm", "converged of replicates",
         "log CL: bias / RMSE / coverage", "log V: bias / RMSE / coverage",
         "log Ka: bias / RMSE / coverage", "Ka variance: bias / RMSE",
         "mean abs difference from pooled (log CL, log V, log Ka, three variances)"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---"], rows)


VARIANCES = ("omega_ETA_CL", "omega_ETA_V", "omega_ETA_KA")
LOG_FIXED = ("log_CL", "log_V", "log_Ka")


def decisions(study):
    """The frozen protocol's three rules (`protocol.json` `thresholds`), applied to the held-out run."""
    arms = {s["id"]: s["summary"] for s in study["scenarios"]}
    s1 = arms["S1_calibrated"]["map"]["quantities"]
    coverage = [s1[q]["coverage_all"] for q in LOG_FIXED]
    s7 = arms["S7_sequential"]
    karlsson = s7["map_chart_omega_karlsson"]["difference_from_pooled"]
    by_n = s7["map_chart_omega_n"]["difference_from_pooled"]
    ratios = [karlsson[q]["mean_abs"] / by_n[q]["mean_abs"] for q in VARIANCES]
    fixed_no_worse = all(karlsson[q]["mean_abs"] <= by_n[q]["mean_abs"] for q in LOG_FIXED)
    chart = s7["map_chart"]["difference_from_pooled"]
    natural = s7["map_natural"]["difference_from_pooled"]
    gains = [chart[q]["mean_abs"] - natural[q]["mean_abs"] for q in LOG_FIXED]
    return [
        ("D1", "S1 MAP coverage of log CL, log V, log Ka each in [0.92, 0.975]",
         " / ".join(f"{c:.3f}" for c in coverage), all(0.92 <= c <= 0.975 for c in coverage)),
        ("D2", "S7 Karlsson df within 10% of df = N_A on every variance, no worse on the fixed effects",
         "variance ratios " + " / ".join(f"{r:.2f}" for r in ratios)
         + f"; fixed effects {'no worse' if fixed_no_worse else 'worse'}",
         all(r <= 1.10 for r in ratios) and fixed_no_worse),
        ("D3", "S7 natural transport closer to pooled than chart by at least 0.05 on each log fixed effect",
         "chart minus natural " + " / ".join(f"{g:+.4f}" for g in gains), all(g >= 0.05 for g in gains)),
    ]


def decision_table(study):
    rows = [[rule, text, measured, "met" if met else "not met"] for rule, text, measured, met in decisions(study)]
    return table(["rule", "frozen threshold", "held-out measurement", "outcome"],
                 ["---", "---", "---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_prior"
    report = json.loads((layer / "reports" / "evidence.json").read_text())

    densities = table(
        ["factor", "chart coordinates", "-log pi at the model's point"],
        ["---", "---", "---:"],
        [[case["case"], ", ".join(f"`{l}`" for l in case["labels"]), f"{case['value']:.6f}"]
         for case in report["densities"]["cases"]])

    nwpri = report["nwpri"]
    identity = table(
        ["alpha", "beta", "variance", "-log pi (nwpri, df = 2 alpha, omega_p = beta / alpha)"],
        ["---:", "---:", "---:", "---:"],
        [[f"{r['alpha']:g}", f"{r['beta']:g}", f"{r['variance']:g}", f"{r['value']:.6f}"]
         for r in nwpri["identity"]])
    reading_rows = []
    for reading in nwpri["readings"]:
        s = reading["details"]["summaries"]
        reading_rows.append([
            f"`{reading['convention']}`", f"{reading['df']:g}", f"{reading['matrix'][0][0]:g}",
            f"{reading['details']['scale'][0][0]:.4f}", f"{s['mode'][0][0]:.4f}",
            f"{s['mean'][0][0]:.4f}" if s.get("mean") else "none",
            f"{s['inverse_mean_precision'][0][0]:.4f}"])
    readings = table(
        ["reading", "df", "declared [0][0]", "Psi [0][0]", "mode [0][0]", "mean [0][0]",
         "E[Omega^-1]^-1 [0][0]"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"], reading_rows)

    update = report["gaussian_update"]
    estimators = table(
        ["estimator", "A", "B", "update A", "update B", "largest relative distance",
         "objective = likelihood + prior"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---"],
        [[f"`{r['estimator']}`", f"{r['estimate'][0]:.6f}", f"{r['estimate'][1]:.6f}",
          f"{r['update'][0]:.6f}", f"{r['update'][1]:.6f}", f"{r['largest_relative_error']:.1e}",
          "yes" if r["objective_is_likelihood_plus_prior"] else "no"]
         for r in update["estimators"]])

    posterior = report["posterior_local"]
    p, e = posterior["precision"], posterior["expected"]
    posterior_table = table(
        ["entry", "posterior_local precision", "H_D + C^-1"],
        ["---", "---:", "---:"],
        [[f"[{i}][{j}]", f"{p[i][j]:.6f}", f"{e[i][j]:.6f}"] for i in range(2) for j in range(2)]
        + [["likelihood block at the posterior mode", posterior["likelihood_outcome"],
            f"ridge {posterior['likelihood_ridge']:g}"],
           ["posterior_local", posterior["posterior_outcome"], f"ridge {posterior['posterior_ridge']:g}"]])

    sequential = report["sequential"]
    sequential_rows = [["study B alone (no prior)",
                        f"{sequential['study_b_alone_difference_in_pooled_se'][0]:+.3f}",
                        f"{sequential['study_b_alone_difference_in_pooled_se'][1]:+.3f}",
                        f"{sequential['study_b_alone_omega'][0][0]:.3f}"]]
    for row in sequential["sequential"]:
        sequential_rows.append([row["prior"], f"{row['difference_in_pooled_se'][0]:+.3f}",
                                f"{row['difference_in_pooled_se'][1]:+.3f}", f"{row['omega'][0][0]:.3f}"])
    sequential_rows.append(["pooled fit of A and B", "0", "0", f"{sequential['pooled_omega'][0][0]:.3f}"])
    sequential_table = table(
        ["study B fitted with", "A minus pooled (pooled SE)", "B minus pooled (pooled SE)", "Omega[A][A]"],
        ["---", "---:", "---:", "---:"], sequential_rows)

    refusals = table(
        ["declaration", "refused by name", "message"],
        ["---", "---", "---"],
        [[r["case"], "yes" if r["refused"] else "**no**", r["message"].replace("|", "/")]
         for r in report["refusals"]])

    blocks = {}
    for name, stem in [("study-pilot", "study_pilot"), ("study-held-out", "study")]:
        path = layer / "reports" / f"{stem}.json"
        blocks[name] = study_table(json.loads(path.read_text())) if path.exists() else \
            "Not run yet."
    held_out = layer / "reports" / "study.json"
    blocks["study-decisions"] = decision_table(json.loads(held_out.read_text())) \
        if held_out.exists() else "Not run yet."

    render(layer / "README.md", {
        **blocks,
        "densities": densities, "nwpri-identity": identity, "nwpri-readings": readings,
        "estimators": estimators, "posterior": posterior_table, "sequential": sequential_table,
        "refusals": refusals,
    }, args.check, "python3 validation/scripts/render_population_prior.py")


if __name__ == "__main__":
    main()
