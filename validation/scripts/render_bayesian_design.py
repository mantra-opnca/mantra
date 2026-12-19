"""Render the tables of `validation/bayesian_design/README.md` (issue #383) from its reports.
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_bayesian_design.py [ROOT] [--mode smoke|full] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import render, table  # noqa: E402


def g(x, digits=3):
    if x is None:
        return "n/a"
    return f"{x:.{digits}g}"


def rate_cell(rate):
    i = rate["interval"]
    return f"{rate['name']} {rate['successes']}/{rate['trials']} = {rate['rate']:.2f} [{i['lower']:.2f}, {i['upper']:.2f}]"


def oracle_tables(o):
    checks = table(["check", "holds"], ["---", "---"],
                   [[c["check"], "yes" if c["passed"] else "**no**"] for c in o["checks"]])
    ds = o["cases"]["ds"]
    strength = table(["prior on (THETA, BETA)", "Ds of Q, MANTRA", "oracle", "data Schur + prior entry",
                      "posterior SD of BETA"], ["---", "---:", "---:", "---:", "---:"],
                     [[k, g(ds[k]["criterion"], 10), g(ds[k]["oracle"], 10), g(ds[k]["wrong_order"], 10),
                       g(ds[k]["posterior_sd_beta"], 4)] for k in ("weak", "moderate", "strong")]
                     + [["none (data alone)", g(ds["data_only"], 10), "", "", ""]])
    ig, fit = o["cases"]["information_gain"], o["cases"]["map_fit"]
    gain = table(["quantity", "value"], ["---", "---:"], [
        ["Gaussian information gain, closed form ln det(I + P F) / 2", g(ig["closed_form"], 10)],
        ["from MANTRA's Ds over (THETA, BETA)", g(ig["mantra"], 10)],
        [f"Monte Carlo, {ig['draws']} draws (MCSE)", f"{g(ig['monte_carlo'], 6)} ({g(ig['mcse'], 2)})"],
        ["MAP fit: THETA, BETA", ", ".join(g(v, 8) for v in fit["map"])],
        ["GLS posterior mean at the fit's variances", ", ".join(g(v, 8) for v in fit["gls_posterior_mean"])],
        [f"SD of THETA + {g(fit['contrast_x'])} BETA, posterior_local", g(fit["contrast_sd"], 5)],
        ["the same, variances held at their estimates", g(fit["contrast_sd_given_variances"], 5)]])
    return checks, strength, gain


def ranking_tables(r):
    columns = list(r["columns"])
    rows = []
    for design in sorted(r["columns"]["weak"]):
        row = [design]
        for c in columns:
            v = r["columns"][c][design]
            rank = r["ranking"][c].index(design) + 1 if design in r["ranking"][c] else None
            row.append(f"{g(v, 4)} ({rank})" if v is not None else "not evaluable")
        rows.append(row)
    values = table(["design", *[f"{c} (rank)" for c in columns]], ["---"] + ["---:"] * len(columns), rows)
    pair = [f for f in r["order_changes"] if set(f["designs"]) == {"rich_12_decorrelated", "rich_12_growth_curve"}]
    changes = table(["designs", "between", "difference, then"], ["---", "---", "---"],
                    [[" vs ".join(f["designs"]), " and ".join(f["between"]), ", ".join(g(x, 3) for x in f["differences"])]
                     for f in pair])
    return values, changes, len(r["order_changes"])


def target_cell(rec):
    t = rec.get("target")
    if not t:
        return ["", "", "", ""]
    return [g(t["bias"]), g(t["rmse"]), g(t["fit_coverage"], 2), g(t["mean_posterior_sd"])]


def matrix_table(cells, fixture):
    rows = []
    for rec in cells:
        if rec.get("fixture") != fixture:
            continue
        if "error" in rec:
            rows.append([rec["id"], "**error**: " + rec["error"].splitlines()[0], "", "", "", "", "", "", "", ""])
            continue
        d = rec["denominators"]
        decision = rec.get("decision")
        rates = "; ".join(rate_cell(x) for x in decision["rates"]) if decision else "no target"
        counts = decision["counts"] if decision else {}
        unresolved = f"{counts.get('unresolved', 0)}/{counts.get('no_posterior', 0)}" if decision else ""
        first = rec["strata"][0]
        split = ", ".join(f"{s['first']}+{s['second']}" for s in rec.get("prior_split", [])) or ""
        rows.append([rec["id"], f"{d['converged']}/{d['requested']}", *target_cell(rec), rates, unresolved,
                     f"{g(first['rmse_log'])} / {g(first['mean_dosing_loss'])}", split])
    return table(["cell", "converged", "target bias", "target RMSE", "coverage", "posterior SD", "decision rate [95%]",
                  "unresolved / no posterior", "first stratum: log-CL RMSE / dosing loss", "prior split"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---"], rows)


def why_table(cells):
    seen, rows = set(), []
    for rec in cells:
        key = (rec.get("fixture"), rec.get("why"))
        if key in seen or rec.get("why") is None:
            continue
        seen.add(key)
        rows.append([rec["fixture"], rec["why"], str(sum(1 for c in cells if (c.get("fixture"), c.get("why")) == key))])
    return table(["fixture", "factor", "cells"], ["---", "---", "---:"], rows)


def sampled_table(s, full):
    def counts(record):
        c = (record.get("decision") or {}).get("counts", {})
        return f"{c.get('act', 0)}/{c.get('no_act', 0)}/{c.get('unresolved', 0)}/{c.get('no_posterior', 0)}"

    rows = []
    for c in s["cells"]:
        rows.append([c["cell"], "local Gaussian", counts(c["local"]), "", "", "", "", ""])
        for sampler, sampled in c["sampled"].items():
            ps = sampled.get("posterior_study") or {}
            rows.append([c["cell"], sampler, counts(sampled),
                         f"{ps.get('qualified', 0)}/{ps.get('not_qualified', 0)}/{ps.get('failed', 0)}",
                         str(ps.get("divergences", 0)), g(ps.get("median_max_r_hat"), 4),
                         g(ps.get("median_min_ess_bulk"), 4),
                         g(sampled.get("wall_seconds"), 3) if full else "-"])
    return table(["cell", "posterior read", "act/no act/unresolved/no posterior", "samples qualified/not/failed",
                  "divergences", "median max R-hat", "median min bulk ESS", "wall s"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def invariance_table(inv):
    return table(["cell", "max iterations", "replicates", "failed replicates", "no posterior", "1 thread", "2 threads",
                  "8 threads", "equal"], ["---", "---:", "---:", "---:", "---:", "---", "---", "---", "---"],
                 [[r["cell"] + (f" ({r['sampler']})" if r.get("sampler") else ""), str(r["max_iterations"]),
                   str(r["replicates"]),
                   str(r["failed_replicates"]), str(r["no_posterior"]),
                   *(r["digests"][t][:16] for t in ("1", "2", "8")), "yes" if r["equal"] else "**no**"]
                  for r in inv["runs"]])


def stan_table(s):
    rows = []
    for name, rec in s["scenarios"].items():
        local = rec.get("local_gaussian", {})
        for k in ("CL", "V", "half_life", "auc", "p_cl_exceeds"):
            stan = rec.get("stan", {}).get("summary", {}).get(k)
            if stan is None:
                rows.append([name, k, "Stan failed", "", "", "", ""])
                continue

            def mantra(sampler):
                meta = rec.get("mantra", {}).get(sampler, {})
                x = meta.get("summary", {}).get(k)
                return f"{g(x['mean'], 4)} ({g(x['sd'], 3)})" if x else meta.get("failed", "n/a")

            error = (local.get("error_in_posterior_sd") or {}).get(k)
            ratio = (local.get("sd_ratio") or {}).get(k)
            rows.append([name, k, f"{g(stan['mean'], 4)} ({g(stan['sd'], 3)})", mantra("nuts"),
                         mantra("metropolis-gibbs"),
                         g(error, 3) if error is not None else local.get("failed", "n/a"), g(ratio, 3)])
    return table(["scenario", "contrast", "Stan mean (SD)", "MANTRA NUTS mean (SD)", "MANTRA Metropolis-Gibbs mean (SD)",
                  "local Gaussian error (posterior SDs)", "local SD / Stan SD"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:"], rows)


def stan_qualification_table(s):
    rows = []
    for name, rec in s["scenarios"].items():
        local = rec.get("local_gaussian", {})
        row = [name, local.get("outcome", local.get("failed", "n/a"))]
        for sampler in ("nuts", "metropolis-gibbs"):
            meta = rec.get("mantra", {}).get(sampler, {})
            row.append("failed" if "failed" in meta else ("qualified" if meta.get("qualified") else
                       "not qualified: " + "; ".join(r.split(";")[0] for r in meta.get("reasons", []))))
        row.append(str(rec.get("stan", {}).get("divergences", "n/a")))
        rows.append(row)
    return table(["scenario", "posterior_local metric", "MANTRA NUTS", "MANTRA Metropolis-Gibbs", "Stan divergences"],
                 ["---", "---", "---", "---", "---:"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "bayesian_design"
    r = json.loads(evidence_tier.report_path(layer / "reports", "bayesian_design", args.mode).read_text())
    checks, strength, gain = oracle_tables(r["oracle"])
    values, changes, flips = ranking_tables(r["ranking"])
    cells = r["matrices"]["cells"]
    blocks = {
        "oracle": checks, "strength": strength, "gain": gain, "ranking": values,
        "ranking_changes": changes + f"\n\n{flips} ordered pairs change order between some two prior strengths in all.",
        "plan": why_table(cells),
        "pediatric": matrix_table(cells, "pediatric"),
        "rare_disease": matrix_table(cells, "rare_disease"),
        "subpopulation": matrix_table(cells, "subpopulation"),
        "sampled": sampled_table(r["sampled"], args.mode == "full"),
        "invariance": invariance_table(r["invariance"]),
        "sizes": table(["", "value"], ["---", "---:"], [
            ["replicates per cell", str(r["matrices"]["replicates"])],
            ["replicates per sampled cell", str(r["sampled"]["replicates"])],
            *[[f"{sampler}: chains x (warm-up + kept) transitions",
               f"{rules['chains']} x ({rules['warmup']} + {rules['draws']})"]
              for sampler, rules in r["sampled"]["sampling"].items()],
            ["cells run", str(len(cells))],
            ["cells planned (pediatric, rare disease, subpopulation)",
             ", ".join(str(v) for v in r["cells_planned"].values())]]
            # Timings and memory vary run to run: the full page states them, the smoke page does not.
            + ([["wall seconds, all cells", g(sum(c.get("wall_seconds", 0) for c in cells), 4)],
                ["largest resident memory of a cell, MB",
                 g(max((c.get("runtime_max_rss_bytes") or 0) for c in cells) / 1e6, 4)]]
               if args.mode == "full" else [])),
    }
    figures = {"figure_oracle": ("oracle-schur-order", "Ds of Q, the oracle and the wrong Schur order by prior strength"),
               "figure_ranking": ("ranking-against-prior", "Design ranks against prior strength"),
               "figure_decisions": ("decision-rates", "Decision rates with Clopper-Pearson intervals, a panel per fixture"),
               "figure_strata": ("pediatric-strata", "RMSE of the log typical CL by target stratum"),
               "figure_sampled": ("sampled-readings", "Each sampled cell's replicates by reading")}
    for block, (stem, alt) in figures.items():
        blocks[block] = f"![{alt}](assets/{evidence_tier.asset_name(stem, 'png', args.mode)})"
    if args.mode == "full":
        stan_path = layer / "reports" / "nonlinear_reference.json"
        if stan_path.exists():
            stan = json.loads(stan_path.read_text())
            blocks["nonlinear"] = stan_table(stan)
            blocks["nonlinear_qualification"] = stan_qualification_table(stan)
    template = None
    if args.mode == "smoke":
        # The smoke page is the full page's prose with the smoke notice, less the on-demand Stan section.
        heading, _, body = (layer / "README.md").read_text().partition("\n")
        body = body[:body.index("## 6. Nonlinear reference against Stan")].rstrip("\n") + "\n"
        template = heading + "\n\n" + evidence_tier.smoke_notice("on-demand bayesian-design") + body
        template = f"{template.rstrip(chr(10))}\n\n{evidence_tier.STAMP.format(mode='smoke')}\n"
    render(evidence_tier.readme_path(layer, args.mode), blocks, args.check,
           f"python3 validation/scripts/render_bayesian_design.py . --mode {args.mode}", template)


if __name__ == "__main__":
    main()
