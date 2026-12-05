#!/usr/bin/env python3
"""Render validation/pmx_coveval/README.md's tables from its ledger and reports (issue #318, Stages 8-9).

The stratified run's tables, headline and figure come from `reports/stratified.json`; its direct SCM
is the one reused from the run it names (`scm_reused_from`), which the renderer checks row by row.

    python3 validation/scripts/render_pmx_coveval.py . [--check]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402
import dashboard_style as style  # noqa: E402

TITLE = "PMX-CovEval, ported (issue #318)"
FULL_RECIPE = "pmx-coveval-commutability"
FAMILIES = {"1": "strm_1: one compartment, oral", "2": "strm_2: two compartments, oral",
            "3": "strm_3: two compartments, Michaelis-Menten", "4": "strm_4: two compartments, first-order + MM"}


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"pmx_coveval: {message}")


# The stratified run (Stage 9): methods in the order the tables and the figure list them.
# A method a run did not record is left out of that run's tables.
METHODS = [("scm", "SCM (direct fits)"), ("draw_stepwise", "draw stepwise"), ("draw_lasso", "draw LASSO"),
           ("draw_aalasso", "draw AALASSO"), ("draw_aalasso_one_se", "draw AALASSO (one-SE)"),
           ("draw_scm_plus", "draw SCM+"), ("draw_cossac_like", "draw COSSAC-like"),
           ("draw_samba_like", "draw SAMBA-like"), ("draw_projpred_gs", "draw projpred (Gaussian 0.1)"),
           ("draw_projpred_gs_best", "draw projpred (Gaussian 0.1, best size)"),
           ("draw_projpred_cv", "draw projpred (CV Gaussian)"),
           ("draw_projpred_cv_best", "draw projpred (CV Gaussian, best size)"),
           ("ebe_regression", "EBE regression"), ("score_screen", "score screen"),
           ("cossac", "COSSAC (Laplace refits)"), ("samba", "SAMBA (Laplace refits)"),
           ("covsamba", "covSAMBA (Laplace refits)"), ("cossac_saem", "COSSAC (SAEM + IS)"),
           ("samba_saem", "SAMBA (SAEM + IS)"), ("covsamba_saem", "covSAMBA (SAEM + IS)")]
# Issue #365: each conventional method beside the upstream result it is MANTRA's reading of.
CONVENTIONAL = [("cossac", "cossac"), ("cossac_saem", "cossac"), ("samba", "covsamba"), ("samba_saem", "covsamba"),
                ("covsamba", "covsamba"), ("covsamba_saem", "covsamba")]
# The draw-bank methods the selection table has no column for: listed in a table of their own.
MORE = ["draw_aalasso", "draw_aalasso_one_se", "draw_scm_plus", "draw_cossac_like", "draw_samba_like",
        "draw_projpred_gs", "draw_projpred_gs_best", "draw_projpred_cv", "draw_projpred_cv_best"]
UPSTREAM = [("covsamba", "covSAMBA (upstream)"), ("cossac", "COSSAC (upstream)")]
OUTCOMES = [("exact", "exact truth", style.TEAL), ("extra", "extra pairs only", style.ORANGE),
            ("missed", "missed pairs only", style.BLUE), ("both", "missed and extra", style.PINK),
            ("failed", "failed or undecided", style.TEXT_MUTED)]


def short(scenario):
    parts = scenario.split("_")
    covm, design = parts[parts.index("covm") + 1], parts[parts.index("clint") + 1]
    return f"strm_{parts[1]} {design} covm_{covm}"


def pair(name):
    return name.replace("_i~", "~")


def outcome(row, method):
    """(category, extra pairs, missed pairs) of a method on a scenario; None for a failure."""
    selected = row["methods"].get(method)
    if selected is None:
        return "failed", [], []
    truth = set(row["truth"])
    extra, missed = sorted(set(selected) - truth), sorted(truth - set(selected))
    category = "both" if extra and missed else "extra" if extra else "missed" if missed else "exact"
    return category, extra, missed


def upstream_outcome(row, method):
    metrics = row["withdrawn_upstream"].get(method)
    if not metrics:
        return "failed"
    if metrics["correct_model"]:
        return "exact"
    missed = metrics["TPR_pair"] is not None and metrics["TPR_pair"] < 1
    extra = metrics["PPV_pair"] is not None and metrics["PPV_pair"] < 1
    # Upstream's `correct_model` also asks for the true functional form; a set of pairs that is
    # right with a form that is not counts here as neither missed nor extra.
    return "both" if missed and extra else "missed" if missed else "extra" if extra else "form"


def cell(row, method, names=True):
    category, extra, missed = outcome(row, method)
    if category == "failed":
        return "failed"
    if category == "exact":
        return "exact"
    if names:
        return " ".join([f"+{pair(p)}" for p in extra] + [f"-{pair(p)}" for p in missed])
    return " ".join(([f"+{len(extra)}"] if extra else []) + ([f"-{len(missed)}"] if missed else []))


def mean(values):
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.2f}" if values else ""


def recorded(rows):
    return [(m, label) for m, label in METHODS
            if any(m in row["methods"] or f"{m}" in row["failures"] for row in rows)]


def statistics(rows, methods):
    """The benchmark's other statistics per method, over the scenarios whose selected set was fitted."""
    if not any(row.get("final_models") for row in rows):
        return "Not recorded by the run this page reads."
    out = []
    for key, label in [("truth", "true model"), ("base", "base model")] + methods:
        fitted = [(row["final_models"].get(key), row["final_models"].get("truth")) for row in rows
                  if row.get("final_models")]
        fitted = [(m, t) for m, t in fitted if m and "failure" not in m]

        def average(field, digits=1):
            # The median over scenarios: strm_1's observations near zero put its relative
            # concentration errors in the tens of thousands of percent, and a mean reports only them.
            values = sorted(m[field] for m, _ in fitted if m.get(field) is not None)
            if not values:
                return ""
            middle = len(values) // 2
            median = values[middle] if len(values) % 2 else 0.5 * (values[middle - 1] + values[middle])
            return f"{median:.{digits}f}"
        bic = [m["bic"] - t["bic"] for m, t in fitted if m.get("bic") is not None and t and t.get("bic") is not None]
        out.append([label, str(len(fitted)),
                    f"{sum(bic) / len(bic):+.1f}" if bic else "",
                    f"{sum(1 for m, _ in fitted if m.get('irse50'))}/{len(fitted)}",
                    average("concentration_rmpe"), average("concentration_rrmse"),
                    average("auc_ss_rmpe"), average("auc_ss_rrmse")])
    return table(["selected by", "scenarios fitted", "mean BIC - true model's", "iRSE50",
                  "median conc. rMPE (%)", "median conc. rRMSE (%)", "median AUC_ss rMPE (%)",
                  "median AUC_ss rRMSE (%)"], out)


def stratum(scenario):
    return "strm_" + scenario.split("_")[1]


def conventional(rows, methods):
    """Issue #365: the conventional methods' selections per scenario, and their agreement with
    upstream's withdrawn results on the columns its two versions agree on, by structural model."""
    labels = dict(methods)
    present = [(m, upstream) for m, upstream in CONVENTIONAL if m in labels]
    if not present:
        text = "Not recorded by the run this page reads."
        return text, text
    selections = [[short(row["scenario"])] + [cell(row, m) for m, _ in present] for row in rows]
    agreement = []
    for name in sorted({stratum(row["scenario"]) for row in rows}) + ["all"]:
        chosen = [row for row in rows if name == "all" or stratum(row["scenario"]) == name]
        for method, upstream in present:
            pairs = [(row["metrics"].get(method), row["withdrawn_upstream"].get(upstream), row) for row in chosen]
            both = [(ours, theirs, row) for ours, theirs, row in pairs if ours and theirs]

            def difference(ours_key, theirs_key):
                values = [o[ours_key] - t[theirs_key] for o, t, _ in both
                          if o.get(ours_key) is not None and t.get(theirs_key) is not None]
                return f"{sum(values) / len(values):+.2f}" if values else ""
            stable = [((row.get("final_models") or {}).get(method) or {}).get("irse50") for _, _, row in both]
            agreement.append([
                name, labels[method], f"{upstream} (upstream)", str(len(chosen)),
                str(sum(1 for ours, _, _ in pairs if ours is None)), str(len(both)),
                difference("tpr_pair", "TPR_pair"), difference("tnr_pair", "TNR_pair"),
                difference("ppv_pair", "PPV_pair"),
                "{}/{}".format(sum(1 for o, _, _ in both if o["correct_model"]),
                               sum(1 for _, t, _ in both if t["correct_model"])),
                str(sum(1 for o, t, _ in both if bool(o["correct_model"]) == bool(t["correct_model"]))),
                "{}/{}".format(sum(1 for v in stable if v), sum(1 for _, t, _ in both if t.get("iRSE50"))),
                f"{sum(row['seconds'].get(method, 0) for _, _, row in both) / 3600:.2f}",
                f"{sum(t.get('time') or 0 for _, t, _ in both) / 3600:.2f}"])
    return (table(["scenario"] + [labels[m] for m, _ in present], selections, left=1 + len(present)),
            table(["structural model", "method", "beside", "scenarios", "failed here", "both recorded",
                   "TPR, here - upstream", "TNR, here - upstream", "PPV, here - upstream",
                   "exact truth, here/upstream", "same verdict on the truth", "iRSE50, here/upstream",
                   "wall time here (h)", "upstream's time (h)"], agreement, left=3))


def stratified(layer, root, write_figure):
    report = json.loads((layer / "reports" / "stratified.json").read_text())
    rows = report["rows"]
    methods = recorded(rows)
    more = [(m, label) for m, label in methods if m in MORE]
    source = report.get("scm_reused_from")
    if source:
        reused = {r["scenario"]: r for r in json.loads((Path(root) / source["report"]).read_text())["rows"]}
        for row in rows:
            old = reused[row["scenario"]]
            if old["methods"].get("scm") != row["methods"].get("scm") or old["base_fit"] != row["base_fit"]:
                fail(f"{row['scenario']}: the SCM row is not the reused report's")
    selection_rows = []
    for row in rows:
        upstream = [{"exact": "exact", "failed": "", "form": "pairs right, form not"}.get(
            upstream_outcome(row, m), "TPR {tpr:.2f}, {ppv}".format(
                tpr=row["withdrawn_upstream"][m]["TPR_pair"] or 0,
                ppv=("selected none" if row["withdrawn_upstream"][m]["PPV_pair"] is None
                     else f"PPV {row['withdrawn_upstream'][m]['PPV_pair']:.2f}"))) for m, _ in UPSTREAM]
        selection_rows.append([short(row["scenario"]), ", ".join(pair(p) for p in sorted(row["truth"])) or "none",
                               cell(row, "scm"), cell(row, "draw_stepwise"), cell(row, "draw_lasso"),
                               cell(row, "ebe_regression", names=False), cell(row, "score_screen", names=False)]
                              + upstream)
    summary_rows = []
    for method, label in methods:
        metrics = [row["metrics"].get(method) for row in rows]
        seconds = sum(row["seconds"].get(method, 0) + (row["seconds"].get("draw_bank", 0)
                                                       if method.startswith("draw_") else 0) for row in rows)
        summary_rows.append([label, str(sum(1 for m in metrics if m and m["correct_model"])),
                             mean([m and m["tpr_pair"] for m in metrics]),
                             mean([m and m["tnr_pair"] for m in metrics]),
                             mean([m and (None if m["tnr_pair"] is None else 1 - m["tnr_pair"]) for m in metrics]),
                             mean([m and m["ppv_pair"] for m in metrics]),
                             str(sum(1 for m in metrics if m is None)), f"{seconds / 3600:.2f}"])
    for method, label in UPSTREAM:
        metrics = [row["withdrawn_upstream"].get(method) for row in rows]
        summary_rows.append([label, str(sum(1 for m in metrics if m and m["correct_model"])),
                             mean([m and m["TPR_pair"] for m in metrics]),
                             mean([m and m["TNR_pair"] for m in metrics]),
                             mean([m and (None if m["TNR_pair"] is None else 1 - m["TNR_pair"]) for m in metrics]),
                             mean([m and m["PPV_pair"] for m in metrics]),
                             str(sum(1 for m in metrics if m is None)), ""])
    cost_rows = []
    for row in rows:
        s = row["seconds"]
        draw = s.get("draw_bank", 0) + s.get("draw_stepwise", 0)
        redraws = row.get("draw_stepwise_redraws") or {}
        cost_rows.append([short(row["scenario"]), f"{s['base_fit']:.0f}", f"{s.get('draw_bank', 0):.0f}",
                          f"{s.get('draw_stepwise', 0):.0f}", f"{s.get('draw_lasso', 0):.0f}",
                          f"{s.get('scm', 0):.0f}", str(row.get("scm_fits", "")),
                          f"{s['scm'] / draw:.1f}" if draw and s.get("scm") else "",
                          str(sum(r["subjects"] for r in redraws.get("rounds", []))),
                          str(len(redraws.get("tails_left", [])))])
    identical = sum(1 for row in rows if row["methods"].get("draw_stepwise") == row["methods"].get("scm"))
    exact = {m: sum(1 for row in rows if (row["metrics"].get(m) or {}).get("correct_model")) for m, _ in METHODS}
    more_rows = [[short(row["scenario"])] + [cell(row, m) for m, _ in more] for row in rows]
    hours = {m: sum(row["seconds"].get(m, 0) + (row["seconds"].get("draw_bank", 0) if m.startswith("draw_") else 0)
                    for row in rows) / 3600 for m in ("scm", "draw_stepwise")}
    differ = [short(row["scenario"]) for row in rows if row["methods"].get("draw_stepwise") != row["methods"].get("scm")]
    headline = "\n".join([
        f"- Draw stepwise selected the same pairs as SCM in {identical} of {len(rows)} scenarios"
        + (f" (it differs on {', '.join(differ)})." if differ else "."),
        f"- Exact truth: SCM {exact['scm']}, draw stepwise {exact['draw_stepwise']}, draw LASSO "
        f"{exact['draw_lasso']} of {len(rows)}.",
        f"- Wall time over the {len(rows)} scenarios: SCM {hours['scm']:.1f} h, draw bank and stepwise "
        f"{hours['draw_stepwise']:.2f} h.",
        f"- Run at `{report['head'][:8]}`" + (f"; SCM reused from `{source['report'].split('/')[-1]}` (run at "
                                               f"`{source['provenance']['head'][:8]}`)." if source else "."),
    ])
    if write_figure:
        figure(layer, rows, methods)
    conventional_selection, conventional_agreement = conventional(rows, methods)
    return {
        "stratified_conventional": conventional_selection,
        "stratified_agreement": conventional_agreement,
        "stratified_headline": headline,
        "stratified_selection": table(
            ["scenario", "truth", "SCM", "draw stepwise", "draw LASSO", "EBE regression", "score screen",
             "covSAMBA (upstream)", "COSSAC (upstream)"], selection_rows, left=9),
        "stratified_more": (table(["scenario"] + [label for _, label in more], more_rows, left=1 + len(more))
                            if more else "Not recorded by the run this page reads."),
        "stratified_statistics": statistics(rows, methods),
        "stratified_summary": table(["method", "exact truth", "mean TPR", "mean TNR", "mean FPR", "mean PPV",
                                     "failed", "wall time (h)"], summary_rows),
        "stratified_cost": table(["scenario", "base fit (s)", "draw bank (s)", "draw stepwise (s)",
                                  "draw LASSO (s)", "SCM (s)", "SCM fits", "SCM / (bank + stepwise)",
                                  "redrawn subjects", "k above 0.7 left"], cost_rows),
    }


def figure(layer, rows, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    style.use()
    colors = {key: color for key, _, color in OUTCOMES}
    colors["form"] = style.PURPLE
    labels = [short(row["scenario"]) for row in rows]
    columns = methods + UPSTREAM
    width = 15 + 0.9 * max(0, len(columns) - 7)
    fig, (grid, cost) = plt.subplots(1, 2, figsize=(width, 6.8),
                                     gridspec_kw={"width_ratios": [1.45 * len(columns) / 7, 1.25]})
    for i, row in enumerate(rows):
        for j, (method, _) in enumerate(columns):
            if (method, _) in UPSTREAM:
                category, text = upstream_outcome(row, method), ""
            else:
                category, extra, missed = outcome(row, method)
                text = " ".join(([f"+{len(extra)}"] if extra else []) + ([f"-{len(missed)}"] if missed else []))
            grid.add_patch(plt.Rectangle((j, i), 0.94, 0.9, color=colors[category]))
            if text:
                grid.text(j + 0.47, i + 0.45, text, ha="center", va="center", fontsize=9, color=style.BG_DARK)
    grid.set_xlim(0, len(columns))
    grid.set_ylim(len(rows), 0)
    grid.set_xticks([j + 0.47 for j in range(len(columns))])
    grid.set_xticklabels([label.replace(" (", "\n(") for _, label in columns], rotation=30, ha="right",
                         fontsize=9)
    grid.set_yticks([i + 0.45 for i in range(len(rows))])
    grid.set_yticklabels(labels, fontsize=9)
    grid.tick_params(length=0)
    for spine in grid.spines.values():
        spine.set_visible(False)
    grid.set_title("Selected pairs against the truth (+ extra, - missed)", fontsize=11)
    handles = [Patch(color=color, label=label) for _, label, color in OUTCOMES]
    handles.insert(4, Patch(color=style.PURPLE, label="pairs right, form not (upstream)"))
    grid.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=9,
                frameon=False)
    # Every timed method: one row per method, one mark per scenario. A draw method's time includes
    # the bank it reads. A projpred run gives both of its sizes, so it has one row; EBE regression
    # takes under a second and is left off the axis, as the title says.
    timed = []
    for method, label in methods:
        if method.endswith("_best") or method == "ebe_regression":
            continue
        if method.startswith("draw_projpred"):
            label = label.replace(")", ", both sizes)")
        timed.append((method, label))
    small, large = style.TEAL, style.ORANGE
    for k, (method, _) in enumerate(timed):
        for row in rows:
            seconds = row["seconds"].get(method)
            if not seconds or method in row.get("failures", {}):
                continue
            if method.startswith("draw_"):
                seconds += row["seconds"].get("draw_bank", 0)
            pooled = "pooled" in row["scenario"]
            cost.scatter([seconds / 60], [k], color=large if pooled else small, marker="o" if pooled else "D",
                         s=34, alpha=0.85, zorder=3)
    cost.scatter([], [], color=small, marker="D", s=34, label="phase-1 scenario (83 subjects)")
    cost.scatter([], [], color=large, marker="o", s=34, label="pooled scenario (637 subjects)")
    cost.set_xscale("log")
    ticks = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
    cost.set_xticks(ticks)
    cost.set_xticklabels([f"{t:g}" for t in ticks])
    cost.minorticks_off()
    cost.set_ylim(len(timed) - 0.5, -0.5)
    cost.set_yticks(range(len(timed)))
    cost.set_yticklabels([label for _, label in timed], fontsize=9)
    cost.grid(axis="x", which="both")
    cost.set_xlabel("wall time per scenario (minutes, log scale)")
    cost.set_title("Wall time by method, one mark per scenario\n(EBE regression: under a second)", fontsize=11)
    cost.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=9, frameon=False)
    fig.tight_layout()
    assets = layer / "assets"
    assets.mkdir(exist_ok=True)
    fig.savefig(assets / "stratified.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "pmx_coveval"
    ledger = json.loads((layer / "ledger.json").read_text())["scenarios"]
    if len(ledger) != 127:
        fail(f"the ledger holds {len(ledger)} scenarios, not 127")
    by_family = collections.defaultdict(collections.Counter)
    for row in ledger:
        by_family[row["strm"]][row["postre"]] += 1
    ledger_rows = [[FAMILIES[f], str(sum(c.values())), str(c["in_scope"]), str(c["unsupported"])]
                   for f, c in sorted(by_family.items())]
    ledger_rows.append(["all", str(len(ledger)), str(sum(c["in_scope"] for c in by_family.values())),
                        str(sum(c["unsupported"] for c in by_family.values()))])
    forms = collections.Counter(form for row in ledger for form in row["truth"].values())
    pairs = collections.Counter(len(row["truth"]) for row in ledger)
    form_rows = [[form, str(forms[form])] for form in sorted(forms)]
    count_rows = [[str(k), str(pairs[k])] for k in sorted(pairs)]

    report = json.loads((layer / "reports" / "commutability.json").read_text())
    commutability_rows = []
    for row in report["scenarios"]:
        tight = row.get("at_generic_ode_rtol_1e-11")
        far = row["residuals_beyond_one"]
        if row["max_relative_difference"] > 1e-6:
            fail(f"{row['scenario']}: MANTRA left the oracle by {row['max_relative_difference']:.2e} (relative)")
        if abs(row["residual_robust_sd"] - 0.2) > 0.02 or abs(row["residual_median"]) > 0.02:
            fail(f"{row['scenario']}: upstream's residuals at the true parameters are not its sigma's")
        commutability_rows.append([
            f"`{row['scenario']}`", str(row["observations"]),
            f"{row['max_relative_difference']:.1e}", f"{row['median_relative_difference']:.1e}",
            f"{tight['max_relative_difference']:.1e}" if tight else "",
            f"{row['residual_median']:.3f}", f"{row['residual_robust_sd']:.3f}", str(len(far))])
    blocks = {
        **stratified(layer, args.root, not args.check),
        "ledger": table(["family", "scenarios", "PostRe in scope", "PostRe unsupported (named)"], ledger_rows),
        "truth": table(["true form", "pairs"], form_rows) + "\n\n" + table(["true pairs", "scenarios"], count_rows),
        "commutability": table(
            ["scenario", "observations", "max rel. diff.", "median rel. diff.", "max at rtol 1e-11",
             "residual median", "residual robust SD", "residuals beyond 1"], commutability_rows),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, FULL_RECIPE, "render_pmx_coveval.py")
    else:
        print("wrote", splice_readme_blocks(layer, "full", blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
