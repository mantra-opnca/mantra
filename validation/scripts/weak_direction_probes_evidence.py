#!/usr/bin/env python3
"""Verdicts, tables and plots for validation/weak_direction_probes/README.md (issue #47).

`python3 validation/scripts/weak_direction_probes_evidence.py .` reads
`reports/gate.json` (from the on-demand weak_direction_probes_gate.py) and, when present,
`reports/outcomes.json` (from weak_direction_probes_outcomes.py), scores each gate exactly as the README
declared it, draws the figures into `assets/` with the shared dashboard palette, and rewrites the region of
README.md between the GENERATED markers. Quick: no model is run here.
"""
import json
import math
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

style.use()
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/weak_direction_probes"
ASSETS = DIR / "assets"
ASSETS.mkdir(exist_ok=True)
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
RHO_THRESHOLD = 0.7

PROBES = [
    ("P_straight", "straight probe |ratio - 1|"),
    ("P_profile", "profile probe |ratio - 1|"),
    ("P_geodesic", "geodesic departure"),
]
BASELINES = [
    ("expected_log10_condition", "log10 condition (expected FIM)"),
    ("expected_inv_lambda_min", "1/lambda_min (expected FIM)"),
    ("observed_log10_condition", "log10 condition (observed Hessian)"),
    ("observed_inv_lambda_min", "1/lambda_min (observed Hessian)"),
    ("straight_probe_asymmetry", "straight-probe asymmetry (#48 baseline)"),
]
WALD_VARIANCE = ("wald_log_ic50_variance", "Wald variance of log IC50 (uncertainty gate only)")
BOOTSTRAP_RESAMPLES = 2000
BEST_TOL = 0.01
MIN_DISTINCT_OUTCOMES = 4


def fmt(x, digits=4):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    if x == 0:
        return "0"
    return f"{x:.{digits}g}"


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else float("nan")


def derived(row):
    """Predictor and baseline values for one scenario (the README's declared definitions)."""
    o, e = row["observed_spectrum"], row["expected_spectrum"]
    return {
        "P_straight": row.get("P_straight"),
        "P_profile": row.get("P_profile"),
        "P_geodesic": row.get("geodesic_departure"),
        "expected_log10_condition": e["log10_condition"],
        "expected_inv_lambda_min": 1 / e["lambda_min"] if e["lambda_min"] and e["lambda_min"] > 0 else None,
        "observed_log10_condition": o["log10_condition"],
        "observed_inv_lambda_min": 1 / o["lambda_min"] if o["lambda_min"] and o["lambda_min"] > 0 else None,
        "straight_probe_asymmetry": row.get("straight_probe_asymmetry"),
        "wald_log_ic50_variance": row["fit"].get("log_ic50_wald_variance"),
    }


def evaluable(row, predictor):
    """Why a scenario is excluded for `predictor`, or None when it counts (declared rules)."""
    if not row["fit"]["converged"]:
        return "fit did not converge"
    if row["observed_status"] == "failed" or row["expected_status"] == "failed":
        return "a geometry report is failed"
    if row["outcome"] is None:
        return "outcome undefined (profile ends or Wald variance unusable, or no outcome run)"
    if predictor == "P_profile":
        if row.get("profile_error"):
            return "profile probe could not run"
        pts = row.get("profile_points") or []
        if not pts or pts[0]["change"] is None or pts[-1]["change"] is None:
            return "profile endpoints not evaluated"
    if predictor in derived(row) and derived(row)[predictor] is None:
        return "predictor undefined"
    return None


def score(rows, baselines=BASELINES):
    """Spearman of each predictor/baseline with the outcome on the scenarios the predictor can use."""
    out = {}
    for key, label in PROBES + baselines:
        usable = [r for r in rows
                  if evaluable(r, key if key.startswith("P_") else "baseline") is None
                  and derived(r)[key] is not None]
        xs = [derived(r)[key] for r in usable]
        ys = [r["outcome"] for r in usable]
        out[key] = {"label": label, "n": len(usable),
                    "rho": spearman(xs, ys) if len(usable) >= 3 else float("nan"),
                    "points": list(zip([r["tag"] for r in usable], xs, ys))}
    return out


def bootstrap_interval(points, seed=0):
    """Percentile 90% interval of Spearman rho over resampled scenarios (descriptive)."""
    if len(points) < 4:
        return None, None
    rng = random.Random(seed)
    rhos = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [points[rng.randrange(len(points))] for _ in points]
        r = spearman([x for _, x, _ in sample], [y for _, _, y in sample])
        if not math.isnan(r):
            rhos.append(r)
    if len(rhos) < 100:
        return None, None
    rhos.sort()
    return rhos[int(0.05 * len(rhos))], rhos[int(0.95 * len(rhos)) - 1]


def verdicts(scores, baselines=BASELINES, evaluable_outcome=True):
    best_baseline = max(
        ((k, abs(scores[k]["rho"])) for k, _ in baselines if not math.isnan(scores[k]["rho"])),
        key=lambda kv: kv[1], default=(None, float("nan")))
    out = {}
    for key, label in PROBES:
        rho = scores[key]["rho"]
        met = (evaluable_outcome and not math.isnan(rho) and rho >= RHO_THRESHOLD
               and not math.isnan(best_baseline[1]) and rho > best_baseline[1])
        lo, hi = bootstrap_interval(scores[key]["points"])
        out[key] = {"label": label, "rho": rho, "n": scores[key]["n"], "met": met,
                    "best_baseline": best_baseline[0], "best_baseline_abs_rho": best_baseline[1],
                    "ci": [lo, hi], "evaluable": evaluable_outcome}
    return out


def plots(rows, scores, verdict):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, label) in zip(axes, PROBES):
        pts = scores[key]["points"]
        by_tag = {r["tag"]: r for r in rows}
        for tag, x, y in pts:
            r = by_tag[tag]
            ax.scatter([x], [y], s=46, color={1.0: style.TEAL, 3.0: style.ORANGE, 10.0: style.PURPLE}[r["residual_scale"]],
                       edgecolor=style.TEXT_LIGHT, linewidth=0.4)
        ax.set_xlabel(label)
        ax.set_ylabel("O = |ln(profile deficit / Wald deficit)| along log IC50")
        v = verdict[key]
        ax.set_title(f"rho = {fmt(v['rho'], 3)} (n = {v['n']}); {'met' if v['met'] else 'not met'}")
        ax.grid(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"residual scale {s:g}")
               for s, c in ((1.0, style.TEAL), (3.0, style.ORANGE), (10.0, style.PURPLE))]
    axes[0].legend(handles=handles, loc="best")
    fig.tight_layout()
    fig.savefig(ASSETS / "gate_scatter.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    names = [label for _, label in PROBES] + [label for _, label in BASELINES]
    vals = [abs(scores[k]["rho"]) if not math.isnan(scores[k]["rho"]) else 0.0 for k, _ in PROBES + BASELINES]
    colors = [style.TEAL] * len(PROBES) + [style.TEXT_MUTED] * len(BASELINES)
    ax.barh(range(len(names)), vals, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(RHO_THRESHOLD, color=style.PINK, ls="--", label="declared rho threshold 0.7")
    ax.set_xlabel("|Spearman rho| with the outcome")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "gate_rho.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharey=False)
    for ax, r in zip(axes.flat, rows):
        pts = [p for p in r.get("profile_points", []) if p["change"] is not None]
        if pts:
            ax.plot([p["t"] for p in pts], [p["change"] for p in pts], "o-", color=style.TEAL, label="profile")
            ax.plot([p["t"] for p in pts], [p["predicted"] for p in pts], "--", color=style.ORANGE, label="1/2 t^2 lambda")
        ax.set_title(f"s={r['residual_scale']:g}, IC50={r['ic50']:g}", fontsize=9)
        ax.grid(True)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Profile along the weakest eigendirection (unit information distance) vs the metric's quadratic prediction")
    fig.tight_layout()
    fig.savefig(ASSETS / "profile_vs_prediction.png", dpi=140)
    plt.close(fig)


def table(headers, rows):
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(esc(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def wd_cell(row):
    w = row.get("weakest_direction")
    if not w:
        return "n/a"
    return f"{w['dominant']} ({fmt(w['dominant_loading'], 3)}); {fmt(w['log_ic50_loading'], 2)}"


def generated(gate, scores, verdict):
    rows = gate["scenarios"]
    d = gate["design"]
    parts = ["## Gate result (generated from `reports/gate.json`)", ""]
    parts.append(
        f"{len(rows)} scenarios, residual scale x data-generating IC50 as declared above; seed {d['seed']}, "
        f"{d['subjects']} subjects; outcome window `d = {d['outcome_delta']}`; profile probes with "
        f"{2 * d['profile_points_per_side'] + 1} points, gradient tolerance {d['gradient_tolerance']}.")
    parts.append("")
    parts.append("### Verdicts")
    parts.append("")
    parts.append(table(
        ["probe predictor", "n", "Spearman rho", "strongest baseline", "its |rho|", "gate"],
        [[v["label"], v["n"], fmt(v["rho"], 3), dict(BASELINES).get(v["best_baseline"], "n/a"),
          fmt(v["best_baseline_abs_rho"], 3), "**met**" if v["met"] else "not met"] for v in verdict.values()]))
    parts.append("")
    met = [v["label"] for v in verdict.values() if v["met"]]
    parts.append(
        f"**Reading.** {'Met for: ' + ', '.join(met) + '.' if met else 'No probe predictor meets the declared gate.'} "
        "This is a statement about approximation failure of the quadratic (Wald) description along `log IC50` "
        "in this 12-scenario family, one dataset per scenario. Uncertainty, convergence and model discrimination "
        "have their own gates in the second declaration (results below when `reports/outcomes.json` exists).")
    parts.append("")
    negative = [f"{s['label']} ({fmt(s['rho'], 3)})" for s in scores.values()
                if not math.isnan(s["rho"]) and s["rho"] < 0]
    parts.append(
        "**Signs.** A predictor is meant to rise with the outcome. The declared rule requires the probe's "
        "own signed `rho >= 0.7` and compares it with each baseline's `|rho|`; both are applied as declared. "
        + (f"Negative correlations here: {', '.join(negative)}. A negative `rho` means the quantity falls as the "
           "quadratic approximation worsens, so it ranks scenarios but not in the direction a failure predictor "
           "should; it counts against the probe's own verdict and still counts as a baseline's `|rho|`."
           if negative else "No correlation is negative."))
    parts.append("")
    loaded = [r for r in rows if r.get("weakest_direction")]
    on_ic50 = [r for r in loaded if abs(r["weakest_direction"]["log_ic50_loading"] or 0.0) >= 0.5]
    off_ic50 = [r for r in loaded if r not in on_ic50]
    if loaded:
        parts.append(
            f"**What the weakest direction was.** In {len(on_ic50)} of {len(loaded)} scenarios it loads on "
            f"`log_IC50` (absolute loading >= 0.5 of a unit vector); in {len(off_ic50)} it does not "
            f"({', '.join(r['tag'] + ' -> ' + r['weakest_direction']['dominant'] for r in off_ic50) or 'none'}). "
            "A predictor read from a direction that is not the outcome's coordinate tells about that other "
            "direction, so the scenario split itself can drive a rank correlation.")
        parts.append("")
        parts.append(
            "**Post hoc, not part of the verdict.** The same correlations restricted to the scenarios whose "
            f"weakest direction loads on `log_IC50` (n = {len(on_ic50)}), chosen after seeing the table above:")
        parts.append("")
        sub = []
        for key, label in PROBES + BASELINES:
            use = [r for r in on_ic50 if derived(r)[key] is not None]
            sub.append([label, len(use),
                        fmt(spearman([derived(r)[key] for r in use], [r["outcome"] for r in use]), 3)
                        if len(use) >= 3 else "n/a"])
        parts.append(table(["quantity", "n", "Spearman rho (post hoc subset)"], sub))
        parts.append("")
    parts.append("![predictors against the outcome](assets/gate_scatter.png)")
    parts.append("")
    parts.append("![|rho| of probes and baselines](assets/gate_rho.png)")
    parts.append("")
    parts.append("### All correlations (probes and every baseline)")
    parts.append("")
    parts.append(table(["quantity", "n", "Spearman rho"],
                       [[s["label"], s["n"], fmt(s["rho"], 3)] for s in scores.values()]))
    parts.append("")
    parts.append("### Per-scenario table")
    parts.append("")
    body = []
    for r in rows:
        v = derived(r)
        reasons = sorted({x for k in ("P_straight", "P_profile", "P_geodesic")
                          if (x := evaluable(r, k)) is not None})
        body.append([r["tag"], r["fit"]["converged"], r["observed_status"], r["expected_status"],
                     fmt(v["P_straight"]), fmt(v["P_profile"]), fmt(v["P_geodesic"]),
                     fmt(v["expected_log10_condition"], 3), fmt(v["observed_log10_condition"], 3),
                     fmt(r["outcome"]), wd_cell(r), "; ".join(reasons) or "evaluable"])
    parts.append(table(
        ["scenario", "fit converged", "observed status", "expected status", "P_straight", "P_profile",
         "P_geodesic", "log10 cond (exp)", "log10 cond (obs)", "outcome O", "weakest direction (dominant loading; log IC50 loading)",
         "exclusions"], body))
    parts.append("")
    parts.append("### Profile probe against the straight probe")
    parts.append("")
    body = []
    for r in rows:
        dn = r.get("profile_denominators") or {}
        body.append([r["tag"], fmt(r.get("straight_ratio"), 4), fmt(r.get("profile_ratio"), 4),
                     fmt(r.get("straight_ratio_fixed"), 4), fmt(r.get("profile_ratio_fixed"), 4),
                     f"{dn.get('evaluated', 'n/a')}/{dn.get('requested', 'n/a')}",
                     r.get("profile_status") or "n/a"])
    parts.append(table(
        ["scenario", "straight ratio (unit info.)", "profile ratio (unit info.)", "straight ratio (fixed 0.1)",
         "profile ratio (fixed 0.1)", "profile points evaluated", "profile status"], body))
    parts.append("")
    parts.append("A ratio is realized / predicted objective change (`1/2 t^2 lambda`); the straight "
                 "probe holds every other coordinate, the profile re-optimizes them.")
    parts.append("")
    parts.append("![profile vs the metric's quadratic prediction](assets/profile_vs_prediction.png)")
    return "\n".join(parts)

ALL_BASELINES = BASELINES + [WALD_VARIANCE]
OUTCOME_GATES = [
    ("U", "uncertainty", "Wald under-coverage of `log IC50` (U)", lambda sc: sc["uncertainty"]["U"],
     BASELINES + [WALD_VARIANCE]),
    ("C", "convergence", "fraction of perturbed starts not at the best objective (C)",
     lambda sc: sc["convergence"]["C"], BASELINES),
    ("M", "model discrimination", "fraction of replicates not preferring the true model (M)",
     lambda sc: sc["discrimination"]["M"], BASELINES),
]


def outcome_gate(gate_rows, outcomes, symbol, extract, baselines):
    by_tag = {sc["tag"]: sc for sc in outcomes["scenarios"]}
    rows = [dict(r, outcome=extract(by_tag[r["tag"]]) if r["tag"] in by_tag else None) for r in gate_rows]
    values = {round(r["outcome"], 12) for r in rows if r["outcome"] is not None}
    scores = score(rows, baselines)
    return rows, scores, verdicts(scores, baselines, evaluable_outcome=len(values) >= MIN_DISTINCT_OUTCOMES), len(values)


def outcome_plots(gates):
    fig, axes = plt.subplots(len(gates), 3, figsize=(13, 3.8 * len(gates)))
    for gi, (symbol, name, _, rows, scores, verdict, _) in enumerate(gates):
        by_tag = {r["tag"]: r for r in rows}
        for ax, (key, label) in zip(axes[gi], PROBES):
            for tag, x, y in scores[key]["points"]:
                ax.scatter([x], [y], s=46, color={1.0: style.TEAL, 3.0: style.ORANGE, 10.0: style.PURPLE}[by_tag[tag]["residual_scale"]],
                           edgecolor=style.TEXT_LIGHT, linewidth=0.4)
            v = verdict[key]
            state = "not evaluable" if not v["evaluable"] else ("met" if v["met"] else "not met")
            ax.set_title(f"{name}: rho = {fmt(v['rho'], 3)} (n = {v['n']}); {state}", fontsize=9)
            ax.set_xlabel(label)
            ax.set_ylabel(symbol)
            ax.grid(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"residual scale {s:g}")
               for s, c in ((1.0, style.TEAL), (3.0, style.ORANGE), (10.0, style.PURPLE))]
    axes[0][0].legend(handles=handles, loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / "outcomes_scatter.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(gates), figsize=(5.2 * len(gates), 4), sharex=True)
    for ax, (symbol, name, _, rows, scores, verdict, _), in zip(axes, gates):
        baselines = [b for b in BASELINES + [WALD_VARIANCE] if b[0] in scores]
        keys = PROBES + baselines
        vals = [abs(scores[k]["rho"]) if not math.isnan(scores[k]["rho"]) else 0.0 for k, _ in keys]
        ax.barh(range(len(keys)), vals, color=[style.TEAL] * len(PROBES) + [style.TEXT_MUTED] * len(baselines))
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([label for _, label in keys] if ax is axes[0] else [], fontsize=7)
        ax.axvline(RHO_THRESHOLD, color=style.PINK, ls="--")
        ax.set_title(f"{name} ({symbol})", fontsize=9)
        ax.set_xlabel("|Spearman rho|")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(ASSETS / "outcomes_rho.png", dpi=140)
    plt.close(fig)


def coverage_plot(outcomes):
    scs = outcomes["scenarios"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, sc in enumerate(scs):
        for off, kind, color in ((-0.15, "wald", style.TEAL), (0.15, "profile", style.ORANGE)):
            c = sc["uncertainty"]["coverage"][kind]["0.95"]
            ax.errorbar([i + off], [c["coverage"]], yerr=[[c["coverage"] - c["wilson"][0]], [c["wilson"][1] - c["coverage"]]],
                        fmt="o", color=color, capsize=2, label=kind if i == 0 else None)
    ax.axhline(0.95, color=style.TEXT_MUTED, ls="--", label="nominal 95%")
    ax.set_xticks(range(len(scs)))
    ax.set_xticklabels([sc["tag"] for sc in scs], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"coverage of true log IC50 (K = {scs[0]['uncertainty']['replicates']})")
    ax.legend(fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(ASSETS / "coverage_by_scenario.png", dpi=140)
    plt.close(fig)


def cov_triplet(c):
    return "/".join(f"{c[lv]['coverage']:.2f}" for lv in ("0.8", "0.9", "0.95"))


def post_hoc(outcomes, gate_rows):
    """Descriptive decompositions chosen after seeing the verdict tables; not part of any gate."""
    runs = [json.loads(line) for line in (DIR / "reports/outcome_runs.jsonl").read_text().splitlines()]
    starts = [r for r in runs if r["kind"] == "start" and not r["reference"]]
    reps = [r for r in runs if r["kind"] == "replicate"]
    tags = [r["tag"] for r in gate_rows]
    wm = {t: sum(r["class"] == "worse_mode" for r in starts if r["tag"] == t) / sum(1 for r in starts if r["tag"] == t)
          for t in tags}
    nc = [r for r in starts if r["class"] == "not_converged"]
    near = sum(1 for r in nc if r["gap"] is not None and r["gap"] <= BEST_TOL)
    rows = []
    for key, label in PROBES + BASELINES:
        xs = [derived(r)[key] for r in gate_rows]
        use = [(x, wm[r["tag"]]) for x, r in zip(xs, gate_rows) if x is not None]
        rows.append([label, len(use), fmt(spearman([a for a, _ in use], [b for _, b in use]), 3) if len(use) >= 3 else "n/a"])
    full_bad = sum(1 for r in reps if r["fit_failed"] or r["converged"] is False)
    comp_bad = sum(1 for r in reps if r["comp_failed"] or r["comp_converged"] is False)
    low_gap = sum(1 for r in reps if r["nll_gap"] is not None and not r["discriminated"])
    undefined = sum(1 for r in reps if r["nll_gap"] is None)
    parts = ["### Post hoc decompositions (chosen after the verdict tables; not part of any gate)", ""]
    parts.append(
        f"* **`C` mixes two things.** Of the {len(starts)} perturbed starts, {len(nc)} ended `not_converged` (the "
        f"30-iteration budget), and {near} of those were already within {BEST_TOL} NLL of the best objective; the "
        "rest of `C` is starts that converged to a worse mode. Spearman rho of each predictor with the fraction of "
        "starts in the `worse_mode` class alone (n = 12):")
    parts.append("")
    parts.append(table(["quantity", "n", "rho with the worse-mode fraction"], rows))
    parts.append("")
    parts.append(
        f"* **`M` is almost entirely fit non-convergence, not a small likelihood gap.** Of {len(reps)} replicates, "
        f"{undefined} have no NLL gap because a fit failed or did not converge ({full_bad} with the true model, "
        f"{comp_bad} with the competitor) and only {low_gap} have a defined gap at or below the threshold. A "
        "`M` correlation therefore ranks scenarios by how often the 30-iteration fit of the true model fails to "
        "converge, which is the convergence outcome again, not a discrimination power curve.")
    parts.append("")
    return "\n".join(parts)


def generated_outcomes(gate_rows, outcomes):
    d = outcomes["design"]
    gates = [(sym, name, desc, *outcome_gate(gate_rows, outcomes, sym, ext, bl)) for sym, name, desc, ext, bl in OUTCOME_GATES]
    outcome_plots([(sym, name, desc, rows, sc, vd, nd) for sym, name, desc, rows, sc, vd, nd in gates])
    coverage_plot(outcomes)
    t = outcomes.get("timing", {})
    parts = ["## Second gate result (generated from `reports/outcomes.json`)", ""]
    parts.append(
        f"{len(outcomes['scenarios'])} scenarios; uncertainty and model discrimination: K = {d['replicates']} datasets "
        f"per scenario (seed {d['replicate_seed']}); convergence: {d['starts']} declared starts (seed {d['start_seed']}) "
        f"of the seed-7 dataset. Wall time of the run {fmt(t.get('wall_s'), 3)} s "
        f"(profile {fmt((t.get('profile') or {}).get('mean_s'), 3)} s each, fits "
        f"{fmt((t.get('replicate_fit') or {}).get('mean_s'), 2)} s each).")
    parts.append("")
    parts.append("### Verdicts")
    parts.append("")
    for sym, name, desc, rows, scores, verdict, nd in gates:
        parts.append(f"**{name.capitalize()}: {desc}.** The outcome takes {nd} distinct values over the scenarios.")
        parts.append("")
        body = []
        for v in verdict.values():
            lo, hi = v["ci"]
            gate_cell = "not evaluable" if not v["evaluable"] else ("**met**" if v["met"] else "not met")
            body.append([v["label"], v["n"], fmt(v["rho"], 3), "n/a" if lo is None else f"[{fmt(lo, 2)}, {fmt(hi, 2)}]",
                         dict(ALL_BASELINES).get(v["best_baseline"], "n/a"),
                         fmt(v["best_baseline_abs_rho"], 3), gate_cell])
        parts.append(table(["probe predictor", "n", "Spearman rho", "bootstrap 90% interval", "strongest baseline",
                            "its |rho|", "gate"], body))
        parts.append("")
        met = [v["label"] for v in verdict.values() if v["met"]]
        ties = [v["label"] for v in verdict.values() if v["evaluable"] and not v["met"] and not math.isnan(v["rho"])
                and v["rho"] >= RHO_THRESHOLD and abs(v["rho"] - v["best_baseline_abs_rho"]) < 1e-12]
        reading = ("met for " + ", ".join(met) + "." if met else
                   ("not evaluable (too few distinct outcome values for a rank correlation)."
                    if not next(iter(verdict.values()))["evaluable"] else "no probe predictor meets the declared gate."))
        if ties:
            reading += (f" {', '.join(ties)} reaches rho >= {RHO_THRESHOLD} but is exactly tied with the strongest "
                        "baseline (the outcome has few distinct values, so their rank patterns coincide); the declared "
                        "rule needs *strictly* above, so it is not met.")
        parts.append("Reading: " + reading)
        parts.append("")
    parts.append("![probe predictors against each new outcome](assets/outcomes_scatter.png)")
    parts.append("")
    parts.append("![|rho| of probes and baselines per outcome](assets/outcomes_rho.png)")
    parts.append("")
    parts.append("### All correlations")
    parts.append("")
    keys = PROBES + BASELINES + [WALD_VARIANCE]
    body = []
    for key, label in keys:
        cells = []
        for sym, name, desc, rows, scores, verdict, nd in gates:
            sc = scores.get(key)
            cells.append(fmt(sc["rho"], 3) if sc and sc["n"] >= 3 else "n/a (not a baseline of this gate)" if not sc else "n/a")
        body.append([label] + cells)
    parts.append(table(["quantity"] + [f"rho with {sym} ({name})" for sym, name, *_ in gates], body))
    parts.append("")
    parts.append("### Uncertainty per scenario")
    parts.append("")
    body = []
    for sc in outcomes["scenarios"]:
        u = sc["uncertainty"]
        w95, p95 = u["coverage"]["wald"]["0.95"], u["coverage"]["profile"]["0.95"]
        body.append([sc["tag"], f"{u['fit_failed']}/{u['replicates']}", f"{u['fit_not_converged']}/{u['replicates']}",
                     cov_triplet(u["coverage"]["wald"]), cov_triplet(u["coverage"]["profile"]),
                     f"[{w95['wilson'][0]:.2f}, {w95['wilson'][1]:.2f}]", f"[{p95['wilson'][0]:.2f}, {p95['wilson'][1]:.2f}]",
                     p95["open_ended"], u["profile_invalid"], f"{p95['hit_valid_profiles_only']}/{p95['n']}",
                     fmt(u["U"], 3)])
    parts.append(table(
        ["scenario", "fit failed", "fit not converged", "Wald coverage 80/90/95%", "profile coverage 80/90/95%",
         "Wald 95% Wilson", "profile 95% Wilson", "profile 95% open-ended", "invalid profiles",
         "profile 95% covered by a valid profile", "U"], body))
    parts.append("")
    total_invalid = sum(sc["uncertainty"]["profile_invalid"] for sc in outcomes["scenarios"])
    total_reps = sum(sc["uncertainty"]["replicates"] for sc in outcomes["scenarios"])
    parts.append(
        "**Added after a smoke run, before the full run (descriptive; it does not enter `U`).** The profile's "
        "centre grid point is the fit itself, so a valid profile reproduces the fit's objective there. For some "
        "replicates it does not: the nuisance minimizer's chain settles in a worse basin and the Wilks interval is "
        "then not an interval of the fitted profile. In the one smoke-run case examined the profile was flat "
        "across the whole `IC50` window at the competitor (no-drug-effect) model's NLL, which suggests that "
        f"plateau; it was not examined in the others. {total_invalid} of {total_reps} replicate profiles are invalid by this check "
        "(centre value differs from the fit objective by more than 0.01 nats). The profile coverage columns "
        "keep their intervals as declared; the 'valid profile' column counts a covered replicate only when its "
        "profile was valid.")
    parts.append("")
    parts.append("![coverage of true log IC50, Wald vs profile](assets/coverage_by_scenario.png)")
    parts.append("")
    parts.append("### Convergence per scenario")
    parts.append("")
    body = []
    for sc in outcomes["scenarios"]:
        c = sc["convergence"]
        k = c["classes"]
        body.append([sc["tag"], k["best"], k["near"], k["worse_mode"], k["not_converged"], k["failed"],
                     c["boundary_starts"], fmt(c["max_converged_gap"], 3), fmt(c["C"], 3)])
    parts.append(table(["scenario", "best", "near", "worse_mode", "not_converged", "failed", "starts with boundary diagnostics",
                        "largest converged NLL gap", "C"], body))
    parts.append("")
    parts.append(post_hoc(outcomes, gate_rows))
    parts.append("")
    parts.append("### Model discrimination per scenario")
    parts.append("")
    body = []
    for sc in outcomes["scenarios"]:
        m = sc["discrimination"]
        body.append([sc["tag"], f"{m['discriminated']}/{m['replicates']}", m["comp_failed"], m["comp_not_converged"],
                     m["undefined_gap"], fmt(m["median_nll_gap"], 3), fmt(m["M"], 3)])
    parts.append(table(["scenario", "true model preferred", "competitor fits failed", "competitor not converged",
                        "undefined NLL gap (a fit failed or did not converge)", "median NLL gap", "M"], body))
    return "\n".join(parts)



def main():
    path = DIR / "reports/gate.json"
    if not path.exists():
        print("reports/gate.json not present: run `just weak-direction-probes-gate` first", file=sys.stderr)
        return
    gate = json.loads(path.read_text())
    rows = gate["scenarios"]
    scores = score(rows)
    verdict = verdicts(scores)
    plots(rows, scores, verdict)
    body = generated(gate, scores, verdict)
    opath = DIR / "reports/outcomes.json"
    if opath.exists():
        outcomes = json.loads(opath.read_text())
        if len(outcomes["scenarios"]) == len(rows):
            body += "\n\n" + generated_outcomes(rows, outcomes)
        else:
            print("reports/outcomes.json covers a subset of the scenarios: not rendered", file=sys.stderr)
    readme = DIR / "README.md"
    text = readme.read_text()
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    readme.write_bytes((head + BEGIN + "\n" + body + "\n" + END + tail).encode())
    for key, v in verdict.items():
        print(key, fmt(v["rho"], 3), "met" if v["met"] else "not met")


if __name__ == "__main__":
    main()
