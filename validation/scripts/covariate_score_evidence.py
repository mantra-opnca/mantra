#!/usr/bin/env python3
"""Covariate screening by a score test at a fitted null (issue #85): simulation evidence.

`python3 validation/scripts/covariate_score_evidence.py . --mode smoke|full` simulates populations
with numpy (closed-form one-compartment IV bolus; nothing of the engine generates data), fits the
null model with `mantra fit` (the default `Rtr`), and runs `mantra screen-covariates` on ten
declared candidates five ways: against the exact observed `LaplaceContinuous` Hessian (with the
robust statistic beside it), against the Laplace expected information by Monte Carlo (the score
outer product over virtual subjects simulated at the null), against the first-order Fisher-Rao
information in its full and block-diagonal variants, and once more with
every candidate fitted (`confirm`) for the conventional control, a likelihood-ratio test per
candidate (an SCM forward step). Two further candidates are refused by name every time (a covariate
whose declaration admits missing states, a constant one), so failure visibility is counted too.

Per scenario and statistic it reports rejection rates at 0.05 by candidate class (the true effect,
a correlated decoy, unassociated covariates), the agreement of each score gate with the
likelihood-ratio gate, the score statistic against `2 dNLL` for the true candidate, the form
attribution (the spline's residual against the linear term, and AIC over the fitted forms as the
control), the denominators, and, in the full tier, the wall cost of the screen against fitting every
candidate.

The full tier (`just covariate-score-screening`, on demand) runs 100 replicates per scenario; the
smoke tier (`just validation`) runs 3 on three scenarios and writes only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import score_study_common as common  # noqa: E402
from score_study_common import (  # noqa: E402
    RICH, SPARSE, TRUTH, null_model, rate, simulate_population, write_json,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/covariate_score_screening"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
WORK = ROOT / "target/covariate_score_screening" / MODE
for d in (FIX, REP, ASSETS, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = 3 if SMOKE else 100
ALPHA = 0.05
LAPLACE_DRAWS = 5 if SMOKE else 20

# The effect on CL each scenario simulates (log scale), and the subjects and schedule.
SCENARIOS = {
    "null": {"n": 60, "times": RICH, "effect": None},
    "null_sparse": {"n": 30, "times": SPARSE, "effect": None},
    "power_025": {"n": 60, "times": RICH, "effect": ("wt_power", 0.25)},
    "power_050": {"n": 60, "times": RICH, "effect": ("wt_power", 0.5)},
    "power_075": {"n": 60, "times": RICH, "effect": ("wt_power", 0.75)},
    "step": {"n": 60, "times": RICH, "effect": ("wt_step", 0.4)},
    "sex": {"n": 60, "times": RICH, "effect": ("sex", 0.3)},
    "rare_genotype": {"n": 60, "times": RICH, "effect": ("geno_pm", 0.6)},
}
SMOKE_SCENARIOS = ["null", "power_050", "step"]
SEED = {name: 85_000 + 1_000 * i for i, name in enumerate(SCENARIOS)}

# What each scenario's truth makes of a candidate: the true effect, a decoy correlated with it, or
# nothing associated with the data.
WT_ON_CL = ["CL_i~WT:linear-log", "CL_i~WT:fp(0.5)", "CL_i~WT:rcs3-log"]
TRUE_CANDIDATES = {
    "wt_power": WT_ON_CL,
    "wt_step": WT_ON_CL,
    "sex": ["CL_i~SEX:contrasts"],
    "geno_pm": ["CL_i~GENO:contrasts"],
}
DECOYS = {"wt_power": ["CL_i~BSA:linear-log"], "wt_step": ["CL_i~BSA:linear-log"]}


def request(confirm, information=None):
    numeric = lambda cov, forms, param="CL_i": {  # noqa: E731
        "individual_parameter": param, "covariate": cov, "entry": "multiplicative", "forms": forms}
    spline = {"kind": "restricted_cubic_spline", "knots": {"kind": "quantiles", "quantiles": [0.1, 0.5, 0.9]}}
    candidates = [
        numeric("WT", [{"kind": "linear", "reference": 70.0},
                       {"kind": "fractional_polynomial", "powers": [0.5], "reference": 70.0}, spline]),
        numeric("AGE", [{"kind": "linear", "reference": 50.0}, spline]),
        numeric("BSA", [{"kind": "linear", "reference": 1.8}]),
        numeric("SEX", [{"kind": "treatment_contrasts", "reference_level": "F"}]),
        numeric("GENO", [{"kind": "treatment_contrasts", "reference_level": "EM"}]),
        numeric("WT", [{"kind": "linear", "reference": 70.0}], "V_i"),
        numeric("HT", [{"kind": "linear", "reference": 170.0}]),
        numeric("SITE", [{"kind": "linear", "reference": 1.0}]),
    ]
    document = {
        "schema_version": "mantra.covariate-screening-request/v1alpha1",
        "gate": {"statistic": "information", "alpha": ALPHA, "multiplicity": "none"},
        "candidates": candidates,
    }
    if information is not None:
        document["information"] = information
    if confirm:
        document["confirm"] = {"select": {"kind": "top", "count": 12}, "optimizer": "rtr",
                               "fit": {"max_iterations": 300}}
    return document


def simulate(scenario, replicate):
    """One population of a scenario: the shared simulator under the scenario's keyed generator."""
    return simulate_population(SCENARIOS[scenario], np.random.default_rng([SEED[scenario], replicate]))


def run(argv):
    return common.run(MANTRA, argv, ROOT)


def replicate(task):
    scenario, index = task
    work = WORK / scenario / f"r{index:03d}"
    work.mkdir(parents=True, exist_ok=True)
    model, events = work / "null.model.json", work / "population.events.json"
    write_json(model, null_model())
    write_json(events, simulate(scenario, index))
    out = {"scenario": scenario, "replicate": index}
    fit = work / "null-fit.json"
    result, _ = run(["fit", str(model), str(events), "--optimizer", "rtr", "--max-iterations", "300",
                     "--no-uncertainty", "--threads", "1", "--output", str(fit)])
    if result.returncode != 0:
        out["null_fit"] = {"status": "failed", "error": result.stderr.strip().splitlines()[-1:]}
        return out
    fitted = json.loads(fit.read_text())
    out["null_fit"] = {"status": "converged" if fitted["converged"] else "not_converged",
                       "objective": fitted["objective"]}
    screens = {}
    observed = {"kind": "observed_hessian"}
    for label, document in (("observed", request(False, observed)),
                            ("first_order", request(False, {"kind": "first_order_fisher_rao",
                                                            "variant": "full"})),
                            ("first_order_block", request(False, {"kind": "first_order_fisher_rao",
                                                                  "variant": "block_diagonal"})),
                            ("laplace_expected", request(False, {
                                "kind": "laplace_expected", "form": "score_outer_product",
                                "draws": {"virtual_subjects": LAPLACE_DRAWS,
                                          "seed": SEED[scenario] + index},
                                "conditional_hessian_flag_below": 0.3})),
                            ("confirm", request(True, observed))):
        req, report = work / f"{label}.request.json", work / f"{label}.report.json"
        write_json(req, document)
        result, seconds = run(["screen-covariates", str(model), str(events), "--fit-result", str(fit),
                               "--request", str(req), "--threads", "1", "--output", str(report)])
        if result.returncode != 0:
            screens[label] = {"status": "failed", "error": result.stderr.strip().splitlines()[-1:]}
            continue
        screens[label] = {"status": "ok", "seconds": seconds, "report": json.loads(report.read_text())}
    out["screens"] = screens
    return out


def candidate_rows(outcome):
    """One row per candidate of a replicate whose screens all ran."""
    screens = outcome.get("screens", {})
    if any(screens.get(k, {}).get("status") != "ok" for k in SCREENS):
        return []
    observed = screens["observed"]["report"]
    first = {c["id"]: c for c in screens["first_order"]["report"]["candidates"]}
    block = {c["id"]: c for c in screens["first_order_block"]["report"]["candidates"]}
    expected = {c["id"]: c for c in screens["laplace_expected"]["report"]["candidates"]}
    confirm = {c["id"]: c for c in screens["confirm"]["report"]["candidates"]}
    rows = []
    for c in observed["candidates"]:
        score = c.get("score") or {}
        fo = (first[c["id"]].get("score") or {})
        fob = (block[c["id"]].get("score") or {})
        le = (expected[c["id"]].get("score") or {})
        fitted = confirm[c["id"]].get("confirm") or {}
        df = score.get("degrees_of_freedom")
        lrt = fitted.get("two_delta_nll")
        rows.append({
            "id": c["id"],
            "outcome": c["outcome"],
            "refusal": (c.get("refusal") or {}).get("code"),
            "qualified": c["qualified"],
            "unqualified_because": c.get("unqualified_because", []),
            "df": df,
            "observed": score.get("statistic"),
            "observed_p": score.get("p_value"),
            "robust": (score.get("robust") or {}).get("statistic"),
            "robust_p": (score.get("robust") or {}).get("p_value"),
            "first_order": fo.get("statistic"),
            "first_order_p": fo.get("p_value"),
            "first_order_block": fob.get("statistic"),
            "first_order_block_p": fob.get("p_value"),
            "laplace_expected": le.get("statistic"),
            "laplace_expected_p": le.get("p_value"),
            "lrt": lrt,
            "lrt_p": float(chi2.sf(max(lrt, 0.0), df)) if lrt is not None and df else None,
            "confirm_outcome": fitted.get("outcome"),
            "nll": fitted.get("objective"),
        })
    return rows


def classify(scenario, candidate):
    effect = SCENARIOS[scenario]["effect"]
    if effect is None:
        return "unassociated"
    if candidate in TRUE_CANDIDATES[effect[0]]:
        return "true"
    if candidate in DECOYS.get(effect[0], []):
        return "decoy"
    return "unassociated"


STATISTICS = ["observed", "robust", "laplace_expected", "first_order", "first_order_block", "lrt"]
SCORES = STATISTICS[:-1]
SCREENS = ("observed", "first_order", "first_order_block", "laplace_expected", "confirm")
PALETTE = style.SERIES + [style.TEXT_LIGHT]


def summarize(scenario, outcomes):
    rows = [(o["replicate"], r) for o in outcomes for r in candidate_rows(o)]
    evaluated = [(i, r) for i, r in rows if r["outcome"] == "evaluated"]
    denominators = {
        "replicates": len(outcomes),
        "null_fit_failed": sum(o["null_fit"]["status"] == "failed" for o in outcomes),
        "null_fit_not_converged": sum(o["null_fit"]["status"] == "not_converged" for o in outcomes),
        "screen_failed": sum(any(s.get("status") == "failed" for s in o.get("screens", {}).values())
                             for o in outcomes),
        "candidate_rows": len(rows),
        "refused": sum(r["outcome"] == "refused" for _, r in rows),
        "refusal_codes": sorted({r["refusal"] for _, r in rows if r["refusal"]}),
        "evaluation_failed": sum(r["outcome"] == "evaluation_failed" for _, r in rows),
        "evaluated": len(evaluated),
        "unqualified": sum(not r["qualified"] for _, r in evaluated),
        "unqualified_reasons": sorted({reason for _, r in evaluated for reason in r["unqualified_because"]}),
        "confirm_not_converged": sum(r["confirm_outcome"] == "not_converged" for _, r in evaluated),
        "confirm_failed": sum(r["confirm_outcome"] == "failed" for _, r in evaluated),
        "confirm_above_null": sum(r["confirm_outcome"] == "above_null" for _, r in evaluated),
    }
    rejection = {}
    for cls in ("true", "decoy", "unassociated"):
        members = [r for _, r in evaluated if classify(scenario, r["id"]) == cls]
        if not members:
            continue
        rejection[cls] = {
            stat: rate([(r[f"{stat}_p"] <= ALPHA) if r[f"{stat}_p"] is not None else None for r in members])
            for stat in STATISTICS
        }
    agreement = {}
    for stat in SCORES:
        both = [(r[f"{stat}_p"] <= ALPHA, r["lrt_p"] <= ALPHA) for _, r in evaluated
                if r[f"{stat}_p"] is not None and r["lrt_p"] is not None]
        agreement[stat] = {
            "score_and_lrt_reject": sum(a and b for a, b in both),
            "score_only": sum(a and not b for a, b in both),
            "lrt_only": sum(b and not a for a, b in both),
            "neither": sum(not a and not b for a, b in both),
        }
    ratios = {}
    for stat in SCORES:
        values = [r[stat] / r["lrt"] for _, r in evaluated
                  if classify(scenario, r["id"]) == "true" and r[stat] is not None and r["lrt"]
                  and r["lrt"] > 1.0]
        ratios[stat] = {"median_ratio_to_lrt": float(np.median(values)) if values else None,
                        "count": len(values)}
    # Form attribution over WT on CL: the spline's residual against the linear term on the log
    # chart, and AIC over the three fitted forms as the control.
    attribution = {"residual_rejects": [], "aic_picks_spline": [], "lowest_aic": {}}
    for o in outcomes:
        screens = o.get("screens", {})
        if screens.get("observed", {}).get("status") != "ok":
            continue
        for a in screens["observed"]["report"].get("attribution", []):
            if a["covariate"] != "WT" or a["individual_parameter"] != "CL_i":
                continue
            for f in a["forms"]:
                if f["candidate"] == "CL_i~WT:linear-log" and f.get("residual_statistic") is not None:
                    attribution["residual_rejects"].append(
                        bool(chi2.sf(max(f["residual_statistic"], 0.0), f["residual_degrees_of_freedom"]) <= ALPHA))
        fitted = {r["id"]: r for r in candidate_rows(o) if r["id"] in WT_ON_CL}
        if len(fitted) == 3 and all(r["nll"] is not None for r in fitted.values()):
            aic = {k: 2 * r["nll"] + 2 * r["df"] for k, r in fitted.items()}
            best = min(aic, key=aic.get)
            attribution["aic_picks_spline"].append(best == "CL_i~WT:rcs3-log")
            attribution["lowest_aic"][best] = attribution["lowest_aic"].get(best, 0) + 1
    attribution["residual_rejects"] = rate(attribution["residual_rejects"])
    attribution["aic_picks_spline"] = rate(attribution["aic_picks_spline"])
    cost = {}
    if not SMOKE:
        triples = [(o["screens"]["observed"]["seconds"], o["screens"]["laplace_expected"]["seconds"],
                    o["screens"]["confirm"]["seconds"])
                   for o in outcomes if all(o.get("screens", {}).get(k, {}).get("status") == "ok"
                                            for k in ("observed", "laplace_expected", "confirm"))]
        if triples:
            cost = {"median_screen_seconds": float(np.median([t[0] for t in triples])),
                    "median_laplace_expected_screen_seconds": float(np.median([t[1] for t in triples])),
                    "median_screen_and_fit_all_seconds": float(np.median([t[2] for t in triples])),
                    "median_cost_ratio": float(np.median([t[2] / t[0] for t in triples]))}
    true_rows = [{"replicate": i, **{k: r[k] for k in ("id", *SCORES, "lrt", "df")}}
                 for i, r in evaluated if classify(scenario, r["id"]) == "true"]
    return {"scenario": scenario, "simulation": {k: v for k, v in SCENARIOS[scenario].items()},
            "denominators": denominators, "rejection_at_alpha": rejection, "agreement_with_lrt": agreement,
            "true_candidate_ratio": ratios, "attribution": attribution, "cost": cost,
            "true_candidate_statistics": true_rows}


def main():
    if not MANTRA.exists():
        sys.exit(f"{MANTRA} is missing: build the release CLI first")
    scenarios = SMOKE_SCENARIOS if SMOKE else list(SCENARIOS)
    tasks = [(s, i) for s in scenarios for i in range(REPLICATES)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(replicate, tasks))
    summary = []
    for scenario in scenarios:
        mine = [o for o in outcomes if o["scenario"] == scenario]
        summary.append(summarize(scenario, mine))
    report = evidence_provenance.stamp({
        "mode": MODE,
        "replicates": REPLICATES,
        "alpha": ALPHA,
        "truth": TRUTH,
        "scenarios": summary,
    }, ROOT)
    path = evidence_tier.report_path(REP, "study", MODE)
    write_json(path, report)
    write_json(FIX / "null.model.json", null_model())
    write_json(FIX / "screen.request.json", request(True, {"kind": "observed_hessian"}))
    plot(summary)
    print("wrote", path)


def plot(summary):
    style.use()
    labels = {"observed": "score, observed", "robust": "score, robust",
              "laplace_expected": "score, Laplace expected (MC)",
              "first_order": "score, first-order full", "first_order_block": "score, first-order block",
              "lrt": "LRT (fitted)"}
    groups = [(sc["scenario"], cls) for sc in summary for cls in ("true", "unassociated")
              if cls in sc["rejection_at_alpha"]]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(groups) * 4 + 1.2))
    for k, stat in enumerate(STATISTICS):
        ys = np.arange(len(groups)) + (k - 2.5) * 0.13
        values, errors = [], []
        for name, cls in groups:
            entry = next(sc for sc in summary if sc["scenario"] == name)["rejection_at_alpha"][cls][stat]
            values.append(np.nan if entry["rate"] is None else entry["rate"])
            errors.append(0.0 if entry["monte_carlo_se"] is None else 1.96 * entry["monte_carlo_se"])
        ax.errorbar(values, ys, xerr=errors, fmt="o", ms=4, capsize=2, color=PALETTE[k],
                    label=labels[stat])
    ax.axvline(ALPHA, lw=0.8, color=style.TEXT_MUTED, ls="--")
    ax.set_yticks(range(len(groups)), [f"{n}: {c}" for n, c in groups], fontsize=7)
    ax.set_xlabel(f"rejection rate at {ALPHA} (95% Monte Carlo interval)")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "rejection", "png", MODE), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    top = 1.0
    for k, stat in enumerate(SCORES):
        xs, ys = [], []
        for sc in summary:
            for row in sc["true_candidate_statistics"]:
                if row[stat] is not None and row["lrt"] is not None:
                    xs.append(max(row["lrt"], 1e-3))
                    ys.append(max(row[stat], 1e-3))
        if xs:
            ax.scatter(xs, ys, s=10, alpha=0.6, color=PALETTE[k], label=labels[stat])
            top = max(top, max(xs), max(ys))
    ax.plot([1e-3, top], [1e-3, top], lw=0.8, color=style.TEXT_MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("2 dNLL of the fitted candidate (true effect)")
    ax.set_ylabel("score statistic at the null")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "score_vs_lrt", "png", MODE), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
