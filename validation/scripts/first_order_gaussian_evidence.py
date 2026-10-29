#!/usr/bin/env python3
"""Evidence for the `FirstOrderGaussianContinuous` objective's evaluator (issue #305).

`python3 validation/scripts/first_order_gaussian_evidence.py .` regenerates the fixtures
(`generate_first_order_gaussian_fixtures.py`) and the independent oracle
(`first_order_gaussian_oracle.py`), runs the real `mantra evaluate-population --population-objective
first-order-gaussian-continuous` on every fixture, and writes
`validation/first_order_gaussian/reports/comparison.json` and the figure. The README's tables are
rendered from the report by `render_first_order_gaussian.py`, which fails when a bound the page
states no longer holds.

Each difference is scaled by the quantity's own conditioning: the value relative to itself, a score
entry in units of its coordinate's Fisher standard deviation `sqrt(F_aa)` (the score's own scale
under the law), a Fisher cell in units of `sqrt(F_aa F_bb)`.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/first_order_gaussian"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
for d in (REP, ASSETS):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "generate_first_order_gaussian_fixtures.py"), str(ROOT)], check=True)
subprocess.run([sys.executable, str(HERE / "first_order_gaussian_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())
MANTRA = ROOT / "target/release/mantra"


def evaluate(model, events):
    out = subprocess.run(
        [str(MANTRA), "evaluate-population", str(FIX / model), str(FIX / events),
         "--population-objective", "first-order-gaussian-continuous"],
        check=True, capture_output=True, text=True, cwd=ROOT,
    )
    return json.loads(out.stdout)["evaluation"]


def compare(evaluation, reference):
    if evaluation["layout"]["parameters"] != reference["parameters"]:
        raise SystemExit(f"layouts differ: {evaluation['layout']['parameters']} vs {reference['parameters']}")
    fisher = np.array(reference["fisher"])
    sd = np.sqrt(np.diag(fisher))
    score = np.array(evaluation["score"])
    return {
        "value": evaluation["value"],
        "value_relative_difference": abs(evaluation["value"] - reference["value"]) / abs(reference["value"]),
        "score_difference_in_fisher_sd": float(np.max(np.abs(score - np.array(reference["score"])) / sd)),
        "fisher_difference_in_fisher_sd": float(np.max(np.abs(np.array(evaluation["fisher"]["values"]) - fisher) / np.outer(sd, sd))),
        "score_norm_in_fisher_sd": float(np.max(np.abs(score) / sd)),
        "fisher_condition_number": float(np.linalg.cond(fisher / np.outer(sd, sd))),
        "coordinates": len(reference["parameters"]),
    }


def main():
    cases = {}
    for case, entry in oracle["cases"].items():
        events = entry.get("events") or ("lmm.events.json" if case == "lmm" else "oral.events.json")
        evaluation = evaluate(f"{case}.model.json", events)
        row = compare(evaluation, entry)
        sd = np.sqrt(np.diag(np.array(entry["fisher"])))
        row["oracle_finite_difference_vs_closed_form_score_in_fisher_sd"] = float(
            np.max(np.abs(np.array(entry["finite_difference_score"]) - np.array(entry["score"])) / sd))
        row["subjects"] = entry["subjects"]
        row["records_per_subject"] = entry["records_per_subject"]
        row["records"] = evaluation["counts"]
        cases[case] = row
    optimum = dict(oracle["lmm_optimum"], parameters=oracle["cases"]["lmm"]["parameters"])
    at_optimum = compare(evaluate("lmm_optimum.model.json", "lmm.events.json"), optimum)
    report = {"oracle_digits": oracle["digits"], "cases": cases, "lmm_optimum": at_optimum}
    (REP / "comparison.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())

    style.use()
    names = list(cases)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(names))
    width = 0.27
    floor = 1e-17
    for k, (key, label) in enumerate([
        ("value_relative_difference", "value (relative)"),
        ("score_difference_in_fisher_sd", "score (Fisher sd)"),
        ("fisher_difference_in_fisher_sd", "Fisher (Fisher sd)"),
    ]):
        ax.bar(x + (k - 1) * width, [max(cases[n][key], floor) for n in names], width, label=label,
               color=(style.TEAL, style.ORANGE, style.PURPLE)[k])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("mantra vs oracle")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "oracle_agreement.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
