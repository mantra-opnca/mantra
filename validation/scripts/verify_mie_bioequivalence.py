#!/usr/bin/env python3
"""Asserts what `validation/mie_bioequivalence`'s pages state (issue #237): every draw agrees with
the closed form, every wrong implementation is caught, the design evaluator is thread-invariant and
resumes to the fresh result, and every study stays in its denominator.

    python3 validation/scripts/verify_mie_bioequivalence.py ROOT --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
import render_mie_bioequivalence  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation/mie_bioequivalence"
    report = evidence_tier.report_path(layer / "reports", "study", args.mode)
    if not report.exists():
        print(f"verify_mie_bioequivalence: no {report.name}; nothing to verify")
        return
    study = json.loads(report.read_text())
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    check(study["fit"]["converged"], "the observed study's fit did not converge")
    check(study["fit"]["uncertainty_qualified"], "the geometric uncertainty is not qualified")
    for arm, oracle in study["oracle"].items():
        check(oracle["max_relative_gmr_difference"] < 1e-8,
              f"{arm}: a draw's GMR differs from the closed form by "
              f"{oracle['max_relative_gmr_difference']:.1e}")
        for interval in oracle["intervals"]:
            check(interval["max_relative_difference"] < 1e-8,
                  f"{arm} {interval['metric']}: the interval differs from NumPy's quantiles")
    for row in study["adversarial"]:
        check(row["caught"], f"not caught: {row['wrong_implementation']}")
    design = study["design"]
    check(design["thread_invariant"], "the design report differs between one and four threads")
    check(design["resumed_equals_fresh"], "a resumed design evaluation differs from a fresh one")
    for c in design["characteristics"]:
        check(sum(c["status_counts"].values()) == c["studies"],
              f"{c['candidate']} {c['truth']}: a study is missing from its denominator")
    for label, analysis in study["analyses"].items():
        d = analysis["denominators"]
        check(d["pairs_requested"] == d["pairs_successful"] + d["pairs_failed"],
              f"{label}: pair denominators do not add up")
    for row in study.get("kernel_scaling", []):
        check(row["identical"], f"the population report differs on {row['threads']} threads")
    nca = layer / "reports" / "nca_comparison.json"
    if args.mode == "full" and nca.exists():
        comparison = json.loads(nca.read_text())
        worst = max(comparison["pknca_against_numpy"]["max_relative_difference"].values())
        check(worst < 1e-10, f"PKNCA and the NumPy NCA differ by {worst:.1e}")
        for c in comparison["cells"]:
            check(sum(c["concordance"].values()) == c["studies"] == c["mie"]["n"] == c["nca"]["n"],
                  f"NCA comparison {c['candidate']} {c['truth']}: a study is missing")
        check(len(comparison["studies"]) == sum(c["studies"] for c in comparison["cells"]),
              "NCA comparison: the per-study rows do not cover every study")
    sir = render_mie_bioequivalence.sir_diagnosis(layer) if args.mode == "full" else None
    if sir:
        for (design, truth), r in sir.items():
            label = f"SIR {design} {truth}"
            check(r["same_data"], f"{label}: the geometric arm's studies are not SIR's")
            check(0 < r["shift"] < 0.005,
                  f"{label}: SIR's median is not a little above the geometric arm's ({r['shift']:+.4f})")
            check(1.0 < r["width_ratio"] < 1.1,
                  f"{label}: SIR's interval is not a few percent wider ({r['width_ratio']:.3f})")
            if truth.endswith("080") or truth.endswith("125"):
                gap = abs(r["sir"] - r["geometric"]) / r["studies"]
                check(gap <= 0.04, f"{label}: type-I is {gap:.2f} from the geometric arm's")
            if truth.endswith("080"):
                upper = sir[(design, truth[:-3] + "125")]
                check(r["before"] > upper["before"],
                      f"{label}: the run before the fix was not lopsided toward 0.80")
        rich = sir[("n24_rich", "high_080")]
        check(rich["sir"] / (rich["studies"] - rich["unqualified"]) > rich["sir"] / rich["studies"],
              "leaving the unqualified studies out does not raise the rich design's type-I error")
    full = render_mie_bioequivalence.full_diagnosis(layer) if args.mode == "full" else None
    if full:
        for arm, d in full.items():
            check(d["reproduced"] == d["reduced_studies"],
                  f"full {arm}: a reduced study is not reproduced")
            check(d["same_estimates"] == d["studies"],
                  f"full {arm}: a study's fitted effects differ from the geometric arm's")
            for (design, truth), c in d["cells"].items():
                check(c["studies"] == 500, f"full {arm} {design} {truth}: not 500 studies")
    if failures:
        raise SystemExit("verify_mie_bioequivalence:\n  " + "\n  ".join(failures))
    print(f"verify_mie_bioequivalence: {args.mode} evidence holds")


if __name__ == "__main__":
    main()
