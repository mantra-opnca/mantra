#!/usr/bin/env python3
"""Render the tables of `validation/postre/README.md` (full tier) or `README.smoke.md` (smoke tier)
from `reports/study.json` / `reports/study_smoke.json` (issue #318), failing when a statement of the
page no longer holds:
* every bank's anchor reproduces its base fit and every point reconciles (its checks passed);
* the recycled objective is within 1e-3 nats of the exact frozen-nuisance objective at every
  refitted structure's start;
* every planned replicate is in each method's denominator.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_postre.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, asset_name, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Likelihood-surface covariate identification (issue #318)"
FULL_RECIPE = "postre-study"
METHODS = {
    "postre_G": "PostRe, arm G (Gaussian MAP)",
    "postre_Gs": "PostRe, arm G, chi-square-scaled tolerance",
    "postre_H": "PostRe, arm H (horseshoe)",
    "scm": "stepwise, direct fits",
    "ebe_regression": "EBE regression",
    "ooka": "Ooka et al. posterior summaries",
    "score_screen": "score screen (#85)",
    "cossac": "COSSAC, Laplace refits (#365)", "samba": "SAMBA, Laplace refits (#365)",
    "covsamba": "covSAMBA, Laplace refits (#365)", "cossac_saem": "COSSAC, SAEM + importance sampling (#365)",
    "samba_saem": "SAMBA, SAEM + importance sampling (#365)",
    "covsamba_saem": "covSAMBA, SAEM + importance sampling (#365)",
}


def table(headers, rows, left=2):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"postre: {message}")


def fmt(value, spec=".3f"):
    return "" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "postre"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())

    rows = study["rows"]
    for row in rows:
        checks = row.get("bank_checks")
        if checks is not None and not checks["passed"]:
            fail(f"{row['scenario']} replicate {row['replicate']}: bank checks failed: {checks['problems']}")
    # The preregistered fidelity limits (protocol.json), the p95 one applied to the maximum.
    protocol = json.loads((layer / "protocol.json").read_text())
    if protocol.get("status") == "frozen":
        body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
        if protocol.get("frozen_digest") != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest():
            fail("protocol.json was edited after it was frozen: record the change as an amendment and its new digest")
    limits = protocol["fidelity_limits"]
    fidelity = study["fidelity_abs_nats"]
    if fidelity["median"] is not None and fidelity["median"] > limits["candidate_delta_abs_error_nats_median"]:
        fail(f"the recycled objective's median distance from the exact frozen-nuisance one is {fidelity['median']} nats")
    if fidelity["max"] is not None and fidelity["max"] > limits["candidate_delta_abs_error_nats_p95"]:
        fail(f"the recycled objective left the exact frozen-nuisance one by {fidelity['max']} nats")
    selection_rows = []
    for entry in study["summary"]:
        if entry["planned"] != study["replicates"]:
            fail(f"{entry['scenario']} {entry['method']}: {entry['planned']} planned, not {study['replicates']}")
        selection_rows.append([
            f"`{entry['scenario']}`", METHODS[entry["method"]], str(entry["planned"]),
            str(entry["failed_or_none"]), fmt(entry["tpr_pair"]), fmt(entry["fpr_pair"]),
            fmt(entry["correct_model"]),
        ])
    bank_rows = []
    for row in rows:
        checks = row.get("bank_checks") or {}
        cold = checks.get("cold_start") or {}
        bank_rows.append([
            f"`{row['scenario']}`", str(row["replicate"]), fmt(checks.get("anchor_difference"), ".2e"),
            fmt(checks.get("reconciliation_max_relative"), ".1e"), fmt(cold.get("max_nll_difference"), ".1e"),
            str(row.get("reference_G_qualified")), str(row.get("reference_H_qualified")),
            str(row.get("selection_reversed")), ", ".join(sorted(row["failures"])) or "none",
        ])
    blocks = {
        "selection": table(["scenario", "method", "planned", "failed or no selection", "TPR (pair)",
                            "FPR (pair)", "exactly the truth"], selection_rows),
        "fidelity": table(["refitted structures", "median abs. error (nats)", "max abs. error (nats)"],
                          [[str(fidelity["count"]), fmt(fidelity["median"], ".2e"), fmt(fidelity["max"], ".2e")]],
                          left=0),
        "banks": table(["scenario", "replicate", "anchor - fit (nats)", "reconciliation (rel.)",
                        "cold start (nats)", "arm G qualified", "arm H qualified", "selection reversed by refit",
                        "failed stages"], bank_rows),
    }
    figures = ["recovery", "fidelity", "effect"] + (["cost"] if args.mode == "full" else [])
    captions = {
        "recovery": "Pair recovery by scenario and method (95% Wilson intervals)",
        "fidelity": "Recycled against exact frozen-nuisance objective at every refitted structure",
        "effect": "The CL~WT coefficient: recycled, frozen-nuisance fit and full refit, against the truth",
        "cost": "Seconds per replicate by stage",
    }
    blocks["figures"] = "\n\n".join(
        f"![{captions[name]}](assets/{asset_name(name, 'png', args.mode)})" for name in figures)
    if args.mode == "full":
        import statistics
        stages = [("base_fit", "base fit"), ("bank", "bank"), ("select_G", "select, arm G"),
                  ("select_Gs", "select, arm G scaled"), ("select_H", "select, arm H"), ("refit_G", "refits, arm G"), ("scm", "stepwise, direct fits"), ("ooka", "Ooka et al."),
                  *[(key, METHODS[key]) for key in ("cossac", "samba", "covsamba", "cossac_saem", "samba_saem",
                                                    "covsamba_saem")]]
        cost_rows = []
        for key, label in stages:
            values = [row["seconds"][key] for row in rows if key in row.get("seconds", {})]
            if values:
                cost_rows.append([label, str(len(values)), fmt(statistics.median(values), ".2f"),
                                  fmt(max(values), ".2f")])
        fits = [row["scm_fits"] for row in rows if "scm_fits" in row]
        cost_rows.append(["stepwise fits per replicate", str(len(fits)),
                          fmt(statistics.median(fits), ".0f") if fits else "", fmt(max(fits), ".0f") if fits else ""])
        blocks["cost"] = table(["stage", "replicates", "median (s)", "max (s)"], cost_rows, left=1)
        failure_rows = []
        for row in rows:
            for stage, message in sorted(row["failures"].items()):
                failure_rows.append([f"`{row['scenario']}`", str(row["replicate"]), stage,
                                     message.replace(f"{Path(args.root).resolve()}/", "").splitlines()[0].split("Error: ")[-1][:120].replace("|", "/")])
        blocks["failures"] = table(["scenario", "replicate", "stage", "named failure"], failure_rows or [["", "", "", "none"]])
        blocks.pop("banks")
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_postre.py")
    else:
        print("wrote", splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
