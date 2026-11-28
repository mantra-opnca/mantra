#!/usr/bin/env python3
"""Render validation/pmx_coveval/README.md's tables from its ledger and reports (issue #318, Stage 8).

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

TITLE = "PMX-CovEval, ported (issue #318)"
FULL_RECIPE = "pmx-coveval-commutability"
FAMILIES = {"1": "strm_1: one compartment, oral", "2": "strm_2: two compartments, oral",
            "3": "strm_3: two compartments, Michaelis-Menten", "4": "strm_4: two compartments, first-order + MM"}


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"pmx_coveval: {message}")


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
