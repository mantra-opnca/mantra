#!/usr/bin/env python3
"""Render the hash, prediction-equivalence and fingerprint tables of `validation/commutability/README.md`
from `reports/commutability_report.json` (issue #174). `--check` writes nothing and fails when the page
is out of date.

    python3 validation/scripts/render_commutability.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def hashes_block(report):
    rows = []
    for f in report["verified_fixtures"]:
        identical = f["source_hash"] == f["reconstructed_hash"]
        verdict = f"**Identical ({f['fixed_point_verified']})**" if identical else f"**Differs ({f['fixed_point_verified']})**"
        rows.append([f"`{f['fixture']}`", f"`{f['source_hash'][:16]}...`", f"`{f['reconstructed_hash'][:16]}...`", verdict])
    return table(
        ["Fixture Package", "Original SHA-256", "Reconstructed SHA-256", "Fixed Point Verified?"],
        [":---", ":---", ":---", ":---:"],
        rows,
    )


def predictions_block(report):
    compared = [f for f in report["verified_fixtures"] if f["prediction_check"] is not None]
    skipped = [f for f in report["verified_fixtures"] if f["prediction_check"] is None]
    lines = []
    for number, f in enumerate(compared, start=1):
        check = f["prediction_check"]
        verdict = "within" if check["passed"] else "**outside**"
        lines += [
            f"{number}. **`{f['fixture']}`:**",
            f"   - **Max absolute difference:** {sci(check['max_abs_diff'])}.",
            f"   - **Max relative difference:** {sci(check['max_rel_diff'])} ({verdict} the script's tolerance of "
            "$10^{-5}$ absolute and relative).",
        ]
    names = ", ".join(f"`{f['fixture']}`" for f in skipped)
    lines.append("")
    lines.append(
        f"No prediction comparison is recorded for {len(skipped)} fixtures ({names}): the script compares only fixtures "
        "whose events file has every bolus or extravascular dose at $t = 0$."
    )
    return "\n".join(lines)


def fingerprints_block(report):
    return "\n".join(
        f"- `{f['fixture'].removesuffix('.model.json')}`: `{f['prediction_fingerprint']}`" for f in report["verified_fixtures"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "commutability"
    report = json.loads((layer / "reports" / "commutability_report.json").read_text())
    render(
        layer / "README.md",
        {
            "fixed-points": hashes_block(report),
            "prediction-equivalence": predictions_block(report),
            "fingerprints": fingerprints_block(report),
        },
        args.check,
        "python3 validation/scripts/render_commutability.py .",
    )


if __name__ == "__main__":
    main()
