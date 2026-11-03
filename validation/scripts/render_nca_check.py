"""Renders validation/nca_check/README.md's tables from reports/nca_check.json and
reports/comparison.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_nca_check.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "NCA predictive checks (issue #87)"
LABELS = {"cmax": "Cmax", "tmax": "Tmax", "cmin": "Cmin", "tmin": "Tmin", "clast": "Clast", "tlast": "Tlast",
          "auclast": "AUClast", "lambda_z": "λz", "half_life": "t½", "aucinf_obs": "AUCinf,obs", "cl": "CL",
          "cl_f": "CL/F"}


def summary_block(report):
    p, s = report["population"], report["simulation"]
    checks = report["checks"]
    rows = [
        ["Population", f"{p['subjects']} subjects ({', '.join(p['groups'])}), {p['doses']} doses each, "
                       f"{p['samples']} samples, {p['below_limit']} below {p['lloq']} mg/L"],
        ["Model", f"`{p['model']}` (the truth), and a control with clearance 1.6 times the truth's"],
        ["Simulations", f"{s['replicates']} replicates (seed {s['seed']}), {s['failures']} failed"],
        ["Values compared with the oracle", f"{sum(c['compared'] for c in checks):,} across {len(checks)} checks"],
        [f"Disagreements beyond a relative {report['tolerance']:.0e}".replace("e-0", "e-"),
         str(sum(c["mismatch_count"] for c in checks))],
        ["Requests refused by name", f"{sum(r['refused'] and r['phrase_found'] for r in report['refusals'])} "
                                     f"of {len(report['refusals'])}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def checks_block(report):
    rows = []
    for c in report["checks"]:
        b = c["blq"]
        rows.append([
            f"`{c['name']}`",
            c["description"],
            str(c["profiles"]),
            f"{b['predose']} / {b['postdose']} / {b['terminal']}",
            f"{b['substituted']} / {b['excluded']}",
            f"{c['missing']} / {c['excluded']}",
            str(c["leading_area_missing"]),
            f"{c['compared']:,}",
            str(c["mismatch_count"]),
        ])
    return table(
        ["Check", "Recipe", "Profiles", "Below limit: predose / postdose / terminal",
         "Substituted / left out", "Missing / excluded records", "AUClast without the leading area",
         "Values compared", "Disagreements"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def calibration_block(report):
    rows = []
    for name in ("first_dose", "control_misspecified"):
        c = next(c for c in report["checks"] if c["name"] == name)
        for r in c["calibration"]:
            lo, hi = r["simulated_median_interval"]
            rows.append([
                "truth" if name == "first_dose" else "CL × 1.6",
                LABELS[r["metric"]],
                f"{r['observed_median']:.4g}",
                f"{lo:.4g} to {hi:.4g}",
                f"{100 * r['observed_median_percentile']:.1f}",
                f"{r['outside_interval']} of {r['profiles']}",
            ])
    return table(
        ["Model", "Metric", "Observed median", "Replicates' medians, 90% interval",
         "Observed median's percentile", "Profiles outside their own 90% interval"],
        ["---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def refusals_block(report):
    rows = [[r["case"], "yes" if r["refused"] and r["phrase_found"] else "**no**",
             r["message"].replace("|", "\\|")] for r in report["refusals"]]
    return table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)


def comparison_block(root):
    path = root / "validation" / "nca_check" / "reports" / "comparison.json"
    if not path.exists():
        return "The provider comparison has not been run (`just nca-check-comparison`).\n"
    r = json.loads(path.read_text())
    out = []
    for res in r["results"]:
        rows = []
        for p in res["pairs"]:
            explained = "; ".join(f"{v} {k}" for k, v in p["explained"].items())
            rows.append([
                LABELS[p["metric"]],
                f"{p['left']} – {p['right']}",
                f"{p['compared']:,}",
                f"{p['largest_relative']:.1e}",
                str(p["beyond_tolerance"]),
                str(p["one_absent"]) + (f", and {explained}" if explained else ""),
            ])
        out.append(f"**{res['integration'].replace('_', ' ')}**: {res['datasets']} datasets, "
                   f"{res['profiles']:,} profiles\n")
        out.append(table(["Metric", "Providers", "Values compared", "Largest relative gap",
                          f"Beyond {r['tolerance']:.0e}".replace("e-0", "e-"), "On one side only"],
                         ["---", "---", "---:", "---:", "---:", "---"], rows))
    out.append(f"opnca: `{r['versions']['opnca']}`; PKNCA {r['versions']['PKNCA']}; run at {describe(r)}.\n")
    return "\n".join(part.rstrip("\n") + "\n" for part in out).replace("|\n**", "|\n\n**")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "nca_check"
    report = json.loads((layer / "reports" / "nca_check.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "checks": checks_block(report),
        "calibration": calibration_block(report),
        "refusals": refusals_block(report),
        "comparison": comparison_block(root),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "nca-check-evidence", "render_nca_check.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "nca-check-evidence")


if __name__ == "__main__":
    main()
