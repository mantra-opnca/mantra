#!/usr/bin/env python3
"""Render `validation/posterior_predictive/README.md` from `reports/evidence.json` (issue #304), and
fail where a bound the page states does not hold. `--check` writes nothing and fails when the page
is out of date.

    python3 validation/scripts/render_posterior_predictive.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "Posterior predictive checks (issue #304)"
RECIPE = "posterior-predictive"

# The bounds the page states.
NATURAL_GAP = 1e-12        # a replicate's natural values against the draw's chart coordinates mapped
PREDICTION_GAP = 1e-9      # a simulated prediction against the closed form
Z = 4.0                    # the chi-square and residual statistics, in standard errors
SHARE = 0.25               # observed percentiles outside the simulated interval: at most (check), above (control)
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2}
CONTROL = "conflict_control"


def fail(message):
    raise SystemExit(f"validation/posterior_predictive: {message}")


def gate(report):
    for name, sample in report["samples"].items():
        if not sample["qualification"]["qualified"]:
            fail(f"the {name} sample is not qualified: {sample['qualification'].get('reasons')}")
        if not sample["draws_digest_matches"]:
            fail(f"the {name} sample's draws are not the bytes its result records")
    for check in report["checks"]:
        name, o = check["name"], check["oracle"]
        if check["vpc_statistics_mismatched"]:
            fail(f"{name}: {check['vpc_statistics_mismatched']} VPC statistics differ from the oracle")
        if not o["selection_matches"]:
            fail(f"{name}: the replicates are not the draws the thinning rule selects")
        if o["largest_natural_gap"] > NATURAL_GAP:
            fail(f"{name}: natural values {o['largest_natural_gap']:.1e} from the draws")
        if o["largest_prediction_gap"] > PREDICTION_GAP:
            fail(f"{name}: predictions {o['largest_prediction_gap']:.1e} from the closed form")
        if abs(o["residual_z"]) > Z:
            fail(f"{name}: residuals at z = {o['residual_z']:.2f} from each draw's residual law")
        if check["subjects"] == "sampled":
            if o["subject_effects_mismatched"]:
                fail(f"{name}: {o['subject_effects_mismatched']} subjects not at their drawn effects")
        elif abs(o["chi_square_z"]) > Z:
            fail(f"{name}: new subjects' effects at z = {o['chi_square_z']:.2f} from each draw's Omega")
        if name == CONTROL and abs(o["chi_square_z_package_omega"]) <= Z:
            fail("the control's effects are not told apart from the package's Omega")
        share = check["outside"]["outside"] / check["outside"]["points"]
        if name == CONTROL and share <= SHARE:
            fail(f"the control is not flagged: {share:.0%} of the observed percentiles outside")
        if name != CONTROL and share > SHARE:
            fail(f"{name}: {share:.0%} of the observed percentiles outside the simulated interval")


def summary_block(report):
    p = report["population"]
    rows = []
    for name, label in (("posterior", "weakly informative (`fixtures/prior.json`)"),
                        ("conflict", "Ka lognormal at 0.3 /h, log-sd 0.05 (`fixtures/prior_conflict.json`)")):
        s = report["samples"][name]
        by = {r["name"]: r for r in s["natural"]}
        cells = [f"{by[k]['mean']:.3g} ± {by[k]['sd']:.2g}" for k in ("CL", "V", "Ka")]
        worst = max(r["r_hat"] for r in s["natural"])
        rows.append([label, f"{s['warmup']} + {s['draws']}", *cells, f"{worst:.4f}",
                     "yes" if s["qualification"]["qualified"] else "**no**"])
    lead = (f"{p['subjects']} subjects, {p['observations']} observations (50, 100 or 200 mg orally, eleven samples each), "
            f"simulated once from `{p['truth']}` (CL {TRUTH['CL']:g}, V {TRUTH['V']:g}, Ka {TRUTH['Ka']:g}; seed "
            f"{p['seed']}) with no limit of quantification. Each posterior is sampled by `metropolis-gibbs`, "
            f"{report['sampling']['chains']} chains, seed {report['sampling']['seed']}; posterior mean ± sd of the "
            "natural values:\n\n")
    return lead + table(["prior", "warm-up + kept per chain", "CL", "V", "Ka", "largest R-hat", "qualified"],
                        ["---", "---:", "---:", "---:", "---:", "---:", "---"], rows)


def share_text(o):
    return f"{o['outside']} of {o['points']}"


def width_ratio(layer):
    """The sampled-subjects intervals' width over the new-subject check's, the median over every bin
    and percentile."""
    widths = {}
    for name in ("new_subjects", "sampled_subjects"):
        summary = json.loads((layer / "reports/summaries" / f"{name}.json").read_text())
        widths[name] = [q["upper"] - q["lower"] for b in summary["strata"][0]["bins"] for q in b["simulated"]]
    ratios = sorted(s / n for s, n in zip(widths["sampled_subjects"], widths["new_subjects"]))
    return ratios[len(ratios) // 2], ratios[0], ratios[-1]


def checks_block(report, layer):
    rows = []
    for c in report["checks"]:
        by = {b["probability"]: b for b in c["outside"]["by_percentile"]}
        rows.append([f"`{c['name']}`", c["what"], f"{c['oracle']['replicates']} (one in {c['thin']})",
                     share_text(c["outside"]),
                     " / ".join(f"{by[p]['outside']}" for p in (0.05, 0.5, 0.95)),
                     f"{c['vpc_statistics_compared']}", f"{c['vpc_statistics_mismatched']}", c["bundle_status"]])
    return table(["check", "simulation", "replicates (draws)", "observed percentiles outside the 90% interval",
                  "of which 5th / 50th / 95th", "VPC statistics compared", "differing from the oracle",
                  "simulation bundle"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---"], rows) + (
        "\n\nThe sampled-subjects check's 90%% intervals are %.2f times as wide as the new-subject check's "
        "(the median over every bin and percentile; %.2f to %.2f)." % width_ratio(layer))


def bins_block(layer):
    """Coverage by time bin: each observed percentile against its simulated 90% interval, for the
    new-subject check and the control."""
    out = []
    for name, label in (("new_subjects", "New subjects"), ("conflict_control", "Control")):
        summary = json.loads((layer / "reports/summaries" / f"{name}.json").read_text())
        rows = []
        for b in summary["strata"][0]["bins"]:
            cells = []
            for o, q in zip(b["observed"], b["simulated"]):
                inside = q["lower"] <= o["value"] <= q["upper"]
                text = f"{o['value']:.3g} in [{q['lower']:.3g}, {q['upper']:.3g}]"
                cells.append(text if inside else f"**{o['value']:.3g} outside [{q['lower']:.3g}, {q['upper']:.3g}]**")
            rows.append([f"{b['x']:g}", str(b["records"]), *cells])
        out.append(f"**{label}** (`{name}`), observed percentile in its simulated 90% interval, mg/L\n\n" + table(
            ["time (h)", "records", "5th", "50th", "95th"], ["---:", "---:", "---", "---", "---"], rows))
    return "\n\n".join(out)


def oracle_block(report):
    rows = []
    for c in report["checks"]:
        o = c["oracle"]
        if c["subjects"] == "sampled":
            effects = f"{o['subject_effects_mismatched']} of {o['subject_effects_compared']} differ from the draw's"
        else:
            effects = (f"{o['chi_square_mean']:.4f} (z {o['chi_square_z']:+.2f}); the package's Omega instead: "
                       f"z {o['chi_square_z_package_omega']:+.1f}")
        rows.append([f"`{c['name']}`", "yes" if o["selection_matches"] else "**no**",
                     f"{o['largest_natural_gap']:.1e}", f"{o['largest_prediction_gap']:.1e}", f"{o['records']}",
                     effects, f"{o['residual_mean_square']:.4f} (z {o['residual_z']:+.2f})"])
    return table(["check", "replicates are the selected draws", "largest natural-value gap",
                  "largest prediction gap", "records", "subjects' effects", "residual mean square"],
                 ["---", "---", "---:", "---:", "---:", "---", "---:"], rows)


def figures_block(report):
    titles = {"new_subjects": "New subjects", "sampled_subjects": "Sampled subjects (in-sample)",
              "conflict_control": "Control: a prior in conflict with the data on Ka"}
    return "\n\n".join(f"**{titles[c['name']]}**\n\n![{titles[c['name']]}](assets/{c['name']}.png)"
                       for c in report["checks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/posterior_predictive"
    report = json.loads((layer / "reports/evidence.json").read_text())
    gate(report)
    blocks = {
        "summary": summary_block(report),
        "checks": checks_block(report, layer),
        "bins": bins_block(layer),
        "oracle": oracle_block(report),
        "figures": figures_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_posterior_predictive.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE)


if __name__ == "__main__":
    main()
