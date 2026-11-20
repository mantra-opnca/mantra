#!/usr/bin/env python3
"""Render `validation/posterior_sbc/README.md` (full) or `README.smoke.md` (smoke) from the
layer's report (issue #304), and fail where a preregistered criterion does not hold. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_posterior_sbc.py [ROOT] --mode smoke|full [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "Simulation-based calibration of the posterior samplers (issue #304)"
FULL_RECIPE = "posterior-sbc"
LIKELIHOOD_GAP = 1e-9
LABELS = {"metropolis_gibbs": "Metropolis-within-Gibbs", "nuts": "NUTS",
          "control": "control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri`"}


def fail(message):
    raise SystemExit(f"validation/posterior_sbc: {message}")


def gate(report, mode):
    for name, arm in report["arms"].items():
        if arm["failed"]:
            fail(f"{name}: {len(arm['failed'])} fits failed: {arm['failed'][:2]}")
        if arm["largest_likelihood_gap"] > LIKELIHOOD_GAP:
            fail(f"{name}: the oracle's log-likelihood is {arm['largest_likelihood_gap']:.1e} from the sampler's")
        failing = [q for q, u in arm["uniformity"].items() if not u["passes"]]
        if name != "control" and failing:
            fail(f"{name}: ranks not uniform for {failing}")
        if name == "control" and mode == "full" and not failing:
            fail("the control passes every quantity: calibration cannot tell the convention mistake")


def short(quantity):
    return quantity.replace("omega_log_cholesky", "omega")


def setup_block(report, mode):
    s = report["schedule"]
    counts = ", ".join(f"{LABELS[a].split(':')[0]} {n}" for a, n in report["replicates"].items())
    schedules = "; ".join(f"`{k}` {v['warmup']} warm-up and {v['draws']} kept transitions, every {v['thin']}th"
                          for k, v in s["by_sampler"].items())
    return (f"One-compartment IV bolus (`{report['model']}`), {report['subjects']} subjects sampled at "
            f"{', '.join(f'{t:g}' for t in report['times'])} h. Per replicate, {s['chains']} chains started at prior "
            f"draws: {schedules} kept draw of each chain; the first {s['kept']} of those ranked against the truth. "
            f"Replicates: {counts}. NumPy {report['versions']['numpy']}, SciPy {report['versions']['scipy']}.")


def arms_block(report):
    rows = []
    for name, arm in report["arms"].items():
        ess = sorted(x for x in arm["smallest_bulk_ess"] if x is not None)
        rows.append([LABELS[name], str(arm["replicates"]), str(arm["ranked"]), str(len(arm["failed"])),
                     str(arm["unqualified"]),
                     f"{arm['replicates_with_divergences']} ({arm['divergences']})",
                     str(arm["failed_transitions"] + arm["failed_proposals"]),
                     f"{ess[0]:.0f} / {ess[len(ess) // 2]:.0f}" if ess else "-",
                     f"{arm['largest_likelihood_gap']:.1e}"])
    return table(["arm", "replicates", "ranked", "fits failed", "unqualified (kept)",
                  "replicates with a divergence after warm-up (divergences)",
                  "failed gradients or proposals after warm-up, all replicates", "smallest bulk ESS: least / median",
                  "log-likelihood against the oracle"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def uniformity_block(report):
    arms = list(report["arms"])
    rows = []
    for quantity in report["quantities"]:
        cells = []
        for name in arms:
            u = report["arms"][name]["uniformity"][quantity]
            mark = "" if u["passes"] else " **fails**"
            cells.append(f"{u['smallest_tail']:.3g}{mark} (chi-square p {u['chi_square_p']:.2g})")
        rows.append([f"`{short(quantity)}`", *cells])
    gammas = ", ".join(f"{g:.2e} at {n} replicates" for n, g in report["criterion"]["gamma"].items())
    lead = (f"Each cell: the smallest two-sided binomial tail probability of the rank ECDF over the "
            f"evaluation points (Säilynoja et al. 2022). A quantity fails below the simultaneous level gamma "
            f"for a family-wise {report['criterion']['family_alpha']:g} over the "
            f"{len(report['quantities'])} quantities ({gammas}); the chi-square over twenty bins is reported "
            "beside it, not used.\n\n")
    return lead + table(["quantity", *[LABELS[a] for a in arms]], ["---", *["---:"] * len(arms)], rows)


REASON_CLASSES = (
    ("proposals after warm-up were rejected because the posterior could not be evaluated",
     "a proposal after warm-up whose posterior could not be evaluated"),
    ("divergent transitions after warm-up", "divergent transitions after warm-up"),
    ("R-hat of", "an R-hat"),
    ("bulk ESS of", "a bulk ESS"),
    ("tail ESS of", "a tail ESS"),
)


def reason_classes(arm):
    """The kinds of reason among an arm's unqualified samples, in a fixed order."""
    found = []
    for needle, label in REASON_CLASSES:
        if any(needle in reason for reason in arm["unqualified_reasons"]):
            found.append(label)
    known = [n for n, _ in REASON_CLASSES]
    stray = [r for r in arm["unqualified_reasons"] if not any(n in r for n in known)]
    if stray:
        fail(f"an unqualified reason of no known kind: {stray[0]}")
    return found


def reading_block(report):
    """What the full run shows, read from the report so a rerun cannot leave it stale."""
    samplers = [a for a in report["arms"] if a != "control"]
    passing = [LABELS[a] for a in samplers if all(u["passes"] for u in report["arms"][a]["uniformity"].values())]
    control = report["arms"]["control"]
    failing = [f"`{short(q)}`" for q, u in control["uniformity"].items() if not u["passes"]]
    out = [f"- Calibrated: {' and '.join(passing)} pass all {len(report['quantities'])} quantities. The control "
           f"fails {len(failing)} ({', '.join(failing)}): reading the inverse-Wishart the other way changes the "
           "prior on Omega, and the test sees it."]
    # A variance is exp(2c) of its log-Cholesky diagonal, a monotone map, so the two rank alike.
    for arm in report["arms"].values():
        if [r[3] for r in arm["ranks"]] != [r[6] for r in arm["ranks"]]:
            fail("omega_0_0 and omega_variance[ETA_CL] rank differently")
    out.append("- `omega_0_0` and `omega_variance[ETA_CL]` have the same ranks in every replicate: the variance is "
               "`exp(2 c)` of that coordinate, a monotone map. Both were preregistered and both are kept.")
    for name in report["arms"]:
        arm = report["arms"][name]
        if arm["unqualified"]:
            out.append(f"- {LABELS[name]}: {arm['unqualified']} of {arm['ranked']} samples unqualified, their ranks "
                       f"kept. Kinds of reason: {'; '.join(reason_classes(arm))}.")
    unevaluated = [r for arm in report["arms"].values() for r in arm["unqualified_reasons"]
                   if REASON_CLASSES[0][0] in r]
    if not unevaluated:
        return "\n".join(out)
    if not all("zero_residual_variance" in r for r in unevaluated):
        fail("a proposal could not be evaluated for a reason other than zero residual variance")
    out.append("- A proposal whose posterior could not be evaluated is, in every reason recorded, one where a "
               "subject's predicted concentration far in the tail is so small that its proportional residual "
               "variance underflows to zero, which the zero-variance rule (issue #312) refuses. The "
               "proposal is rejected, as a Metropolis step must reject a density of zero. Gate GB decided "
               "that such a point is a density of zero, not a failure (`docs/posterior-sampling.md`, \"The "
               "result\"). This run predates that decision, so these samples are unqualified here. The "
               "rejection was already the step the chain took, so after the decision the "
               "Metropolis-within-Gibbs draws and ranks are the same, and only the qualification changes.")
    return "\n".join(out)


def figures_block(report, mode):
    out = ["![ECDF differences](assets/" + evidence_tier.asset_name("ecdf", "png", mode) + ")",
           "![Rank histograms](assets/" + evidence_tier.asset_name("ranks", "png", mode) + ")"]
    if "control" in report["arms"]:
        out.insert(1, "![The control](assets/" + evidence_tier.asset_name("ecdf_control", "png", mode) + ")")
    return "\n\n".join(out)


def provenance(report):
    if "head" not in report:
        return "Every-commit slice, rerun by `just validation`."
    return f"Run at `{(report['head'] or 'unknown')[:8]}`" + (" on a modified tree." if report.get("working_tree_dirty") else ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/posterior_sbc"
    report = json.loads(evidence_tier.report_path(layer / "reports", "sbc", args.mode).read_text())
    gate(report, args.mode)
    blocks = {
        "provenance": provenance(report),
        "setup": setup_block(report, args.mode),
        "arms": arms_block(report),
        "uniformity": uniformity_block(report),
        "figures": figures_block(report, args.mode),
    }
    if args.mode == "full":
        blocks["reading"] = reading_block(report)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_posterior_sbc.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
