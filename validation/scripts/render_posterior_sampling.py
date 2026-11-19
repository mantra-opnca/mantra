#!/usr/bin/env python3
"""Render `validation/posterior_sampling/README.md` (full) or `README.smoke.md` (smoke) from the
layer's reports (issue #304), and fail when a bound the page states no longer holds. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_posterior_sampling.py [ROOT] --mode smoke|full [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "Posterior samplers: NUTS and Metropolis-within-Gibbs (issue #304)"
FULL_RECIPE = "posterior-sampling"

# The bounds the page states.
Z = 4.0                                    # a mean or sd from a reference, in combined Monte Carlo errors
R_HAT = {"full": 1.01, "smoke": 1.02}      # rank-normalized split R-hat on the exact case
DEFECT_Z = 4.0                             # the record before the fix must sit beyond this many errors

SAMPLERS = [("nuts", "NUTS"), ("metropolis_gibbs", "Metropolis-within-Gibbs"),
            ("numpy_gibbs", "NumPy conjugate Gibbs")]


def fail(message):
    raise SystemExit(f"validation/posterior_sampling: {message}")


def short(name):
    return name.replace("omega_log_cholesky", "omega")


def z(value, reference, key):
    error = "mcse_mean" if key == "mean" else "mcse_sd"
    return (value[key] - reference[key]) / (value[error] ** 2 + reference[error] ** 2) ** 0.5


def figure(stem, alt, mode):
    return f"![{alt}](assets/{evidence_tier.asset_name(stem, 'png', mode)})"


def merged(evidence, numpy):
    rows = evidence["exact_marginal"]["coordinates"]
    for row, other in zip(rows, numpy["coordinates"]):
        if row["coordinate"] != other["coordinate"]:
            fail(f"the NumPy report's coordinates differ: {other['coordinate']} against {row['coordinate']}")
        row["numpy_gibbs"] = other
    return rows


def setup(evidence, numpy, mode):
    case = evidence["exact_marginal"]
    s = case["schedules"]
    lines = [
        f"{case['case']}; seed {s['seed']}, {s['chains']} chains per sampler.",
        "",
        table(["sampler", "state", "warm-up per chain", "kept per chain"], ["---", "---", "---:", "---:"], [
            ["NUTS", "non-centred, `w` with `eta = B(c) w`", str(s["nuts"]["warmup"]), str(s["nuts"]["draws"])],
            ["Metropolis-within-Gibbs", "centred, `eta`", str(s["metropolis_gibbs"]["warmup"]),
             str(s["metropolis_gibbs"]["draws"])],
            ["random-walk Metropolis on the exact marginal (reference, Rust test support)", "population only",
             f"{s['marginal_random_walk']['kept_from']}", str(s["marginal_random_walk"]["iterations"] - s["marginal_random_walk"]["kept_from"])],
            [f"NumPy conjugate Gibbs (reference, NumPy {numpy['versions']['numpy']}, SciPy {numpy['versions']['scipy']})",
             "centred", str(numpy["burn_in"]), str(numpy["kept"])],
        ]),
        "",
        figure("densities", "Marginal densities", mode),
    ]
    return "\n".join(lines)


def agreement(rows, mode):
    """Means and sds against the random walk on the exact marginal; MANTRA's also against NumPy."""
    blocks = []
    for key, title in [("mean", "Posterior mean"), ("sd", "Posterior sd")]:
        error = "mcse_mean" if key == "mean" else "mcse_sd"
        body = []
        for row in rows:
            reference = row["marginal_random_walk"]
            cells = [f"`{short(row['coordinate'])}`", f"{reference[key]:.5f} ± {reference[error]:.5f}"]
            for sampler, name in SAMPLERS:
                value = z(row[sampler], reference, key)
                if abs(value) > Z:
                    fail(f"{name}, {row['coordinate']}: {key} {value:+.2f} errors from the reference")
                cells.append(f"{row[sampler][key]:.5f} ({value:+.2f})")
            for sampler, name in SAMPLERS[:2]:
                value = z(row[sampler], row["numpy_gibbs"], key)
                if abs(value) > Z:
                    fail(f"{name}, {row['coordinate']}: {key} {value:+.2f} errors from the NumPy sampler")
                cells.append(f"{value:+.2f}")
            body.append(cells)
        blocks.append(f"**{title}** (in parentheses, the difference from the reference in combined Monte Carlo "
                      f"errors; bound ±{Z:g})\n\n" + table(
                          ["coordinate", "exact-marginal random walk ± MCSE", "NUTS", "Metropolis-within-Gibbs",
                           "NumPy conjugate Gibbs", "NUTS against NumPy", "Metropolis-within-Gibbs against NumPy"],
                          ["---", "---:", "---:", "---:", "---:", "---:", "---:"], body))
    return "\n\n".join(blocks) + "\n\n" + figure("agreement", "Agreement in Monte Carlo errors", mode)


def diagnostics(evidence, rows, mode):
    case = evidence["exact_marginal"]
    bound = R_HAT[mode]
    body = []
    for sampler, name in SAMPLERS[:2]:
        worst = max(row[sampler]["r_hat"] for row in rows)
        if worst >= bound:
            fail(f"{name}: R-hat {worst:.4f} at or above {bound}")
        bulk = min(row[sampler]["ess_bulk"] for row in rows)
        tail = min(row[sampler]["ess_tail"] for row in rows)
        chains = case[sampler]["chains"]
        if sampler == "nuts":
            divergences = sum(c["divergences"] for c in chains)
            failures = sum(c["failed_transitions"] for c in chains)
            if divergences or failures:
                fail(f"NUTS: {divergences} divergences and {failures} failed transitions after warm-up")
            detail = (f"step sizes {min(c['step_size'] for c in chains):.3f} to {max(c['step_size'] for c in chains):.3f}, "
                      f"mean depth {sum(c['mean_depth'] for c in chains) / len(chains):.2f}, "
                      f"E-BFMI {min(c['e_bfmi'] for c in chains):.2f} or more, "
                      f"{sum(c['warmup_divergences'] for c in chains)} divergences in warm-up")
        else:
            divergences = "-"
            failures = sum(c["failed_proposals"] for c in chains)
            if failures:
                fail(f"Metropolis-within-Gibbs: {failures} failed proposals")
            exact = sum(c["omega_exact_draws"] for c in chains)
            walked = sorted({w["coordinate"] for c in chains for w in c["walk_scales"]})
            detail = (f"{exact} exact inverse-Wishart draws, mean step accepted "
                      f"{sum(c['mean']['accepted'] for c in chains)} of {sum(c['mean']['proposed'] for c in chains)}, "
                      f"random walk on {', '.join(f'`{w}`' for w in walked) or 'nothing'}")
        body.append([name, f"{worst:.4f}", f"{bulk:.0f}", f"{tail:.0f}", str(divergences), str(failures), detail])
    return (f"Rank-normalized split R-hat below {bound} on every coordinate, no divergence and no failure after warm-up:\n\n"
            + table(["sampler", "largest R-hat", "smallest bulk ESS", "smallest tail ESS", "divergences",
                     "failures", "what each chain did"], ["---", "---:", "---:", "---:", "---:", "---:", "---"], body))


def defect(rows, record, schedule, mode):
    label = "omega_log_cholesky_1_0"
    row = next(r for r in rows if r["coordinate"] == label)
    before = next(r for r in record["coordinates"] if r["coordinate"] == label)
    reference = row["marginal_random_walk"]
    before_z = (before["mean"] - reference["mean"]) / (before["mcse_mean"] ** 2 + reference["mcse_mean"] ** 2) ** 0.5
    if abs(before_z) <= DEFECT_Z:
        fail(f"the record before the fix is only {before_z:+.2f} errors from the reference")
    now_z = z(row["nuts"], reference, "mean")
    r = record["run"]
    body = [
        [f"NUTS at `{record['head']}` (record)", f"{r['warmup']} + {r['draws']}", f"{before['mean']:+.5f} ± {before['mcse_mean']:.5f}",
         f"{before_z:+.1f}"],
        ["NUTS now, this page's run", f"{schedule['warmup']} + {schedule['draws']}",
         f"{row['nuts']['mean']:+.5f} ± {row['nuts']['mcse_mean']:.5f}", f"{now_z:+.1f}"],
        ["exact-marginal random walk", "", f"{reference['mean']:+.5f} ± {reference['mcse_mean']:.5f}", ""],
    ]
    return (table(["run", "per chain", f"mean of `{label}` ± MCSE", "from the reference (errors)"],
                  ["---", "---:", "---:", "---:"], body)
            + "\n\n" + figure("nuts_defect", "The NUTS defect", mode))


def efficiency(evidence, mode):
    cases = [("linear-Gaussian", evidence["exact_marginal"])]
    if "oral" in evidence:
        cases.append(("one-compartment oral", evidence["oral"]))
    body = []
    for title, case in cases:
        for sampler, name in SAMPLERS[:2]:
            rows = case["coordinates"]
            cost = case[sampler]["cost"]
            bulk = sorted(row[sampler]["ess_bulk"] for row in rows)
            cells = [title, name, f"{rows[0][sampler]['draws']}", f"{cost['subject_passes']:,} ({cost['kind']})",
                     f"{bulk[0]:.0f}", f"{bulk[len(bulk) // 2]:.0f}",
                     f"{1000 * bulk[0] / cost['subject_passes']:.3f}"]
            if mode == "full":
                seconds = case[sampler]["wall_seconds"]
                cells += [f"{seconds:.0f}", f"{bulk[0] / seconds:.1f}"]
            body.append(cells)
    head = ["case", "sampler", "kept draws", "subject passes after warm-up", "smallest bulk ESS", "median bulk ESS",
            "smallest ESS per 1000 passes"]
    align = ["---", "---", "---:", "---:", "---:", "---:", "---:"]
    if mode == "full":
        head += ["wall seconds (warm-up included)", "smallest ESS per second"]
        align += ["---:", "---:"]
    return table(head, align, body) + "\n\n" + figure("efficiency", "Effective draws per subject pass", mode)


def oral(evidence, mode):
    if "oral" not in evidence:
        return "Full tier only: `just on-demand posterior-sampling`."
    case = evidence["oral"]
    rows = case["coordinates"]
    gibbs_worst = max(row["metropolis_gibbs"]["r_hat"] for row in rows)
    if gibbs_worst >= R_HAT["full"]:
        fail(f"oral: Metropolis-within-Gibbs R-hat {gibbs_worst:.4f}")
    chains = case["nuts"]["chains"]
    divergences = sum(c["divergences"] for c in chains)
    nuts_worst = max(row["nuts"]["r_hat"] for row in rows)
    qualified = divergences == 0 and nuts_worst < R_HAT["full"]
    s = case["schedules"]
    lead = (f"{case['case']}; NUTS {s['nuts']['warmup']} + {s['nuts']['draws']} and Metropolis-within-Gibbs "
            f"{s['metropolis_gibbs']['warmup']} + {s['metropolis_gibbs']['draws']} per chain, {s['chains']} chains each. "
            f"Metropolis-within-Gibbs: largest R-hat {gibbs_worst:.4f}. NUTS: largest R-hat {nuts_worst:.3f}, "
            f"{divergences} divergences after warm-up, so this run is "
            + ("qualified." if qualified else "**not qualified** (a divergence or R-hat at or above 1.01), and its "
               "column is shown as what it gave, not as an estimate."))
    body = []
    for row in rows:
        n, g = row["nuts"], row["metropolis_gibbs"]
        body.append([f"`{short(row['coordinate'])}`", f"{g['mean']:.4f} ± {g['mcse_mean']:.4f}", f"{g['sd']:.4f}",
                     f"{g['ess_bulk']:.0f}", f"{n['mean']:.4f} ± {n['mcse_mean']:.4f}", f"{n['sd']:.4f}",
                     f"{n['ess_bulk']:.0f}", f"{n['r_hat']:.3f}", f"{z(n, g, 'mean'):+.1f}"])
    per_chain = table(["NUTS chain", "step size", "divergences", "mean accept", "mean depth", "E-BFMI"],
                      ["---:", "---:", "---:", "---:", "---:", "---:"],
                      [[str(c["chain"]), f"{c['step_size']:.4f}", str(c["divergences"]), f"{c['mean_accept_stat']:.3f}",
                        f"{c['mean_depth']:.2f}", f"{c['e_bfmi']:.2f}"] for c in chains])
    return (lead + "\n\n" + table(
        ["coordinate", "MwG mean ± MCSE", "MwG sd", "MwG bulk ESS", "NUTS mean ± MCSE", "NUTS sd", "NUTS bulk ESS",
         "NUTS R-hat", "NUTS from MwG (errors)"], ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        body) + "\n\n" + per_chain + "\n\n" + figure("oral", "Oral fixture marginals", mode))


def provenance(evidence):
    if "head" not in evidence:
        return "Every-commit slice, rerun by `just validation`."
    return f"Run at `{(evidence['head'] or 'unknown')[:8]}`" + (" on a modified tree." if evidence.get("working_tree_dirty") else ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/posterior_sampling"
    evidence = json.loads(evidence_tier.report_path(layer / "reports", "evidence", args.mode).read_text())
    numpy = json.loads(evidence_tier.report_path(layer / "reports", "numpy_gibbs", args.mode).read_text())
    record = json.loads((layer / "fixtures/nuts_defect_68371ab4.json").read_text())
    rows = merged(evidence, numpy)
    blocks = {
        "provenance": provenance(evidence),
        "exact_setup": setup(evidence, numpy, args.mode),
        "exact_agreement": agreement(rows, args.mode),
        "exact_diagnostics": diagnostics(evidence, rows, args.mode),
        "defect": defect(rows, record, evidence["exact_marginal"]["schedules"]["nuts"], args.mode),
        "efficiency": efficiency(evidence, args.mode),
        "oral": oral(evidence, args.mode),
    }
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_posterior_sampling.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
