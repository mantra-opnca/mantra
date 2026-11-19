#!/usr/bin/env python3
"""Render `validation/posterior_stan/README.md` from its report (issue #304), and fail where a
preregistered criterion does not hold. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_posterior_stan.py [ROOT] [--check]
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "MANTRA's posterior samplers against Stan (issue #304)"
RECIPE = "posterior-stan"
PRIMARY = ["mantra_nuts", "mantra_metropolis_gibbs"]
NUTS_PAIRS = [("mantra_nuts", "stan_nuts"), ("mantra_nuts_095", "stan_nuts_095")]
P_BEYOND_2 = math.erfc(2 / math.sqrt(2))  # two-sided, for a standard normal


def fail(message):
    raise SystemExit(f"validation/posterior_stan: {message}")


def short(quantity):
    return quantity.replace("omega_log_cholesky", "omega")


def gate(report):
    for d in report["datasets"]:
        for name, arm in d["arms"].items():
            if "failed" in arm:
                fail(f"dataset {d['replicate']}: {name} failed: {arm['failed']}")
    tolerance = report["density"]["tolerance"]
    for name, points in report["density"]["points"].items():
        worst = max(abs(p["relative_deviation"]) for p in points)
        if worst > tolerance:
            fail(f"{name}: Stan's log density and MANTRA's potential differ by {worst:.1e} beyond the constant")
    bound = report["criterion"]["z_bound"]
    for d in report["datasets"]:
        for name in PRIMARY:
            for stat, zs in d["z"][name].items():
                for quantity, z in zip(report["quantities"], zs):
                    if abs(z) > bound:
                        fail(f"dataset {d['replicate']}: {name}'s posterior {stat} of {quantity} is {z:.2f} MCSEs "
                             f"from Stan's, beyond {bound:.2f}")


def every_z(report, name):
    return [z for d in report["datasets"] for zs in d["z"][name].values() for z in zs]


def divergent(arm):
    """MANTRA counts a failed gradient apart from a divergence; Stan counts both as divergent."""
    return arm["divergences"] + arm.get("failed_transitions", 0)


def setup_block(report):
    arms = []
    for name, arm in report["arms"].items():
        what = f"`{arm['sampler']}`" if arm["side"] == "mantra" else "CmdStan NUTS (`diag_e`)"
        delta = f", target acceptance {arm['target_acceptance']:g}" if arm["target_acceptance"] else ""
        arms.append(f"{report['labels'][name]}: {what}, {arm['chains']} chains of {arm['warmup']} warm-up and "
                    f"{arm['draws']} kept transitions{delta}")
    v = report["versions"]
    return (f"One-compartment IV bolus (`{report['model']}`), {report['subjects']} subjects, the calibration study's "
            f"replicates {report['replicates'][0]} to {report['replicates'][-1]} ({len(report['replicates'])} datasets) under "
            f"its prior; Stan's model `{report['stan_model']}`. Arms: " + "; ".join(arms) +
            f". CmdStan {v['cmdstan']}, cmdstanpy {v['cmdstanpy']}, NumPy {v['numpy']}, SciPy {v['scipy']}.")


def density_block(report):
    d = report["density"]
    rows = []
    for name, points in d["points"].items():
        worst = max(abs(p["relative_deviation"]) for p in points)
        rows.append([report["labels"][name], str(len(points)), str(len({p["replicate"] for p in points})),
                     f"{d['constant']:.10f}", f"{worst:.1e}", f"{d['tolerance']:.0e}"])
    return table(["sampler whose draws are evaluated", "draws", "datasets", "constant",
                  "largest deviation from it, relative", "tolerance"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def agreement_block(report):
    names = report["quantities"]
    rows = []
    for k, quantity in enumerate(names):
        cells = [f"`{short(quantity)}`"]
        for name in PRIMARY:
            for stat in ("mean", "sd"):
                cells.append(f"{max(abs(d['z'][name][stat][k]) for d in report['datasets']):.2f}")
        rows.append(cells)
    head = ["quantity"] + [f"{report['labels'][n]}: largest absolute z of the {s}" for n in PRIMARY
                           for s in ("mean", "SD")]
    lead = []
    for name in PRIMARY:
        zs = every_z(report, name)
        beyond = sum(1 for z in zs if abs(z) > 2)
        # The chance of at least this many beyond 2 if the comparisons were independent normals.
        tail = sum(math.comb(len(zs), k) * P_BEYOND_2 ** k * (1 - P_BEYOND_2) ** (len(zs) - k)
                   for k in range(beyond, len(zs) + 1))
        lead.append(f"{report['labels'][name]}: {len(zs)} comparisons, root mean square z "
                    f"{statistics.fmean(z * z for z in zs) ** 0.5:.2f}, {beyond} beyond |z| = 2 "
                    f"({len(zs) * P_BEYOND_2:.1f} expected if both sides sample the one posterior; at least "
                    f"{beyond} has binomial probability {tail:.2f}, the comparisons taken as independent, "
                    "which the quantities of one dataset are not)")
    c = report["criterion"]
    return (f"Each cell: the largest, over the {len(report['datasets'])} datasets, of the difference from Stan "
            f"in combined Monte Carlo standard errors. The bound is {c['z_bound']:.2f}, a family-wise "
            f"{c['family_alpha']:g} over {c['comparisons']} comparisons.\n\n" + "\n".join(f"- {line}" for line in lead) +
            "\n\n" + table(head, ["---"] + ["---:"] * (len(head) - 1), rows))


def behaviour_rows(report):
    rows = []
    for name in report["arms"]:
        arms = [d["arms"][name] for d in report["datasets"]]
        nuts = report["arms"][name]["sampler"] == "nuts"
        kept = report["arms"][name]["draws"] * report["arms"][name]["chains"]
        unqualified = sum(1 for a in arms if a.get("qualified") is False)
        rows.append([
            report["labels"][name],
            f"{sum(1 for a in arms if a['divergences'])} ({sum(a['divergences'] for a in arms)})",
            str(sum(a.get("failed_transitions", 0) for a in arms)) if report["arms"][name]["side"] == "mantra" else "-",
            f"{statistics.median(statistics.fmean(a['step_size']) for a in arms):.4f}" if nuts else "-",
            f"{statistics.median(a['mean_depth'] for a in arms):.2f}" if nuts else "-",
            str(sum(a["max_depth_hits"] for a in arms)) if nuts else "-",
            f"{statistics.median(a['gradients'] / kept for a in arms):.0f}" if nuts else "-",
            f"{statistics.median(1000 * min(a['summary']['ess']) / a['gradients'] for a in arms):.2f}" if nuts else "-",
            f"{statistics.median(min(a['summary']['ess']) / a['seconds'] for a in arms):.0f}",
            f"{statistics.median(a['seconds'] for a in arms):.1f}",
            str(unqualified) if report["arms"][name]["side"] == "mantra" else "-",
        ])
    return rows


def behaviour_block(report):
    return table(["arm", "datasets with a divergence after warm-up (divergences)", "failed gradients after warm-up",
                  "median step size", "median mean tree depth", "transitions at the largest depth",
                  "median gradients per kept draw", "median smallest ESS per 1000 gradients",
                  "median smallest ESS per second", "median seconds", "unqualified samples"],
                 ["---"] + ["---:"] * 10, behaviour_rows(report))


def divergences_block(report):
    rows = []
    for d in report["datasets"]:
        a = d["arms"]
        rows.append([str(d["replicate"]),
                     *[f"{divergent(a[m])} / {divergent(a[s])}" for m, s in NUTS_PAIRS],
                     *[f"{statistics.fmean(a[m]['step_size']):.4f} / {statistics.fmean(a[s]['step_size']):.4f}"
                       for m, s in NUTS_PAIRS],
                     f"{a['mantra_nuts']['max_depth_hits']} / {a['stan_nuts']['max_depth_hits']}"])
    return table(["dataset", "divergent at 0.8: MANTRA / Stan", "divergent at 0.95: MANTRA / Stan",
                  "step size at 0.8: MANTRA / Stan", "step size at 0.95: MANTRA / Stan",
                  "transitions at the largest depth at 0.8: MANTRA / Stan"],
                 ["---:"] * 6, rows)


def reading_block(report):
    labels = report["labels"]
    out = []
    worst = max(abs(p["relative_deviation"]) for ps in report["density"]["points"].values() for p in ps)
    out.append(f"- The density: at every draw evaluated, Stan's log density and MANTRA's potential add to the "
               f"constant within {worst:.0e} of the log density, for both MANTRA targets, so the two programs "
               "sample one posterior.")
    bound = report["criterion"]["z_bound"]
    largest = max(abs(z) for n in PRIMARY for z in every_z(report, n))
    out.append(f"- The posterior: every mean and standard deviation of both MANTRA samplers is within "
               f"{largest:.2f} combined MCSEs of Stan's (bound {bound:.2f}).")
    for mine, theirs in NUTS_PAIRS:
        delta = report["arms"][mine]["target_acceptance"]
        m = [d["replicate"] for d in report["datasets"] if divergent(d["arms"][mine])]
        s = [d["replicate"] for d in report["datasets"] if divergent(d["arms"][theirs])]
        both = sorted(set(m) & set(s))
        out.append(f"- Divergent transitions at target acceptance {delta:g}: MANTRA on {len(m)} of "
                   f"{len(report['datasets'])} datasets, Stan on {len(s)}, both on {len(both)}"
                   + (f" ({', '.join(map(str, both))})." if both else "."))
    ratio = statistics.median(
        (d["arms"]["mantra_nuts"]["seconds"] / d["arms"]["mantra_nuts"]["gradients"])
        / (d["arms"]["stan_nuts"]["seconds"] / d["arms"]["stan_nuts"]["gradients"]) for d in report["datasets"])
    steps = statistics.median(statistics.fmean(d["arms"]["mantra_nuts"]["step_size"])
                              / statistics.fmean(d["arms"]["stan_nuts"]["step_size"]) for d in report["datasets"])
    out.append(f"- Step size after warm-up, MANTRA over Stan, median over datasets: {steps:.2f}. Wall time per "
               f"gradient, {labels['mantra_nuts']} over {labels['stan_nuts']}, median: {ratio:.1f} (issue #341).")
    return "\n".join(out)


def provenance(report):
    return f"Run at `{(report.get('head') or 'unknown')[:8]}`" + (
        " on a modified tree." if report.get("working_tree_dirty") else ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/posterior_stan"
    report = json.loads((layer / "reports" / "stan.json").read_text())
    gate(report)
    blocks = {"provenance": provenance(report), "setup": setup_block(report), "density": density_block(report),
              "agreement": agreement_block(report), "behaviour": behaviour_block(report),
              "divergences": divergences_block(report), "reading": reading_block(report)}
    if args.check:
        evidence_tier.check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_posterior_stan.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE))


if __name__ == "__main__":
    main()
