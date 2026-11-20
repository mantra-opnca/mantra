#!/usr/bin/env python3
"""Render `validation/nonparametric/README.md` from `reports/evidence.json` (issue #304), and fail
where a bound the page states does not hold. `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_nonparametric.py [ROOT] [--check]
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "NPAG: nonparametric maximum likelihood (issue #304)"
RECIPE = "nonparametric"

# The bounds the page states.
LIKELIHOOD_GAP = 1e-9      # MANTRA's log-likelihood against the oracle's at the same support, relative
DENSITY_GAP = 1e-8         # each subject's log density, absolute
FINE_GRID_SLACK = 1e-3     # MANTRA's log-likelihood at least the fine grid's, less this
CERTIFICATE = 1e-3         # D of MANTRA's solution at every fine-grid point at most this
MASS = 0.15                # the mass near an atom against the atom's weight
LOCATION = 0.15            # the mass's centre against the atom, each coordinate
SIGMA = 0.03               # the residual scale against the truth's
# Pmetrics's objective is computed at its interior point's weights before they are normalized
# (pmcore 0.28.0, `ipm::burke`), and their sum is one only to its tolerance, 1e-8; at the normalized
# weights it writes, the log-likelihood can differ by up to N times that.
PMETRICS_SIMPLEX = 1e-8


def fail(message):
    raise SystemExit(f"validation/nonparametric: {message}")


def relative(a, b):
    return abs(a - b) / max(1.0, abs(b))


def gate(report):
    a = report["fixed_grid"]
    if relative(a["log_likelihood"], a["oracle_log_likelihood"]) > LIKELIHOOD_GAP:
        fail("the fixed grid's log-likelihood is not the oracle's at the same support")
    if a["largest_subject_density_gap"] > DENSITY_GAP:
        fail(f"a subject's density is {a['largest_subject_density_gap']:.1e} from the oracle's")
    if a["log_likelihood"] < a["fine_grid"]["log_likelihood"] - FINE_GRID_SLACK:
        fail("the adaptive search is beaten by the fine grid")
    if a["largest_directional_derivative_fine"] > CERTIFICATE:
        fail(f"D reaches {a['largest_directional_derivative_fine']:.2e} off the support")
    if len(a["support"]) > a["subjects"]:
        fail("more support points than subjects")
    if a["grid_stop"] != "converged_grid":
        fail(f"the fixed-grid layer's search stopped by {a['grid_stop']}")
    b = report["recovery"]
    for row in b["rows"]:
        d = row["dataset"]
        if row["grid_stop"] != "converged_grid" or row["shared_stop"] != "settled":
            fail(f"dataset {d} stopped by {row['grid_stop']} / {row['shared_stop']}")
        if relative(row["log_likelihood"], row["oracle_log_likelihood"]) > LIKELIHOOD_GAP:
            fail(f"dataset {d}: the log-likelihood is not the oracle's at the same support")
        if row["support_points"] > b["subjects"]:
            fail(f"dataset {d}: more support points than subjects")
        if abs(row["sigma_prop"] - b["sigma_truth"]) > SIGMA:
            fail(f"dataset {d}: SIGMA_PROP {row['sigma_prop']:.3f}")
        if row["held_as_reference"] != ["CL", "V"] or row["shared_parameters"] != ["SIGMA_PROP"]:
            fail(f"dataset {d}: held {row['held_as_reference']}, shared {row['shared_parameters']}")
        for atom in row["atoms"]:
            if abs(atom["mass"] - atom["weight"]) > MASS:
                fail(f"dataset {d}: mass {atom['mass']:.3f} near the atom of weight {atom['weight']:.3f}")
            if atom["centre"] is None or max(abs(c - l) for c, l in zip(atom["centre"], atom["location"])) > LOCATION:
                fail(f"dataset {d}: the mass near {atom['location']} is centred at {atom['centre']}")


def g(x, digits=4):
    return f"{x:.{digits}g}"


def summary_block(report):
    t = report["truth"]
    a, b = report["fixed_grid"], report["recovery"]
    atoms = ", ".join(f"{x['eta_cl']:g} (weight {x['weight']:g})" for x in a["atoms"])
    atoms2 = "; ".join(f"({x['location'][0]:+g}, {x['location'][1]:+g}) weight {x['weight']:.3g}"
                       for x in b["atoms"])
    return (f"The calibration study's IV bolus (`{report['model']}`; CL {t['CL']:g}, V {t['V']:g}, "
            f"proportional error {t['SIGMA_PROP']:g}, {t['dose']:g} mg, samples at "
            f"{', '.join(f'{x:g}' for x in t['times'])} h), data generated in NumPy (seed "
            f"{report['generator_seed']}).\n\n"
            f"- **Fixed grid and certificate:** {a['subjects']} subjects, `ETA_CL` from the atoms {atoms}; "
            f"box [{a['box'][0]:g}, {a['box'][1]:g}].\n"
            f"- **Recovery:** {b['datasets']} datasets of {b['subjects']} subjects, (`ETA_CL`, `ETA_V`) from "
            f"{atoms2}; `SIGMA_PROP` starting at {b['sigma_start']:g} against the truth's {b['sigma_truth']:g}.\n"
            f"- **Bootstrap:** {a['bootstrap']['replicates']} `fixed_support` replicates of the first layer.")


def fixed_grid_block(report):
    a = report["fixed_grid"]
    c = a["certificate"]
    rows = [
        ["log-likelihood, MANTRA", g(a["log_likelihood"], 10)],
        ["log-likelihood, the oracle at MANTRA's support", g(a["oracle_log_likelihood"], 10)],
        ["largest subject log-density gap", f"{a['largest_subject_density_gap']:.1e}"],
        [f"log-likelihood, NumPy NPML on {a['fine_grid']['points']} fine-grid points",
         g(a["fine_grid"]["log_likelihood"], 10)],
        ["the NumPy NPML's own largest D (its shortfall from the fine grid's maximum is at most this)",
         f"{a['fine_grid']['largest_directional_derivative']:.2e} after {a['fine_grid']['em_iterations'] + 1} EM "
         "iterations"],
        ["MANTRA less the fine grid", f"{a['log_likelihood'] - a['fine_grid']['log_likelihood']:+.2e}"],
        ["largest D of MANTRA's solution over the fine grid", f"{a['largest_directional_derivative_fine']:.2e} "
         f"at {a['at']:+.3f}"],
        ["largest D on the support (MANTRA's certificate)", f"{c['largest_directional_derivative']:.2e}"],
        ["largest D at the off-grid probes", f"{a['probes']['largest_directional_derivative']:.2f} "
         f"({a['probes']['points']} probes)"],
        ["interior point: mu, complementarity, duality gap",
         f"{c['mu']:.1e}, {c['complementarity_residual']:.1e}, {c['duality_gap']:.1e}"],
        ["support points (subjects)", f"{len(a['support'])} ({a['subjects']})"],
        ["fine-grid support points with weight above 1e-6", str(a["fine_grid"]["support_points"])],
        ["stops", f"grid `{a['grid_stop']}`, shared `{a['shared_stop']}`, {len(a['cycles'])} cycles"],
    ]
    support = ", ".join(f"{p['eta_cl']:+.3f} ({p['weight']:.3f})" for p in a["support"])
    return (table(["quantity", "value"], ["---", "---:"], rows)
            + f"\n\nMANTRA's support, `ETA_CL` (weight): {support}.\n")


def recovery_block(report):
    b = report["recovery"]
    rows = []
    for row in b["rows"]:
        cells = [str(row["dataset"]), f"{row['support_points']} / {b['subjects']}",
                 f"`{row['grid_stop']}`, `{row['shared_stop']}` ({row['shared_rounds']} rounds)"]
        for atom in row["atoms"]:
            centre = ", ".join(f"{c:+.2f}" for c in atom["centre"])
            cells.append(f"{atom['mass']:.3f} ({atom['drawn']} drawn) at ({centre})")
        cells += [f"{row['unassigned_mass']:.3f}", f"{row['sigma_prop']:.4f}",
                  f"{relative(row['log_likelihood'], row['oracle_log_likelihood']):.0e}"]
        rows.append(cells)
    heads = ["dataset", "support / N", "stops"]
    heads += [f"mass near ({a['location'][0]:+g}, {a['location'][1]:+g}), weight {a['weight']:.3g}"
              for a in b["atoms"]]
    heads += [f"mass farther than {b['near']:g}", "SIGMA_PROP", "log-likelihood gap to the oracle"]
    return table(heads, ["---:", "---:", "---"] + ["---:"] * (len(heads) - 3), rows)


def bootstrap_block(report):
    a = report["fixed_grid"]
    boot = a["bootstrap"]
    means = sorted(m for m in boot["mean"] if m is not None)
    lls = sorted(v for v in boot["log_likelihood"] if v is not None)

    def q(values, p):
        k = (len(values) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return values[lo] + (values[hi] - values[lo]) * (k - lo)

    rows = [
        ["replicates (failed)", f"{boot['replicates']} ({boot['failed']})"],
        ["support's mean of ETA_CL: full data", f"{a['mean']:+.4f}"],
        ["support's mean: 5%, 50%, 95% of replicates", ", ".join(f"{q(means, p):+.4f}" for p in (0.05, 0.5, 0.95))],
        ["log-likelihood: full data", g(a["log_likelihood"], 6)],
        ["log-likelihood: 5%, 50%, 95% of replicates", ", ".join(g(q(lls, p), 6) for p in (0.05, 0.5, 0.95))],
    ]
    return table(["quantity", "value"], ["---", "---:"], rows)


def external_block(layer):
    """nlmixr2's NPAG on the first layer's data, on demand (`just on-demand nonparametric-nlmixr2`)."""
    report = json.loads((layer / "reports/nlmixr2.json").read_text())
    m, n = report["mantra"], report["nlmixr2"]
    gain = report["nlmixr2_less_mantra"]
    if gain > m["largest_directional_derivative_fine"]:
        fail(f"nlmixr2's support scores {gain:.2e} above MANTRA's, beyond MANTRA's own bound "
             f"{m['largest_directional_derivative_fine']:.2e}")
    revision = (report.get("head") or "unknown")[:8]
    dirty = " on a modified tree" if report.get("working_tree_dirty") else ""
    v = report["versions"]
    rows = [
        ["MANTRA `npag`", str(m["points"]), g(m["oracle_log_likelihood"], 10), f"`{m['grid_stop']}`",
         f"{m['cycles']} cycles in the last search"],
        [f"nlmixr2est {v['nlmixr2est']} `npag`", str(n["points"]), g(n["oracle_log_likelihood"], 10),
         "converged" if n["converged"] else "not converged", f"{n['cycles']} cycles, {n['seconds']:.1f} s"],
    ]
    return (f"Run at `{revision}`{dirty}; R {v['R']}, rxode2 {v['rxode2']}.\n\n"
            + table(["fit", "support points", "log-likelihood (the NumPy oracle)", "stop", "cost"],
                    ["---", "---:", "---:", "---", "---"], rows)
            + f"\n\nnlmixr2's support less MANTRA's: {gain:+.2e} nats. MANTRA's own bound on what any "
            f"point mass could add, the largest `D` of its solution over the fine grid, is "
            f"{m['largest_directional_derivative_fine']:.2e}; the renderer fails above it.\n")


def pmetrics_block(layer):
    """Pmetrics's NPAG on the first layer's data, on demand (`just on-demand nonparametric-pmetrics`):
    every support scored under both laws, each tool held to its own certificate on the law it
    maximized."""
    report = json.loads((layer / "reports/pmetrics.json").read_text())
    p, s, fine, bound = report["pmetrics"], report["scores"], report["fine_grid"], report["largest_directional_derivative"]
    if not p["converged"]:
        fail(f"Pmetrics stopped by {p['status']} after {p['cycles']} cycles")
    if abs(p["own_log_likelihood"] - s["observation"]["pmetrics"]) > report["subjects"] * PMETRICS_SIMPLEX:
        fail(f"Pmetrics's own log-likelihood {p['own_log_likelihood']:.10g} is not the oracle's observation-scale "
             f"value {s['observation']['pmetrics']:.10g} at its support")
    if s["observation"]["mantra"] - s["observation"]["pmetrics"] > bound["observation"]:
        fail("MANTRA's support beats Pmetrics's on Pmetrics's law by more than Pmetrics's own bound")
    if s["prediction"]["pmetrics"] - s["prediction"]["mantra"] > bound["prediction"]:
        fail("Pmetrics's support beats MANTRA's on MANTRA's law by more than MANTRA's own bound")
    if fine["observation"]["log_likelihood"] - s["observation"]["pmetrics"] > bound["observation"]:
        fail("Pmetrics's shortfall from the fine grid on its law exceeds its own bound")
    revision = (report.get("head") or "unknown")[:8]
    dirty = " on a modified tree" if report.get("working_tree_dirty") else ""
    v = report["versions"]
    labels = [("mantra", "MANTRA `npag`"), ("nlmixr2", "nlmixr2est `npag`"), ("pmetrics", f"Pmetrics {v['Pmetrics']} NPAG")]
    rows = [[label] + [g(s[law][tool], 10) for law in ("prediction", "observation")] for tool, label in labels]
    rows.append(["the fine grid's NPML (NumPy, multiplicative EM)"]
                + [g(fine[law]["log_likelihood"], 10) for law in ("prediction", "observation")])
    return (f"Run at `{revision}`{dirty}; R {v['R']}, pharmsol {v.get('pharmsol', '?')}, pmcore "
            f"{v.get('pmcore', '?')}. Pmetrics: {p['points']} support points, converged after {p['cycles']} cycles "
            f"({p['seconds']:.1f} s), on its defaults "
            f"({p['settings_in_force']['config']['cycles']} cycles at most, a Sobol' start of "
            f"{p['settings_in_force']['prior']['Sobol'][0]} points).\n\n"
            + table(["support", "log-likelihood, sd = 0.1 f(eta) (MANTRA's law)",
                     "log-likelihood, sd = 0.1 y (Pmetrics's law)"], ["---", "---:", "---:"], rows)
            + f"\n\nPmetrics's own objective gives {p['own_log_likelihood']:.8f}; the oracle's observation-scale "
            f"value at its support is {s['observation']['pmetrics']:.8f}, within the {report['subjects']} x "
            f"{PMETRICS_SIMPLEX:g} its unnormalized weights allow. On its law Pmetrics's support is "
            f"{s['observation']['pmetrics'] - s['observation']['mantra']:+.2f} nats above MANTRA's, and on MANTRA's "
            f"law MANTRA's is {s['prediction']['mantra'] - s['prediction']['pmetrics']:+.2f} above Pmetrics's: each "
            f"maximizes its own law. The largest `D` over the fine grid of each law's maximizer bounds what any "
            f"support could add under that law: {bound['prediction']:.2e} (MANTRA's law) and "
            f"{bound['observation']:.2e} (Pmetrics's law); the renderer fails where the other tool's support, or the "
            f"fine grid, exceeds the maximizer by more.\n")


def figures_block():
    return ("![The fixed grid and its certificate](assets/fixed_grid.png)\n\n"
            "![Recovery in two effects](assets/recovery.png)\n\n"
            "![The bootstrap](assets/bootstrap.png)\n\n"
            "![nlmixr2 and Pmetrics on the first layer's data](assets/external.png)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/nonparametric"
    report = json.loads((layer / "reports/evidence.json").read_text())
    gate(report)
    blocks = {
        "summary": summary_block(report),
        "fixed_grid": fixed_grid_block(report),
        "recovery": recovery_block(report),
        "bootstrap": bootstrap_block(report),
        "external": external_block(layer),
        "pmetrics": pmetrics_block(layer),
        "figures": figures_block(),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_nonparametric.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE)


if __name__ == "__main__":
    main()
