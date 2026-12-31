#!/usr/bin/env python3
"""The posterior and the Pareto archive of a calibration (issue #450).

The model is the binding reaction `L + R <-> C` with proportional error, whose complex has the closed
form written here (`complex_at`); MANTRA solves the reaction as an ODE. KON and KOFF are calibrated.

1. Simulation-based calibration of `mantra qsp posterior`: truths drawn from the prior, records from
   the truth, and each truth's rank among thinned posterior draws, which is uniform for a right
   posterior. A control samples under a prior half as wide as the one that drew the truths, and must fail.
2. One data set's sample against a grid quadrature, under both gradient realizations.
3. `mantra qsp pareto` on two experiments whose records disagree, against a front found here by
   scipy's bounded minimizer of weighted sums over many weights.

Usage: qsp_posterior.py ROOT --mode smoke|full [--binary PATH] [--output DIR] [--check]
"""

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from scipy import optimize, stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

RECIPE = "on-demand qsp-posterior"
MODEL = "fixtures/reactions/binding.model.json"
TIMES = [0.25, 0.5, 1.0, 2.0, 5.0]
L0, R0, PROP = 4.0, 2.5, 0.1
NAMES = ["KON", "KOFF"]
PRIOR = [(np.log(0.5), 0.6), (np.log(0.4), 0.6)]
CONFLICT = {"early": (1.0, 0.25), "late": (0.35, 0.6)}
RANKS, BINS = 100, 20
ALPHA = 0.001


def complex_at(log_kon, log_koff, times):
    """The complex's concentration: a Riccati equation between the roots of its rate."""
    kon, koff = np.exp(log_kon)[..., None], np.exp(log_koff)[..., None]
    total = L0 + R0 + koff / kon
    gap = np.sqrt(total**2 - 4 * L0 * R0)
    low, high = 0.5 * (total - gap), 0.5 * (total + gap)
    decay = np.exp(-kon * gap * np.asarray(times))
    return low * high * (1 - decay) / (high - low * decay)


def records(theta, rng, sd=PROP):
    h = complex_at(np.array(theta[0]), np.array(theta[1]), TIMES)
    return h * (1 + sd * rng.standard_normal(h.shape))


def nll(log_kon, log_koff, y):
    h = complex_at(log_kon, log_koff, TIMES)
    return np.sum(np.log(PROP * h) + 0.5 * ((y - h) / (PROP * h)) ** 2, axis=-1)


def protocol(experiments):
    return {"schema_version": "mantra.qsp-protocol/v1alpha1", "id": "binding-calibration",
            "context_of_use": {"question": "Which binding constants explain the complex?",
                               "intended_outputs": ["complex concentration"]},
            "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
            "conditions": [{"id": "baseline", "values": {}}],
            "experiments": [{"id": e, "condition": "baseline", "split": "calibration",
                             "initial_state": {"policy": "declared"}, "interventions": [],
                             "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]} for e in experiments]}


def measurements(data):
    return {"schema_version": "mantra.qsp-measurements/v1alpha1", "protocol": "binding-calibration",
            "rows": [{"experiment": e, "endpoint": "COMPLEX", "time": t,
                      "record": {"kind": "observation", "value": float(v)}}
                     for e, values in data.items() for t, v in zip(TIMES, values)]}


def common(schema, held):
    return {"schema_version": schema, "dependence": "independent_records", "failure_policy": "refuse_trial",
            "held": {"schema_version": "mantra.held-parameter-request/v1alpha1",
                     "held": [{"kind": "parameter", "id": p} for p in held]}}


def posterior_request(seed, warmup, draws, width=1.0):
    return common("mantra.qsp-posterior-request/v1alpha1", ["V", "L0", "R0", "PROP"]) | {
        "prior": {"schema_version": "mantra.population-prior/v1alpha1", "factors": [
            {"kind": "scalar", "parameter": p, "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": m, "dispersion": {"sd": width * s}}}
            for p, (m, s) in zip(NAMES, PRIOR)]},
        "sampling": {"seed": seed, "chains": 4, "warmup": warmup, "draws": draws}}


def mantra(binary, model, folder, command, data, request, *flags, threads=1):
    """The command's result, or the last line it failed with."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{n}.json" for n in ("protocol", "measurements", "request", "result")]
    for path, body in zip(paths, (protocol(data), measurements(data), request)):
        path.write_bytes(json.dumps(body).encode())
    done = subprocess.run([str(binary), "qsp", command, str(model), *map(str, paths[:3]), "--threads", str(threads),
                           "--output", str(paths[3]), *flags], capture_output=True, text=True, timeout=600)
    if done.returncode:
        return None, (done.stderr.strip().splitlines() or ["no message"])[-1]
    return json.loads(paths[3].read_text()), None


def pooled(result):
    """The population draws, chain by chain."""
    return np.array([d["population"] for d in result["sample"]["draws"]])


def calibration(binary, model, folder, settings, width):
    """Ranks of the truth among RANKS - 1 evenly spaced draws of each qualified or unqualified sample."""
    def replicate(i):
        rng = np.random.default_rng([450, i])
        truth = [m + s * rng.standard_normal() for m, s in PRIOR]
        y = records(truth, rng)
        result, failure = mantra(binary, model, folder / f"{width}-{i}", "posterior", {"one": y},
                                 posterior_request(1000 + i, settings["warmup"], settings["draws"], width))
        if failure:
            return {"failure": failure}
        draws = pooled(result)
        kept = draws[np.linspace(0, len(draws) - 1, RANKS - 1).round().astype(int)]
        test = [*truth, float(nll(*np.array(truth), y))]
        against = np.column_stack([kept, nll(kept[:, 0], kept[:, 1], y)])
        return {"ranks": [int(np.sum(against[:, k] < test[k])) for k in range(3)],
                "qualified": result["sample"]["qualification"]["qualified"]}

    with concurrent.futures.ThreadPoolExecutor(settings["workers"]) as pool:
        done = list(pool.map(replicate, range(settings["replicates"])))
    scored = [d for d in done if "ranks" in d]
    quantities = {}
    for k, name in enumerate(["ln KON", "ln KOFF", "negative log-likelihood"]):
        counts = np.histogram([d["ranks"][k] for d in scored], bins=BINS, range=(0, RANKS))[0]
        quantities[name] = {"counts": counts.tolist(), "p": float(stats.chisquare(counts).pvalue)}
    return {"prior_width": width, "requested": len(done), "scored": len(scored),
            "failures": sorted({d["failure"] for d in done if "failure" in d}),
            "qualified": sum(d["qualified"] for d in scored), "quantities": quantities}


def against_grid(binary, model, folder, settings):
    rng = np.random.default_rng(450)
    y = records([np.log(0.8), np.log(0.3)], rng)
    axes = [np.linspace(m - 6 * s, m + 6 * s, 1201) for m, s in PRIOR]
    a, b = np.meshgrid(*axes, indexing="ij")
    log_density = -nll(a, b, y) - sum(0.5 * ((x - m) / s) ** 2 for x, (m, s) in zip((a, b), PRIOR))
    weight = np.exp(log_density - log_density.max())
    marginals = [weight.sum(axis=1), weight.sum(axis=0)]
    exact = []
    for x, w in zip(axes, marginals):
        w = w / w.sum()
        mean = float(np.sum(w * x))
        exact.append({"mean": mean, "sd": float(np.sqrt(np.sum(w * (x - mean) ** 2)))})
    out = {"observed": y.tolist(), "exact": exact, "runs": {}}
    draws = {}
    for gradient in ("forward", "checkpointed_adjoint"):
        result, failure = mantra(binary, model, folder / f"grid-{gradient}", "posterior", {"one": y},
                                 posterior_request(7, 1000, settings["grid_draws"]), "--ode-gradient", gradient, threads=4)
        if failure:
            sys.exit(f"{gradient}: {failure}")
        rows = [{k: c[k] for k in ("name", "mean", "sd", "mcse_mean", "mcse_sd", "r_hat")}
                for c in result["sample"]["coordinates"]]
        for row, e in zip(rows, exact):
            row["mean_z"] = (row["mean"] - e["mean"]) / row["mcse_mean"]
            row["sd_z"] = (row["sd"] - e["sd"]) / row["mcse_sd"]
        out["runs"][gradient] = {"qualified": result["sample"]["qualification"]["qualified"], "coordinates": rows}
        draws[gradient] = pooled(result)
    curves = []
    for k, (x, w) in enumerate(zip(axes, marginals)):
        near = np.abs(x - exact[k]["mean"]) < 4.5 * exact[k]["sd"]
        height, edges = np.histogram(draws["forward"][:, k], bins=40, density=True)
        curves.append({"x": x[near][::4].tolist(), "density": (w / (w.sum() * (x[1] - x[0])))[near][::4].tolist(),
                       "edges": edges.tolist(), "histogram": height.tolist()})
    out["curves"] = curves
    return out


def front(binary, model, folder, settings):
    data = {e: complex_at(np.log(np.array(k)), np.log(np.array(l)), TIMES) for e, (k, l) in CONFLICT.items()}
    box = [(np.log(0.05), np.log(5.0)), (np.log(0.02), np.log(4.0))]
    request = common("mantra.qsp-pareto-request/v1alpha1", ["V", "L0", "R0"]) | {
        "cost": {"transform": "log", "weights": [{"endpoint": "COMPLEX", "weight": 1.0 / PROP**2}]},
        "objectives": [{"id": e, "experiments": [e]} for e in data],
        "box": [{"target": {"kind": "parameter", "id": p}, "range": {"chart": list(side)}} for p, side in zip(NAMES, box)],
        "search": {"primary_objective": "early", "caps_per_objective": settings["caps"],
                   "additional_starts": 4, "seed": 450},
        "archive": {"dominance": 1e-4, "duplicate": 1e-3}}
    result, failure = mantra(binary, model, folder / "pareto", "pareto", data, request)
    if failure:
        sys.exit(f"pareto: {failure}")

    def costs(x):
        h = complex_at(np.array(x[0]), np.array(x[1]), TIMES)
        return np.array([0.5 * np.sum(((np.log(y) - np.log(h)) / PROP) ** 2) for y in data.values()])

    reference = []
    for w in 1 / (1 + np.exp(-np.linspace(-14, 14, settings["weights"]))):
        weighted = lambda x, w=w: float(np.dot([w, 1 - w], costs(x)))  # noqa: E731
        best = min((optimize.minimize(weighted, s, bounds=box, method="L-BFGS-B",
                                      options={"ftol": 1e-15, "gtol": 1e-10})
                    for s in ([-0.7, -0.9], [-1.0, -0.4], [0.0, -1.4])), key=lambda r: r.fun)
        reference.append(costs(best.x))
    reference = np.array(sorted(map(tuple, reference)))
    scale = np.ptp(reference, axis=0)
    members = np.array([m["values"] for m in result["members"]])
    recomputed = np.array([costs(m["point"]) for m in result["members"]])
    # The distance to the reference's polyline, in units of the front's range.
    p, q = members / scale, reference / scale
    start, step = q[:-1], np.diff(q, axis=0)
    t = np.clip(np.sum((p[:, None] - start) * step, axis=2) / np.maximum(np.sum(step**2, axis=1), 1e-300), 0, 1)
    distance = np.linalg.norm(p[:, None] - (start + t[..., None] * step), axis=2).min(axis=1)
    return {"members": members.tolist(), "parameters": [m["parameters"][:2] for m in result["members"]],
            "reference": reference.tolist(), "counts": result["counts"],
            "largest_distance_to_reference": float(distance.max()),
            "largest_cost_difference": float(np.abs(members - recomputed).max()),
            "summed_cost": {k: result["summed_cost"][k] for k in ("values", "position", "converged")}}


def checks(report):
    out = {}
    for arm in report["calibration"]:
        right = arm["prior_width"] == 1.0
        smallest = min(q["p"] for q in arm["quantities"].values()) * len(arm["quantities"])
        name = "ranks are uniform under the right prior" if right else "ranks are not uniform under the control"
        out[name] = (smallest > ALPHA) == right
        out[f"every replicate is scored (prior width {arm['prior_width']:g})"] = arm["scored"] == arm["requested"]
    for gradient, run in report["grid"]["runs"].items():
        out[f"the {gradient} sample is qualified and within 4 Monte Carlo errors of the grid"] = run["qualified"] and all(
            abs(c[z]) < 4 for c in run["coordinates"] for z in ("mean_z", "sd_z"))
    pareto = report["pareto"]
    out["the archive is within 0.2% of the front's range of the reference"] = pareto["largest_distance_to_reference"] < 2e-3
    out["each member's costs are the closed form's to 1e-4"] = pareto["largest_cost_difference"] < 1e-4
    return out


def render(report):
    smoke = report["mode"] == "smoke"
    figure = evidence_tier.asset_name("posterior_and_front", "png", report["mode"])
    lines = [
        "# The posterior and the Pareto archive of a calibration (issue #450)", "",
        "<!-- Rendered by validation/scripts/qsp_posterior.py from its report. Do not edit by hand. -->", "",
        "`mantra qsp posterior` and `mantra qsp pareto` on the binding reaction `L + R <-> C`, KON and KOFF "
        "calibrated. The references use the complex's closed form and no MANTRA code; MANTRA solves the "
        "reaction as an ODE.", ""]
    if smoke:
        lines += ["**Smoke run.** It shows that every arm runs. Its rank tests are not evidence.", ""]
    lines += [f"![Ranks, a posterior against its grid, and the front](assets/{figure})", "",
              "## Checks", "", "| check | holds |", "|---|---|",
              *[f"| {k} | {'yes' if v else '**no**'} |" for k, v in report["checks"].items()], "",
              "## Simulation-based calibration", "",
              "Each replicate draws its truth from the prior and its records from the truth. The truth's rank "
              f"among {RANKS - 1} thinned draws is uniform where the posterior is right. The p-value is a chi-square "
              f"test over {BINS} bins, and the check is at {ALPHA} over the three quantities. The control samples "
              "under a prior half as wide as the one the truths came from.", "",
              "| prior width | replicates | scored | qualified | " + " | ".join(
                  f"p, {k}" for k in report["calibration"][0]["quantities"]) + " |",
              "|" + "---|" * 7]
    for arm in report["calibration"]:
        lines.append(f"| {arm['prior_width']:g} | {arm['requested']} | {arm['scored']} | {arm['qualified']} | "
                     + " | ".join(f"{q['p']:.2g}" for q in arm["quantities"].values()) + " |")
    lines += ["", "Unqualified samples (mostly an R-hat just above 1.01) stay in the ranks: leaving them out "
              "would select on the sampler's own verdict.", "",
              "## One data set against a grid quadrature", "",
              "| gradient | coordinate | mean | grid | error / MCSE | SD | grid | error / MCSE | R-hat |", "|" + "---|" * 9]
    for gradient, run in report["grid"]["runs"].items():
        for c, e in zip(run["coordinates"], report["grid"]["exact"]):
            lines.append(f"| `{gradient}` | `{c['name']}` | {c['mean']:.4f} | {e['mean']:.4f} | {c['mean_z']:+.1f} | "
                         f"{c['sd']:.4f} | {e['sd']:.4f} | {c['sd_z']:+.1f} | {c['r_hat']:.4f} |")
    p = report["pareto"]
    n = p["counts"]
    lines += ["", "## Two experiments that disagree", "",
              "The records of `early` and `late` are the closed form's at different constants, so no point fits "
              "both. The reference front minimizes weighted sums of the two costs with scipy over "
              f"{len(p['reference'])} weights.", "",
              f"- {len(p['members'])} members from {n['solves']} solves ({n['converged']} converged, {n['budget']} out of "
              f"budget, {n['infeasible']} infeasible, {n['failed']} failed); {n['subproblems_unsolved']} of "
              f"{n['subproblems']} subproblems unsolved.",
              f"- Largest distance from a member to the reference front: {p['largest_distance_to_reference']:.1e} of its range.",
              f"- The summed cost's optimum is at ({p['summed_cost']['values'][0]:.2f}, "
              f"{p['summed_cost']['values'][1]:.2f}): `{p['summed_cost']['position']['kind']}`.", "",
              "The archive is an approximation of the front. It is not a posterior and says nothing of probability.", "",
              "Run it with `just on-demand qsp-posterior`.", ""]
    return "\n".join(lines)


def plot(report, path):
    import matplotlib.pyplot as plt

    style.use()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    right, control = report["calibration"]
    expected = right["scored"] / BINS
    low, high = stats.binom.ppf([0.005, 0.995], right["scored"], 1 / BINS)
    for ax, name in zip(axes[0], right["quantities"]):
        x = (np.arange(BINS) + 0.5) / BINS
        ax.axhspan(low, high, color="0.5", alpha=0.25, lw=0, label="99% of a uniform rank's bins")
        ax.bar(x, right["quantities"][name]["counts"], 0.9 / BINS, color="C0", label="declared prior")
        ax.step(x, control["quantities"][name]["counts"], where="mid", color="C1", lw=1.4, label="control: half-width prior")
        ax.axhline(expected, color="0.7", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("rank of the truth")
    axes[0][0].set_ylabel("replicates")
    for ax, curve, name in zip(axes[1], report["grid"]["curves"], ["ln KON", "ln KOFF"]):
        ax.stairs(curve["histogram"], curve["edges"], fill=True, color="C0", alpha=0.55, label="draws")
        ax.plot(curve["x"], curve["density"], color="0.9", lw=1.4, label="grid quadrature")
        ax.set_xlabel(name)
        ax.set_ylim(0, 1.35 * max(curve["histogram"]))
    axes[1][0].set_ylabel("posterior density")
    axes[1][1].legend(frameon=False, loc="upper left")
    ax, pareto = axes[1][2], report["pareto"]
    ax.plot(*np.array(pareto["reference"]).T, color="0.9", lw=1.4, label="reference front")
    ax.plot(*np.array(pareto["members"]).T, "o", color="C0", ms=5, label="archive")
    ax.plot(*pareto["summed_cost"]["values"], "D", color="C1", ms=6, label="summed cost's optimum")
    ax.set_xlabel("cost of the early experiment")
    ax.set_ylabel("cost of the late experiment")
    ax.legend(frameon=False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".", type=pathlib.Path)
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    root = options.root.resolve()
    folder = options.output or root / "validation/qsp_posterior"
    if options.check:
        report = json.loads((folder / "reports/qsp_posterior.json").read_text())
        if checks(report) != report["checks"] or not all(report["checks"].values()):
            sys.exit("validation/qsp_posterior: a check does not hold")
        if (folder / "README.md").read_text() != evidence_tier._stamped(render(report), "full"):
            sys.exit("validation/qsp_posterior/README.md is not what its report renders")
        return
    smoke = options.mode == "smoke"
    settings = ({"replicates": 40, "warmup": 200, "draws": 200, "grid_draws": 500, "caps": 6, "weights": 60, "workers": 6}
                if smoke else
                {"replicates": 1000, "warmup": 500, "draws": 500, "grid_draws": 2000, "caps": 16, "weights": 400, "workers": 10})
    binary = (options.binary or root / "target/release/mantra").resolve()
    model = root / MODEL
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        report = {"mode": options.mode, "settings": settings,
                  "grid": against_grid(binary, model, scratch, settings),
                  "pareto": front(binary, model, scratch, settings)}
        print("grid and front done", flush=True)
        report["calibration"] = []
        for width in (1.0, 0.5):
            report["calibration"].append(calibration(binary, model, scratch, settings, width))
            print(f"calibration at width {width} done", flush=True)
    report["checks"] = checks(report)
    report = evidence_provenance.stamp(report, root)
    path = evidence_tier.report_path(folder / "reports", "qsp_posterior", options.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    plot(report, evidence_tier.asset_path(folder / "assets", "posterior_and_front", "png", options.mode))
    evidence_tier.write_readme(folder, options.mode, render(report), RECIPE)
    failed = [k for k, v in report["checks"].items() if not v]
    if failed and not smoke:
        sys.exit("failed: " + "; ".join(failed))
    print("checks:", json.dumps(report["checks"], indent=1))


if __name__ == "__main__":
    main()
