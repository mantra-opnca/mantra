"""Issue #281's information-geometric research gates 1-3 (the coverage study is gate 4).

Each gate names its operator, its expectation, chart and nuisance treatment, and a promotion rule
declared here before any run. A gate that does not meet its rule is a recorded negative result and
the simpler method stays the default.

* Gate 1, nuisance-model fitting: the trust region stepped in the expected (Fisher) information of the
  declared nuisance law given the row features, in the declared chart (the default), against the
  observed Hessian and the chart's Euclidean metric, on both scenarios, a near-unidentifiable
  transition (the paper's IE50 = 1000) and a near-separated hazard.
  Rule: expected information stays the default only if no other metric fails fewer fits and none
  converges in fewer median iterations.

* Gate 2, intervention pullback geometry: `g(e) = sum_k (d pi_k / d e)^2 / pi_k`, the Fisher-Rao
  metric of the interventional discrete failure-time law `pi(e) = (S_{k-1}(e) - S_k(e), S_n(e))`
  pulled back to the exposure level `e`. Expectation: under the interventional law, marginal over
  the mediator histories and the target baselines. Chart: `e`. Nuisance: plug-in, not profiled.
  Approximation: MANTRA's Monte Carlo curve on a dense level grid (common random numbers), central
  differences. Compared: K curve points equally spaced in `e` against equally spaced in the
  metric's arc length, by the integrated absolute error of the piecewise-linear interpolant against
  the dense curve. Rule: promote only at an error reduction of at least 25% in at least two fixtures
  and never more than 10% worse.

* Gate 3, overlap geometry: the generalized eigenvalues of `S_k(e)` against `Sigma_k(e)`, where
  `S_k(e) = sum_rows K_h(E - e) phi phi' / sum K_h` is the kernel-localized second moment of the
  hazard's features `phi = (1, e, b)` over the observed at-risk rows of interval k (exposure set to
  the level), and `Sigma_k(e)` their second moment under the interventional mediator law (the
  independent g-formula's draws). Never called a Fisher information. Its smallest eigenvalue over
  intervals 2..n flags a level below 0.1. Compared with the ordinary support verdicts along the
  positivity stress ladder, against the replicate bias. Rule: promote only if it flags the levels
  whose mean absolute error exceeds 5 pp at an earlier rung, or with fewer false flags.

    uv run python3 validation/scripts/causal_er_gates.py . --mode smoke|full
"""

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_evidence as evidence  # noqa: E402
import causal_er_oracle as oracle  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

TIERS = {
    "smoke": {"reference": 3000, "subjects": 100, "gate1": 2, "gate3": 1, "dense": 21, "large": 300},
    "full": {"reference": 25000, "subjects": 200, "gate1": 30, "gate3": 20, "dense": 41, "large": 1000},
}
SEED = 2811
METRICS = ("expected_information", "observed_hessian", "euclidean")


def run_request(binary, scenario, trial, request):
    with tempfile.TemporaryDirectory(prefix="causal_er_gate_") as workdir:
        return evidence.run_mantra(binary, scenario, dgp.events_document(trial), request, workdir)


def gate1(binary, tier):
    fixtures = {
        "dose": ("dose", None),
        "pk": ("pk", None),
        "weak_transition": ("dose", dict(dgp.SCENARIOS["dose"], ie50=1000.0)),
        "near_separation": ("dose", dict(dgp.SCENARIOS["dose"], alpha_b=9.0, alpha_0=-6.0)),
    }
    out = {}
    for f, (name, (scenario, param)) in enumerate(fixtures.items()):
        reference = dgp.simulate(scenario, tier["reference"], np.random.default_rng([SEED, 1, f]), param=param)

        def one(index):
            trial = dgp.sample_trial(reference, tier["subjects"], np.random.default_rng([SEED, 1, f, index]))
            rows = {}
            for metric in METRICS:
                request = requests.request(scenario, draws=2)
                request["numerics"]["nuisance_metric"] = metric
                report, failure = run_request(binary, scenario, trial, request)
                if report is None:
                    rows[metric] = {"failure": failure}
                    continue
                rows[metric] = {
                    fit["role"]: {"converged": fit["converged"], "iterations": fit["iterations"],
                                  "stop": fit["stop"], "objective": fit["objective"],
                                  "estimates": fit["estimates"]}
                    for fit in report["grids"][0]["nuisance_fits"]
                }
            return rows

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(one, range(tier["gate1"])))
        summary = {}
        for metric in METRICS:
            failures = sum("failure" in r[metric] for r in results)
            iterations = [fit["iterations"] for r in results if "failure" not in r[metric] for fit in r[metric].values()]
            summary[metric] = {"fits": len(results), "failed": failures,
                               "median_iterations": float(np.median(iterations)) if iterations else None,
                               "reasons": sorted({r[metric]["failure"]["reason"][:160] for r in results if "failure" in r[metric]})}
        # Do the fits that succeeded under every metric reach the same optimum?
        agree = [
            abs(r[m][role]["objective"] - r["expected_information"][role]["objective"])
            / max(1.0, abs(r["expected_information"][role]["objective"]))
            for r in results
            if all("failure" not in r[x] for x in METRICS)
            for m in METRICS[1:]
            for role in r["expected_information"]
        ]
        summary["max_relative_objective_difference"] = float(max(agree)) if agree else None
        out[name] = summary
        print(f"gate 1 {name}: " + ", ".join(f"{m} failed {summary[m]['failed']}/{summary[m]['fits']}" for m in METRICS), flush=True)
    fisher = [out[n]["expected_information"] for n in out]
    others = {m: [out[n][m] for n in out] for m in METRICS[1:]}
    keep = all(
        sum(f["failed"] for f in fisher) <= sum(o["failed"] for o in others[m])
        and np.median([f["median_iterations"] or np.inf for f in fisher]) <= np.median([o["median_iterations"] or np.inf for o in others[m]])
        for m in others
    )
    return {"fixtures": out, "rule": "expected information stays the default only if no other metric fails fewer fits and none converges in fewer median iterations", "default_kept": bool(keep)}


def fisher_rao(levels, curves):
    """`g(e)` on the dense grid from the cumulative risk curves `[level][interval]`."""
    risk = np.array(curves)
    survival = 1.0 - risk
    previous = np.hstack([np.ones((risk.shape[0], 1)), survival[:, :-1]])
    pi = np.hstack([previous - survival, survival[:, -1:]])
    dpi = np.gradient(pi, levels, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.nansum(np.where(pi > 1e-12, dpi ** 2 / pi, 0.0), axis=1)
    return g


def interpolation_error(levels, curve, points):
    approx = np.interp(levels, points, np.interp(points, levels, curve))
    return float(np.trapz(np.abs(approx - curve), levels))


def gate2(binary, tier):
    levels = np.linspace(0.5, 2.5, tier["dense"])
    fixtures = {
        "dose": ("dose", None),
        "pk": ("pk", None),
        "steep_exposure_effect": ("dose", dict(dgp.SCENARIOS["dose"], alpha_e=2.5, alpha_0=-6.0)),
    }
    out = {}
    for f, (name, (scenario, param)) in enumerate(fixtures.items()):
        reference = dgp.simulate(scenario, tier["reference"], np.random.default_rng([SEED, 2, f]), param=param)
        trial = dgp.sample_trial(reference, tier["large"], np.random.default_rng([SEED, 2, f, 0]))
        request = requests.request(scenario, draws=20, levels=[float(x) for x in levels])
        request["estimand"]["contrasts"] = []
        report, failure = run_request(binary, scenario, trial, request)
        if report is None:
            out[name] = {"failure": failure}
            continue
        curves = [c["cumulative_risk"] for c in report["grids"][0]["curve"]]
        acerc = np.array([c[-1] for c in curves])
        g = fisher_rao(levels, curves)
        arc = np.concatenate([[0.0], np.cumsum(0.5 * (np.sqrt(g[1:]) + np.sqrt(g[:-1])) * np.diff(levels))])
        rows = []
        for k in (3, 5, 7):
            euclid = np.linspace(levels[0], levels[-1], k)
            geodesic = np.interp(np.linspace(0.0, arc[-1], k), arc, levels)
            e_err = interpolation_error(levels, acerc, euclid)
            g_err = interpolation_error(levels, acerc, geodesic)
            rows.append({"points": k, "euclidean_error": e_err, "arc_length_error": g_err,
                         "reduction": 1.0 - g_err / e_err if e_err > 0 else 0.0,
                         "arc_length_points": geodesic.tolist()})
        out[name] = {"levels": levels.tolist(), "acerc": acerc.tolist(), "metric": g.tolist(), "allocations": rows}
        print(f"gate 2 {name}: reductions {[round(r['reduction'], 3) for r in rows]}", flush=True)
    reductions = {n: max(r["reduction"] for r in v["allocations"]) for n, v in out.items() if "allocations" in v}
    worst = min(r["reduction"] for v in out.values() if "allocations" in v for r in v["allocations"])
    promote = sum(r >= 0.25 for r in reductions.values()) >= 2 and worst >= -0.10
    return {"fixtures": out, "operator": "Fisher-Rao metric of the interventional discrete failure-time law pulled back to the exposure level; expectation under the interventional law marginal over mediator histories and target baselines; chart e; plug-in nuisance; Monte Carlo curve with common random numbers, central differences",
            "rule": "promote at an error reduction >= 25% in >= 2 fixtures and never more than 10% worse",
            "best_reduction": reductions, "worst_reduction": worst, "promoted": bool(promote)}


def support_eigenvalue(t, simulated, level, interval, bandwidth):
    """Smallest generalized eigenvalue of the observed localized moment against the interventional one."""
    at = t["interval"] == interval
    if not np.any(at):
        return 0.0
    w = np.exp(-0.5 * ((t["e"][at] - level) / bandwidth) ** 2)
    if w.sum() < 1e-12:
        return 0.0
    phi = np.column_stack([np.ones(at.sum()), np.full(at.sum(), level), t["b"][at]])
    s = (phi * (w / w.sum())[:, None]).T @ phi
    sim = simulated[interval - 1].ravel()
    psi = np.column_stack([np.ones(sim.size), np.full(sim.size, level), sim])
    sigma = psi.T @ psi / sim.size
    # Generalized eigenvalues of (S, Sigma); the level column is collinear with the intercept in
    # both, so the pair is reduced to the (1, b) block.
    keep = [0, 2]
    s2, sig2 = s[np.ix_(keep, keep)], sigma[np.ix_(keep, keep)]
    lower = np.linalg.cholesky(sig2)
    inv = np.linalg.inv(lower)
    return float(np.linalg.eigvalsh(inv @ s2 @ inv.T).min())


def simulated_mediators(t, level, n_intervals, draws, rng):
    kb, ie50, sigma = oracle.fit_transition(t)
    b0, b1 = oracle.baselines(t)
    b = np.repeat(b1[:, None], draws, axis=1)
    out = [b.copy()]
    for _ in range(1, n_intervals):
        mu = oracle.transition_mean((kb, ie50), b0[:, None], level, b)
        b = np.maximum(mu + sigma * np.abs(mu) * rng.standard_normal(b.shape), oracle.FLOOR)
        out.append(b.copy())
    return out


def gate3(binary, tier):
    ladder = (0.0, 4.0, 8.0, 12.0)
    out = []
    for j, gamma in enumerate(ladder):
        param = dict(dgp.SCENARIOS["dose"], gamma_b=gamma)
        reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 3, j]), param=param)

        def one(index):
            trial = dgp.sample_trial(reference, tier["subjects"], np.random.default_rng([SEED, 3, j, index]))
            request = requests.request("dose", draws=10)
            request["outputs"] = {"person_interval_rows": True}
            report, failure = run_request(binary, "dose", trial, request)
            if report is None:
                return {"failure": failure}
            grid = report["grids"][0]
            t = oracle.table(grid["rows"])
            truth = {level: float(v[-1]) for level, v in dgp.truth(trial).items()}
            rows = []
            for c, p in zip(grid["curve"], grid["positivity"]):
                level = c["level"]
                sim = simulated_mediators(t, level, dgp.N_INTERVALS, 10, np.random.default_rng([SEED, 3, j, index, 7]))
                eig = [support_eigenvalue(t, sim, level, i, 0.25) for i in range(2, dgp.N_INTERVALS + 1)]
                rows.append({"level": level, "bias": c["acerc"] - truth[level],
                             "ordinary": [i["verdict"] for i in p["intervals"]][1:],
                             "min_eigenvalue": float(min(eig))})
            return {"levels": rows}

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(one, range(tier["gate3"])))
        out.append({"gamma_b": gamma, "replicates": results})
        print(f"gate 3 gamma_B={gamma}: {sum('levels' in r for r in results)}/{len(results)}", flush=True)
    # Flags per rung and level, against the levels whose mean absolute error exceeds 5 pp.
    table = []
    for step in out:
        ok = [r for r in step["replicates"] if "levels" in r]
        for k, level in enumerate(evidence.LEVELS):
            bias = float(np.mean([abs(r["levels"][k]["bias"]) for r in ok])) * 100
            ordinary = float(np.mean([any(v in ("unsupported", "extrapolation_dominated") for v in r["levels"][k]["ordinary"]) for r in ok]))
            geometric = float(np.mean([r["levels"][k]["min_eigenvalue"] < 0.1 for r in ok]))
            table.append({"gamma_b": step["gamma_b"], "level": level, "mean_abs_error_pp": bias,
                          "biased": bias > 5.0, "ordinary_flag_rate": ordinary, "geometric_flag_rate": geometric,
                          "median_min_eigenvalue": float(np.median([r["levels"][k]["min_eigenvalue"] for r in ok]))})

    def score(key):
        hits = sum(row[key] >= 0.5 for row in table if row["biased"])
        false = sum(row[key] >= 0.5 for row in table if not row["biased"])
        return hits, false

    ordinary, geometric = score("ordinary_flag_rate"), score("geometric_flag_rate")
    promote = (geometric[0] > ordinary[0] and geometric[1] <= ordinary[1]) or (geometric[0] >= ordinary[0] and geometric[1] < ordinary[1])
    return {"ladder": out, "table": table,
            "operator": "smallest generalized eigenvalue over intervals 2..n of the kernel-localized observed second moment of the hazard features (1, b) at the level against their interventional second moment; Gaussian kernel, bandwidth 0.25; never a Fisher information",
            "rule": "promote only if it flags the levels whose mean absolute error against the truth exceeds 5 pp more often, or with fewer false flags, than the ordinary verdicts",
            "ordinary": {"biased_flagged": ordinary[0], "false_flags": ordinary[1]},
            "geometric": {"biased_flagged": geometric[0], "false_flags": geometric[1]},
            "biased_cells": sum(row["biased"] for row in table), "cells": len(table), "promoted": bool(promote)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    tier = TIERS[args.mode]
    binary = str(root / "target/release/mantra")
    started = time.time()
    report = {"schema": "mantra.causal-er-gates/v1", "mode": args.mode, "tier": tier,
              "gate1": gate1(binary, tier), "gate2": gate2(binary, tier), "gate3": gate3(binary, tier)}
    report["seconds"] = round(time.time() - started, 1)
    evidence_provenance.stamp(report, root)
    out = evidence_tier.report_path(root / "validation/causal_er/reports", "gates", args.mode)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out} in {report['seconds']} s")


if __name__ == "__main__":
    main()
