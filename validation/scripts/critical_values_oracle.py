#!/usr/bin/env python3
"""Independent references for the weighted chi-square reference of a score statistic (issue #195).

`python3 validation/scripts/critical_values_oracle.py . --mode smoke|full` drives the production
Rust pieces (`crates/mantra-information/examples/critical_values_oracle.rs`: the weighted chi-square
law of `mantra_model::weighted_chi_square`, Ruben's series, and the weighted-reference operator of
`mantra_information::score_calibration`) and compares them with computations that share none of
their algorithms:

- A. the law against Imhof's inversion integral by 25-digit mpmath quadrature, a NumPy Monte Carlo
  draw, and the two approximations a modeller would otherwise reach for (a scaled chi-square matched
  on the first two moments, and the unweighted chi-square);
- B. an exact linear-Gaussian fixture, whose score statistic is an exact quadratic form in a Gaussian
  vector, so the weighted law with the analytic weights is its exact law: sizes of the chi-square, the
  analytic weighted and the estimated-weight references, the coverage of the weights' bootstrap
  interval, and the reparameterization invariance of the observed and expected information;
- C. the boundary survey: chi-bar-square weights of one and two variance components from orthant
  probabilities against a Monte Carlo cone projection, and the critical values they give.

Nothing here fits a model. The data are drawn by NumPy; the engine generates none of them.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import nnls
from scipy.stats import chi2, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
from score_study_common import rate, write_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
SMOKE = args.mode == "smoke"
DIR = ROOT / "validation/critical_values"
REP = DIR / "reports"
WORK = ROOT / "target/critical_values" / args.mode
for d in (REP, WORK):
    d.mkdir(parents=True, exist_ok=True)
EXAMPLE = ROOT / "target/release/examples/critical_values_oracle"
ALPHA = 0.05
LEVELS = [0.1, 0.05, 0.01]
mp.mp.dps = 25


def rust(mode, cases, tag):
    """The production pieces on `cases`; their JSON answer."""
    source, target = WORK / f"{tag}.in.json", WORK / f"{tag}.out.json"
    write_json(source, {"cases": cases}, indent=None)
    done = subprocess.run([str(EXAMPLE), mode, str(source), str(target)], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"critical_values_oracle {mode} failed: {done.stderr}")
    return json.loads(target.read_text())["cases"]


# ---------------------------------------------------------------------------------------------
# A. The law
# ---------------------------------------------------------------------------------------------
def imhof_sf(weights, x):
    """P(sum w_j Z_j^2 > x) by Imhof's (1961) integral, `1/2 + (1/pi) int_0^inf sin(theta)/(u rho)`."""
    w = [mp.mpf(v) for v in weights]
    x = mp.mpf(x)

    def integrand(u):
        if u == 0:
            return (sum(w) - x) / 2
        theta = sum(mp.atan(l * u) for l in w) / 2 - x * u / 2
        rho = mp.fprod([(1 + (l * u) ** 2) ** mp.mpf("0.25") for l in w])
        return mp.sin(theta) / (u * rho)

    return float(mp.mpf(1) / 2 + mp.quadosc(integrand, [0, mp.inf], omega=x / 2) / mp.pi)


def moment_matched_sf(weights, x):
    """Satterthwaite: `a chi2_nu` with `a = sum w^2 / sum w`, `nu = (sum w)^2 / sum w^2`."""
    w = np.asarray(weights, dtype=float)
    a, nu = (w ** 2).sum() / w.sum(), w.sum() ** 2 / (w ** 2).sum()
    return float(chi2.sf(x / a, nu))


LAW_CASES = {
    "one": [3.0],
    "equal3": [2.5, 2.5, 2.5],
    "pair": [1.0, 0.5],
    "triple": [2.0, 1.0, 0.25],
    "near_equal": [1.0, 1.0, 0.1],
    "spread_100": [1.0, 0.01],
    "five": [1.0, 0.8, 0.6, 0.4, 0.2],
    "spread_1e9": [1.0, 1e-9],
}
SMOKE_LAW_CASES = ["equal3", "pair", "near_equal", "spread_1e9"]


def law_study():
    names = SMOKE_LAW_CASES if SMOKE else list(LAW_CASES)
    cases = []
    for name in names:
        w = np.array(LAW_CASES[name])
        cases.append({"name": name, "weights": w.tolist(),
                      "xs": (w.sum() * np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0])).tolist(),
                      "levels": LEVELS})
    started = time.perf_counter()
    answers = rust("law", cases, "law")
    rust_seconds = time.perf_counter() - started
    draws = 400_000 if SMOKE else 4_000_000
    rng = np.random.default_rng(195_001)
    out = []
    for case, answer in zip(cases, answers):
        row = {"name": case["name"], "weights": case["weights"]}
        if "refused" in answer:
            row["refused"] = answer["refused"]
            out.append(row)
            continue
        w = np.array(case["weights"])
        sample = (rng.standard_normal((draws, len(w))) ** 2) @ w
        reference = [imhof_sf(case["weights"], x) for x in case["xs"]]
        mc = [float((sample > x).mean()) for x in case["xs"]]
        mc_se = [float(np.sqrt(max(p * (1 - p), 1e-12) / draws)) for p in mc]
        quantile_error = [abs(imhof_sf(case["weights"], q["value"]) - q["level"]) for q in answer["quantiles"]]
        unweighted = [float(chi2.sf(x, len(w))) for x in case["xs"]]
        row.update({
            "xs": case["xs"],
            "terms": answer["terms"],
            "truncation_bound": answer["truncation_bound"],
            "sf_production": answer["sf"],
            "sf_imhof": reference,
            "sf_monte_carlo": mc,
            "max_abs_error_vs_imhof": float(np.max(np.abs(np.array(answer["sf"]) - reference))),
            "max_z_vs_monte_carlo": float(np.max(np.abs((np.array(answer["sf"]) - mc) / np.array(mc_se)))),
            "cdf_plus_sf_error": float(np.max(np.abs(np.array(answer["cdf"]) + np.array(answer["sf"]) - 1))),
            "quantiles": answer["quantiles"],
            "max_level_error_of_quantiles": float(max(quantile_error)),
            "max_abs_error_moment_matched": float(np.max(np.abs(
                np.array([moment_matched_sf(case["weights"], x) for x in case["xs"]]) - reference))),
            "max_abs_error_unweighted_chi_square": float(np.max(np.abs(np.array(unweighted) - reference))),
        })
        out.append(row)
    return {"draws": draws, "cases": out, "rust_seconds": rust_seconds}


# ---------------------------------------------------------------------------------------------
# B. The exact linear-Gaussian fixture
# ---------------------------------------------------------------------------------------------
TIMES = np.array([0.5, 1.0, 2.0, 4.0])
OMEGA_TRUE, SIGMA_TRUE = 1.5, 0.5


def covariance(omega, sigma):
    return omega * np.ones((len(TIMES), len(TIMES))) + sigma * np.eye(len(TIMES))


# What the working model assumes of a subject's four observations against what generated them.
MODELS = {
    "well_specified": covariance(OMEGA_TRUE, SIGMA_TRUE),
    "ignores_correlation": covariance(0.0, OMEGA_TRUE + SIGMA_TRUE),
    "overstates_correlation": covariance(3.0, 0.25),
}


def design(n, k):
    """`[1, t, z, z t]` per subject; `z` the fixed quantiles of a standard normal (design-conditional)."""
    z = norm.ppf((np.arange(n) + 0.5) / n)
    blocks = []
    for zi in z:
        columns = [np.ones_like(TIMES), TIMES, zi * np.ones_like(TIMES), zi * TIMES]
        blocks.append(np.column_stack(columns[: 2 + k]))
    return blocks


def efficient_parts(blocks, working_inverse, k):
    """`I`, the per-subject `Z_i' S^-1` that makes `u = sum G_i y_i`, and `I_eff`."""
    p = blocks[0].shape[1]
    information = sum(x.T @ working_inverse @ x for x in blocks)
    nuisance = slice(0, 2)
    tested = slice(2, 2 + k)
    projection = information[tested, nuisance] @ np.linalg.inv(information[nuisance, nuisance])
    gains = [(x[:, tested] - x[:, nuisance] @ projection.T).T @ working_inverse for x in blocks]
    i_eff = information[tested, tested] - projection @ information[nuisance, tested]
    assert information.shape == (p, p)
    return information, gains, i_eff


def analytic_weights(gains, i_eff, true_covariance):
    j_eff = sum(g @ true_covariance @ g.T for g in gains)
    chol = np.linalg.cholesky(i_eff)
    whitened = np.linalg.solve(chol, np.linalg.solve(chol, j_eff.T).T)
    return np.sort(np.linalg.eigvalsh((whitened + whitened.T) / 2))[::-1]


def exact_study():
    true_cov = covariance(OMEGA_TRUE, SIGMA_TRUE)
    chol_true = np.linalg.cholesky(true_cov)
    sizes = [20, 50] if SMOKE else [20, 50, 100]
    replicates = 2_000 if SMOKE else 20_000
    estimated = 40 if SMOKE else 300
    draws = 50 if SMOKE else 100
    rows = []
    for model_name, working in MODELS.items():
        inverse = np.linalg.inv(working)
        for n in sizes:
            for k in (1, 2):
                blocks = design(n, k)
                information, gains, i_eff = efficient_parts(blocks, inverse, k)
                rho = analytic_weights(gains, i_eff, true_cov)
                chol_eff = np.linalg.cholesky(i_eff)
                rng = np.random.default_rng([195_002, n, k, list(MODELS).index(model_name)])
                stat = np.empty(replicates)
                for r in range(replicates):
                    u = sum(g @ (chol_true @ rng.standard_normal(len(TIMES))) for g in gains)
                    w = np.linalg.solve(chol_eff, u)
                    stat[r] = w @ w
                critical = rust("law", [{"weights": rho.tolist(), "xs": [1.0], "levels": [ALPHA]}],
                                f"law_{model_name}_{n}_{k}")[0]["quantiles"][0]["value"]
                chi_critical = float(chi2.isf(ALPHA, k))
                # Estimated weights: the operator on the data of each replicate, from the null GLS fit.
                p = 2 + k
                cases = []
                tested_names = [f"b{2 + j}" for j in range(k)]
                for r in range(estimated):
                    gen = np.random.default_rng([195_003, n, k, list(MODELS).index(model_name), r])
                    y = [chol_true @ gen.standard_normal(len(TIMES)) for _ in range(n)]
                    xn = [x[:, :2] for x in blocks]
                    beta_n = np.linalg.solve(sum(x.T @ inverse @ x for x in xn),
                                             sum(x.T @ inverse @ yi for x, yi in zip(xn, y)))
                    scores = [x.T @ inverse @ (yi - xn_i @ beta_n) for x, yi, xn_i in zip(blocks, y, xn)]
                    cases.append({"parameters": [f"b{j}" for j in range(p)],
                                  "score": np.sum(scores, axis=0).tolist(),
                                  "subject_scores": [s.tolist() for s in scores],
                                  "information": information.tolist(), "tested": tested_names,
                                  "levels": [ALPHA], "bootstrap": {"draws": draws, "seed": 195 + r}})
                answers = rust("operator", cases, f"operator_{model_name}_{n}_{k}")
                ok = [a for a in answers if a.get("weighted_reference", {}).get("withheld") is None
                      and "weighted_reference" in a]
                rejects_estimated = [a["result"]["statistic"] > a["weighted_reference"]["critical_values"][0]["weighted"]
                                     for a in ok]
                rejects_chi = [a["result"]["statistic"] > chi_critical for a in ok]
                robust = [a["result"]["robust"]["p_value"] <= ALPHA for a in ok
                          if a["result"]["robust"]["p_value"] is not None]
                covered = [bool(a["weighted_reference"]["bootstrap"]["weight_intervals"][0][0] <= rho[0]
                                <= a["weighted_reference"]["bootstrap"]["weight_intervals"][0][1]) for a in ok
                           if a["weighted_reference"].get("bootstrap")]
                estimate = np.mean([a["weighted_reference"]["weights"] for a in ok], axis=0) if ok else None
                rows.append({
                    "model": model_name, "subjects": n, "tested": k,
                    "analytic_weights": rho.tolist(),
                    "critical_value": {"chi_square": chi_critical, "weighted_analytic": critical},
                    "size": {
                        "chi_square": rate((stat > chi_critical).tolist()),
                        "weighted_analytic": rate((stat > critical).tolist()),
                    },
                    "estimated_replicates": estimated,
                    "estimated_withheld": estimated - len(ok),
                    "size_estimated": {
                        "chi_square": rate(rejects_chi),
                        "weighted_estimated": rate(rejects_estimated),
                        "robust": rate(robust),
                    },
                    "mean_estimated_weights": None if estimate is None else estimate.tolist(),
                    "weight_interval_coverage_of_largest": rate(covered),
                    "replicates": replicates,
                })
    return rows


def invariance_study():
    """The observed and expected information under `psi = phi + c phi^2` of the first tested coordinate."""
    n, k = 60, 1
    blocks = design(n, k)
    inverse = np.linalg.inv(MODELS["well_specified"])
    information = sum(x.T @ inverse @ x for x in blocks)
    gen = np.random.default_rng(195_004)
    chol = np.linalg.cholesky(covariance(OMEGA_TRUE, SIGMA_TRUE))
    y = [chol @ gen.standard_normal(len(TIMES)) + x @ np.array([0.0, 0.0, 0.0])[: x.shape[1]] for x in blocks]
    xn = [x[:, :2] for x in blocks]
    beta_n = np.linalg.solve(sum(x.T @ inverse @ x for x in xn), sum(x.T @ inverse @ yi for x, yi in zip(xn, y)))
    scores = [x.T @ inverse @ (yi - x_n @ beta_n) for x, yi, x_n in zip(blocks, y, xn)]
    score = np.sum(scores, axis=0)
    names = ["b0", "b1", "b2"]

    def statistic(info, subject_scores, total):
        answer = rust("operator", [{"parameters": names, "score": np.asarray(total).tolist(),
                                    "subject_scores": [np.asarray(s).tolist() for s in subject_scores],
                                    "information": np.asarray(info).tolist(), "tested": ["b2"],
                                    "levels": [ALPHA], "bootstrap": None}], "invariance")[0]
        return answer["result"]["statistic"]

    base = statistic(information, scores, score)
    rows = []
    for c in (0.0, 0.5, 2.0):
        # psi = phi + c phi^2 at phi = 0: dpsi/dphi = 1, d2psi/dphi2 = 2c. The score is unchanged; the
        # expected information is unchanged; the observed Hessian gains s_psi * 2c on the tested entry.
        observed = information.copy()
        observed[2, 2] += score[2] * 2 * c
        rows.append({"curvature_of_reparameterization": 2 * c,
                     "statistic_original": base,
                     "statistic_expected_information": statistic(information, scores, score),
                     "statistic_observed_hessian": statistic(observed, scores, score)})
    return {"subjects": n, "tested_score": float(score[2]), "rows": rows}


# ---------------------------------------------------------------------------------------------
# C. Boundary survey: chi-bar-square of one and two variance components
# ---------------------------------------------------------------------------------------------
def chi_bar_sf(weights, x):
    return float(sum(w * (chi2.sf(x, j) if j else float(x <= 0)) for j, w in enumerate(weights)))


def chi_bar_quantile(weights, level):
    low, high = 0.0, 100.0
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if chi_bar_sf(weights, mid) > level else (low, mid)
    return (low + high) / 2


def boundary_study():
    draws = 20_000 if SMOKE else 200_000
    rows = []
    rng = np.random.default_rng(195_005)
    for correlation in (0.0, 0.5, -0.5, 0.9):
        information = np.array([[1.0, correlation], [correlation, 1.0]])
        # Weights of the orthant: w_2 = P(z > 0) for z ~ N(0, I^-1), w_0 = P(score < 0) for N(0, I).
        r_estimator = -correlation  # the correlation of I^-1 for a 2x2 unit-diagonal matrix
        w2 = 0.25 + np.arcsin(r_estimator) / (2 * np.pi)
        w0 = 0.25 + np.arcsin(correlation) / (2 * np.pi)
        closed = [float(w0), float(1 - w0 - w2), float(w2)]
        # Monte Carlo cone projection: the active-face dimension of min_{theta >= 0} (z - theta)' I (z - theta).
        lower = np.linalg.cholesky(information)
        counts = np.zeros(3)
        statistics = np.empty(draws)
        for i in range(draws):
            z = np.linalg.solve(information, lower @ rng.standard_normal(2))  # z ~ N(0, I^-1)
            theta, _ = nnls(lower.T, lower.T @ z)
            counts[int((theta > 1e-12).sum())] += 1
            resid = lower.T @ (z - theta)
            statistics[i] = z @ information @ z - resid @ resid
        mc = (counts / draws).tolist()
        rows.append({
            "information_correlation": correlation, "closed_form_weights": closed, "monte_carlo_weights": mc,
            "max_weight_error": float(np.max(np.abs(np.array(mc) - closed))),
            "critical_value_chi_bar": chi_bar_quantile(closed, ALPHA),
            "critical_value_monte_carlo": float(np.quantile(statistics, 1 - ALPHA)),
            "critical_value_chi_square_2": float(chi2.isf(ALPHA, 2)),
            "critical_value_half_half_mixture_of_chi_square_1_and_2": chi_bar_quantile([0, 0.5, 0.5], ALPHA),
        })
    one = {"closed_form_weights": [0.5, 0.5], "critical_value_chi_bar": chi_bar_quantile([0.5, 0.5], ALPHA),
           "critical_value_chi_square_1": float(chi2.isf(ALPHA, 1))}
    return {"draws": draws, "one_component": one, "two_components": rows}


def main():
    started = time.perf_counter()
    report = {
        "schema": "mantra.critical-values-oracle/v1",
        "mode": args.mode,
        "alpha": ALPHA,
        "law": law_study(),
        "exact_linear_gaussian": exact_study(),
        "invariance": invariance_study(),
        "boundary": boundary_study(),
        "seconds": time.perf_counter() - started,
    }
    evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(REP, "oracle", args.mode), report)
    print("wrote", evidence_tier.report_path(REP, "oracle", args.mode))


if __name__ == "__main__":
    main()
