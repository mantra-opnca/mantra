#!/usr/bin/env python3
"""Check issue #202's population-prior evidence against SciPy, independently of the engine.

    python3 validation/scripts/verify_population_prior.py [ROOT]

Every density the report states is recomputed from its declaration with `scipy.stats` (the
inverse-Wishart with `scipy.stats.invwishart`); the NWPRI reading against the inverse-gamma NONMEM's
guide declares it to be; each inverse-Wishart reading's mode and mean against SciPy's and its
`E[Omega^-1]^-1` against the inverse of SciPy's Wishart mean of `Omega^-1`. Then the bounds the README
states: every estimator on the Gaussian update, `posterior_local` on `H_D + C^-1`, the prior from a
fit moving study B toward the pooled fit, and every refusal by name. Exits non-zero on a failure.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation/population_prior/reports/evidence.json"
STUDY = ROOT / "validation/population_prior/reports/study.json"
PROTOCOL = ROOT / "validation/population_prior/protocol.json"

# What the README and docs/population-priors.md state the frozen decision rules gave.
STATED_DECISIONS = {"D1": True, "D2": False, "D3": False}

DENSITY_TOLERANCE = 1e-9
UPDATE_TOLERANCE = 2e-4
PRECISION_TOLERANCE = 1e-8

failures = []


def claim(condition, message):
    if not condition:
        failures.append(message)


def normal_sd(mean, dispersion):
    (kind, value), = dispersion.items()
    if kind == "sd":
        return value
    if kind == "variance":
        return math.sqrt(value)
    if kind == "precision":
        return 1.0 / math.sqrt(value)
    if kind == "historical_se":
        return value["value"]
    if kind == "interval":
        half = 0.5 * (value["upper"] - value["lower"])
        return half / stats.norm.ppf(0.5 * (1.0 + value["probability"]))
    raise ValueError(kind)


def student_t_scale(nu, dispersion):
    (kind, value), = dispersion.items()
    return value if kind == "scale" else value * math.sqrt((nu - 2.0) / nu)


def scalar_oracle(factor, values):
    """-log p of a scalar factor at the model's own value of its parameter."""
    natural = values[factor["parameter"]]
    variable = natural if factor["measure"] == "natural" else math.log(natural)
    family = factor["family"]
    kind = family["kind"]
    truncated = factor.get("support") == "truncate_to_parameter_domain"
    if kind == "normal":
        sd = normal_sd(family["mean"], family["dispersion"])
        if truncated:
            return -stats.truncnorm.logpdf(variable, (0.0 - family["mean"]) / sd, np.inf,
                                           loc=family["mean"], scale=sd)
        return -stats.norm.logpdf(variable, family["mean"], sd)
    if kind == "lognormal":
        if "median" in family:
            mu, sigma = math.log(family["median"]), math.log(family["gsd"])
        else:
            mu, sigma = family["mu"], family["sigma"]
        return -stats.lognorm.logpdf(variable, sigma, scale=math.exp(mu))
    if kind == "student_t":
        nu = family["nu"]
        scale = student_t_scale(nu, family["dispersion"])
        density = stats.t(nu, loc=family["location"], scale=scale)
        log = density.logpdf(variable)
        if truncated:
            log -= math.log(density.sf(0.0))
        return -log
    if kind == "inverse_gamma":
        return -stats.invgamma.logpdf(variable, family["alpha"], scale=family["beta"])
    if kind == "beta":
        return -stats.beta.logpdf(variable, family["alpha"], family["beta"])
    raise ValueError(kind)


def gaussian_oracle(factor, values):
    point = [values[p] for p in factor["parameters"]]
    if factor["measure"] == "chart":
        point = [math.log(v) for v in point]
    if "covariance" in factor and factor["covariance"] is not None:
        covariance = np.array(factor["covariance"])
    else:
        covariance = np.linalg.inv(np.array(factor["precision"]))
    w = factor.get("precision_multiplier") or 1.0
    return -stats.multivariate_normal.logpdf(point, factor["mean"], covariance / w)


def scale_of(convention, matrix, df):
    matrix = np.array(matrix)
    q = matrix.shape[0]
    return df * matrix if convention == "nwpri" else (df + q + 1) * matrix


def inverse_wishart_oracle(factor, omega, effects):
    order = [effects.index(e) for e in factor["effects"]]
    declared_omega = np.array(omega)[np.ix_(order, order)]
    data = factor["input"]
    matrix = data.get("omega_p", data.get("matrix"))
    psi = scale_of(data["convention"], matrix, data["df"])
    return -stats.invwishart.logpdf(declared_omega, df=data["df"], scale=psi)


def protocol_digest(protocol):
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def verify_study(study):
    """The held-out run was made under the frozen protocol, and the decisions and findings the README
    states are what it measured (recomputed here from the per-arm summaries, not read from the page)."""
    protocol = json.loads(PROTOCOL.read_text())
    claim(protocol["frozen"] and protocol["frozen_digest"] == protocol_digest(protocol),
          "protocol.json is not frozen under its own digest")
    claim(study["phase"] == "held_out" and study["protocol_frozen"]
          and study["protocol_digest"] == protocol["frozen_digest"],
          "study.json is not the held-out run under the frozen protocol")
    arms = {s["id"]: s["summary"] for s in study["scenarios"]}
    for scenario in arms.values():
        for arm, entry in scenario.items():
            claim(entry["converged"] + entry["failed"] + entry["not_converged"] == entry["replicates"],
                  f"{arm}: a replicate left its arm's denominator")

    fixed = ("log_CL", "log_V", "log_Ka")
    variances = ("omega_ETA_CL", "omega_ETA_V", "omega_ETA_KA")
    s1 = arms["S1_calibrated"]["map"]["quantities"]
    d1 = all(0.92 <= s1[q]["coverage_all"] <= 0.975 for q in fixed)
    s7 = arms["S7_sequential"]
    distance = {arm: {q: v["mean_abs"] for q, v in s7[arm]["difference_from_pooled"].items()}
                for arm in s7 if arm != "pooled"}
    karlsson, by_n = distance["map_chart_omega_karlsson"], distance["map_chart_omega_n"]
    d2 = all(karlsson[q] <= 1.10 * by_n[q] for q in variances) and \
        all(karlsson[q] <= by_n[q] for q in fixed)
    d3 = all(distance["map_chart"][q] - distance["map_natural"][q] >= 0.05 for q in fixed)
    for rule, met in [("D1", d1), ("D2", d2), ("D3", d3)]:
        claim(met == STATED_DECISIONS[rule],
              f"{rule}: the held-out run gives {'met' if met else 'not met'}, the README states otherwise")

    # The findings the README states beside the decisions.
    s3 = arms["S3_sparse"]
    rate = lambda entry: entry["converged"] / entry["replicates"]
    claim(rate(s3["map"]) < 0.5 and rate(s3["mle"]) < 0.2 and rate(s3["map_full"]) == 1.0,
          "S3: a fixed-effect prior alone under half, unpenalized under a fifth, the full prior in all")
    claim(rate(s7["mle"]) < 0.5 and rate(s7["map_chart"]) < 0.5
          and 0.6 <= rate(s7["map_chart_omega_n"]) <= 0.75 and rate(s7["map_full"]) >= 0.95,
          "S7: completion rates are not as the README states")
    claim(all(distance["map_full"][q] == min(d[q] for d in distance.values()) for q in distance["map_full"]),
          "S7: map_full is not the closest to the pooled fit on every quantity")
    claim(all(abs(distance["map_chart"][q] - distance["map_natural"][q]) < 0.002 for q in fixed),
          "S7: chart and natural transport differ by 0.002 or more")
    claim(all(arms[s]["naive_held"]["quantities"][q]["coverage_all"] == 0.0
              for s in arms if "naive_held" in arms[s] for q in fixed),
          "the naive control covered a truth")
    s2 = arms["S2_conflicting"]
    claim(s2["map"]["quantities"]["log_CL"]["bias"] > 0.03 and abs(s2["mle"]["quantities"]["log_CL"]["bias"]) < 0.01
          and s2["map"]["quantities"]["log_CL"]["coverage_all"] < 0.9,
          "S2: the conflicting prior's bias and coverage are not as stated")
    s5 = arms["S5_misspecified"]
    claim(all(s5["map"]["quantities"][q]["coverage_all"] >= s5["mle"]["quantities"][q]["coverage_all"]
              for q in fixed), "S5: the MAP fit covers less than the unpenalized fit")
    s6 = arms["S6_boundary"]
    claim(s6["map"]["quantities"]["omega_ETA_KA"]["bias"] > 0.02
          and abs(s6["mle"]["quantities"]["omega_ETA_KA"]["bias"]) < 0.005,
          "S6: the inverse-Wishart's pull on the near-zero variance is not as stated")


def main():
    report = json.loads(REPORT.read_text())
    densities = report["densities"]
    values = densities["parameter_values"]
    for case in densities["cases"]:
        factor = case["factor"]
        if factor["kind"] == "scalar":
            expected = scalar_oracle(factor, values)
        elif factor["kind"] == "multivariate_normal":
            expected = gaussian_oracle(factor, values)
        else:
            expected = inverse_wishart_oracle(factor, densities["omega"], densities["omega_effects"])
        got = case["value"]
        claim(abs(got - expected) <= DENSITY_TOLERANCE * max(1.0, abs(expected)),
              f"{case['case']}: engine {got!r} against SciPy {expected!r}")

    nwpri = report["nwpri"]
    for row in nwpri["identity"]:
        expected = -stats.invgamma.logpdf(row["variance"], row["alpha"], scale=row["beta"])
        claim(abs(row["value"] - expected) <= DENSITY_TOLERANCE * max(1.0, abs(expected)),
              f"nwpri identity alpha={row['alpha']} beta={row['beta']} at {row['variance']}: "
              f"{row['value']!r} against the inverse-gamma's {expected!r}")
    for reading in nwpri["readings"]:
        details = reading["details"]
        psi = scale_of(reading["convention"], reading["matrix"], reading["df"])
        distribution = stats.invwishart(df=reading["df"], scale=psi)
        summaries = details["summaries"]
        claim(np.allclose(summaries["mode"], distribution.mode(), rtol=1e-12, atol=0),
              f"{reading['convention']}: mode")
        claim(np.allclose(summaries["mean"], distribution.mean(), rtol=1e-12, atol=0),
              f"{reading['convention']}: mean")
        precision_mean = stats.wishart(df=reading["df"], scale=np.linalg.inv(psi)).mean()
        claim(np.allclose(summaries["inverse_mean_precision"], np.linalg.inv(precision_mean),
                          rtol=1e-10, atol=0),
              f"{reading['convention']}: E[Omega^-1]^-1")
        if reading["convention"] == "nwpri":
            claim(np.allclose(summaries["inverse_mean_precision"], reading["matrix"], rtol=1e-12),
                  "nwpri: E[Omega^-1]^-1 is the declared omega_p")
        else:
            claim(np.allclose(summaries["mode"], reading["matrix"], rtol=1e-12),
                  "mode: the mode is the declared matrix")

    update = report["gaussian_update"]
    for row in update["estimators"]:
        claim(row["largest_relative_error"] <= UPDATE_TOLERANCE,
              f"{row['estimator']}: {row['largest_relative_error']:.2e} from the Gaussian update")
        claim(row["objective_is_likelihood_plus_prior"],
              f"{row['estimator']}: its objective is not the likelihood plus the prior")
    for point in update["path"]:
        claim(abs(point["a"] - point["a_update"]) <= UPDATE_TOLERANCE * (1 + abs(point["a_update"])),
              f"path at w={point['precision_multiplier']}: A off the update")

    posterior = report["posterior_local"]
    got, expected = np.array(posterior["precision"]), np.array(posterior["expected"])
    claim(np.max(np.abs(got - expected)) <= PRECISION_TOLERANCE * np.max(np.abs(expected)),
          "posterior_local's (A, B) precision is not H_D + C^-1")
    claim(posterior["posterior_outcome"] == "PositiveDefinite" and posterior["posterior_ridge"] == 0.0,
          "posterior_local took a ridge")
    claim(posterior["qualified"], "the prior-informed report is not qualified by posterior_local")

    sequential = report["sequential"]
    alone = max(abs(v) for v in sequential["study_b_alone_difference_in_pooled_se"])
    rows = {row["prior"]: max(abs(v) for v in row["difference_in_pooled_se"])
            for row in sequential["sequential"]}
    parameters_only = rows["chart (a, b)"]
    with_omega = rows["chart (a, b) + inverse-wishart on omega, nwpri, df 40"]
    claim(parameters_only < alone, "a prior from study A does not move study B toward the pooled fit")
    claim(with_omega < parameters_only, "carrying Omega as well does not move study B closer")

    for row in report["refusals"]:
        claim(row["refused"], f"{row['case']}: not refused as `{row['expected']}` ({row['message']})")

    if STUDY.exists():
        verify_study(json.loads(STUDY.read_text()))

    if failures:
        for failure in failures:
            print("FAIL:", failure)
        raise SystemExit(1)
    print(f"population prior evidence verified: {len(densities['cases'])} densities, "
          f"{len(nwpri['identity'])} NWPRI identities, {len(update['estimators'])} estimators, "
          f"{len(report['refusals'])} refusals"
          + (f", held-out study and decisions {STATED_DECISIONS}" if STUDY.exists() else ""))


if __name__ == "__main__":
    main()
