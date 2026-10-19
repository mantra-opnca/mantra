#!/usr/bin/env python3
"""Independent NumPy/SciPy oracle for issue #108's supported SIR provider.

Reads the retained-candidate reports written by the `sir_validation` example and the CLI
simulation-consumption artifacts, and re-derives, without sharing any production algorithm:
the proposal draw (Cholesky of the recorded proposal covariance, Box-Cox back-transform), the
importance weights and their normalization/ESS, the resampling law, the weighted second-moment and
Box-Cox/correlation-cap proposal updates, the resample summaries, the dOFV chi-square diagnostics
in both directions, denominator accounting, and one-draw-per-replicate simulation consumption.

The LaplaceContinuous objective itself is *not* re-derived here (there is no independent NumPy
Laplace implementation in this repository); dOFV is taken from the production objective and
checked only for internal consistency (draw objective vs candidate dOFV) and against chi-square.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

args = sys.argv[1:]
ROOT = Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
MODE = "full"
if "--mode" in args:
    MODE = args[args.index("--mode") + 1]
if MODE not in ("smoke", "full"):
    print(f"Error: unknown --mode {MODE!r}", file=sys.stderr)
    sys.exit(1)
SUFFIX = "_smoke" if MODE == "smoke" else ""
REPORTS = ROOT / "validation/sir/reports"
RUNS = json.load(open(REPORTS / f"sir_oracle_runs{SUFFIX}.json"))
STUDY = json.load(open(REPORTS / f"sir_study{SUFFIX}.json"))
OUTPUT = REPORTS / f"external_oracle{SUFFIX}.json"

FAILURES = []


def check(condition, message):
    if not condition:
        FAILURES.append(message)
    return bool(condition)


def close(a, b, rel=1e-8, abs_=1e-10):
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rel, atol=abs_))


def box_cox_inverse(value, transform):
    lam = transform["lambda"]
    if lam is None:
        return value
    if abs(lam) < 1e-5:
        shifted = math.exp(value)
    else:
        base = lam * value + 1.0
        if base <= 0:
            return None
        shifted = base ** (1.0 / lam)
    return shifted - transform["shift"]


def box_cox_forward(value, transform):
    lam = transform["lambda"]
    if lam is None:
        return value
    shifted = value + transform["shift"]
    if abs(lam) < 1e-5:
        return math.log(shifted)
    return (shifted**lam - 1.0) / lam


def box_cox_log_jacobian(values, transforms):
    total = 0.0
    for value, transform in zip(values, transforms):
        if transform["lambda"] is not None:
            total += (transform["lambda"] - 1.0) * math.log(value + transform["shift"])
    return total


def pearson(x, y):
    if len(x) < 2:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def fit_box_cox(samples, fitted):
    """PsN-style grid over [-3, 3] at resolution 0.2, maximizing the correlation between the sorted
    transformed sample and normal scores; near-identity (|lambda-1| < 0.2) collapses to identity."""
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[0]
    scores = stats.norm.ppf((np.arange(n) + 0.5) / n)
    transforms = []
    for column in range(samples.shape[1]):
        values = samples[:, column]
        minimum = min(values.min(), fitted[column])
        shift = max(1e-5 - minimum, 0.0)
        best = None
        for grid in range(31):
            lam = -3.0 + grid * 0.2
            transformed = np.sort([box_cox_forward(v, {"lambda": lam, "shift": shift}) for v in values])
            corr = pearson(transformed, scores)
            if corr is not None and (best is None or corr > best[0]):
                best = (corr, lam)
        if best is None or abs(best[1] - 1.0) < 0.2:
            transforms.append({"lambda": None, "shift": 0.0})
        else:
            transforms.append({"lambda": best[1], "shift": shift})
    return transforms


def dofv_checks(values, dimension, alpha, effective_n=None):
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    cdf = stats.chi2.cdf(ordered, dimension)
    forward = float(np.max(cdf - np.arange(n) / n))
    reverse = float(np.max((np.arange(n) + 1) / n - cdf))
    allowance = math.sqrt(math.log(1.0 / alpha) / (2.0 * (effective_n if effective_n is not None else n)))
    return {
        "forward_excess": forward,
        "reverse_excess": reverse,
        "allowance": allowance,
        "adequate": forward <= allowance,
        "significantly_below": reverse > allowance,
        "mean": float(np.mean(ordered)),
        "df_ratio": float(np.mean(ordered) / dimension),
    }


def omega_is_spd(natural, descriptors):
    entries = [natural[i] for i, d in enumerate(descriptors) if d["kind"] in ("omega_variance", "omega_covariance")]
    if not entries:
        return True
    m = int((math.sqrt(8 * len(entries) + 1) - 1) / 2)
    matrix = np.zeros((m, m))
    k = 0
    for i in range(m):
        for j in range(i + 1):
            matrix[i, j] = matrix[j, i] = entries[k]
            k += 1
    return bool(np.all(np.linalg.eigvalsh(matrix) > 0))


def outside_domain(natural, descriptors):
    for value, d in zip(natural, descriptors):
        if d["lower_bound"] is not None and value <= d["lower_bound"]:
            return True
        if d["upper_bound"] is not None and value >= d["upper_bound"]:
            return True
    return not omega_is_spd(natural, descriptors)


summary = {"runs": [], "study": [], "adaptation_checks": {"weighted_second_moment": 0, "resample_box_cox": 0}}
resample_law_z = []

for entry in RUNS["runs"]:
    report = entry["report"]
    label = f"{entry['fixture']}/{entry['arm']}"
    request = report["request"]
    uncertainty = report["uncertainty"]
    descriptors = uncertainty["parameters"]
    fitted = np.asarray(uncertainty["fitted_point"]["natural_values"], dtype=float)
    dimension = len(fitted)
    alpha = request["d_ofv"]["alpha"]
    run_summary = {"label": label, "iterations": []}
    previous = None
    for iteration in report["iterations"]:
        k = iteration["iteration"]
        tag = f"{label} iteration {k}"
        candidates = iteration["candidates"]
        check(len(candidates) == iteration["candidates_requested"], f"{tag}: retained candidate list length")
        proposal = iteration["proposal"]
        transforms = proposal["box_cox"]
        center = np.asarray(proposal["center"], dtype=float)
        covariance = np.asarray(proposal["covariance"], dtype=float)
        lower = np.linalg.cholesky(covariance)
        # 1. Proposal draw reconstruction and weights.
        log_weights = {}
        counts = {"evaluated": 0, "outside_declared_domain": 0, "evaluation_failed": 0}
        for c in candidates:
            z = np.asarray(c["standard_normal"], dtype=float)
            y = center + lower @ z
            natural = [box_cox_inverse(float(v), t) for v, t in zip(y, transforms)]
            disposition = c["disposition"]
            if disposition == "evaluated":
                counts["evaluated"] += 1
                check(None not in natural and close(natural, c["natural_values"], 1e-9, 1e-12), f"{tag}: candidate {c['attempt']} natural values are not center + L z back-transformed")
                log_q_y = -0.5 * float(z @ z)
                log_q_natural = log_q_y + box_cox_log_jacobian(natural, transforms)
                check(close(log_q_natural, c["log_q_natural"], 1e-9, 1e-9), f"{tag}: candidate {c['attempt']} log q natural")
                if request["measure"] == "natural":
                    expected = -0.5 * c["d_ofv"] - log_q_natural
                elif request["measure"] == "transformed_space_compatibility":
                    expected = -0.5 * c["d_ofv"] - log_q_y
                else:
                    expected = None
                if expected is not None:
                    check(close(expected, c["log_weight"], 1e-9, 1e-9), f"{tag}: candidate {c['attempt']} log weight")
                log_weights[c["attempt"]] = c["log_weight"]
            else:
                counts[disposition] += 1
                check(c["normalized_weight"] == 0.0 and c["log_weight"] is None, f"{tag}: failed candidate {c['attempt']} must carry zero weight")
                if disposition == "outside_declared_domain":
                    invalid = None in natural or outside_domain([v for v in natural], descriptors)
                    check(invalid, f"{tag}: candidate {c['attempt']} reported outside the domain but its natural vector is valid")
        check(counts["evaluated"] == iteration["candidates_successful"], f"{tag}: successful count")
        check(counts["outside_declared_domain"] == iteration["candidates_outside_domain"], f"{tag}: outside-domain count")
        check(counts["evaluation_failed"] == iteration["candidates_evaluation_failed"], f"{tag}: evaluation-failed count")
        # 2. Normalization and ESS.
        attempts = sorted(log_weights)
        lw = np.array([log_weights[a] for a in attempts])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        by_attempt = dict(zip(attempts, w))
        check(all(close(by_attempt.get(c["attempt"], 0.0), c["normalized_weight"], 1e-9, 1e-14) for c in candidates), f"{tag}: normalized weights")
        check(close(1.0 / np.sum(w**2), iteration["effective_sample_size"], 1e-9), f"{tag}: ESS")
        check(close(w.max(), iteration["maximum_normalized_weight"], 1e-9), f"{tag}: maximum normalized weight")
        # 3. Resample: membership, denominators, law.
        sources = iteration["resample_source_attempts"]
        cand_by_attempt = {c["attempt"]: c for c in candidates}
        check(all(cand_by_attempt[s]["disposition"] == "evaluated" for s in sources), f"{tag}: resampled a failed candidate")
        check(close([2 * 0 + cand_by_attempt[s]["d_ofv"] for s in sources], iteration["resample_d_ofv_values"], 1e-12, 1e-12), f"{tag}: resample dOFV values are their source candidates'")
        if request["resampling"] == "capped_no_replacement":
            check(len(set(sources)) == len(sources), f"{tag}: capped resampling repeated a candidate")
        else:
            sq = float(np.sum(w**2))
            var = float(np.sum(w**3) - sq**2)
            selected = np.array([by_attempt[s] for s in sources])
            if var > 0:
                z_stat = (selected.mean() - sq) / math.sqrt(var / len(sources))
                resample_law_z.append({"label": tag, "z": float(z_stat)})
                check(abs(z_stat) < 4.5, f"{tag}: resampling law E[w_selected] = sum w^2 violated (z={z_stat:.2f})")
        # 4. dOFV diagnostics in both directions.
        proposal_d = [c["d_ofv"] for c in candidates if c["disposition"] == "evaluated"]
        n_resample = len(iteration["resample_d_ofv_values"])
        ess_resample = 1.0 / np.sum(w**2)
        for name, values, block, n_eff in (
            ("proposal", proposal_d, iteration["proposal_d_ofv"], len(proposal_d)),
            ("resample", iteration["resample_d_ofv_values"], iteration["resample_d_ofv"], 1.0 / (1.0 / n_resample + 1.0 / ess_resample)),
        ):
            expected = dofv_checks(values, dimension, alpha, n_eff)
            check(close(n_eff, block["dkw_effective_sample_size"], 1e-9), f"{tag}: {name} DKW effective sample size")
            check(close(expected["allowance"], block["qualification"]["one_sided_dkw_allowance"], 1e-9), f"{tag}: {name} DKW allowance")
            check(expected["adequate"] == block["qualification"]["cdf_adequate"], f"{tag}: {name} forward adequacy flag")
            check(expected["significantly_below"] == block["significantly_below_chi_square"], f"{tag}: {name} reverse flag")
            check(close(expected["forward_excess"], block["qualification"]["maximum_chi_square_cdf_excess_over_empirical"], 1e-8, 1e-10), f"{tag}: {name} forward excess")
            check(close(expected["reverse_excess"], block["maximum_empirical_cdf_excess_over_chi_square"], 1e-8, 1e-10), f"{tag}: {name} reverse excess")
            check(close(expected["df_ratio"], block["empirical_df_ratio"], 1e-9), f"{tag}: {name} df ratio")
        check(iteration["proposal_under_dispersed"] == iteration["proposal_d_ofv"]["significantly_below_chi_square"], f"{tag}: under-dispersed flag is the reverse statistic")
        # 5. Proposal update from the previous iteration.
        if previous is not None:
            prev_it, prev_w = previous
            adaptation = request["adaptation"]["kind"]
            factor = proposal["variance_inflation"]
            if adaptation == "weighted_second_moment":
                xs = np.array([cand_by_attempt_prev["natural_values"] for cand_by_attempt_prev in prev_it["candidates"] if cand_by_attempt_prev["disposition"] == "evaluated"])
                ws = np.array([prev_w[c["attempt"]] for c in prev_it["candidates"] if c["disposition"] == "evaluated"])
                dev = xs - fitted
                moment = (dev * ws[:, None]).T @ dev
                check(close(center, fitted, 1e-12, 1e-12), f"{tag}: adapted proposal must stay centred at the fitted point")
                check(close(covariance / factor, moment, 1e-6, 1e-12), f"{tag}: weighted second-moment update")
                summary["adaptation_checks"]["weighted_second_moment"] += 1
            elif adaptation == "resample_box_cox":
                resampled = np.array([cand_prev["natural_values"] for cand_prev in (
                    {c["attempt"]: c for c in prev_it["candidates"]}[s] for s in prev_it["resample_source_attempts"])])
                expected_transforms = fit_box_cox(resampled, fitted)
                check(
                    all(
                        (a["lambda"] is None and b["lambda"] is None)
                        or (a["lambda"] is not None and b["lambda"] is not None and abs(a["lambda"] - b["lambda"]) < 1e-9 and abs(a["shift"] - b["shift"]) < 1e-9)
                        for a, b in zip(expected_transforms, transforms)
                    ),
                    f"{tag}: Box-Cox transforms fitted from the resample",
                )
                transformed = np.array([[box_cox_forward(v, t) for v, t in zip(row, expected_transforms)] for row in resampled])
                cov = np.cov(transformed, rowvar=False, ddof=1)
                cap = request["adaptation"].get("correlation_cap")
                if cap is not None:
                    d = np.sqrt(np.diag(cov))
                    corr = cov / np.outer(d, d)
                    for i in range(len(d)):
                        for j in range(i):
                            if abs(corr[i, j]) > cap:
                                cov[i, j] = cov[j, i] = math.copysign(cap, corr[i, j]) * d[i] * d[j]
                center_expected = [box_cox_forward(float(v), t) for v, t in zip(fitted, expected_transforms)]
                check(close(center, center_expected, 1e-9, 1e-12), f"{tag}: Box-Cox centre")
                check(close(covariance / factor, cov, 1e-6, 1e-10), f"{tag}: Box-Cox-space sample covariance with correlation cap")
                summary["adaptation_checks"]["resample_box_cox"] += 1
        run_summary["iterations"].append({"iteration": k, "ess": iteration["effective_sample_size"], "resample_df_ratio": iteration["resample_d_ofv"]["empirical_df_ratio"]})
        previous = (iteration, by_attempt)
    # 6. Final resample -> provider-neutral report and summaries.
    last = report["iterations"][-1]
    draws = uncertainty["draws"]
    cand_last = {c["attempt"]: c for c in last["candidates"]}
    check(len(draws) == len(last["resample_source_attempts"]) == uncertainty["counts"]["requested"] == uncertainty["counts"]["successful"], f"{label}: draw count")
    check(uncertainty["counts"]["failed"] == 0, f"{label}: resample failures")
    base_ok = True
    for index, (draw, source) in enumerate(zip(draws, last["resample_source_attempts"])):
        cand = cand_last[source]
        base_ok &= draw["draw"] == index and draw["status"] == "ok"
        base_ok &= close(draw["natural_values"], cand["natural_values"], 0, 0) and close(draw["coordinates"], cand["coordinates"], 0, 0)
        base_ok &= close(draw["standard_normal"], cand["standard_normal"], 0, 0)
        base_ok &= close(draw["d_ofv"], cand["d_ofv"], 1e-12, 1e-12) and close(draw["d_ofv"], 2 * draw["delta_objective"], 1e-12, 1e-12)
    check(base_ok, f"{label}: draw i is resampled candidate i with consistent dOFV")
    rows = np.array([d["natural_values"] for d in draws])
    for j, ps in enumerate(uncertainty["parameter_summaries"]):
        col = rows[:, j]
        nat = ps["natural"]
        check(close(np.std(col, ddof=1) ** 2, nat["variance"], 1e-9, 1e-14), f"{label}: {ps['descriptor']['parameter']} resample variance")
        check(close(np.median(col), nat["median"], 1e-9, 1e-14), f"{label}: {ps['descriptor']['parameter']} median")
        for q in nat["quantiles"]:
            check(close(np.quantile(col, q["probability"], method="linear"), q["value"], 1e-9, 1e-14), f"{label}: {ps['descriptor']['parameter']} quantile {q['probability']}")
        if ps["relative_standard_error_percent"] is not None:
            check(close(100 * np.std(col, ddof=1) / abs(fitted[j]), ps["relative_standard_error_percent"], 1e-9), f"{label}: {ps['descriptor']['parameter']} RSE")
    check(close(np.cov(rows, rowvar=False), uncertainty["natural_matrix_summary"]["covariance"], 1e-8, 1e-14), f"{label}: resample covariance")
    # 7. Denominators across iterations.
    counts = report["candidate_counts"]
    screening = report["first_proposal_screening"]
    rejected = [a for a in screening if not a["accepted"]]
    requested = sum(it["candidates_requested"] for it in report["iterations"]) + sum(a["candidates_requested"] for a in rejected)
    check(counts["requested"] == requested == counts["evaluated"], f"{label}: requested denominator")
    check(counts["requested"] == counts["successful"] + counts["outside_declared_domain"] + counts["evaluation_failed"], f"{label}: denominators add up")
    # 8. First-proposal screening: re-derive each attempt's flag and the width progression.
    if request["first_proposal"]["kind"] == "screen_and_inflate":
        policy = request["first_proposal"]
        check(len(screening) >= 1 and screening[-1]["accepted"] and not any(a["accepted"] for a in screening[:-1]), f"{label}: exactly the last screening attempt is accepted")
        for a in screening:
            flag = a["maximum_empirical_cdf_excess_over_chi_square"] is not None and a["maximum_empirical_cdf_excess_over_chi_square"] > a["dkw_allowance"]
            check(flag == a["significantly_below_chi_square"], f"{label}: screening attempt {a['attempt']} flag")
            check(close(a["dkw_allowance"], math.sqrt(math.log(1.0 / alpha) / (2.0 * a["candidates_successful"])), 1e-9), f"{label}: screening attempt {a['attempt']} allowance")
        for prev, nxt in zip(screening[:-1], screening[1:]):
            factor = min(max(dimension / prev["mean_d_ofv"], 1.25), policy["maximum_factor"])
            check(close(nxt["variance_inflation"], prev["variance_inflation"] * factor, 1e-9), f"{label}: screening width progression after attempt {prev['attempt']}")
        check(close(report["iterations"][0]["proposal"]["variance_inflation"], screening[-1]["variance_inflation"], 1e-12), f"{label}: iteration 1 uses the accepted attempt's proposal")
        summary.setdefault("screening", []).append({"label": label, "attempts": len(screening)})
    else:
        check(screening == [], f"{label}: screening record without a screening policy")
    summary["runs"].append(run_summary)

summary["resampling_law_z_scores"] = resample_law_z

# ---- Study-level aggregates -------------------------------------------------------------------
for fixture in STUDY["fixtures"]:
    dimension = fixture["dimension"]
    for arm in fixture["arms"]:
        finals = [run["iterations"][-1] for run in arm["runs"]]
        alls = [it for run in arm["runs"] for it in run["iterations"]]
        adequate = [bool(it["resample_cdf_adequate"]) for it in alls]
        # Re-derive adequacy/df from the raw dOFV values so the study table is not taken on trust.
        recomputed = []
        for it in alls:
            n_res = len(it["resample_d_ofv_values"])
            check_values = dofv_checks(it["resample_d_ofv_values"], dimension, 0.01, 1.0 / (1.0 / n_res + 1.0 / it["effective_sample_size"]))
            recomputed.append(check_values["adequate"])
            check(check_values["adequate"] == it["resample_cdf_adequate"], f"{fixture['fixture']}/{arm['arm']}: study adequacy flag")
            check(close(check_values["df_ratio"], it["resample_empirical_df_ratio"], 1e-9), f"{fixture['fixture']}/{arm['arm']}: study df ratio")
            check(check_values["significantly_below"] == it["resample_significantly_below_chi_square"], f"{fixture['fixture']}/{arm['arm']}: study reverse flag")
        sd_by_seed = np.array([[p["natural_sd"] for p in run["final_parameter_summaries"]] for run in arm["runs"]], dtype=float)
        summary["study"].append({
            "fixture": fixture["fixture"],
            "arm": arm["arm"],
            "runs": len(arm["runs"]),
            "resample_adequate_fraction_all_iterations": float(np.mean(adequate)),
            "final_resample_adequate_fraction": float(np.mean([bool(f["resample_cdf_adequate"]) for f in finals])),
            "final_mean_df_ratio": float(np.mean([f["resample_empirical_df_ratio"] for f in finals])),
            "final_df_ratio_min": float(np.min([f["resample_empirical_df_ratio"] for f in finals])),
            "final_df_ratio_max": float(np.max([f["resample_empirical_df_ratio"] for f in finals])),
            "final_proposal_under_dispersed_fraction": float(np.mean([bool(f["proposal_under_dispersed"]) for f in finals])),
            "final_significantly_below_fraction": float(np.mean([bool(f["resample_significantly_below_chi_square"]) for f in finals])),
            "final_mean_ess": float(np.mean([f["effective_sample_size"] for f in finals])),
            "final_mean_max_weight": float(np.mean([f["maximum_normalized_weight"] for f in finals])),
            "sd_cv_across_seeds": (np.std(sd_by_seed, axis=0, ddof=1) / np.mean(sd_by_seed, axis=0)).tolist() if len(arm["runs"]) > 1 else None,
            "mean_sd": np.mean(sd_by_seed, axis=0).tolist(),
        })

# ---- PsN-style per-iteration table: proposal vs resample apparent df -------------------------
# The empirical df of a sample is mean(dOFV). Importance resampling concentrates mass where the
# target is, so for a proposal at least as wide as the target the resample's apparent df must be
# below the proposal's at every iteration; for an under-dispersed proposal the weights pull
# outward and the relation reverses. Both directions are recomputed here from raw dOFV values.
NOT_UNDER = {"block_covariance_weighted_adaptation", "block_covariance_no_adaptation", "full_observed_geometry_weighted_adaptation", "omega_sd_inflated_1_5"}
UNDER = {"under_dispersed_proposal_control"}
summary["per_iteration_df"] = []
for fixture in STUDY["fixtures"]:
    dimension = fixture["dimension"]
    for arm in fixture["arms"]:
        iterations = len(arm["runs"][0]["iterations"])
        table = []
        for k in range(iterations):
            proposal_df = []
            resample_df = []
            for run in arm["runs"]:
                it = run["iterations"][k]
                resample_df.append(float(np.mean(it["resample_d_ofv_values"])) / dimension)
                proposal_df.append(it["proposal_mean_d_ofv"] / dimension)
            fewer = float(np.mean([r < p for r, p in zip(resample_df, proposal_df)]))
            table.append({"iteration": k + 1, "proposal_df_ratio": float(np.mean(proposal_df)), "resample_df_ratio": float(np.mean(resample_df)), "fraction_resample_below_proposal": fewer})
            if arm["arm"] in NOT_UNDER:
                check(fewer >= 0.9, f"{fixture['fixture']}/{arm['arm']} iteration {k + 1}: resample df not below proposal df in {fewer:.0%} of seeds")
            if arm["arm"] in UNDER:
                check(fewer == 0.0, f"{fixture['fixture']}/{arm['arm']} iteration {k + 1}: an under-dispersed proposal's resample df must exceed the proposal's")
        summary["per_iteration_df"].append({"fixture": fixture["fixture"], "arm": arm["arm"], "iterations": table})

# ---- Simulation consumption (CLI artifacts) ---------------------------------------------------
simulation_path = REPORTS / "sir_simulation.json"
uncertainty_path = REPORTS / "sir_uncertainty.json"
if simulation_path.exists() and uncertainty_path.exists():
    simulation = json.load(open(simulation_path))
    uncertainty = json.load(open(uncertainty_path))
    consumed = simulation["consumed_draws"]
    check(len(consumed) == len(uncertainty["draws"]), "simulation: one consumed draw per resample draw")
    check(all(c["replicate"] == i == c["source_draw"] for i, c in enumerate(consumed)), "simulation: replicate i consumes draw i")
    check(all(close(c["natural_values"], d["natural_values"], 0, 0) and close(c["coordinates"], d["coordinates"], 0, 0) for c, d in zip(consumed, uncertainty["draws"])), "simulation: consumed vectors are the draws, unmodified")
    check(simulation["source"]["provider"] == "sir" and simulation["source"]["draw_construction"] == "sampling_importance_resampling", "simulation: provider provenance")
    summary["simulation_consumption"] = {"replicates": len(consumed), "provider": simulation["source"]["provider"]}
else:
    check(False, "simulation consumption artifacts are missing (run the CLI recipe first)")

summary["failures"] = FAILURES
summary["passed"] = not FAILURES
json.dump(summary, open(OUTPUT, "w", newline="\n"), indent=2)
if FAILURES:
    print(f"SIR oracle FAILED with {len(FAILURES)} discrepancies; first 10:", file=sys.stderr)
    for message in FAILURES[:10]:
        print("  -", message, file=sys.stderr)
    sys.exit(1)
print(f"SIR oracle passed: {len(RUNS['runs'])} retained runs, {len(summary['study'])} study arms -> {OUTPUT}")
