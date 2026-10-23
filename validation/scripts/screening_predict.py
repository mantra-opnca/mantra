#!/usr/bin/env python3
"""Predict a 20-replicate screening campaign from a screening report (issue #50).

Each cell of a campaign of `--campaign-replicates` per cell is drawn two ways from the report's
m replicates: by resampling whole replicates (an optimistic bound: what the report never saw
never happens) and by drawing every count a limit reads (recovery, false certainty,
indeterminate, class-or-indeterminate, three-compartment and negative-candidate preferences, the
retained envelope holding the truth, failures) from its Jeffreys posterior, Beta(k + 1/2,
m - k + 1/2) (a pessimistic bound: an unseen event keeps some probability, which a ceiling of one
in twenty feels). The campaign's limits are scored as the study scores them (`evaluate_limits` and
`graduation` in `population_screening_study.rs`, ported here and held to the report's own limit
outcomes before anything is predicted), so the result is each policy's probability of meeting
each limit and of graduating under the declared criterion. It is a screen, not the campaign.

    python3 validation/scripts/screening_predict.py REPORT [--draws N] [--campaign-replicates N]
                                                    [--seed N] [--output PATH]
"""

import argparse
import json
from pathlib import Path

import numpy as np

Z = 1.959963984540054
POLICY_ID = "population_screening_policy/"
FLAGS = ("recovery", "false_certainty", "indeterminate", "class_or_indeterminate", "three_compartment",
         "negative", "envelope")


def wilson_half(count, n):
    p = count / n
    return Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)


def ambiguous(scenario, information):
    klass = scenario.get("equivalence_class")
    if not klass:
        return False
    levels = klass.get("declared_at")
    return levels is None or {"subjects": information["subjects"], "samples": information["samples"]} in levels


def replicate_flags(row, policy):
    """The study's per-replicate flags for one policy (`summarize`); a failed replicate has none."""
    p = row["policies"].get(policy)
    if p is None:
        return {f: False for f in FLAGS} | {"negative": False}
    indeterminate = p["outcome"] == "geometrically_indeterminate"
    envelope = bool(p.get("retained_intended_use") and p["retained_intended_use"].get("truth_within_envelope"))
    return {
        "recovery": bool(p["recovered"]),
        "false_certainty": bool(p["false_certainty"]),
        "indeterminate": indeterminate,
        "class_or_indeterminate": indeterminate or p["outcome"] == "plausible_alternatives"
        or (p["outcome"] == "preferred" and len(p["preferred"]) > 1),
        "three_compartment": bool(p.get("three_compartment_preferred")),
        "negative": bool(p.get("negative_candidate_preferred")),
        "envelope": envelope,
    }


def cell_counts(scenario, cell, policies):
    """Counts per policy and flag over the cell's replicates, with the study's ambiguity rule."""
    rows = cell["replicates"]
    amb = ambiguous(scenario, cell["information"])
    counts = {}
    for policy in policies:
        flags = [replicate_flags(r, policy) for r in rows]
        c = {f: sum(fl[f] for fl in flags) for f in FLAGS}
        c["false_indeterminacy"] = 0 if amb else c["indeterminate"]
        c["class_or_indeterminate"] = c["class_or_indeterminate"] if amb else 0
        counts[policy] = c
    failed = sum(1 for r in rows if not r["evaluable"])
    return {"policies": counts, "failed": failed, "planned": len(rows)}


def evaluate_limits(scenario, cells, policies):
    """The study's `evaluate_limits`, vectorized over draws: each count is an array (or scalar)."""
    out = []
    highest, lowest = cells[-1], cells[0]
    n = highest["planned"]

    def rate(cell, policy, name):
        k = np.asarray(cell["policies"][policy][name], dtype=float)
        return k / cell["planned"], wilson_half(k, cell["planned"])

    def worst(policy, name):
        rates = np.stack([np.broadcast_to(rate(c, policy, name)[0], np.shape(rate(highest, policy, name)[0]))
                          for c in cells])
        return rates.max(axis=0)
    for policy in policies:
        for limit, threshold in scenario["limits_declared"].items():
            if limit == "recovery_floor_at_highest_information":
                value, met = rate(highest, policy, "recovery")[0], None
                met = value >= threshold
            elif limit == "false_certainty_ceiling":
                value = worst(policy, "false_certainty")
                met = value <= threshold
            elif limit == "false_indeterminacy_ceiling_at_highest_information":
                value = rate(highest, policy, "false_indeterminacy")[0]
                met = value <= threshold
            elif limit == "failure_fraction_ceiling":
                value = np.max(np.stack([np.asarray(c["failed"], dtype=float) / max(c["planned"], 1) for c in cells]),
                               axis=0)
                met = value <= threshold
            elif limit == "class_or_indeterminate_floor":
                value = rate(highest, policy, "class_or_indeterminate")[0]
                met = value >= threshold
            elif limit == "class_or_indeterminate_floor_at_lowest_information":
                value = rate(lowest, policy, "class_or_indeterminate")[0]
                met = value >= threshold
            elif limit == "intended_use_truth_within_retained_envelope_floor_at_highest_information":
                value = rate(highest, policy, "envelope")[0]
                met = value >= threshold
            elif limit == "three_compartment_preferred_ceiling":
                value = worst(policy, "three_compartment")
                met = value <= threshold
            elif limit == "negative_candidate_preferred_ceiling":
                value = worst(policy, "negative")
                met = value <= threshold
            else:
                raise SystemExit(f"limit {limit}")
            out.append({"scenario": scenario["id"], "policy": policy, "limit": limit, "value": value, "met": met})
        if scenario["family"] == "recoverable" and len(cells) > 1:
            low_rec = rate(lowest, policy, "recovery")[0]
            top_rec, top_rec_half = rate(highest, policy, "recovery")
            out.append({"scenario": scenario["id"], "policy": policy, "limit": "paired_information_recovery_does_not_fall",
                        "value": top_rec, "met": top_rec >= low_rec - top_rec_half})
            low_ind = rate(lowest, policy, "false_indeterminacy")[0]
            top_ind, top_ind_half = rate(highest, policy, "false_indeterminacy")
            out.append({"scenario": scenario["id"], "policy": policy,
                        "limit": "paired_information_indeterminacy_does_not_rise",
                        "value": top_ind, "met": top_ind <= low_ind + top_ind_half})
    del n
    return out


def graduation(limits, rule):
    """The study's `graduation` under preregistered ceilings: per geometric policy, whether it
    meets every counted limit (`attainable`: a limit some evaluated policy meets)."""
    keys = sorted({(l["scenario"], l["limit"]) for l in limits})
    met = {(l["policy"], l["scenario"], l["limit"]): np.asarray(l["met"]) for l in limits}
    policies = sorted({l["policy"] for l in limits})
    attainable = {k: np.any(np.stack([met[(p, *k)] for p in policies if (p, *k) in met]), axis=0) for k in keys}
    result = {}
    for policy in (p for p in policies if p.startswith(POLICY_ID)):
        counted = [k for k in keys if (policy, *k) in met]
        misses = sum(np.where(attainable[k] if rule == "attainable" else True, ~met[(policy, *k)], False)
                     for k in counted)
        result[policy] = misses
    return result


def check_against_report(study):
    """The port must reproduce every limit outcome the report holds."""
    policies = study["protocol"]["policies"] if "policies" in study["protocol"] else None
    mismatches = 0
    for scenario in study["scenarios"]:
        names = list(scenario["cells"][0]["policies"].keys())
        cells = [cell_counts(scenario, c, names) for c in scenario["cells"]]
        ours = {(l["policy"], l["limit"]): l for l in evaluate_limits(scenario, cells, names)}
        for l in scenario["limits"]:
            o = ours.get((l["policy"], l["limit"]))
            if o is None or abs(float(o["value"]) - l["value"]) > 1e-12 or bool(o["met"]) != l["met"]:
                mismatches += 1
                print(f"mismatch {scenario['id']} {l['policy']} {l['limit']}: report {l['value']} {l['met']}, port {o and (float(o['value']), bool(o['met']))}")
    del policies
    return mismatches


def replicate_arrays(scenario, cell, policies):
    """Per policy and flag, the cell's replicates as a 0/1 array (the counts `cell_counts` sums)."""
    amb = ambiguous(scenario, cell["information"])
    arrays = {}
    for policy in policies:
        flags = [replicate_flags(r, policy) for r in cell["replicates"]]
        a = {f: np.array([fl[f] for fl in flags], dtype=int) for f in FLAGS}
        a["false_indeterminacy"] = np.zeros_like(a["indeterminate"]) if amb else a["indeterminate"]
        if not amb:
            a["class_or_indeterminate"] = np.zeros_like(a["class_or_indeterminate"])
        arrays[policy] = a
    failed = np.array([0 if r["evaluable"] else 1 for r in cell["replicates"]], dtype=int)
    return arrays, failed


def predict(study, draws, campaign, seed, method):
    """`jeffreys`: every count from its own posterior (an unseen event keeps some probability, a
    pessimistic bound for ceilings that tolerate one or two). `resample`: whole replicates drawn
    with replacement from the report's (correlations kept, an unseen event never happens, an
    optimistic bound)."""
    rng = np.random.default_rng(seed)
    limits = []
    for scenario in study["scenarios"]:
        names = list(scenario["cells"][0]["policies"].keys())
        drawn = []
        for cell in scenario["cells"]:
            m = len(cell["replicates"])
            if method == "resample":
                arrays, failed = replicate_arrays(scenario, cell, names)
                index = rng.integers(0, m, size=(draws, campaign))
                drawn.append({"planned": campaign, "failed": failed[index].sum(axis=1),
                              "policies": {p: {f: a[index].sum(axis=1) for f, a in arrays[p].items()} for p in names}})
                continue
            observed = cell_counts(scenario, cell, names)

            def draw(k):
                p = rng.beta(k + 0.5, m - k + 0.5, size=draws)
                return rng.binomial(campaign, p)
            drawn.append({"planned": campaign, "failed": draw(observed["failed"]),
                          "policies": {p: {f: draw(c) for f, c in observed["policies"][p].items()}
                                       for p in names}})
        limits.extend(evaluate_limits(scenario, drawn, names))
    misses = graduation(limits, study.get("graduation", {}).get("criterion", {}).get("limits", "attainable"))
    per_limit = {}
    for l in limits:
        per_limit.setdefault(l["policy"], []).append(
            {"scenario": l["scenario"], "limit": l["limit"], "probability_met": float(np.mean(l["met"]))})
    return {
        policy: {
            "probability_graduates": float(np.mean(m == 0)),
            "expected_counted_misses": float(np.mean(m)),
            "limits_at_risk": sorted((x for x in per_limit[policy] if x["probability_met"] < 0.95),
                                     key=lambda x: x["probability_met"]),
        }
        for policy, m in misses.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--campaign-replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--output")
    args = parser.parse_args()
    study = json.loads(Path(args.report).read_text())
    mismatches = check_against_report(study)
    if mismatches:
        raise SystemExit(f"the port disagrees with the report on {mismatches} limit outcomes")
    result = {"report": args.report, "report_head": study.get("head"), "mode": study.get("mode"),
              "replicates_per_cell": len(study["scenarios"][0]["cells"][0]["replicates"]),
              "scenarios": [s["id"] for s in study["scenarios"]], "draws": args.draws,
              "campaign_replicates": args.campaign_replicates, "seed": args.seed,
              "methods": {method: predict(study, args.draws, args.campaign_replicates, args.seed, method)
                          for method in ("resample", "jeffreys")}}
    text = json.dumps(result, indent=1) + "\n"
    if args.output:
        Path(args.output).write_bytes(text.encode())
    for policy in result["methods"]["resample"]:
        low, high = result["methods"]["jeffreys"][policy], result["methods"]["resample"][policy]
        risky = ", ".join(f"{x['scenario']} {x['limit']} {x['probability_met']:.2f}" for x in high["limits_at_risk"][:3])
        print(f"{policy}: P(graduates) {low['probability_graduates']:.2f} to {high['probability_graduates']:.2f}, "
              f"expected counted misses {high['expected_counted_misses']:.2f} to {low['expected_counted_misses']:.2f}; "
              f"at risk (resampled): {risky or 'none'}")


if __name__ == "__main__":
    main()
