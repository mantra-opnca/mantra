#!/usr/bin/env python3
"""Render the inter-occasion variability study's report-backed numbers into
`validation/iov/README.md` (issue #174): the schedule gallery and oracle comparison, the
`joint_laplace` and `structural_marginalization` evidence, the five-treatment comparison, the composed
treatment, the K = 181 Ka regimen, the variance-component study, the screening comparison, the
shrinkage designs and the cohort timings. Each block is written from the committed reports named in
its function; a claim the page makes about a table's shape is asserted here, so a rerun that breaks it
fails `--check` instead of leaving stale prose. `--check` writes nothing and fails when the page is out
of date.

    python3 validation/scripts/render_iov.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = None


def report(name):
    return json.loads((LAYER / "reports" / name).read_text())


def need(condition, message):
    if not condition:
        raise SystemExit(f"validation/iov/README.md: {message}; rewrite the prose around this block")


def sci(value, digits=2):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def signed(value, digits=3):
    return f"{value:+.{digits}f}".replace("-", "−")


def minus(value, digits=3):
    return f"{value:.{digits}f}".replace("-", "−")


def pct(value, digits=0):
    return f"{100 * value:.{digits}f}%"


# --------------------------------------------------------------------------------------------
# §1 Occasion schedules
# --------------------------------------------------------------------------------------------

TRIGGERS = {
    "every_dose": "every dose",
    "every_2nd_dose": "every 2nd dose",
    "every_3rd_dose": "every 3rd dose",
    "administration_change": "administration change",
    "formulation_change": "formulation change",
    "period_change": "period change",
    "period_occurrence": "period occurrence",
}
MUTATIONS = {
    "sharing_swapped": "pooled and independent sharing swapped",
    "change_as_occurrence": "series change treated as series occurrence",
    "nth_off_by_one": "`every_nth` counted off by one",
    "policy_swapped": "`own_occasion` and `join_first` swapped",
    "trigger_in_previous_occasion": "trigger record kept in the previous occasion",
    "missing_counts_as_included": "missing observations counted as included",
}


def rule_text(rule):
    trigger = rule["trigger"]
    kind = trigger["kind"]
    if kind == "dose":
        if trigger.get("every_nth"):
            what = f"every {trigger['every_nth']}{'nd' if trigger['every_nth'] == 2 else 'th'} dose"
        elif trigger.get("tag_change"):
            what = f"{trigger['tag_change']} change"
        elif trigger.get("administration_change"):
            what = "route change"
        else:
            what = "every dose"
    elif kind == "series_change":
        what = "series change"
    else:
        what = kind.replace("_", " ")
    sharing = "independent" if rule["sharing"]["mode"] == "independent" else "pooled"
    return f"{what}, {sharing}, `{rule['before_first_boundary']}`"


def gallery_block():
    gallery = report("occasion_gallery.json")
    rows = []
    for case in gallery["cases"]:
        schedule = case["schedule"]
        if "error" in schedule:
            rows.append([f"`{case['name']}`", case["description"], rule_text(case["rule"]), "—", "—",
                         "explicit rejection", "", ""])
            continue
        counts = {}
        for group in schedule["groups"]:
            counts[group["informativeness"]] = counts.get(group["informativeness"], 0) + 1
        rows.append(
            [
                f"`{case['name']}`",
                case["description"],
                rule_text(case["rule"]),
                str(len(schedule["occasions"])),
                str(len(schedule["groups"])),
                str(counts.get("directly_observed", 0)),
                str(counts.get("carry_over_only", 0)),
                str(counts.get("structurally_non_informative", 0)),
            ]
        )
    return table(
        ["Case", "Design", "Rule", "Occasions", "Groups", "Directly observed", "Carry-over only", "Non-informative"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def gallery_prose():
    gallery = report("occasion_gallery.json")
    case = next(c for c in gallery["cases"] if c["name"] == "sparse/every_dose_own_baseline")
    groups = case["schedule"]["groups"]
    counts = {}
    for group in groups:
        counts[group["informativeness"]] = counts.get(group["informativeness"], 0) + 1
    own = counts.get("directly_observed", 0)
    carry = counts.get("carry_over_only", 0)
    none = counts.get("structurally_non_informative", 0)
    return (
        f"The complex design makes the identifiability question concrete. Re-rolling at every dose of a "
        f"sparsely sampled regimen yields {len(groups)} groups, and **{carry + none} of them have no sample "
        f"of their own**: {carry} can reach the likelihood only through carry-over, and {none} cannot reach "
        "it at all. Coarsening the rule (every 2nd dose) or pooling by a scientific key (formulation, "
        "route) changes the number of groups a subject draws, and how many of them the data can inform, "
        "without touching the data."
    )


def oracle_table():
    comparison = report("occasion_oracle_comparison.json")
    gallery = report("occasion_gallery.json")
    sums = {}
    policies = set()
    for row in comparison["by_rule"]:
        if row["category"] != "randomized":
            continue
        trigger, sharing, policy = row["rule"].split("/")
        policies.add(policy)
        entry = sums.setdefault((trigger, sharing), [0, 0, 0, 0])
        for index, key in enumerate(["cases", "accepted", "rejected", "agree"]):
            entry[index] += row[key]
    rows = []
    for (trigger, sharing), (cases, accepted, rejected, agree) in sorted(
        sums.items(), key=lambda item: (list(TRIGGERS).index(item[0][0]), item[0][1])
    ):
        rows.append([TRIGGERS[trigger], sharing, str(cases), str(accepted), str(rejected), f"{agree}/{cases}"])
    named = sum(1 for row in comparison["by_rule"] if row["category"] != "randomized")
    rows.append(
        [f"**All, including the {len(gallery['cases'])} named cases**", "", f"**{comparison['total_cases']}**", "", "",
         f"**{comparison['agreeing_cases']}/{comparison['total_cases']}**"]
    )
    need(named == len(gallery["cases"]), "the named cases no longer match the gallery")
    return table(
        ["Trigger", "Sharing", f"Cases ({len(policies)} policies × {gallery['random_subjects']} subjects)",
         "Accepted", "Explicit rejections", "Oracle agreement"],
        ["---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def oracle_prose():
    comparison = report("occasion_oracle_comparison.json")
    gallery = report("occasion_gallery.json")
    policies = {row["rule"].split("/")[2] for row in comparison["by_rule"] if row["category"] == "randomized"}
    return (
        f"`validation/scripts/verify_iov_occasion_oracle.py` reimplements the documented semantics from the "
        "compiled records alone and compares record-to-group assignment, group labels and occasion lists, "
        f"informativeness, and explicit rejections. It covers the {len(gallery['cases'])} named cases above "
        f"plus a seeded randomized sweep of {gallery['random_subjects']} subjects (3–15 records each, with "
        "timestamp ties, IV/extravascular doses, tablet/solution/unrecorded formulations, "
        "observed/censored/missing samples, and period A/B/C/unrecorded series events) under every "
        f"trigger × sharing × pre-boundary policy ({len(policies)} policies)."
    )


def mutation_table():
    comparison = report("occasion_oracle_comparison.json")
    rows = []
    for item in comparison["mutation_sensitivity"]:
        need(item["disagreeing_cases"] > 0, f"mutation {item['mutation']} is no longer detected")
        rows.append([MUTATIONS[item["mutation"]], str(item["disagreeing_cases"])])
    return table(["Mutation (plausible wrong implementation)", "Disagreeing cases"], ["---", "---:"], rows)


# --------------------------------------------------------------------------------------------
# §2 joint_laplace and §3 structural_marginalization
# --------------------------------------------------------------------------------------------


def accuracy_table():
    evidence = report("joint_laplace_evidence.json")
    rows = []
    previous = None
    for item in evidence["accuracy_vs_sampling_density"]:
        need(item["analytic"]["converged"] and item["generic_ode"]["converged"], "a kernel no longer converges")
        analytic, ode = item["analytic"]["relative_error"], item["generic_ode"]["relative_error"]
        need(previous is None or (analytic < previous[0] and ode < previous[1]),
             "relative error no longer improves monotonically with density")
        previous = (analytic, ode)
        rows.append([str(item["observations"]), f"{analytic:.3f}",
                     f"{ode:.4f}"])
    return table(
        ["Observations/occasion", "Analytical: relative error", "generic_ode: relative error"],
        ["---:", "---:", "---:"],
        rows,
    )


def accuracy_note():
    evidence = report("joint_laplace_evidence.json")
    first = evidence["accuracy_vs_sampling_density"][0]["analytic"]
    return (
        f"The observations=1 analytical figure divides by a reference NLL near zero "
        f"(`{minus(first['reference_nll'], 3)}`), which inflates the *relative* number without a large "
        f"*absolute* one (`|{minus(first['laplace_nll'], 3)} - ({minus(first['reference_nll'], 3)})| = "
        f"{abs(first['laplace_nll'] - first['reference_nll']):.3f}`); this is a caveat on this specific cell, "
        "not a discrepancy between kernels."
    )


def cross_kernel_prose():
    evidence = report("joint_laplace_evidence.json")
    worst = max(item["max_abs_mode_difference"] for item in evidence["cross_kernel_mode_agreement"])
    return (
        f"The recovered `[eta, kappa]` mode agrees to within `{sci(worst, 1)}` at every density — two "
        "independent numerical pathways (closed-form `propagate` vs. diffsol's BDF integration through "
        "the forward-over-forward augmented second-order solve) landing on the same answer."
    )


def recovery_table(evidence):
    recovery = evidence["multi_occasion_recovery"]
    rows = []
    for index, (true, got) in enumerate(zip(recovery["true_kappa"], recovery["recovered_kappa"]), start=1):
        rows.append([str(index), minus(true, 2), minus(got, 3), f"{100 * (1 - got / true):.0f}%"])
    return table(
        ["Occasion", "True κ", "Recovered κ", "Shrinkage toward the prior mean"],
        ["---:", "---:", "---:", "---:"],
        rows,
    )


def joint_recovery_table():
    evidence = report("joint_laplace_evidence.json")
    need(evidence["multi_occasion_recovery"]["converged"], "the K=4 recovery no longer converges")
    return recovery_table(evidence)


def sm_accuracy_prose():
    sm = report("structural_marginalization_evidence.json")["accuracy_vs_sampling_density"]
    jl = report("joint_laplace_evidence.json")["accuracy_vs_sampling_density"]
    for a, b in zip(sm, jl):
        need(abs(a["relative_error"] - b["analytic"]["relative_error"]) < 1e-9,
             "structural_marginalization no longer tracks joint_laplace's accuracy")
    errors = ", ".join(f"{item['relative_error']:.3f}" for item in sm)
    agreements = [item["joint_laplace_relative_agreement"] for item in sm]
    return (
        f"`structural_marginalization`'s accuracy against the independent 2D quadrature oracle exactly tracks "
        f"`joint_laplace`'s own numbers from §2 ({errors}) — expected, since it is solving the identical "
        "reduced 2D problem. The load-bearing number is the second line: agreement with `joint_laplace`'s "
        f"own `laplace_nll` on the full, untruncated K=2 subject is at most `{sci(max(agreements), 2)}` "
        "relative — machine-precision confirmation of the exact-cancellation derivation, not a coincidence "
        "of this particular design."
    )


def sm_cost_prose():
    rows = report("structural_marginalization_evidence.json")["dimensionality_reduction_vs_trailing_groups"]
    reduced = {row["reduced_latent_dimension"] for row in rows}
    need(len(reduced) == 1, "the reduced width is no longer constant")
    full = [row["full_latent_dimension"] for row in rows]
    return (
        f"`structural_marginalization`'s Newton search runs at a constant latent width of {reduced.pop()} "
        "(`q=1, K'=1, r=1`) regardless of `m`, while `joint_laplace`'s width on the same subject grows "
        f"linearly (`q + (1+m)r`, reaching {max(full)} at `m={rows[-1]['trailing_non_informative_occasions']}`) "
        "— the concrete cost evidence RQ1 asks for, and the reason this strategy exists at all given §2 "
        "already shows `joint_laplace` computes the same answer for free."
    )


def sm_multi_prose():
    recovery = report("structural_marginalization_evidence.json")["multi_group_recovery"]
    return (
        "The informative occasions' kappa recovery "
        f"({', '.join(minus(k, 3) for k in recovery['recovered_kappa'])} against "
        f"{', '.join(minus(k, 2) for k in [0.25, -0.25])}; the same expected MAP shrinkage as §2's K=4 case) "
        "is unaffected by the two marginalized occasions, which are correctly identified "
        f"(`marginalized_groups = {recovery['marginalized_groups']}`) and excluded from the Newton search "
        f"entirely (reduced dimension {recovery['reduced_latent_dimension']} of a full "
        f"{recovery['full_latent_dimension']})."
    )


BLOCKS_1 = {
    "gallery": gallery_block,
    "gallery-prose": gallery_prose,
    "oracle-prose": oracle_prose,
    "oracle-table": oracle_table,
    "mutation-table": mutation_table,
    "jl-accuracy": accuracy_table,
    "jl-accuracy-note": accuracy_note,
    "jl-cross-kernel": cross_kernel_prose,
    "jl-recovery": joint_recovery_table,
    "sm-accuracy": sm_accuracy_prose,
    "sm-cost": sm_cost_prose,
    "sm-multigroup": sm_multi_prose,
}

# --------------------------------------------------------------------------------------------
# §4 All five latent treatments on shared designs
# --------------------------------------------------------------------------------------------

STRATEGY_ORDER = ["joint_laplace", "structural_marginalization", "shrink_to_prior_mean", "block_elimination",
                  "linearized_kappa_fo", "linearized_kappa_foce", "composed"]


def strategy(case, name):
    return next(s for s in case["strategies"] if s["strategy"] == name)


def nats_cell(value, converged=True, fell_back=False):
    return signed(value) + ("†" if not converged else "") + (" ‡" if fell_back else "")


def carry_table():
    comparison = report("latent_treatment_comparison.json")
    threshold = comparison["model"]["shrink_threshold"]
    rows = []
    for case in comparison["carry_over_gap"]["cases"]:
        row = [f"{case['gap_hours']:g}"]
        for name in STRATEGY_ORDER:
            s = strategy(case, name)
            row.append(nats_cell(s["laplace_nll"] - case["oracle_nll"], s["converged"], bool(s.get("fell_back"))))
        rows.append(row)
    return table(
        ["gap (h)", "joint", "structural", f"shrink (thr {threshold:g})", "block", "FO", "FOCE", "composed"],
        ["---:"] * 8,
        rows,
    )


def carry_intro():
    comparison = report("latent_treatment_comparison.json")
    cases = comparison["carry_over_gap"]["cases"]
    info = [strategy(case, "shrink_to_prior_mean")["data_information_diagonal"][1] for case in cases]
    need(all(a > b for a, b in zip(info, info[1:])), "group 0's information no longer falls with the gap")
    return (
        f"An unsampled dose at 0, then a dose at `gap` followed by six samples. Group 0's kappa reaches the "
        f"likelihood only through the amount it leaves behind; its data information (right panel) falls from "
        f"{info[0]:.1f} to {info[-1]:.3f} as the gap grows from {cases[0]['gap_hours']:g} h to "
        f"{cases[-1]['gap_hours']:g} h."
    )


def carry_reading():
    comparison = report("latent_treatment_comparison.json")
    cases = comparison["carry_over_gap"]["cases"]
    threshold = comparison["model"]["shrink_threshold"]
    engaged = []
    for case in cases:
        gap = case["gap_hours"]
        shrink = strategy(case, "shrink_to_prior_mean")
        group0 = shrink["data_information_diagonal"][1]
        differs = abs(shrink["laplace_nll"] - strategy(case, "joint_laplace")["laplace_nll"]) > 1e-9
        need(differs == (group0 < threshold), f"shrink_to_prior_mean engages other than where information < {threshold}")
        if differs:
            engaged.append(gap)
        need(abs(strategy(case, "structural_marginalization")["laplace_nll"]
                 - strategy(case, "joint_laplace")["laplace_nll"]) < 1e-9, "structural marginalization differs from joint_laplace")
        need(strategy(case, "composed").get("fell_back"), "a composed evaluation kept its block result")
    worst = max(cases, key=lambda c: abs(strategy(c, "joint_laplace")["laplace_nll"] - c["oracle_nll"]))
    gap_w = worst["gap_hours"]
    joint_err = strategy(worst, "joint_laplace")["laplace_nll"] - worst["oracle_nll"]
    need(abs(strategy(worst, "shrink_to_prior_mean")["laplace_nll"] - worst["oracle_nll"]) < abs(joint_err),
         "shrinking no longer lands closer to the truth at the worst gap")
    unconverged = [(c["gap_hours"], s["strategy"]) for c in cases for s in c["strategies"] if not s["converged"]]
    need(len(unconverged) == 1 and unconverged[0][1] == "linearized_kappa_foce", "the unconverged strategies changed")
    normalized = [strategy(c, "composed")["max_normalized_dropped_carry_over_sensitivity"] for c in cases]
    pinned = []
    for case in cases:
        comp = strategy(case, "composed")["laplace_nll"]
        joint = strategy(case, "joint_laplace")["laplace_nll"]
        shrink = strategy(case, "shrink_to_prior_mean")["laplace_nll"]
        need(abs(comp - joint) < 1e-9 or abs(comp - shrink) < 1e-9, "composed no longer reproduces joint_laplace or shrink_to_prior_mean")
        if abs(comp - joint) > 1e-9:
            pinned.append(case["gap_hours"])
    gaps = lambda values: " and ".join(f"{g:g}" for g in values)
    return (
        "`laplace_nll − oracle`, nats. `structural_marginalization` has nothing to marginalize here (no group "
        "is structurally non-informative), so it reproduces `joint_laplace`; `shrink_to_prior_mean` engages "
        f"only once group 0's information drops below the threshold (gaps {gaps(engaged)}). "
        f"The gap-{gap_w:g} row is worth noting: `joint_laplace` itself is {abs(joint_err):.2f} nats off "
        "there (the oracle was cross-checked against independent importance sampling, a hand check no report "
        "holds) because group 0's posterior is shaped by the nonlinear `exp(−k·T·e^κ)` carry-over path; "
        "shrinking that group happened to land *closer* to the truth. FOCE's single † is an iteration cap at "
        f"the gap ({unconverged[0][0]:g} h) where the carry-over information crosses the prior's scale. ‡ marks a "
        "composed evaluation that fell back to the full-width path: on this design every gap does (normalized "
        f"dropped sensitivity {min(normalized):.2f}–{max(normalized):.2f}), so `composed` reproduces "
        "`joint_laplace`, or `shrink_to_prior_mean` where full-width screening pins group 0 "
        f"(gap {gaps(pinned)})."
    )


def spacing_prose():
    comparison = report("latent_treatment_comparison.json")
    cases = comparison["occasion_spacing"]["cases"]
    first, last = cases[0], cases[-1]

    def err(case, name):
        return strategy(case, name)["laplace_nll"] - case["reference_nll"]

    block_dropped = [strategy(c, "block_elimination")["max_dropped_carry_over_sensitivity"] for c in cases]
    block_err = [err(c, "block_elimination") for c in cases]
    need(all(a >= b for a, b in zip(block_err, block_err[1:])), "block_elimination's error no longer shrinks with spacing")
    fell = [(c["spacing_hours"], strategy(c, "composed")["fell_back"],
             strategy(c, "composed")["max_normalized_dropped_carry_over_sensitivity"]) for c in cases]
    kept = [item for item in fell if not item[1]]
    fallen = [item for item in fell if item[1]]
    need(kept and fallen and max(f[0] for f in fallen) < min(k[0] for k in kept), "composed's fallback pattern changed")
    by_hours = {c["spacing_hours"]: c for c in cases}
    mid = by_hours[36.0]
    near_exact = next(c for c in cases if abs(err(c, "block_elimination")) < 1e-3)
    fo = [err(c, "linearized_kappa_fo") for c in cases]
    foce = [err(c, "linearized_kappa_foce") for c in cases]
    need(all(v < 0 for v in fo), "FO is no longer low throughout")
    return (
        f"`block_elimination`'s error tracks its reported dropped carry-over sensitivity (right panel): "
        f"{signed(block_err[0], 2)} nats at {first['spacing_hours']:g} h spacing (dropped ‖∂state/∂κ_prev‖ ≈ "
        f"{block_dropped[0]:.0f} mg), {signed(err(mid, 'block_elimination'), 2)} at {mid['spacing_hours']:g} h, "
        f"and indistinguishable from `joint_laplace` from {near_exact['spacing_hours']:g} h on (dropped "
        f"sensitivity {block_dropped[cases.index(near_exact)]:.0e} at {near_exact['spacing_hours']:g} h, "
        f"{block_dropped[-1]:.0e} at {last['spacing_hours']:g} h). `composed` falls back through "
        f"{max(f[0] for f in fallen):g} h (normalized {fallen[0][2]:.2f} → {fallen[-1][2]:.2f}) and keeps the "
        f"block result from {kept[0][0]:g} h on ({kept[0][2]:.3f}, {signed(err(by_hours[kept[0][0]], 'composed'), 4)} "
        f"nats). FO sits {min(-v for v in fo):.1f}–{max(-v for v in fo):.1f} nats low throughout: these "
        "occasions deviate from the typical profile by ±20–30%, well into where a first-order expansion in κ "
        f"at 0 breaks down; FOCE stays within {min(abs(v) for v in foce):.2f}–{max(abs(v) for v in foce):.2f}."
    )


def pi_prose():
    comparison = report("latent_treatment_comparison.json")
    cases = comparison["pi_sweep"]["cases"]

    def err(case, name):
        return strategy(case, name)["laplace_nll"] - case["oracle_nll"]

    coincide = [abs(err(c, n)) for c in cases for n in
                ("joint_laplace", "structural_marginalization", "shrink_to_prior_mean", "block_elimination")]
    foce = [(c["pi"], abs(err(c, "linearized_kappa_foce"))) for c in cases]
    fo = [(c["pi"], err(c, "linearized_kappa_fo")) for c in cases]
    tight = [v for p, v in foce if p >= 0.3]
    beyond = [v for p, v in fo if p > fo[0][0]]
    need(all(v > 0 for v in beyond) and fo[0][1] < 0, "FO's error pattern across pi changed")
    return (
        f"With both occasions sampled and far from any carry-over, `joint_laplace`, "
        f"`structural_marginalization`, `shrink_to_prior_mean`, and `block_elimination` coincide "
        f"({min(coincide):.3f}–{max(coincide):.3f} nats from the oracle). FOCE is within "
        f"{max(v for _, v in foce):.2f} at every π and within {max(tight):.3f} from π ≥ 0.3. FO's error is not "
        f"monotone in π ({signed(fo[0][1], 2)} at π={fo[0][0]:g}, {signed(min(beyond), 2)} to "
        f"{signed(max(beyond), 2)} beyond): it depends on how far the fixed κ=0 expansion point sits from "
        "where the data put kappa relative to the prior's width."
    )


def shrink_intro():
    d = report("latent_treatment_comparison.json")["shrink_threshold"]
    kinds = d["group_informativeness"]
    need(len(d["data_information_diagonal"]) == len(kinds) + 1, "the shrink-threshold design changed width")
    kappa = d["data_information_diagonal"][1:]
    direct = [v for v, k in zip(kappa, kinds) if k == "directly_observed"]
    one_before = [v for v, k in zip(kappa, kinds) if k == "carry_over_only" and v > 1]
    two_before = [v for v, k in zip(kappa, kinds) if k == "carry_over_only" and v <= 1]
    return (
        "Ten IV doses q12h, two samples after doses 1, 4, 7 and 10 only. Groups alternate between directly "
        f"observed (information ≈ {min(direct[1:]):.0f}), carry-over-only one dose before a sampled occasion "
        f"(≈ {sum(one_before) / len(one_before):.1f}), and carry-over-only two doses before "
        f"(≈ {sum(two_before) / len(two_before):.2f}); the prior precision `1/π²` is ≈ {1 / d['pi'] ** 2:.0f}."
    )


def shrink_table():
    d = report("latent_treatment_comparison.json")["shrink_threshold"]
    total = len(d["group_informativeness"])
    rows = []
    previous = set()
    groups = []
    for case in d["cases"]:
        key = (case["shrunk_count"], round(case["delta_vs_joint_laplace"], 10))
        if groups and groups[-1][0] == key:
            groups[-1][1].append(case)
        else:
            groups.append((key, [case]))
    for (count, _), cases in groups:
        labels = {int(label.rsplit(" ", 1)[1]) for label in cases[0]["shrunk_group_labels"]}
        new = sorted(labels - previous)
        if count == 0:
            text = "0"
        elif count == total:
            text = f"{count} (every occasion)"
        elif previous:
            text = f"{count} (+ occasions {', '.join(map(str, new))})"
        else:
            text = f"{count} (occasions {', '.join(map(str, new))})"
        previous = labels
        delta = cases[0]["delta_vs_joint_laplace"]
        places = 4 if abs(delta) < 0.01 else 2 if abs(delta) < 1 else 1
        cell = "0" if abs(delta) < 1e-12 else signed(delta, places)
        rows.append([", ".join(f"{c['threshold']:g}" for c in cases), text, cell])
    return table(["threshold", "shrunk", "laplace_nll − joint_laplace"], ["---:", "---", "---:"], rows)


def shrink_reading():
    d = report("latent_treatment_comparison.json")["shrink_threshold"]
    by = {}
    for case in d["cases"]:
        by.setdefault(case["shrunk_count"], case)
    counts = sorted(by)
    low, mid = by[counts[1]], by[counts[2]]
    return (
        "Shrinking groups whose information is two orders below the prior precision costs "
        f"{low['delta_vs_joint_laplace']:.3f} nats; shrinking groups whose information is comparable to it "
        f"costs {mid['delta_vs_joint_laplace']:.1f}. Information *relative to the prior precision*, not an "
        "absolute threshold, is the quantity that predicts the cost — an input to Decision Gate 1's "
        "eligibility rule (§7)."
    )


def cost_table():
    comparison = report("latent_treatment_comparison.json")
    rows = []
    for case in comparison["cost_vs_occasions"]["cases"]:
        row = [str(case["occasions"])]
        for name in STRATEGY_ORDER:
            s = strategy(case, name)
            ms = s["wall_time_us"] / 1000
            text = f"{ms:.2f}" if ms < 10 else f"{ms:.1f}"
            if name == "composed" and s.get("fell_back"):
                text += " ‡"
            row.append(text)
        rows.append(row)
    return table(
        ["K", "joint (ms)", "structural", "shrink", "block", "FO", "FOCE", "composed"],
        ["---:"] * 8,
        rows,
    )


def cost_prose():
    cases = report("latent_treatment_comparison.json")["cost_vs_occasions"]["cases"]
    last = cases[-1]
    j, b = strategy(last, "joint_laplace")["wall_time_us"], strategy(last, "block_elimination")["wall_time_us"]
    widths = {strategy(c, "block_elimination")["dual_width"] for c in cases}
    need(widths == {2}, "block_elimination's width is no longer flat")
    need(all(strategy(c, n)["wall_time_us"] > strategy(c, "joint_laplace")["wall_time_us"]
             for c in cases[1:] for n in ("linearized_kappa_fo", "linearized_kappa_foce")),
         "a linearized variant is no longer slower than joint_laplace")
    faster = [c["occasions"] for c in cases if strategy(c, "block_elimination")["wall_time_us"]
              < strategy(c, "joint_laplace")["wall_time_us"]]
    fall = [c for c in cases if c["occasions"] >= 2]
    need(all(strategy(c, "composed")["fell_back"] for c in fall), "composed no longer falls back at every K >= 2")
    normalized = [strategy(c, "composed")["max_normalized_dropped_carry_over_sensitivity"] for c in fall]
    # Wall times are machine fields: under load (validation runs six studies at once) the crossover
    # can move or vanish, so the sentence states what this run measured rather than failing.
    crossover = (f"it is no faster than `joint_laplace` below K = {min(faster)}, and at "
                 f"K={last['occasions']} it is {j / b:.1f}× faster" if faster else
                 "in this run it was not faster than `joint_laplace` at any K measured (a timing under load)")
    return (
        "`block_elimination` is the only strategy whose sensitivity width stays flat (`q + r = 2`) as `K` "
        f"grows; {crossover}. Both `linearized_kappa` variants "
        "are *slower* than `joint_laplace` in this implementation: they still run the full-width second-order "
        "pass (for `∂J/∂η`) and add dense `N×N` marginal-covariance algebra, and FOCE adds an inner kappa "
        "solve per outer evaluation. That is a property of this research implementation, not of linearization "
        "in general — a first-order-only pass would change it — but as implemented, linearization buys no "
        "speed. At 24h spacing every `composed` evaluation with K ≥ 2 falls back (normalized dropped "
        f"sensitivity {min(normalized):.2f}–{max(normalized):.2f}), so it pays for the block attempt *and* "
        "`joint_laplace` — the cost side of the calibration problem §5 documents."
    )


BLOCKS_2 = {
    "lt-carry-intro": carry_intro,
    "lt-carry-table": carry_table,
    "lt-carry-reading": carry_reading,
    "lt-spacing": spacing_prose,
    "lt-pi": pi_prose,
    "lt-shrink-intro": shrink_intro,
    "lt-shrink-table": shrink_table,
    "lt-shrink-reading": shrink_reading,
    "lt-cost-table": cost_table,
    "lt-cost-reading": cost_prose,
}


# --------------------------------------------------------------------------------------------
# §5 Composed latent treatment
# --------------------------------------------------------------------------------------------

import re  # noqa: E402


def composed():
    return report("composed_latent_treatment_evidence.json")


def named(case, name):
    return next(s for s in case["strategies"] if s["strategy"] == name)


def ms_text(value):
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def delta_text(value, places=4):
    return signed(value, places)


KA_COLUMNS = ["composed", "composed_full_width_check", "composed_lookahead_check", "composed_no_fallback"]


def ka_cell(strategy_row):
    fell = strategy_row.get("fallback") is not None
    return f"{ms_text(strategy_row['wall_time_ms'])}{' ‡' if fell else ''} ({delta_text(strategy_row['delta_vs_joint'])})"


def ka_table():
    data = composed()
    settings = data["settings"]
    rows = []
    for case in data["oral_ka_regimen"]["cases"]:
        rows.append(
            [case["design"], str(case["occasions"]), ms_text(named(case, "joint_laplace")["wall_time_ms"]),
             ms_text(named(case, "block_elimination")["wall_time_ms"])]
            + [ka_cell(named(case, name)) for name in KA_COLUMNS]
        )
    return table(
        ["design", "K", "joint (ms)", "block",
         f"normalized check {settings['normalized_dropped_sensitivity_tolerance']:g}",
         f"full-width check {settings['nats_tolerance']:g} nats", f"lookahead check {settings['nats_tolerance']:g} nats",
         "no fallback"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def ka_caption():
    data = composed()
    cases = data["oral_ka_regimen"]["cases"]
    rich = [c for c in cases if c["design"] == "rich"]
    sparse = [c for c in cases if c["design"] == "sparse"]
    for case in rich:
        need(abs(named(case, "structural_marginalization")["delta_vs_joint"]) < 1e-9, "structural marginalization no longer matches joint_laplace on rich subjects")
    sparse_ms = " / ".join(ms_text(named(c, "structural_marginalization")["wall_time_ms"]) for c in sparse)
    timing = {}
    for c in cases:
        timing.setdefault(c["timing"].replace(", machine-dependent", ""), []).append(c["occasions"])
    timing_text = "; ".join(f"{what} at K = {', '.join(str(k) for k in sorted(set(ks)))}" for what, ks in timing.items())
    settings = data["settings"]
    return (
        f"Wall time per subject ({timing_text}; machine-dependent) and, in parentheses, `laplace_nll − joint_laplace` in "
        "nats. ‡ fell back. Every composed column uses structural trimming and relative-information screening at "
        f"{settings['relative_information_threshold']:g}; `structural_marginalization` alone matches `joint_laplace` on rich subjects and "
        f"costs {sparse_ms} ms on sparse ones."
    )


def ka_reading():
    data = composed()
    cases = data["oral_ka_regimen"]["cases"]
    by = {(c["design"], c["occasions"]): c for c in cases}
    ks = sorted({c["occasions"] for c in cases})
    kmin, kmax = ks[0], ks[-1]
    need(all(abs(named(c, "block_elimination")["delta_vs_joint"]) < 0.005 for c in cases), "block_elimination exceeds 0.005 nats")
    big = [by[(d, kmax)] for d in ("rich", "sparse")]
    speed = [named(c, "joint_laplace")["wall_time_ms"] / named(c, "block_elimination")["wall_time_ms"] for c in big]
    block_growth = [named(by[(d, kmax)], "block_elimination")["wall_time_ms"]
                    / named(by[(d, kmin)], "block_elimination")["wall_time_ms"] for d in ("rich", "sparse")]
    joint_growth = [named(by[(d, kmax)], "joint_laplace")["wall_time_ms"]
                    / named(by[(d, kmin)], "joint_laplace")["wall_time_ms"] for d in ("rich", "sparse")]
    sm = named(by[("sparse", kmax)], "structural_marginalization")["wall_time_ms"]
    sm_speed = named(by[("sparse", kmax)], "joint_laplace")["wall_time_ms"] / sm
    widths = {d: (named(by[(d, kmax)], "composed_no_fallback")["full_width"],
                  named(by[(d, kmax)], "composed_no_fallback")["searched_width"]) for d in ("rich", "sparse")}
    sweep = data["threshold_sweep"]
    free = {}
    for sw in sweep:
        counts = {c["threshold"]: c["result"]["shrunk_count"] for c in sw["cases"] if 0 < c["threshold"] <= 0.1}
        need(len(set(counts.values())) == 1, "the shrunk set changes below threshold 0.1")
    normalized = [named(c, "composed")["max_normalized_dropped_carry_over_sensitivity"] for c in cases]
    tol = data["settings"]["normalized_dropped_sensitivity_tolerance"]
    need(all(v > tol for v in normalized) and all(named(c, "composed").get("fallback") for c in cases),
         "the normalized check no longer rejects every Ka subject")
    for c in cases:
        for name in ("composed_full_width_check", "composed_lookahead_check"):
            need(named(c, name).get("fallback") is None, f"{name} no longer keeps every Ka block result")
    rich = by[("rich", kmax)]
    look = named(rich, "composed_lookahead_check")["wall_time_ms"]
    block = named(rich, "block_elimination")["wall_time_ms"]
    joint = named(rich, "joint_laplace")["wall_time_ms"]
    full = named(rich, "composed_full_width_check")["wall_time_ms"]
    look_speed = [named(by[(d, kmax)], "joint_laplace")["wall_time_ms"]
                  / named(by[(d, kmax)], "composed_lookahead_check")["wall_time_ms"] for d in ("rich", "sparse")]
    return "\n".join(
        [
            f"- **`block_elimination` is the speed-up the target scenario needs,** and it is accurate here. At "
            f"K = {kmax} it is {min(speed):.0f}–{max(speed):.0f}× faster than `joint_laplace`, and within 0.005 nats "
            f"on every subject. From K = {kmin} to {kmax} its cost grows {min(block_growth):.1f}–{max(block_growth):.1f}×, "
            f"while `joint_laplace`'s grows {min(joint_growth):.0f}–{max(joint_growth):.0f}× (rich, sparse).",
            f"- **`structural_marginalization` pays off on sparse subjects** ({sm_speed:.1f}× at K = {kmax}), where "
            "most doses follow the last sample.",
            "- **Screening removes what the block carrier already ignores.** At thresholds ≤ 0.1 only groups with "
            "exactly zero own-occasion information are shrunk (unsampled doses). They shrink the searched width "
            f"from {widths['rich'][0]} to {widths['rich'][1]} (rich) or {widths['sparse'][1]} (sparse) without moving "
            "the value.",
            "- **The normalized check defeats the purpose on this scenario.** Ka's effect persists through the "
            f"central compartment across a 24 h interval. The carried curvature is {100 * min(normalized):.1f}–"
            f"{100 * max(normalized):.1f}% of the peak, so every subject exceeds the {tol:g} tolerance and pays for "
            f"block *and* joint, to buy ≤ {max(abs(named(c, 'block_elimination')['delta_vs_joint']) for c in cases):.3f} nats.",
            f"- **Both nats checks keep every Ka block result at {data['settings']['nats_tolerance']:g} nats.** "
            f"The lookahead check costs {look:.2f} ms against the block's {block:.2f} at rich K = {kmax}, so composed is "
            f"{min(look_speed):.0f}–{max(look_speed):.0f}× faster than `joint_laplace` ({joint:.1f} ms). The full-width "
            f"check costs about one `joint_laplace` iteration and grows like it ({full:.1f} ms at rich K = {kmax}), "
            f"which leaves {joint / full:.1f}×.",
        ]
    )


def threshold_table():
    sweep = {sw["design"]: sw for sw in composed()["threshold_sweep"]}
    rich, sparse = sweep["rich"]["cases"], sweep["sparse"]["cases"]
    need([c["threshold"] for c in rich] == [c["threshold"] for c in sparse], "the threshold grids differ")
    groups = []
    for r, s in zip(rich, sparse):
        key = (r["result"]["shrunk_count"], round(r["result"]["delta_vs_joint"], 6),
               s["result"]["shrunk_count"], round(s["result"]["delta_vs_joint"], 6))
        if groups and groups[-1][0] == key:
            groups[-1][1].append(r["threshold"])
        else:
            groups.append((key, [r["threshold"]]))
    rows = []
    for (rc, rd, sc, sd), thresholds in groups:
        label = f"{thresholds[0]:g}" if len(thresholds) == 1 else f"{thresholds[0]:g} – {thresholds[-1]:g}"
        rows.append([label, f"{rc} / {delta_text(rd, 4 if abs(rd) < 0.01 else 3 if abs(rd) < 1 else 2)}",
                     f"{sc} / {delta_text(sd, 4 if abs(sd) < 0.01 else 3 if abs(sd) < 1 else 2)}"])
    return table(["threshold", "rich: shrunk / Δ nats", "sparse: shrunk / Δ nats"], ["---:", "---:", "---:"], rows)


def threshold_reading():
    sweep = {sw["design"]: sw for sw in composed()["threshold_sweep"]}
    info = sweep["rich"]["cases"][0]["result"]["relative_information"]
    positive = sorted({round(v, 3) for v in info if v > 0})
    low = [v for v in positive if v < 1]
    rich_days = [v for v in positive if v >= 1]
    comparison = report("latent_treatment_comparison.json")["shrink_threshold"]
    prior = 1 / comparison["pi"] ** 2
    cases = {c["shrunk_count"]: c for c in comparison["cases"]}
    counts = sorted(cases)
    kappa = comparison["data_information_diagonal"][1:]
    kinds = comparison["group_informativeness"]
    two_before = [v for v, k in zip(kappa, kinds) if k == "carry_over_only" and v <= 1]
    one_before = [v for v, k in zip(kappa, kinds) if k == "carry_over_only" and v > 1]
    sparse_cost = sweep["sparse"]["cases"][-1]["result"]["delta_vs_joint"]
    return (
        f"A trough carries {low[0]:.3f} of the prior precision and a 3h sample {low[1]:.2f}, against "
        f"{min(rich_days):.0f}–{max(rich_days):.0f} for a rich day; shrinking the sparse samples costs "
        f"~{sparse_cost:.1f} nats per subject. The thresholds that are free here (≤ 0.1) are the same range "
        f"[§4](#shrink_to_prior_mean-threshold-on-a-sparse-10-dose-regimen)'s IV evidence found cheap "
        f"({cases[counts[1]]['delta_vs_joint_laplace']:.3f} nats at ratio ≈ {max(two_before) / prior:.3f}, "
        f"{cases[counts[2]]['delta_vs_joint_laplace']:.1f} at ≈ {max(one_before) / prior:.1f})."
    )


def calibration_pin():
    data = composed()
    point = next(p for p in data["check_calibration"]["points"] if p["case"] == "gap 36h")
    comparison = report("latent_treatment_comparison.json")["carry_over_gap"]["cases"]
    case = next(c for c in comparison if c["gap_hours"] == 36.0)
    unscreened = strategy(case, "block_elimination")["laplace_nll"] - strategy(case, "joint_laplace")["laplace_nll"]
    return (
        f"The two differ only where screening pins a carry-over-only group (gap 36 h: "
        f"{point['block_error_nats']:.3f} against {unscreened:.3f})."
    )


def calibration_table():
    sweeps = composed()["check_calibration"]["tolerance_sweeps"]
    labels = {"normalized_sensitivity": "normalized", "full_width_one_step": "full-width", "lookahead_one_step": "lookahead-1"}
    rows = []
    total = None
    for key in ("normalized_sensitivity", "full_width_one_step", "lookahead_one_step"):
        groups = []
        for row in sweeps[key]:
            stats = (row["kept_block"], round(row["worst_kept_abs_error_nats"], 4), row["fell_back_despite_error_below_0_01_nats"],
                     row["kept_despite_error_above_tolerance"])
            if groups and groups[-1][0] == stats:
                groups[-1][1].append(row["tolerance"])
            else:
                groups.append((stats, [row["tolerance"]]))
            total = row["converged_cases"]
        for (kept, worst, fell, above), tolerances in groups:
            label = f"{tolerances[0]:g}" if len(tolerances) == 1 else f"{tolerances[0]:g} – {tolerances[-1]:g}"
            rows.append([labels[key], label, str(kept), f"{worst:.4f}", str(fell), str(above)])
    return table(
        ["check", "tolerance", f"block results kept (of {total})", "worst kept error",
         "fell back although < 0.01 nats", "kept although error above tolerance"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def calibration_reading():
    data = composed()
    points = data["check_calibration"]["points"]
    by = {p["case"]: p for p in points}
    sweeps = data["check_calibration"]["tolerance_sweeps"]
    ka = [p for p in points if p["family"] == "oral_ka_every_dose"]
    ka_norm = [p["max_normalized_dropped_carry_over_sensitivity"] for p in ka]
    ka_err = [abs(p["block_error_nats"]) for p in ka]
    sp = by["spacing 24h"]
    gap = by["gap 6h"]
    need(all(row["kept_despite_error_above_tolerance"] == 0 for key in sweeps for row in sweeps[key]),
         "a check kept a result whose error exceeded its tolerance")
    small = [p for p in points if 5e-4 <= abs(p["block_error_nats"]) < 0.1]
    rel = max(abs(p["lookahead_estimate"]["estimated_nats_error"] - p["block_error_nats"]) / abs(p["block_error_nats"]) for p in small)
    rel_full = max(abs(p["full_width_estimate"]["estimated_nats_error"] - p["block_error_nats"]) / abs(p["block_error_nats"]) for p in small)
    need(all((p["lookahead_estimate"]["estimated_nats_error"] > 0) == (p["block_error_nats"] > 0) for p in small), "an estimate has the wrong sign")
    negative = [p["case"] for p in small if p["block_error_nats"] < 0]
    large = [p for p in points if 0.1 <= abs(p["block_error_nats"]) < 0.5]
    over = max(large, key=lambda p: p["full_width_estimate"]["estimated_nats_error"] / p["block_error_nats"])
    ratio = over["full_width_estimate"]["estimated_nats_error"] / over["block_error_nats"]
    need(all(p["full_width_estimate"]["estimated_nats_error"] >= 0.9 * p["block_error_nats"] for p in large), "an estimate reads nearer than the actual error at a large error")
    need(sweeps["full_width_one_step"] == sweeps["lookahead_one_step"], "the lookahead sweep differs from the full-width sweep")
    tail = max(p["lookahead_estimate"]["tail_normalized_dropped_carry_over_sensitivity"] for p in ka)
    moved = max(abs(p["lookahead_estimate"]["estimated_nats_error"] - p["full_width_estimate"]["estimated_nats_error"]) for p in ka)
    iv = by["spacing 12h"]
    return "\n".join(
        [
            "- **The normalized check is not calibrated.** Ka subjects at a normalized value of "
            f"{min(ka_norm):.2f}–{max(ka_norm):.2f} carry block errors of {min(ka_err):.4f}–{max(ka_err):.4f} nats; 24 h IV "
            f"spacing at {sp['max_normalized_dropped_carry_over_sensitivity']:.2f} carries {abs(sp['block_error_nats']):.3f}; "
            f"a {gap['case'].split()[1]} off-profile carry-over gap at {gap['max_normalized_dropped_carry_over_sensitivity']:.2f} "
            f"carries {abs(gap['block_error_nats']):.2f}.",
            f"- **Both nats estimates are.** Below 0.1 nats they fall within about {100 * max(rel, rel_full):.0f}% of the "
            f"actual error on every case with an error of at least 0.0005 nats, with the right sign, including the Ka subjects whose block "
            f"value sits *below* joint ({', '.join(negative)}). At every tolerance, neither check kept a result whose "
            "error exceeded that tolerance.",
            f"- **At large errors the estimates are conservative.** Where the block error is 0.1–0.5 nats (short "
            f"off-profile gaps), the second-order estimate overshoots it by up to {ratio:.1f}× "
            f"({over['full_width_estimate']['estimated_nats_error']:.2f} against {over['block_error_nats']:.2f} at "
            f"{over['case'].split()[1]}). It reads as further off, never nearer.",
            "- **Lookahead-1 is as good as full-width here.** Every row of its sweep is identical. On Ka it misses "
            f"carry-over two doses back, which is a {tail:.3f} normalized tail sensitivity (reported by the pass "
            f"itself). That moves its estimate by ≤ {moved:.4f} nats. On {iv['case'].replace('spacing ', '')} IV spacing the tail is "
            f"{iv['lookahead_estimate']['tail_normalized_dropped_carry_over_sensitivity']:.3f} and the estimate is "
            f"{iv['lookahead_estimate']['estimated_nats_error']:.4f} against {iv['block_error_nats']:.4f}.",
        ]
    )


def scale_text(scale):
    return f"× {scale:g}"


def block_cell(row):
    if "error" in row:
        match = re.search(r"\((\w+) after (\d+) iterations\)", row["error"])
        detail = f"{match.group(1)} after {match.group(2)} it" if match else "no Laplace term"
        return f"**failed by name** (no Laplace term; {detail})"
    delta = signed(row["delta_vs_joint"], 3 if abs(row["delta_vs_joint"]) < 10 else 1)
    if not row["converged"]:
        return f"**stopped** ({row['iterations']} it, {delta})"
    return f"converged, {row['iterations']} it, {delta}"


def composed_cell(row):
    fallback = row.get("fallback")
    estimate = (row.get("carry_over_estimate") or {}).get("estimated_nats_error")
    ms = ms_text(row["wall_time_ms"])
    if fallback is None:
        return f"kept, {ms} ms"
    if fallback.startswith("BlockNotConverged"):
        return f"fell back (block stopped), {ms} ms"
    if fallback.startswith("DroppedSensitivity"):
        return f"fell back (normalized), {ms} ms"
    if fallback.startswith("EstimatedError"):
        return f"estimate {estimate:.3g}, fell back, {ms} ms"
    return f"fell back ({fallback.split(' ')[0]}), {ms} ms"


def off_profile_table():
    rows = []
    for item in composed()["off_profile_robustness"]:
        s = {row["strategy"]: row for row in item["strategies"]}
        need(all(abs(row["delta_vs_joint"]) < 1e-9 for name, row in s.items() if name.startswith("composed") and name != "composed_no_fallback"),
             "a composed run no longer returns the joint_laplace value")
        joint = s["joint_laplace"]
        rows.append(
            [scale_text(item["observation_scale"]), f"{joint['iterations']} it, {ms_text(joint['wall_time_ms'])} ms",
             block_cell(s["block_elimination"]), block_cell(s["block_elimination_jacobian"]),
             composed_cell(s["composed_lookahead_check"]) + " / " + composed_cell(s["composed_lookahead_check_jacobian"])]
        )
    return table(
        ["observations", "`joint_laplace`", "block, arrow direction", "block, Jacobian direction",
         "composed (lookahead check), arrow / Jacobian"],
        ["---", "---", "---", "---", "---"],
        rows,
    )


def off_profile_reading():
    items = composed()["off_profile_robustness"]
    failed, stopped, converged = [], [], []
    for item in items:
        arrow = next(s for s in item["strategies"] if s["strategy"] == "block_elimination")
        jac = next(s for s in item["strategies"] if s["strategy"] == "block_elimination_jacobian")
        need(jac["converged"], "the Jacobian direction no longer converges at every scale")
        if "error" in arrow:
            failed.append(item["observation_scale"])
        elif not arrow["converged"]:
            stopped.append(item["observation_scale"])
        else:
            converged.append(item["observation_scale"])
            need(abs(arrow["delta_vs_joint"] - jac["delta_vs_joint"]) < 1e-3, "the two directions reach different roots where both converge")
    join = lambda scales: ", ".join(f"{s:g}" for s in scales)
    return (
        "Every composed run returns the `joint_laplace` value (difference 0 at every scale), and records why it "
        f"fell back. The arrow direction fails by name at × {join(failed)} (the block's conditional Hessian has no "
        f"Cholesky factor where its search ended, so the block has no Laplace term, issue #276), converges at × "
        f"{join(converged)} to the Jacobian direction's value, and stops short of a mode at × {join(stopped)}. "
        "Its behaviour at these scales moved with the whitened mode searches (`4154b5ac`, issue #280) and the "
        "no-Laplace-term rule (`638ec9ef`, issue #276); the composed treatments, which fall back to "
        "`joint_laplace`, are unchanged, so this is a property of the arrow search direction alone, not a "
        "change in what the production policy returns (the Jacobian direction is the production one)."
    )


def failfast_reading():
    items = composed()["off_profile_robustness"]
    ratios = []
    for item in items:
        s = {row["strategy"]: row for row in item["strategies"]}
        row = s["composed_lookahead_check"]
        if (row.get("fallback") or "").startswith("BlockNotConverged"):
            ratios.append((row["wall_time_ms"], row["wall_time_ms"] / s["joint_laplace"]["wall_time_ms"]))
    return (
        "A gradient-norm search stops with `LineSearchExhausted` once backtracking passes `2⁻²⁰`; it never "
        f"force-accepts a step. The composed fallback then costs {min(r[0] for r in ratios):.2f}–"
        f"{max(r[0] for r in ratios):.2f} ms, {min(r[1] for r in ratios):.0f}–{max(r[1] for r in ratios):.0f}× "
        "`joint_laplace`."
    )


def converge_reading():
    items = composed()["off_profile_robustness"]
    deltas = [next(s for s in item["strategies"] if s["strategy"] == "block_elimination_jacobian")["delta_vs_joint"] for item in items]
    relative = []
    for item in items:
        s = {row["strategy"]: row for row in item["strategies"]}
        actual = s["block_elimination_jacobian"]["delta_vs_joint"]
        estimate = (s["composed_lookahead_check_jacobian"].get("carry_over_estimate") or {}).get("estimated_nats_error")
        if estimate is not None and actual < 0.3:
            relative.append(abs(estimate - actual) / actual)
    return (
        "`F` has a root at every scale (confirmed independently with finite-difference Levenberg–Marquardt, "
        f"an ablation run no report holds). But off-profile that root sits {min(deltas):.1f}–{max(deltas):.0f} nats "
        "from `joint_laplace`, so the nats check rightly rejects it. The Jacobian direction's value is that the "
        f"*calibrated* check decides, with an estimate of the error (within {100 * max(relative):.0f}% below 0.3 "
        "nats), rather than a non-convergence. It costs about the same as failing fast."
    )


def ka_cost_table():
    cases = composed()["oral_ka_regimen"]["cases"]
    rows = []
    for case in cases:
        def pair(a, b):
            return f"{ms_text(named(case, a)['wall_time_ms'])} / {ms_text(named(case, b)['wall_time_ms'])}"

        rows.append(
            [case["design"], str(case["occasions"]), ms_text(named(case, "joint_laplace")["wall_time_ms"]),
             pair("block_elimination", "block_elimination_jacobian"),
             pair("composed_lookahead_check", "composed_lookahead_check_jacobian")]
        )
    return table(
        ["design", "K", "`joint_laplace` (ms)", "block, arrow / Jacobian", "composed (lookahead check), arrow / Jacobian"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


def ka_cost_reading():
    cases = composed()["oral_ka_regimen"]["cases"]
    gap = max(abs(named(c, "block_elimination")["delta_vs_joint"] - named(c, "block_elimination_jacobian")["delta_vs_joint"]) for c in cases)
    per_iteration = [(named(c, "block_elimination_jacobian")["wall_time_ms"] / named(c, "block_elimination_jacobian")["iterations"])
                     / (named(c, "block_elimination")["wall_time_ms"] / named(c, "block_elimination")["iterations"]) for c in cases]
    saved = [c for c in cases if named(c, "block_elimination_jacobian")["iterations"] < named(c, "block_elimination")["iterations"]]
    kmax = max(c["occasions"] for c in cases)
    speed = [named(c, "joint_laplace")["wall_time_ms"] / named(c, "composed_lookahead_check_jacobian")["wall_time_ms"]
             for c in cases if c["occasions"] == kmax]
    timing = sorted({c["timing"] for c in cases if c["occasions"] == kmax})
    return (
        f"Where both directions converge they reach the same Laplace value to within {gap:.0e} nats. The Jacobian "
        f"direction's wider pass costs up to {max(per_iteration):.1f}× per iteration, and it saves iterations on "
        f"{len(saved)} of {len(cases)} cases. K = {kmax} timings: {'; '.join(timing)}. The Jacobian direction leaves "
        f"composed {min(speed):.0f}–{max(speed):.0f}× faster than `joint_laplace` at K = {kmax}."
    )


BLOCKS_3 = {
    "ka-table": ka_table,
    "ka-caption": ka_caption,
    "ka-reading": ka_reading,
    "threshold-table": threshold_table,
    "threshold-reading": threshold_reading,
    "calibration-pin": calibration_pin,
    "calibration-table": calibration_table,
    "calibration-reading": calibration_reading,
    "off-profile-table": off_profile_table,
    "off-profile-reading": off_profile_reading,
    "failfast": failfast_reading,
    "converge": converge_reading,
    "ka-cost-table": ka_cost_table,
    "ka-cost-reading": ka_cost_reading,
}


# --------------------------------------------------------------------------------------------
# §5 Every-dose Ka on the large-scale cohort (K = 181)
# --------------------------------------------------------------------------------------------

STUDY_LABELS = {"STUDY1": "rich", "STUDY2": "troughs", "STUDY3": "sparse"}
VARIANTS = [("as_is", "as is"), ("resimulated", "resimulated")]


def large(mode):
    return report(f"large_scale_ka_{mode}.json")


def record(case, name):
    return next((r for r in case["records"] if r["strategy"] == name), None)


def percentile(values, q):
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def ls_intro():
    full = large("full")
    settings = full["settings"]
    return (
        f"Generated by `cargo run -p mantra-engine --example iov_large_scale_ka_evidence`. `just validation` runs "
        "the smoke slice (one rich Study 1 subject and one sparse Study 3 subject, single-threaded, "
        "[`reports/large_scale_ka_smoke.json`](reports/large_scale_ka_smoke.json)). `just iov-large-scale-ka-full` "
        f"runs all {len(full['subjects'])} subjects in both variants across {settings['threads']} threads "
        f"([`reports/large_scale_ka_full.json`](reports/large_scale_ka_full.json), {full['total_wall_time_s'] / 60:.0f} "
        "minutes). Settings are evidence values, not Gate 1 defaults: structural trimming, relative-information "
        f"screening at {settings['relative_information_threshold']:g}, and a {settings['nats_tolerance']:g}-nat check "
        "tolerance. Every error and non-convergence stays in the counts."
    )


def smoke_table():
    smoke = large("smoke")
    rows = []
    for key, label in VARIANTS:
        for case in smoke["variants"][key]["cases"]:
            joint = record(case, "joint_laplace")
            arrow = record(case, "block_elimination")
            jac = record(case, "block_elimination_jacobian")
            comp = record(case, "composed_lookahead_check_jacobian")
            struct = record(case, "structural_marginalization")
            fell = comp["fallback"] is not None
            name = f"{case['subject']} ({case['study'].replace('STUDY', 'Study ')}, {case['observations']} samples)"
            rows.append(
                [name if key == "as_is" else case["subject"], label, f"{joint['wall_time_ms']:.0f}",
                 f"{arrow['wall_time_ms']:.0f} / {jac['wall_time_ms']:.0f} ({signed(arrow['delta_vs_joint'], 3)})",
                 f"{comp['wall_time_ms']:.0f}{' ‡' if fell else ''} ({signed(comp['delta_vs_joint'], 3)})",
                 "—" if struct is None else f"{struct['wall_time_ms']:.0f} (exact)"]
            )
    return table(
        ["subject", "data", "`joint_laplace` (ms)", "block, arrow / Jacobian (ms)",
         "composed (lookahead check), Jacobian (ms)", "`structural_marginalization` (ms)"],
        ["---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def smoke_reading():
    smoke = large("smoke")
    case = next(c for c in smoke["variants"]["as_is"]["cases"] if c["subject"] == "SUBJ-001")
    entry = next(x for x in case["calibration"] if x["strategy"] == "composed_lookahead_check")
    tolerance = smoke["settings"]["nats_tolerance"]
    comp = record(case, "composed_lookahead_check")
    need(comp["fallback"] is not None and abs(entry["estimate"]["estimated_nats_error"]) > tolerance,
         "SUBJ-001 as is no longer falls back on the estimate")
    return (
        f"Single-threaded wall time per subject, `laplace_nll − joint_laplace` in nats in parentheses, ‡ fell back. "
        f"On SUBJ-001 as is the block result is {abs(entry['block_error_nats']):.4f} nats below the screened "
        f"fallback, and the lookahead estimate says {abs(entry['estimate']['estimated_nats_error']):.4f}, so it is "
        f"rejected at {tolerance:g} nats and composed pays for the full-width path."
    )


def fallback_text(row):
    parts = []
    names = {"Estimated": "estimate", "NotConverged": "not converged"}
    counts = {}
    for key, count in row["fallbacks"].items():
        label = next((v for k, v in names.items() if k in key), "failed")
        counts[label] = counts.get(label, 0) + count
    for label in ("estimate", "not converged", "failed"):
        if label in counts:
            parts.append(f"{counts[label]} {label}")
    if row["errors"]:
        parts.append(f"{row['errors']} error")
    return ", ".join(parts) if parts else "none"


def cohort_table():
    full = large("full")
    rows = []
    for key, label in VARIANTS:
        for study in ("STUDY1", "STUDY2", "STUDY3"):
            summary = full["variants"][key]["summary"][study]
            jac = summary["strategies"]["composed_lookahead_check_jacobian"]
            arrow = summary["strategies"]["composed_lookahead_check"]
            joint = summary["strategies"]["joint_laplace"]
            rows.append(
                [f"{study.replace('STUDY', '')} ({STUDY_LABELS[study]}, {summary['subjects']})", label,
                 str(jac["block_kept"]), fallback_text(jac), str(arrow["block_kept"]), fallback_text(arrow),
                 f"{jac['median_ms']:.0f} ({joint['median_ms']:.0f})"]
            )
    rows.sort(key=lambda r: (r[1] != "as is", r[0]))
    return table(
        ["study", "data", "block kept, Jacobian direction", "fell back (Jacobian)", "block kept, arrow direction",
         "fell back (arrow)", "median ms, Jacobian (joint)"],
        ["---", "---", "---:", "---", "---:", "---", "---:"],
        rows,
    )


def screening_sums(full):
    out = {}
    for key, _ in VARIANTS:
        cases = full["variants"][key]["cases"]
        diffs = [c["screened_joint_laplace_nll"] - c["joint_laplace_nll"] for c in cases]
        out[key] = (max(abs(v) for v in diffs), sum(diffs), sum(c["joint_laplace_nll"] for c in cases))
    return out


def jacobian_calibration(case):
    return next(x for x in case["calibration"] if x["strategy"] == "composed_lookahead_check_jacobian")


def cohort_reading():
    full = large("full")
    smoke = large("smoke")
    summary = {key: full["variants"][key]["summary"] for key, _ in VARIANTS}
    all_ = {key: summary[key]["ALL"]["strategies"] for key, _ in VARIANTS}
    # single-threaded expectations from the smoke slice
    joint_ms = [record(c, "joint_laplace")["wall_time_ms"] for key, _ in VARIANTS for c in smoke["variants"][key]["cases"]]
    block_ms = [record(c, "block_elimination")["wall_time_ms"] for key, _ in VARIANTS for c in smoke["variants"][key]["cases"]]
    speed = [j / b for j, b in zip(joint_ms, block_ms)]
    widths = {record(c, "block_elimination")["dual_width"] for key, _ in VARIANTS for c in smoke["variants"][key]["cases"]}
    jac_widths = {record(c, "block_elimination_jacobian")["dual_width"] for key, _ in VARIANTS for c in smoke["variants"][key]["cases"]}
    joint_total = {k: all_[k]["joint_laplace"]["total_ms"] / 1000 for k in all_}
    comp_total = {k: all_[k]["composed_lookahead_check_jacobian"]["total_ms"] / 1000 for k in all_}
    info = summary["as_is"]["ALL"]["relative_information"]
    sums = screening_sums(full)
    structural = {k: {s: summary[k][s]["strategies"]["structural_marginalization"]["median_speedup_vs_joint"]
                      for s in ("STUDY2", "STUDY3")} for k in summary}
    need(all(all_[k]["structural_marginalization"]["worst_converged_abs_delta_vs_joint"] < 1e-6 for k in all_),
         "structural_marginalization is no longer exact on the cohort")
    errors = {}
    for key, _ in VARIANTS:
        per = {}
        for case in full["variants"][key]["cases"]:
            entry = jacobian_calibration(case)
            if entry["block_converged"]:
                per.setdefault(case["study"], []).append(entry["block_error_nats"])
        errors[key] = per
    median = lambda values: percentile([abs(v) for v in values], 0.5)
    p90 = lambda values: percentile([abs(v) for v in values], 0.9)
    negative = [sum(v < 0 for v in vals) / len(vals) for per in errors.values() for vals in per.values()]
    return "\n".join(
        [
            "- **`joint_laplace` costs about a second per subject evaluation.** Not at this revision: the "
            f"single-threaded smoke slice takes {min(joint_ms):.0f}–{max(joint_ms):.0f} ms per subject (the "
            "expectation was set when it took about a second). With every strategy in the same parallel run, the "
            f"population takes {joint_total['as_is']:.0f} s (as is) or {joint_total['resimulated']:.0f} s "
            "(resimulated) of summed per-subject time.",
            "- **`block_elimination` would be 50–100× faster.** Not at this revision: "
            f"{min(speed):.0f}–{max(speed):.0f}× single-threaded ({min(block_ms):.0f}–{max(block_ms):.0f} ms), because "
            f"`joint_laplace` got faster while the block search did not. Its search width stays at "
            f"`q + r = {widths.pop()}` (`q + 2r = {jac_widths.pop()}` for the Jacobian). Summed over the population, "
            f"composed with the Jacobian direction takes {comp_total['as_is']:.0f} s against {joint_total['as_is']:.0f} s "
            f"({joint_total['as_is'] / comp_total['as_is']:.0f}×, as is) and {comp_total['resimulated']:.0f} s against "
            f"{joint_total['resimulated']:.0f} s ({joint_total['resimulated'] / comp_total['resimulated']:.0f}×, "
            "resimulated). The remaining time is almost all the fallbacks.",
            "- **Nearly every occasion's Ka information sits far below `1/π²`.** Confirmed: "
            f"{info['below_0_01']:,} of {info['count']:,} occasions on the trimmed subjects fall below relative "
            f"information 0.01, and {100 * info['below_1'] / info['count']:.1f}% below 1. Only Study 1's rich days and "
            f"a few near-dose samples reach it (maximum {info['max']:.1f}). Screening at 0.01 changes the value by less "
            f"than {max(s[0] for s in sums.values()):.2f} nats on any subject, but those changes add up to "
            f"{signed(sums['as_is'][1], 2)} (as is) and {signed(sums['resimulated'][1], 2)} nats (resimulated) over "
            "the population.",
            "- **`structural_marginalization` mainly helps Study 3.** Confirmed: "
            f"{min(structural[k]['STUDY3'] for k in structural):.1f}–{max(structural[k]['STUDY3'] for k in structural):.1f}× "
            f"median on Study 3, {min(structural[k]['STUDY2'] for k in structural):.1f}× on Study 2, and exact everywhere.",
            "- **The truncation suits Ka because absorption completes before the next dose.** Only partly. The "
            f"kept block errors are small (median |error| {min(median(errors[k][s]) for k in errors for s in ('STUDY2', 'STUDY3')):.3f}–"
            f"{max(median(errors[k][s]) for k in errors for s in ('STUDY2', 'STUDY3')):.3f} nats on Studies 2–3), but they "
            f"accumulate over switches. On rich Study 1 subjects the median |error| is {median(errors['as_is']['STUDY1']):.4f} "
            f"(as is) and {median(errors['resimulated']['STUDY1']):.4f} (resimulated), with p90 "
            f"{p90(errors['as_is']['STUDY1']):.3f} and {p90(errors['resimulated']['STUDY1']):.3f}. "
            f"It is {'usually' if min(negative) > 0.5 else 'not usually'} negative.",
        ]
    )


def calibration_stats(full):
    out = {}
    for key, _ in VARIANTS:
        rel, vs_full, tails = [], [], []
        for case in full["variants"][key]["cases"]:
            la = jacobian_calibration(case)
            fw = next(x for x in case["calibration"] if x["strategy"] == "composed_full_width_check")
            err = la["block_error_nats"]
            if la["block_converged"] and la.get("estimate") and fw.get("estimate") and 0.002 < abs(err) < 0.1:
                rel.append(abs(la["estimate"]["estimated_nats_error"] - err) / abs(err))
                vs_full.append(abs(la["estimate"]["estimated_nats_error"] - fw["estimate"]["estimated_nats_error"]))
            if la.get("estimate"):
                tails.append(la["estimate"]["tail_normalized_dropped_carry_over_sensitivity"])
        out[key] = (rel, vs_full, tails)
    return out


def span_pct(values):
    low, high = f"{100 * min(values):.0f}", f"{100 * max(values):.0f}"
    return f"{low}%" if low == high else f"{low}–{high}%"


def cohort_calibration():
    full = large("full")
    tolerance = full["settings"]["nats_tolerance"]
    stats = calibration_stats(full)
    rel_med = [percentile(stats[k][0], 0.5) for k in stats]
    rel_p90 = [percentile(stats[k][0], 0.9) for k in stats]
    vs = [v for k in stats for v in stats[k][1]]
    tails = [v for k in stats for v in stats[k][2]]
    kept_above, fell_within = [], []
    for key, label in VARIANTS:
        for case in full["variants"][key]["cases"]:
            entry = jacobian_calibration(case)
            err = abs(entry["block_error_nats"])
            if not entry.get("estimate"):
                continue
            if entry["kept"] and err > tolerance:
                kept_above.append((label, case["subject"], err, abs(entry["estimate"]["estimated_nats_error"])))
            if not entry["kept"] and entry["block_converged"] and err <= tolerance:
                full_width = next(x for x in case["calibration"] if x["strategy"] == "composed_full_width_check")
                fell_within.append((label, case["subject"], err, abs(entry["estimate"]["estimated_nats_error"]),
                                    entry["estimate"]["newton_decrement_nats"],
                                    abs((full_width.get("estimate") or {}).get("estimated_nats_error", float("nan")))))
    checks = {k: full["variants"][k]["summary"]["ALL"]["checks"]["composed_lookahead_check_jacobian"] for k, _ in VARIANTS}
    for key, label in VARIANTS:
        need(checks[key]["kept_although_error_above_tolerance"] == sum(1 for k in kept_above if k[0] == label),
             "the kept-above-tolerance count disagrees with the summary")
        need(checks[key]["fell_back_although_error_within_tolerance"] == sum(1 for k in fell_within if k[0] == label),
             "the fell-back-within-tolerance count disagrees with the summary")
    worst = max((c for key, _ in VARIANTS for c in full["variants"][key]["cases"] if jacobian_calibration(c).get("estimate")),
                key=lambda c: abs(jacobian_calibration(c)["block_error_nats"]) - abs(jacobian_calibration(c)["estimate"]["estimated_nats_error"]))
    wentry = jacobian_calibration(worst)
    kept_lines = []
    for key, label in VARIANTS:
        items = [k for k in kept_above if k[0] == label]
        if len(items) == 1:
            kept_lines.append(f"{len(items)} subject {label} (actual {items[0][2]:.4f}, estimated {items[0][3]:.4f})")
        else:
            kept_lines.append(f"{len(items)} {label} ({min(i[2] for i in items):.4f}–{max(i[2] for i in items):.4f})")
    fell_lines = "; ".join(f"{item[1]} {item[0]} (actual {item[2]:.4f}, lookahead estimate {item[3]:.4f}, "
                           f"full-width estimate {'n/a' if item[5] != item[5] else format(item[5], '.4f')}, Newton decrement {item[4]:.4f})"
                           for item in fell_within)
    return (
        f"**Calibration holds at K = 181.** On converged block results with `0.002 < |error| < 0.1` nats, the "
        f"lookahead estimate's median relative error is {span_pct(rel_med)} and its p90 "
        f"is {span_pct(rel_p90)}. It differs from the full-width estimate by "
        f"{percentile(vs, 0.5):.4f} nats at the median (at most {max(vs):.3f}), and its tail indicator (carry-over two "
        f"doses back) has median {percentile(tails, 0.5):.3f} and maximum {max(tails):.2f}. The misclassifications "
        "all sit at the tolerance:\n\n"
        f"- **kept although above {tolerance:g} nats:** {' and '.join(kept_lines)};\n"
        f"- **fell back although within tolerance:** {len(fell_within)} in all: {fell_lines}.\n\n"
        f"Far from tolerance the estimate still rejects, but it can undershoot badly. On {worst['subject']} "
        f"({'as is' if worst in full['variants']['as_is']['cases'] else 'resimulated'}), the Jacobian search converged "
        f"to a root {abs(wentry['block_error_nats']):.0f} nats from the fallback, and the estimate read "
        f"{abs(wentry['estimate']['estimated_nats_error']):.2f}."
    )


def cohort_sum():
    full = large("full")
    sums = {}
    for key, _ in VARIANTS:
        sums[key] = (sum(record(c, "composed_lookahead_check_jacobian")["delta_vs_joint"] for c in full["variants"][key]["cases"]),
                     sum(c["joint_laplace_nll"] for c in full["variants"][key]["cases"]))
    return (
        f"Summed over all subjects, composed with the Jacobian direction moves the population objective by "
        f"{signed(sums['as_is'][0], 2)} nats (as is, {sums['as_is'][1]:.1f} total) and "
        f"{signed(sums['resimulated'][0], 2)} (resimulated, {sums['resimulated'][1]:.1f} total)."
    )


def safeguards_outcome():
    full = large("full")
    jac = {key: full["variants"][key]["summary"]["ALL"]["strategies"]["composed_lookahead_check_jacobian"] for key, _ in VARIANTS}
    failed = {key: jac[key]["not_converged"] + jac[key]["errors"] for key in jac}
    return (
        "With these, composed with the Jacobian direction fails to converge on "
        f"{failed['as_is']} subjects as is and on {failed['resimulated']} resimulated (0 errors in both); without them it "
        "failed on tens of subjects (an ablation at `a468dc8d`; no report holds the without-safeguard counts)."
    )


BLOCKS_4 = {
    "ls-intro": ls_intro,
    "ls-smoke-table": smoke_table,
    "ls-smoke-reading": smoke_reading,
    "ls-cohort-table": cohort_table,
    "ls-cohort-reading": cohort_reading,
    "ls-cohort-calibration": cohort_calibration,
    "ls-cohort-sum": cohort_sum,
    "ls-safeguards": safeguards_outcome,
}


# --------------------------------------------------------------------------------------------
# §6 Variance components
# --------------------------------------------------------------------------------------------


def vc(mode):
    return report(f"variance_components_{mode}.json")


def vc_section(mode, name):
    return vc(mode)["sections"][name]["result"]


def design_label(name, placement=False):
    match = re.match(r"kappa_on_(\w+?)_k(\d+)_(\w+)", name)
    placement_name, k, sampling = match.groups()
    label = f"K = {k}, {sampling}"
    if placement:
        label = f"κ on {'CL' if placement_name == 'cl' else 'Ka'}, K = {k}"
    return label


def mean(values):
    return sum(values) / len(values)


def sd(values):
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def vc_intro():
    smoke, full, cohort = vc("smoke"), vc("full"), vc("cohort")
    rows = vc_section("full", "recovery")["rows"]
    replicates = {len(r["replicates"]) for r in rows}
    need(len(replicates) == 1, "the recovery cells no longer share a replicate count")
    pis = sorted({r["pi_true"] for r in rows})
    return (
        "Generated by `cargo run -p mantra-engine --example iov_variance_component_evidence`; `just validation` "
        f"runs the smoke slice inline ({smoke['wall_time_s']:.0f} s, "
        "[`reports/variance_components_smoke.json`](reports/variance_components_smoke.json)), "
        f"`just iov-variance-components-full` the full design grid ({full['wall_time_s'] / 60:.0f} min; its recovery "
        f"cells are the sparse designs at `π_true ∈ {{{', '.join(f'{p:g}' for p in pis)}}}`, {replicates.pop()} replicates each), and "
        f"`just iov-variance-components-cohort` the same profile on the #16 cohort at K = 181 "
        f"({cohort['wall_time_s'] / 60:.0f} min). Checked by `validation/scripts/verify_iov_variance_components.py`."
    )


def vc_control():
    control = vc_section("smoke", "linear_control")
    points = control["points"]
    pi_min = vc("smoke")["settings"]["pi_min"]
    joint = max(abs(p["joint_laplace"]["difference"]) for p in points)
    composed_other = max(abs(p["composed_tol_0_01"]["difference"]) for p in points if p["pi"] != pi_min)
    composed_min = max(abs(p["composed_tol_0_01"]["difference"]) for p in points if p["pi"] == pi_min)
    need(composed_other < 1e-6, "the composed treatment differs from the exact marginal away from pi_min")
    est, ref = control["joint_laplace_estimate"], control["reference_estimate"]
    need(abs(est["omega"] - ref["omega"]) < 1e-5 and abs(est["pi"] - ref["pi"]) < 1e-5, "the searches disagree on the minimizer")
    return "\n".join(
        [
            f"- `joint_laplace` equals the exact marginal at every `(ω, π)` tried, to **{joint:.0e} nats**.",
            f"- Both searches return the same minimizer: `ω̂ = {est['omega']:.6f}`, `π̂ = {est['pi']:.6f}` "
            f"({control['subjects']} subjects, K = {control['doses']}).",
            f"- The composed treatment differs by up to **{composed_min:.2f} nats**, entirely at `π = π_min`, where "
            "relative screening pins every kappa. That is screening cost, not Laplace error — see π → 0 below.",
            f"- The hand-built design matrix `Z` agrees with the kernel's own sensitivities to "
            f"{control['design_matrix_max_abs_kernel_mismatch']:.1e} (max mismatch).",
        ]
    )


def vc_oracle_table():
    result = vc_section("smoke", "oracle_profile")
    rows = [[f"{r['pi']:.2f}", f"{r['oracle_nll']:.4f}", f"{r['joint_laplace_nll']:.4f}", signed(r["laplace_minus_oracle"])]
            for r in result["rows"]]
    return table(["π", "oracle NLL", "`joint_laplace`", "Laplace − oracle"], ["---", "---:", "---:", "---:"], rows)


def vc_oracle_intro():
    result = vc_section("smoke", "oracle_profile")
    return (
        f"{result['subjects']} subjects, κ on Ka, rich sampling, profiled in π at ω = truth against the independent 3D "
        "quadrature oracle."
    )


def vc_oracle_reading():
    result = vc_section("smoke", "oracle_profile")
    gaps = [r["laplace_minus_oracle"] for r in result["rows"]]
    need(all(g > 0 for g in gaps) and gaps == sorted(gaps), "the Laplace-oracle gap is no longer positive and increasing in pi")
    need(result["laplace_argmin_pi"] == result["oracle_argmin_pi"], "the two profiles no longer share a minimum")
    row = next(r for r in result["rows"] if abs(r["pi"] - 0.3) < 1e-9)
    return (
        f"Laplace sits **above** the exact marginal, and the gap grows with π — about "
        f"{row['laplace_minus_oracle'] / result['subjects']:.2f} nats per subject at π = 0.3. It grows fast enough to "
        "matter for a *profile*, but it is monotone in π over this range, so both profiles put their minimum at "
        f"the same grid point (π = {result['laplace_argmin_pi']:g}). A bias that is monotone in π shifts `π̂` less than "
        "its size suggests; the full grid quantifies that with replicates."
    )


def vc_continuity_intro():
    result = vc_section("smoke", "continuity")
    rows = result["rows"]
    last = [abs(r["joint_minus_eta_only"]) for r in rows[-4:]]
    ratios = [b / a for a, b in zip(last, last[1:])]
    pis = [r["pi"] for r in rows[-4:]]
    need(all(abs(ratio / (q2 / q1) ** 2 - 1) < 0.5 for ratio, (q1, q2) in zip(ratios, zip(pis, pis[1:]))),
         "the pi -> 0 gap no longer shrinks like pi squared")
    return (
        "The occasion-aware objective must approach the eta-only objective of the same model without its occasion "
        f"block. It does, with a gap that shrinks like π² (16 doses, rich, {result['subjects']} subjects, ω at truth; "
        f"the eta-only value is {result['eta_only_nll']:.4f}):"
    )


def vc_continuity_table():
    result = vc_section("smoke", "continuity")
    rows = []
    for r in result["rows"]:
        composed = signed(r["composed_minus_eta_only"])
        if r["composed_minus_eta_only"] > 0:
            composed = f"**{composed}**"
        rows.append([f"{r['pi']:g}", minus(r["joint_minus_eta_only"]), composed])
    need(all(r["composed_minus_eta_only"] > 0 for r in result["rows"] if r["pi"] <= 0.01), "composed no longer turns positive below pi = 0.01")
    return table(["π", "`joint_laplace` − eta-only", "composed (0.01 nats) − eta-only"], ["---", "---:", "---:"], rows)


def vc_gate1_note():
    result = vc_section("smoke", "continuity")
    row = next(r for r in result["rows"] if abs(r["pi"] - 0.01) < 1e-12)
    high = [r for r in result["rows"] if r["pi"] >= 0.03]
    need(all(abs(r["composed_nats_screening_minus_joint"] - r["composed_minus_joint"]) < 0.01 for r in high),
         "the two screening rules no longer agree at pi >= 0.03")
    return (
        "**Gate 1 replaced this rule.** §2–§6 are measured under the relative rule; Gate 1 chose "
        "`ScreeningRule::EstimatedNats`, and §7 runs both over this π grid: the nats rule holds π = 0.01 to "
        f"{signed(row['composed_nats_screening_minus_joint'], 3)} nats of `joint_laplace` where the relative rule is "
        f"{signed(row['composed_minus_joint'], 2)}, and agrees with it at π ≥ 0.03."
    )


def vc_information_table():
    rows = []
    for r in vc_section("smoke", "information")["rows"]:
        eig = ", ".join(f"{v:.2f}" for v in r["population"]["eigenvalues"])
        rows.append([design_label(r["design"]), eig, f"{r['population']['condition_number']:.1f}",
                     signed(r["population"]["asymptotic_correlation_log_omega2_log_pi2"]),
                     f"{r['subjects_individually_ill_conditioned']} of {r['subjects']}"])
    return table(["design", "eigenvalues", "condition", "ω–π correlation", "individually ill-conditioned"],
                 ["---", "---", "---:", "---:", "---:"], rows)


def vc_information_intro():
    result = vc_section("smoke", "information")
    rows = result["rows"]
    pi = {r["pi"] for r in rows}
    subjects = {r["subjects"] for r in rows}
    return (
        f"Central differences of the population `joint_laplace` NLL at truth (π = {pi.pop():g}, {subjects.pop()} subjects, "
        "κ on Ka), with two step sizes reported for agreement."
    )


def vc_information_reading():
    rows = vc_section("smoke", "information")["rows"]
    corr = max(abs(r["population"]["asymptotic_correlation_log_omega2_log_pi2"]) for r in rows)
    smallest = [min(r["population"]["eigenvalues"]) for r in rows]
    largest = [(r["doses"], r["sampling"], max(r["population"]["eigenvalues"])) for r in rows]
    by = {(k, s): v for k, s, v in largest}
    need(by[(16, "rich")] > by[(4, "rich")] and by[(16, "sparse")] > by[(4, "sparse")] and by[(4, "rich")] > by[(4, "sparse")],
         "pi's information no longer grows with K and with sampling density")
    subjects = rows[0]["subjects"]
    return "\n".join(
        [
            f"- **ω and π are essentially orthogonal in this parameterization**, on every design tried: |correlation| ≤ "
            f"{corr:.3f}. The ω–π confounding RQ3 asks about does not appear where κ sits on a *different* parameter from "
            "η; the full grid also runs κ on the same parameter as η, which is where it should appear if it does.",
            f"- **π's information grows with K, ω's does not.** The smallest eigenvalue is ω's and stays ~{mean(smallest):.0f} "
            f"({subjects} subjects); the largest is π's and scales with the number of occasions and with sampling density.",
        ]
    )


def vc_smooth_intro():
    result = vc_section("smoke", "profile_smoothness")
    return (
        f"{len(result['pi_grid'])}-point π profiles on one dataset (16 doses, sparse, {result['subjects']} subjects), as "
        "offsets from `joint_laplace`:"
    )


def vc_smooth_table():
    result = vc_section("smoke", "profile_smoothness")
    rows = []
    for key, tolerance in (("composed_tol_0_01", "0.01"), ("composed_tol_0_1", "0.1")):
        profile = result["profiles"][key]
        rows.append([tolerance, f"{profile['max_abs_offset']:.2f}", f"{profile['max_neighbour_jump_of_offset']:.2f}"])
    return table(["nats tolerance", "max abs offset", "largest jump between neighbouring π"], ["---", "---:", "---:"], rows)


def vc_smooth_reading():
    smoke = vc_section("smoke", "profile_smoothness")
    full = vc_section("full", "profile_smoothness")
    grid = smoke["pi_grid"]
    small = [v for key in ("composed_tol_0_01", "composed_tol_0_1")
             for pi, v in zip(grid, smoke["profiles"][key]["offset_vs_joint"]) if pi <= 0.0711]
    far = [v for v in smoke["profiles"]["composed_tol_0_1"]["offset_vs_joint"] if v > 1]
    full_01 = full["profiles"]["composed_tol_0_01"]
    peak = max(range(len(full_01["offset_vs_joint"])), key=lambda i: abs(full_01["offset_vs_joint"][i]))
    guards = vc_section("full", "guards")
    return "\n".join(
        [
            f"- At **small π** both tolerances carry the screening cost above ({min(small):.2f}–{max(small):.2f} nats at "
            "π ≤ 0.07).",
            f"- At **large π** the 0.1 tolerance keeps block results that are {min(far):.0f}–{max(far):.0f} nats wrong. "
            "Those are *far roots* of the estimating equation: with the prior trust region (§5) the search reaches them "
            "only on a few subjects, and the lookahead-1 estimate at them is above the 0.01 tolerance at this scale and "
            "below 0.1. **The nats tolerance is part of the guard against far roots**, but only part: on "
            f"{full['subjects']} subjects the 0.01 tolerance keeps one too ({signed(full_01['offset_vs_joint'][peak], 1)} "
            f"nats at π = {full['pi_grid'][peak]:.1f}, below). A per-subject tolerance cannot bound a population "
            "objective's error, and nothing here bounds *which root* the search reports.",
            "- Either way the population objective moves discontinuously in π as subjects switch carrier, so an outer "
            "search over it cannot assume smoothness.",
        ]
    )


def vc_recovery_smoke_intro():
    smoke_rows = vc_section("smoke", "recovery")["rows"]
    full_rows = vc_section("full", "recovery")["rows"]
    designs = {r["design"] for r in smoke_rows}
    replicates = {len(r["replicates"]) for r in smoke_rows}
    full_replicates = {len(r["replicates"]) for r in full_rows}
    need(len(designs) == 1, "the smoke slice runs more than one design")
    label = design_label(designs.pop())
    ks = sorted({int(re.search(r"_k(\d+)_", r["design"]).group(1)) for r in full_rows})
    return (
        f"The smoke slice runs {replicates.pop()} replicates of one design ({label}, κ on Ka, "
        f"{smoke_rows[0]['subjects']} subjects); the full grid runs {full_replicates.pop()} per cell across both κ "
        f"placements and K ∈ {{{', '.join(map(str, ks))}}}, sparse sampling, at π_true ∈ {{0, 0.3}}. Each replicate also fits "
        "ω alone under the misspecified IIV-only model, and reports `LRT = 2 (NLL_IIV − NLL_IOV)`."
    )


def listed(entries, key, places, joiner=" and "):
    return joiner.join(format(e[key], f".{places}f") for e in entries)


def vc_recovery_smoke():
    rows = vc_section("smoke", "recovery")["rows"]
    by = {r["pi_true"]: r["replicates"] for r in rows}
    real, null = by[0.3], by[0.0]
    j = [r["estimates"]["joint_laplace"] for r in real]
    c = [r["estimates"]["composed_tol_0_01"] for r in real]
    iiv = [r["iiv_only"]["omega"] for r in real]
    need(all(abs(a - b["omega"]) < 0.03 for a, b in zip(iiv, j)), "the IIV-only fit now absorbs occasion variance into omega")
    jn = [r["estimates"]["joint_laplace"] for r in null]
    cn = [r["estimates"]["composed_tol_0_01"] for r in null]

    def pi_text(est):
        return "on the boundary" if est["at_pi_bound"] else f"at {est['pi']:.3f}"

    agree = max(abs(a["pi"] - b["pi"]) for a, b in zip(j, c))
    times_j = [e["wall_time_s"] for e in j + jn]
    times_c = [e["wall_time_s"] for e in c + cn]
    cheap = max(times_c) < 0.5 * min(times_j)
    cost = (f"at a fraction of the cost ({mean(times_c):.2f} s against {mean(times_j):.2f} s per estimate here)" if cheap else
            f"at about the same cost here ({min(times_c + times_j):.2f}–{max(times_c + times_j):.2f} s per estimate; the "
            "speed-up is a K = 181 property, §5)")
    null_text = (f"{pi_text(jn[0])} in one replicate and {pi_text(jn[1])} in the other" if len(jn) == 2
                 else ", ".join(pi_text(e) for e in jn))
    at_bound_pairs = [(a, b) for a, b in zip(jn, cn) if a["at_pi_bound"]]
    need(at_bound_pairs, "no replicate sits on the boundary at pi_true = 0")
    return "\n".join(
        [
            f"- **π_true = 0.3:** `π̂ = {listed(j, 'pi', 3)}`; `ω̂ = {listed(j, 'omega', 3)}` "
            f"against ω_true = 0.3. The IIV-only fit absorbs almost nothing into ω (`ω̂_IIV = {', '.join(format(v, '.3f') for v in iiv)}`), "
            f"and the LRT is {listed(j, 'lrt', 0)} — IOV of this size is not subtle.",
            f"- **π_true = 0:** `π̂` lands {null_text} (the bound is {vc('smoke')['settings']['pi_min']:g}), with LRT "
            f"{listed(jn, 'lrt', 2)} — consistent with the 50:50 χ²₀:χ²₁ mixture the boundary implies, "
            "which the full grid tests properly.",
            f"- **Treatments agree with each other far better than either agrees with truth**: composed at 0.01 nats and "
            f"`joint_laplace` return `π̂` within {agree:.4f} of each other at π_true = 0.3, {cost}. The exception is "
            f"again small π: at π_true = 0 the screening cost keeps composed's `π̂` off the boundary "
            f"({listed([b for _, b in at_bound_pairs], 'pi', 3)} against {listed([a for a, _ in at_bound_pairs], 'pi', 3)} "
            "in the replicate where `joint_laplace` is on the boundary).",
        ]
    )


def grid_rows():
    rows = []
    for row in vc_section("full", "recovery")["rows"]:
        reps = row["replicates"]
        rows.append((row, [r["estimates"]["joint_laplace"] for r in reps], [r["estimates"]["composed_tol_0_01"] for r in reps],
                     [r["iiv_only"]["omega"] for r in reps]))
    return rows


def pm(values, places=3):
    return f"{mean(values):.{places}f} ± {sd(values):.{places}f}"


def vc_grid_intro():
    full = vc("full")
    rows = vc_section("full", "recovery")["rows"]
    return (
        f"Every section above at {rows[0]['subjects']} subjects, plus simulation–estimation over the sparse designs at "
        f"`π_true ∈ {{0, 0.3}}`, {len(rows[0]['replicates'])} replicates each, for all three treatments. Reported as "
        f"mean ± sd over replicates (`ω_true = {rows[0]['omega_true']:g}`)."
    )


def vc_grid_table():
    out = []
    for row, joint, composed, iiv in grid_rows():
        out.append(
            [design_label(row["design"], placement=True).replace(" ,", ","), f"{row['pi_true']:g}", pm([e["omega"] for e in joint]),
             pm([e["pi"] for e in joint]), f"{sum(e['at_pi_bound'] for e in joint)}/{len(joint)}",
             pm([e["pi"] for e in composed]),
             (f"**{pm(iiv)}**" if row["pi_true"] > 0 and row["placement"] == "kappa_on_cl" and row["design"].endswith("k4_sparse") else pm(iiv))]
        )
    return table(["design", "π_true", "`joint_laplace` ω̂", "π̂", "at the π bound", "composed 0.01 π̂", "IIV-only ω̂"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:"], out)


def vc_grid_reading():
    data = grid_rows()
    cell = {(r["placement"], int(re.search(r"_k(\d+)_", r["design"]).group(1)), r["pi_true"]): (j, c, i) for r, j, c, i in data}
    omega_true = data[0][0]["omega_true"]
    need(all(abs(mean([e["omega"] for e in j]) - omega_true) <= sd([e["omega"] for e in j]) for _, j, _, _ in data),
         "omega-hat is no longer within one sd of truth everywhere")
    cl_bias = [abs(mean([e["pi"] for e in cell[("kappa_on_cl", k, 0.3)][0]]) - 0.3) <= sd([e["pi"] for e in cell[("kappa_on_cl", k, 0.3)][0]]) for k in (4, 16)]
    need(all(cl_bias), "pi-hat on the CL designs is no longer unbiased to within the replicate sd")
    ka16 = cell[("kappa_on_ka", 16, 0.3)][0]
    ka4 = cell[("kappa_on_ka", 4, 0.3)][0]
    need(mean([e["pi"] for e in ka16]) < mean([e["pi"] for e in ka4]) < 0.3, "the downward bias no longer grows with K on Ka")
    cl_iiv = mean(cell[("kappa_on_cl", 4, 0.3)][2])
    ka_iiv = mean(cell[("kappa_on_ka", 4, 0.3)][2])
    null_rows = [(k, v) for k, v in cell.items() if k[2] == 0.0]
    at_bound = [sum(e["at_pi_bound"] for e in v[0]) for k, v in null_rows]
    lrt_null = [percentile([e["lrt"] for e in v[0]], 0.5) for k, v in null_rows]
    real = [percentile([e["lrt"] for e in v[0]], 0.5) for k, v in cell.items() if k[2] == 0.3]
    real_cells = {k: percentile([e["lrt"] for e in v[0]], 0.5) for k, v in cell.items() if k[2] == 0.3}
    lo_k = min(real_cells, key=real_cells.get)
    hi_k = max(real_cells, key=real_cells.get)
    name = lambda k: f"{'Ka' if k[0].endswith('ka') else 'CL'}, K = {k[1]}"
    diffs_real = [abs(mean([e["pi"] for e in j]) - mean([e["pi"] for e in c])) for k, (j, c, i) in cell.items() if k[2] == 0.3]
    diffs_null = {k: abs(mean([e["pi"] for e in j]) - mean([e["pi"] for e in c])) for k, (j, c, i) in cell.items() if k[2] == 0.0}
    worst_null = max(diffs_null, key=diffs_null.get)
    wj, wc, _ = cell[worst_null]
    n = len(ka16)
    tallies = [
        (row["design"], row["pi_true"], estimate["tally"])
        for row in vc_section("full", "recovery")["rows"]
        for replicate in row["replicates"]
        for estimate in replicate["estimates"].values()
        if estimate["tally"]["failed_evaluations"]
    ]
    messages = []
    for _, _, tally in tallies:
        need(len(tally["failure_messages"]) > 0, "a failed evaluation names no subject failure")
        messages += [m for m in tally["failure_messages"] if m not in messages]
    failed_by_design = {}
    for design, pi_true, tally in tallies:
        failed_by_design.setdefault((design, pi_true), []).append(tally["failed_evaluations"])
    failed_text = "; ".join(
        f"{design_label(design, placement=True).replace(' ,', ',')} at π_true = {pi_true:g}: {len(counts)} estimates, {sum(counts)} evaluations"
        for (design, pi_true), counts in failed_by_design.items()
    )
    return "\n".join(
        [
            f"- **π is recovered, with a small downward bias that grows with K on the Ka designs** "
            f"({pm([e['pi'] for e in ka16])} at K = 16 against a truth of 0.3; {mean([e['pi'] for e in ka4]):.3f} at K = 4). On the CL "
            "designs it is unbiased to within the replicate sd. ω̂ is within one sd of truth everywhere.",
            f"- **IIV-only misspecification inflates ω only where κ shares η's parameter.** With κ on CL at π_true = 0.3, the "
            f"IIV-only fit returns ω̂ = {cl_iiv:.3f} against a truth of {omega_true:g} — it absorbs the occasion variance. With κ "
            f"on Ka it returns {ka_iiv:.3f}, i.e. nothing: the misspecified model cannot absorb variability the structure does "
            "not let it reach. That is the RQ2 answer, and it is structural, not statistical.",
            f"- **At π_true = 0 the estimate sits on or near the boundary**, with {min(at_bound)}–{max(at_bound)} of {n} "
            f"replicates at the bound and a median LRT of {max(lrt_null):.2f} at most — the point mass the 50:50 χ²₀:χ²₁ mixture "
            f"predicts. Where IOV is real the median LRT is {real_cells[lo_k]:.0f} ({name(lo_k)}) to {real_cells[hi_k]:.0f} ({name(hi_k)}).",
            f"- **The treatments agree with each other to the third decimal of π̂** at π_true = 0.3 (largest difference of "
            f"means {max(diffs_real):.4f}); at π_true = 0 screening keeps composed off the boundary, most at {name(worst_null)} "
            f"({mean([e['pi'] for e in wc]):.3f} against {mean([e['pi'] for e in wj]):.3f}).",
            "- **Failed evaluations stay in the tallies** (`tally.failed_evaluations`): "
            + (f"{failed_text}. A search that tried such a point still finished at a finite objective. What the failed subjects said: "
               + "; ".join(f"\"{m}\"" for m in messages) + "." if failed_text else "none in any cell."),
        ]
    )


def vc_confounding():
    rows = vc_section("full", "information")["rows"]
    cl = [r for r in rows if r["placement"] == "kappa_on_cl"]
    ka = [r for r in rows if r["placement"] == "kappa_on_ka"]
    corr = lambda r: r["population"]["asymptotic_correlation_log_omega2_log_pi2"]
    k4 = {r["sampling"]: r for r in cl if r["doses"] == 4}
    k16s = next(r for r in cl if r["doses"] == 16 and r["sampling"] == "sparse")
    need(abs(corr(k4["sparse"])) > abs(corr(k16s)) and max(abs(corr(r)) for r in ka) < 0.01, "the confounding pattern changed")
    indefinite = [r["subjects_individually_indefinite"] for r in cl if r["subjects_individually_indefinite"]]
    return (
        "**ω–π confounding appears exactly where the placement predicts it.** The asymptotic correlation is "
        f"{signed(corr(k4['rich']), 2)} (K = 4, rich) and {signed(corr(k4['sparse']), 2)} (K = 4, sparse) with κ on CL, against "
        f"|correlation| ≤ {max(abs(corr(r)) for r in ka):.3f} with κ on Ka, and it weakens as K grows ({signed(corr(k16s), 3)} at "
        f"K = 16 sparse). The κ-on-CL designs are also the ones with individually indefinite subjects "
        f"({min(indefinite)}–{max(indefinite)} of {cl[0]['subjects']}). So RQ3's confounding is real but mild, and it is a property of "
        "where the occasion effect sits, not of IOV as such."
    )


def vc_farroot():
    result = vc_section("full", "profile_smoothness")
    profiles = result["profiles"]
    grid = result["pi_grid"]
    peaks = {}
    for key in ("composed_tol_0_01", "composed_tol_0_1"):
        offsets = profiles[key]["offset_vs_joint"]
        peaks[key] = max(range(len(offsets)), key=lambda i: abs(offsets[i]))
    small = [v for pi, v in zip(grid, profiles["composed_tol_0_01"]["offset_vs_joint"]) if pi <= 0.0711]
    return (
        f"**A far root survives the 0.01 tolerance at this scale.** On the {len(grid)}-point profile ({result['subjects']} subjects, "
        f"K = 16 sparse) the composed offset from `joint_laplace` reaches **{signed(profiles['composed_tol_0_01']['offset_vs_joint'][peaks['composed_tol_0_01']], 1)} nats at "
        f"π = {grid[peaks['composed_tol_0_01']]:.2g}** at the 0.01 tolerance and **{signed(profiles['composed_tol_0_1']['offset_vs_joint'][peaks['composed_tol_0_1']], 1)} at "
        f"π = {grid[peaks['composed_tol_0_1']]:.2g}** at 0.1, with {min(small):.1f}–{max(small):.1f} nats of screening cost at π ≤ 0.07. A "
        "per-subject nats tolerance bounds neither the population error nor which root the block search reports, and §5's trust "
        "region narrows the problem without removing it."
    )


def vc_guard_resolved():
    guards = vc_section("full", "guards")
    row = next(r for r in guards["rows"] if r["pi"] == max(g["pi"] for g in guards["rows"]))
    variants = {v["variant"]: v for v in row["variants"]}
    relative = variants["relative_screening_tol_0_01"]
    guard3 = variants["nats_screening_mode_guard_3"]
    budget = variants["nats_screening_population_budget"]
    need(budget["offset_vs_joint"] > 0.5 * relative["offset_vs_joint"], "the population budget now removes the far root")
    return (
        "**Gate 1 resolved this with the mode guard**, not with a population-level statement: §7 shows the far root sits "
        f"{relative['max_block_mode_prior_distance']:.2f} prior standard deviations from the prior mean, and that rejecting block modes "
        f"beyond 3 brings this same {signed(relative['offset_vs_joint'], 1)} nats to {signed(guard3['offset_vs_joint'], 2)}. A "
        "population budget does *not* help here — the far root's own estimated error is small by construction "
        f"({budget['estimated_carry_over_error_nats_after_budget']:.2f} nats after the budget, offset still "
        f"{signed(budget['offset_vs_joint'], 1)}) — which is why the budget and the mode guard are both in the production policy "
        "and neither replaces the other."
    )


def vc_oracle_limit():
    result = vc_section("full", "oracle_profile")
    inside = [r["laplace_minus_oracle"] for r in result["rows"] if 0.1 - 1e-9 <= r["pi"] <= 0.5 + 1e-9]
    low = next(r for r in result["rows"] if abs(r["pi"] - 0.05) < 1e-9)
    need(result["laplace_argmin_pi"] == result["oracle_argmin_pi"], "the full profiles no longer share a minimum")
    return (
        f"**The oracle's own limit.** At {result['subjects']} subjects and {result['oracle_intervals']} quadrature intervals the "
        f"K = 2 profile agrees with `joint_laplace` to {signed(min(inside), 2)}…{signed(max(inside), 2)} nats over π ∈ [0.1, 0.5] "
        f"(both minimized at π = {result['laplace_argmin_pi']:g}), but at π = 0.05 the oracle sits {abs(low['laplace_minus_oracle']):.2f} nats *above* "
        "Laplace, where the posterior is far narrower than the prior window the quadrature samples. Below π ≈ 0.1 the oracle, not "
        "Laplace, is the less trustworthy of the two."
    )


def span_values(values, places):
    low, high = f"{min(values):.{places}f}", f"{max(values):.{places}f}"
    return low if low == high else f"{low}–{high}"


def cohort_result():
    return vc("cohort")["sections"]["cohort"]["result"]


PROFILE_ORDER = ["composed_tol_0_01", "composed_tol_0_1"]


def cohort_profile_table():
    result = cohort_result()
    grid = result["pi_grid"]
    cols = {}
    for key, _ in VARIANTS:
        profiles = result["variants"][key]["profiles"]
        # A point whose search could not evaluate a subject has no objective (None), and is never the minimum.
        joint = {r["pi"]: r["objective"] for r in profiles["joint_laplace"]["rows"]}
        best_joint = min((pi for pi in joint if joint[pi] is not None), key=joint.get)
        entries = {"joint": (joint, best_joint)}
        for name in PROFILE_ORDER:
            comp = {r["pi"]: r["objective"] for r in profiles[name]["rows"]}
            entries[name] = (comp, min((pi for pi in comp if comp[pi] is not None), key=comp.get))
        cols[key] = entries
    rows = []
    for pi in grid:
        row = [f"{pi:g}"]
        for key, _ in VARIANTS:
            joint, best = cols[key]["joint"]
            text = "failed" if joint[pi] is None else f"{joint[pi]:.3f}"
            row.append(f"**{text}**" if pi == best else text)
            for name in PROFILE_ORDER:
                comp, best_c = cols[key][name]
                offset = "n/a" if joint[pi] is None or comp[pi] is None else signed(comp[pi] - joint[pi])
                row.append(f"**{offset}**" if pi == best_c else offset)
        rows.append(row)
    return table(["π", "as is: joint", "composed 0.01", "composed 0.1", "resimulated: joint", "composed 0.01", "composed 0.1"],
                 ["---"] + ["---:"] * 6, rows)


def cohort_profile_reading():
    result = cohort_result()
    full = large("full")
    grid = result["pi_grid"]
    prof = {key: result["variants"][key]["profiles"] for key, _ in VARIANTS}
    obj = lambda key, name: {r["pi"]: r for r in prof[key][name]["rows"]}
    argmin = lambda key, name: min((pi for pi, r in obj(key, name).items() if r["objective"] is not None), key=lambda pi: obj(key, name)[pi]["objective"])
    for name in ["joint_laplace", "composed_tol_0_01", "composed_tol_0_1", "composed_gate1_default"]:
        need(abs(argmin("resimulated", name) - 0.3) < 1e-9, f"the resimulated profile's minimum moved for {name}")
    joint_as = obj("as_is", "joint_laplace")
    joint_total = sum(c["joint_laplace_nll"] for c in full["variants"]["as_is"]["cases"])
    at03 = joint_as[0.3]["objective"]
    need(abs(at03 - joint_total) < 0.1, "the cohort profile no longer reproduces the K = 181 population total")
    best_joint = argmin("as_is", "joint_laplace")
    best_c01 = argmin("as_is", "composed_tol_0_01")
    best_gate = argmin("as_is", "composed_gate1_default")
    c01 = obj("as_is", "composed_tol_0_01")
    gate = obj("as_is", "composed_gate1_default")
    peak_pi = max(grid, key=lambda pi: c01[pi]["objective"] - joint_as[pi]["objective"])
    bias = lambda pi: c01[pi]["objective"] - joint_as[pi]["objective"]
    need(best_c01 != best_joint and best_gate == best_joint, "the screening rule no longer moves the minimum / Gate 1 no longer restores it")
    gate_peak = max(gate[pi]["objective"] - joint_as[pi]["objective"] for pi in grid)
    wall = lambda key, name: sum(r["wall_time_s"] for r in prof[key][name]["rows"])
    speed = [wall(key, "joint_laplace") / wall(key, name) for key, _ in VARIANTS for name in PROFILE_ORDER]
    worst_offset = 0.0
    for key, _ in VARIANTS:
        joint = obj(key, "joint_laplace")
        for name in PROFILE_ORDER:
            for pi, r in obj(key, name).items():
                if joint[pi]["non_converged_subjects"] == 0 and joint[pi]["objective"] is not None:
                    worst_offset = max(worst_offset, abs(r["objective"] - joint[pi]["objective"]))
    unusable = [
        (label, pi, r, obj(key, "composed_tol_0_01")[pi])
        for key, label in VARIANTS
        for pi, r in sorted(obj(key, "joint_laplace").items())
        if r["objective"] is None or r["non_converged_subjects"]
    ]
    need(unusable, "no joint_laplace point of the cohort profile is unusable as a reference any more; rewrite the bullet on it")

    def unusable_point(label, pi, reference, composed):
        if reference["objective"] is None:
            return (
                f"π = {pi:g} {label}: {reference['failed_subjects']} subject could not be evaluated at all (`failed_subjects` "
                f"{reference['failed_subjects']}, `non_converged_subjects` {reference['non_converged_subjects']}{failures_text(reference)}), "
                f"so the point has no objective and no offset, and composed's {composed['objective']:.2f} stands alone"
            )
        return (
            f"π = {pi:g} {label}: {reference['non_converged_subjects']} subject hits the iteration cap in the full-width search, and the "
            f"{signed(composed['objective'] - reference['objective'], 0)} nat \"offset\" is that subject's, not composed's"
        )
    eta = {key: result["variants"][key]["eta_only"] for key, _ in VARIANTS}
    need(all(eta[k]["failed_subjects"] == eta[k]["non_converged_subjects"] for k in eta), "eta-only failures include hard failures")
    count = full["variants"]["as_is"]["summary"]["ALL"]["relative_information"]["count"]
    min_wall = lambda key, name: wall(key, name)
    return "\n".join(
        [
            f"- **The truth is recovered where there is IOV.** The resimulated profile's minimum is at π = 0.3 for every "
            f"treatment, and `joint_laplace`'s π = 0.3 value, {at03:.1f} on the as-is data, reproduces the population total "
            f"the K = 181 cohort evidence of §5 recorded independently ({joint_total:.1f}).",
            f"- **With no IOV in the data, `π̂` is not 0.** The as-is profile bottoms at π = {best_joint:g} rather than at its "
            f"{min(grid):g} bound. The cohort has {count:,} occasions, nearly all of them nearly uninformative, and a small "
            "positive π̂ fits their noise — the RQ4 risk this scenario was flagged for.",
            f"- **The screening rule moves the minimum.** Composed's as-is profile bottoms at π = {best_c01:g}, not {best_joint:g}, "
            f"because its screening bias peaks ({signed(bias(peak_pi), 2)} nats) exactly where `joint_laplace`'s minimum is: at "
            f"π = {peak_pi:g} relative information straddles the 0.01 threshold, so a large share of the 181 occasions per subject "
            f"are pinned. Below and above that the bias falls away ({signed(bias(min(grid)), 3)} at π = {min(grid):g}, "
            f"{signed(bias(0.2), 2)} at π = 0.2). A rule that is free at π = 0.3 shifts `π̂` by a factor of three near zero. **Gate 1's "
            f"nats screening rule puts the minimum back at π = {best_gate:g}** and cuts that peak bias to {signed(gate_peak, 3)} — §7 runs "
            "the same profile.",
            f"- **Cost.** Each `joint_laplace` profile costs {span_values([wall('as_is', 'joint_laplace') / 60, wall('resimulated', 'joint_laplace') / 60], 0)} min ({vc('cohort')['settings']['threads']} threads); composed costs "
            f"{wall('as_is', 'composed_tol_0_01'):.0f} s (as is) and {wall('resimulated', 'composed_tol_0_01'):.0f} s (resimulated) at 0.01 nats and "
            f"{wall('as_is', 'composed_tol_0_1'):.0f} s and {wall('resimulated', 'composed_tol_0_1'):.0f} s at 0.1 — "
            f"**{min(speed):.0f}–{max(speed):.0f}× faster** over the whole profile, with no point worse than {worst_offset:.1f} nats "
            "except where the reference itself failed (below).",
            f"- **`joint_laplace` is not an infallible reference.** {'; '.join(unusable_point(*u) for u in unusable)}. Profile "
            "points record their reference's failure, and `verify_iov_variance_components.py` compares a composed value with its reference "
            "only where the reference has an objective, and tolerates a composed value below it only where the reference did not converge.",
            f"- **The eta-only baseline carries its own caveat:** on this cohort {eta['as_is']['non_converged_subjects']} (as is) and "
            f"{eta['resimulated']['non_converged_subjects']} (resimulated) of {len(full['subjects'])} eta-only searches do not converge under the "
            f"default policy, so the `π = 0` comparison value ({eta['as_is']['objective']:.3f} as is) is looser than the occasion-aware "
            "profile points, which converge everywhere except the points noted above. (`PopulationEvaluation::failed_subjects` counts "
            "unconverged searches plus hard failures; the two counts are equal here, so there were no hard failures, and every subject "
            "is in the objective.)",
        ]
    )


def cohort_intro():
    result = cohort_result()
    return (
        f"The same profile on the #16 cohort: {len(large('full')['subjects'])} subjects, every-dose `KAPPA_KA`, at the truth θ and Ω, for "
        f"the checked-in data (true `π = {result['variants']['as_is']['pi_true']:g}`) and for the same design resimulated with "
        f"`π = {result['variants']['resimulated']['pi_true']:g}`."
    )


BLOCKS_5 = {
    "vc-intro": vc_intro,
    "vc-control": vc_control,
    "vc-oracle-intro": vc_oracle_intro,
    "vc-oracle-table": vc_oracle_table,
    "vc-oracle-reading": vc_oracle_reading,
    "vc-continuity-intro": vc_continuity_intro,
    "vc-continuity-table": vc_continuity_table,
    "vc-gate1-note": vc_gate1_note,
    "vc-information-intro": vc_information_intro,
    "vc-information-table": vc_information_table,
    "vc-information-reading": vc_information_reading,
    "vc-smooth-intro": vc_smooth_intro,
    "vc-smooth-table": vc_smooth_table,
    "vc-smooth-reading": vc_smooth_reading,
    "vc-recovery-intro": vc_recovery_smoke_intro,
    "vc-recovery-smoke": vc_recovery_smoke,
    "vc-grid-intro": vc_grid_intro,
    "vc-grid-table": vc_grid_table,
    "vc-grid-reading": vc_grid_reading,
    "vc-confounding": vc_confounding,
    "vc-farroot": vc_farroot,
    "vc-guard-resolved": vc_guard_resolved,
    "vc-oracle-limit": vc_oracle_limit,
    "vc-cohort-intro": cohort_intro,
    "vc-cohort-table": cohort_profile_table,
    "vc-cohort-reading": cohort_profile_reading,
}


# --------------------------------------------------------------------------------------------
# §7 Decision Gate 1
# --------------------------------------------------------------------------------------------


def g1_smoke_note():
    smoke = vc("smoke")["sections"]
    return (
        "The smoke slices run inline in `just validation` "
        f"(`guards` {smoke['guards']['wall_time_s']:.2f} s, `continuity` {smoke['continuity']['wall_time_s']:.2f} s); the tables "
        "below are the on-demand `--mode full` runs."
    )


def g1_screening_intro():
    result = vc_section("full", "continuity")
    return (
        f"Sixteen doses, rich, {result['subjects']} subjects, ω at truth; the occasion-aware objective against the eta-only "
        f"objective of the same model without its occasion block ({result['eta_only_nll']:.4f}). The two screening columns "
        "differ in nothing but which coordinates screening pinned."
    )


def g1_screening_table():
    result = vc_section("full", "continuity")
    rows = []
    for r in result["rows"]:
        rows.append([f"{r['pi']:g}", minus(r["joint_minus_eta_only"]), signed(r["composed_minus_eta_only"]),
                     signed(r["composed_nats_screening_minus_eta_only"]), signed(r["composed_minus_joint"]),
                     signed(r["composed_nats_screening_minus_joint"])])
    return table(["π", "`joint_laplace` − eta-only", "relative − eta-only", "**nats** − eta-only", "relative − joint", "**nats** − joint"],
                 ["---"] + ["---:"] * 5, rows)


def g1_screening_reading():
    result = vc_section("full", "continuity")
    settings = vc("full")["settings"]
    rows = {r["pi"]: r for r in result["rows"]}
    mid = rows[0.01]
    low = rows[min(rows)]
    for pi, r in rows.items():
        if pi >= 0.03:
            need(abs(r["composed_minus_eta_only"] - r["composed_nats_screening_minus_eta_only"]) < 1e-6,
                 "the two screening rules no longer agree at pi >= 0.03")
    signal = abs(mid["joint_minus_eta_only"])
    need(mid["composed_minus_joint"] > signal and mid["composed_minus_eta_only"] > 0, "the relative rule no longer overshoots at pi = 0.01")
    orders = math.log10(mid["composed_minus_joint"] / mid["composed_nats_screening_minus_joint"])
    match = re.search(r"_k(\d+)_", result["design"])
    coordinates = result["subjects"] * int(match.group(1))
    bound = settings["screening_nats_threshold"] * coordinates
    need(low["composed_nats_screening_minus_joint"] < bound, "the nats rule exceeds its bound")
    return "\n".join(
        [
            f"- **The relative rule's error does not shrink with π.** At π = 0.01 it is {mid['composed_minus_joint']:.2f} nats — larger "
            f"than the whole IOV signal, which is {signal:.2f} — and it puts the composed objective *above* the eta-only objective the "
            "exact value sits below. That is the defect §6 recorded, and it is what moved the cohort π̂ from 0.03 to 0.1.",
            "- **The nats rule is free where the relative rule is right.** At π ≥ 0.03 the two pin the same coordinates and their "
            "columns agree exactly. It diverges only where the relative rule breaks, and there it is "
            f"{orders:.1f} orders of magnitude closer: {signed(mid['composed_nats_screening_minus_joint'], 3)} nats against "
            f"{signed(mid['composed_minus_joint'], 2)}.",
            f"- **Its error is bounded by construction**, at `nats_threshold` per pinned coordinate. Deep in the boundary it too pins "
            f"everything — at π = {min(rows):g} each coordinate's own gain really is below {settings['screening_nats_threshold']:g} — but by then the "
            "total it can lose has fallen with π, and the "
            f"{low['composed_nats_screening_minus_joint']:.3f} observed sits far under the {bound:.2f} that bound allows over "
            f"{coordinates} coordinates.",
        ]
    )


def guard_variants():
    guards = vc_section("full", "guards")
    rows = guards["rows"]
    names = [v["variant"] for v in rows[0]["variants"]]
    budget = guards["population_budget_nats"]
    labels = {}
    for name in names:
        if name == "relative_screening_tol_0_01":
            labels[name] = "relative screening (§5’s policy)"
        elif name == "nats_screening_tol_0_01":
            labels[name] = "nats screening"
        elif name.startswith("nats_screening_mode_guard_") and "budget" not in name:
            limit = name.rsplit("_", 1)[1]
            labels[name] = f"+ mode guard {limit}" if float(limit) != min(guards["mode_guard_sweep"]) else f"+ **mode guard {limit}**"
        elif name == "nats_screening_population_budget":
            labels[name] = f"+ population budget {budget:g}"
        elif name == "nats_screening_mode_guard_and_budget":
            labels[name] = f"+ **mode guard {min(guards['mode_guard_sweep']):g} and budget**"
        else:
            raise SystemExit(f"unlabelled guard variant {name}")
    return guards, labels


def g1_guard_intro():
    guards = vc_section("full", "guards")
    smooth = vc_section("full", "profile_smoothness")
    offsets = smooth["profiles"]["composed_tol_0_01"]["offset_vs_joint"]
    peak = max(offsets, key=abs)
    return (
        f"{guards['subjects']} subjects, κ on Ka, K = 16 sparse — the design whose profile §6 recorded a {signed(peak, 1)} nat far root "
        "on. Every variant uses the lookahead-1 check at an absolute 0.01 nats, so only the guard changes. Offsets are from that "
        "variant's own `joint_laplace`."
    )


def g1_guard_table():
    guards, labels = guard_variants()
    rows = []
    for name, label in labels.items():
        cells = [label]
        for row in guards["rows"]:
            variant = next(v for v in row["variants"] if v["variant"] == name)
            cells.append(signed(variant["offset_vs_joint"]))
        rows.append(cells)
    return table(["variant"] + [f"π = {r['pi']:g}" for r in guards["rows"]], ["---"] + ["---:"] * len(guards["rows"]), rows)


def g1_guard_reading():
    guards, _ = guard_variants()
    rows = {r["pi"]: {v["variant"]: v for v in r["variants"]} for r in guards["rows"]}
    far = max(rows)
    near = sorted(rows)[:-1]
    sweep = guards["mode_guard_sweep"]
    loose, mid, tight = max(sweep), sorted(sweep)[1], min(sweep)
    v = rows[far]
    relative = v["relative_screening_tol_0_01"]
    need(abs(v[f"nats_screening_mode_guard_{loose:g}"]["offset_vs_joint"] - relative["offset_vs_joint"]) < 1e-9,
         "the loosest mode guard now sees the far root")
    need(v[f"nats_screening_mode_guard_{tight:g}"]["offset_vs_joint"] < 1, "the tightest mode guard no longer bounds the offset")
    budget = v["nats_screening_population_budget"]
    need(budget["offset_vs_joint"] > 0.5 * relative["offset_vs_joint"], "the budget now removes the far root")
    for pi in rows:
        need(abs(rows[pi]["nats_screening_tol_0_01"]["offset_vs_joint"] - rows[pi]["relative_screening_tol_0_01"]["offset_vs_joint"]) < 1e-9,
             "the two screening rules no longer agree on the guard design")
    pi_mid = near[-1]
    plain = rows[pi_mid]["nats_screening_tol_0_01"]
    guarded = rows[pi_mid][f"nats_screening_mode_guard_{tight:g}"]
    with_budget = rows[pi_mid]["nats_screening_population_budget"]
    need(abs(guarded["offset_vs_joint"] - plain["offset_vs_joint"]) < 1e-9, "the mode guard now fires below the far-root pi")
    both = {pi: rows[pi]["nats_screening_mode_guard_and_budget"] for pi in rows}
    guard_only = {pi: rows[pi][f"nats_screening_mode_guard_{tight:g}"] for pi in rows}
    budget_only = {pi: rows[pi]["nats_screening_population_budget"] for pi in rows}
    budget_nats = guards["population_budget_nats"]
    for pi in rows:
        need(both[pi]["offset_vs_joint"] <= budget_only[pi]["offset_vs_joint"] + 1e-9, "the two guards together are worse than the budget alone")
        need(both[pi]["offset_vs_joint"] <= guard_only[pi]["offset_vs_joint"] + budget_nats,
             "the two guards together are worse than the mode guard alone by more than the budget's own size")
    mid_variant = v[f"nats_screening_mode_guard_{mid:g}"]
    return "\n".join(
        [
            f"- **The far root sits {relative['max_block_mode_prior_distance']:.2f} prior standard deviations out.** A guard at {loose:g} never "
            f"sees it; at {mid:g} it catches that root and exposes another at {mid_variant['max_block_mode_prior_distance']:.2f}; at {tight:g} the "
            f"population offset falls to {signed(v[f'nats_screening_mode_guard_{tight:g}']['offset_vs_joint'], 2)} nats. That is why the limit is "
            f"{tight:g} and not a rounder number.",
            "- **The budget cannot catch a far root, and was never going to.** Both nats checks estimate the error local to whichever "
            "root was reached, so a far root's contribution to the population estimate is small — the whole cohort estimate at "
            f"π = {far:g} is {relative['estimated_carry_over_error_nats']:.3f} nats against an actual {signed(relative['offset_vs_joint'], 2)}. "
            f"The budget moved it to {signed(budget['offset_vs_joint'], 2)}.",
            f"- **The mode guard cannot bound accumulated error either.** At π ≤ {pi_mid:g} it fires on nothing, while the budget takes "
            f"{signed(plain['offset_vs_joint'], 3)} nats to {signed(with_budget['offset_vs_joint'], 3)} for {with_budget['budget_reruns']} re-runs "
            f"({with_budget['wall_time_s']:.2f} s).",
            "- **The two guards are complementary, and neither substitutes for the other.** Together they are never worse than the budget "
            f"alone and never more than the budget's own {budget_nats:g} nats worse than the mode guard alone "
            f"({', '.join(signed(both[pi]['offset_vs_joint'], 3) for pi in sorted(rows))} against "
            f"{', '.join(signed(guard_only[pi]['offset_vs_joint'], 3) for pi in sorted(rows))} for the guard alone, across π = "
            f"{', '.join(f'{pi:g}' for pi in sorted(rows))}), where the mode guard alone leaves "
            f"{signed(guard_only[far]['offset_vs_joint'], 2)} at π = {far:g} and the budget alone leaves {signed(budget_only[far]['offset_vs_joint'], 2)}. "
            f"The furthest kept block mode falls from {relative['max_block_mode_prior_distance']:.2f} prior standard deviations to "
            f"{guard_only[far]['max_block_mode_prior_distance']:.2f} under the guard and {both[far]['max_block_mode_prior_distance']:.2f} under both, and the "
            f"fallback count at π = {far:g} goes {relative['fallback_subjects']} → {both[far]['fallback_subjects']}.",
            "- **The two screening rules agree here**, as the π → 0 table predicts: this design's π values are all well above where the "
            "relative rule breaks.",
        ]
    )


def g1_cohort_intro():
    result = cohort_result()
    prof = result["variants"]["as_is"]["profiles"]
    joint = {r["pi"]: r["objective"] for r in prof["joint_laplace"]["rows"]}
    rel = {r["pi"]: r["objective"] for r in prof["composed_tol_0_01"]["rows"]}
    best_joint = min(joint, key=joint.get)
    best_rel = min(rel, key=rel.get)
    peak = max(joint, key=lambda pi: rel[pi] - joint[pi])
    return (
        "§6 recorded the sharpest consequence of the relative screening rule: on the #16 cohort with no IOV in the data, "
        f"`joint_laplace`'s profile bottoms at π = {best_joint:g}, but the composed one bottoms at **{best_rel:g}**, because the screening "
        f"bias peaks ({signed(rel[peak] - joint[peak], 2)} nats) exactly where the true minimum sits. That is the test the chosen policy has "
        "to pass. Composed columns are offsets from that variant's own `joint_laplace`."
    )


def g1_cohort_table():
    result = cohort_result()
    grid = result["pi_grid"]
    out = []
    for pi in grid:
        row = [f"{pi:g}"]
        for key, _ in VARIANTS:
            prof = result["variants"][key]["profiles"]
            joint = {r["pi"]: r["objective"] for r in prof["joint_laplace"]["rows"]}
            rel = {r["pi"]: r["objective"] for r in prof["composed_tol_0_01"]["rows"]}
            gate = {r["pi"]: r["objective"] for r in prof["composed_gate1_default"]["rows"]}
            if joint[pi] is None:  # the full-width search could not evaluate a subject: no objective, no offset
                row += ["failed", "n/a", "**n/a**"]
            else:
                row += [f"{joint[pi]:.3f}", signed(rel[pi] - joint[pi]), f"**{signed(gate[pi] - joint[pi])}**"]
        out.append(row)
    return table(["π", "as is: `joint_laplace`", "relative", "**Gate 1**", "resimulated: `joint_laplace`", "relative", "**Gate 1**"],
                 ["---"] + ["---:"] * 6, out)


def cohort_minima():
    result = cohort_result()
    out = {}
    for key, _ in VARIANTS:
        prof = result["variants"][key]["profiles"]
        out[key] = {}
        for name in ("joint_laplace", "composed_tol_0_01", "composed_gate1_default"):
            rows = {r["pi"]: r for r in prof[name]["rows"]}
            out[key][name] = (min((pi for pi in rows if rows[pi]["objective"] is not None), key=lambda pi: rows[pi]["objective"]),
                              sum(r["wall_time_s"] for r in rows.values()))
    return out


def g1_cohort_summary():
    minima = cohort_minima()
    true_pi = cohort_result()["variants"]["resimulated"]["pi_true"]
    names = ("joint_laplace", "composed_tol_0_01", "composed_gate1_default")

    def cell(key, name):
        text = f"π = {minima[key][name][0]:g}"
        differs = minima[key][name][0] != minima[key]["joint_laplace"][0]
        if name == "composed_tol_0_01" and differs:
            return f"**{text}**"
        if name == "composed_gate1_default" and minima[key]["composed_tol_0_01"][0] != minima[key]["joint_laplace"][0]:
            return f"**{text}**"
        return text

    rows = [
        ["as is (true π = 0), minimum at"] + [cell("as_is", n) for n in names],
        [f"resimulated (true π = {true_pi:g}), minimum at"] + [cell("resimulated", n) for n in names],
        ["profile cost, as is / resimulated"] + [f"{minima['as_is'][n][1]:.0f} s / {minima['resimulated'][n][1]:.0f} s" for n in names],
    ]
    return table(["", "`joint_laplace`", "relative", "**Gate 1 default**"], ["---", "---", "---", "---"], rows)


def g1_cohort_reading():
    result = cohort_result()
    minima = cohort_minima()
    grid = result["pi_grid"]
    prof = {key: result["variants"][key]["profiles"] for key, _ in VARIANTS}
    obj = lambda key, name: {r["pi"]: r for r in prof[key][name]["rows"]}
    off = lambda key, name, pi: obj(key, name)[pi]["objective"] - obj(key, "joint_laplace")[pi]["objective"]
    need(minima["as_is"]["composed_gate1_default"][0] == minima["as_is"]["joint_laplace"][0], "Gate 1 no longer recovers the as-is minimum")
    peak = max(grid, key=lambda pi: off("as_is", "composed_tol_0_01", pi))
    reference_failed = {(key, pi) for key, _ in VARIANTS for pi in grid
                        if obj(key, "joint_laplace")[pi]["non_converged_subjects"] or obj(key, "joint_laplace")[pi]["objective"] is None}
    cleaned = [(key, pi) for key, _ in VARIANTS for pi in grid if (key, pi) not in reference_failed]
    gate_worst = max(abs(off(k, "composed_gate1_default", pi)) for k, pi in cleaned)
    rel_worst = max(abs(off(k, "composed_tol_0_01", pi)) for k, pi in cleaned)
    exceptions = [(k, pi) for k, pi in cleaned
                  if abs(off(k, "composed_gate1_default", pi)) > abs(off(k, "composed_tol_0_01", pi))]
    cost = [minima[k]["composed_gate1_default"][1] / minima[k]["composed_tol_0_01"][1] for k, _ in VARIANTS]
    speed = [minima[k]["joint_laplace"][1] / minima[k]["composed_gate1_default"][1] for k, _ in VARIANTS]
    label = dict(VARIANTS)
    closer = ("It is closer at every π on both variants where the reference converged on every subject" if not exceptions else
              "It is closer at every π on both variants where the reference converged on every subject, except " + "; ".join(
                  f"π = {pi:g} {label[k]} ({signed(off(k, 'composed_gate1_default', pi), 3)} against {signed(off(k, 'composed_tol_0_01', pi), 3)})"
                  for k, pi in exceptions))
    return "\n".join(
        [
            f"- **The chosen policy recovers the exact minimum.** At π = {peak:g} its bias is {signed(off('as_is', 'composed_gate1_default', peak), 3)} nats "
            f"against the relative rule's {signed(off('as_is', 'composed_tol_0_01', peak), 3)} — a "
            f"{off('as_is', 'composed_tol_0_01', peak) / off('as_is', 'composed_gate1_default', peak):.0f}-fold reduction precisely where the old rule's "
            f"bias peaked — and the as-is profile bottoms at π = {minima['as_is']['composed_gate1_default'][0]:g} again, not "
            f"{minima['as_is']['composed_tol_0_01'][0]:g}.",
            f"- **{closer}**: at most {gate_worst:.2f} nats against the relative rule's {rel_worst:.2f}. Left out of that comparison, "
            "because the reference itself failed there (recorded in §6): "
            + ("; ".join(f"π = {pi:g} {label[k]}" for k, pi in sorted(reference_failed, key=lambda x: (x[0], x[1]))) or "none")
            + ".",
            f"- **It costs {min(cost):.0f}–{max(cost):.0f} times the biased rule and stays {min(speed):.0f}–{max(speed):.0f}× faster than "
            "`joint_laplace`**, because nats screening pins fewer coordinates and the mode guard sends a few more subjects to the exact "
            "carrier. That is the trade Gate 1 accepted: the cheaper rule was cheap because it was skipping work that mattered.",
        ]
    )


def g1_tolerance_intro():
    full = large("full")
    subjects = len(full["subjects"])
    return (
        f"The #16 cohort: {subjects} subjects, 181 once-daily doses each, every-dose `KAPPA_KA`, evaluated at the truth fixed effects. "
        f"The whole population, summed, on {full['settings']['threads']} threads."
    )


TOLERANCE_ROWS = [
    ("joint_laplace", "`joint_laplace`"),
    ("composed_lookahead_check_jacobian", "composed, **absolute** 0.01 nats"),
    ("composed_per_switch_tolerance", "composed, **per-switch** {per_switch:g}"),
    ("composed_gate1_default", "**Gate 1 default** (per-switch + nats screening + mode guard 3)"),
]


def g1_tolerance_table():
    full = large("full")
    per_switch = full["settings"]["per_switch_nats"]
    rows = []
    for name, label in TOLERANCE_ROWS:
        cells = [label.format(per_switch=per_switch)]
        for key, _ in VARIANTS:
            strategies = full["variants"][key]["summary"]["ALL"]["strategies"]
            row, joint = strategies[name], strategies["joint_laplace"]
            subjects = row["subjects"]
            if name == "joint_laplace":
                cells += [f"{row['total_ms'] / 1000:.0f} s", "1×", "—", "—"]
            else:
                cells += [f"{row['total_ms'] / 1000:.0f} s", f"{joint['total_ms'] / row['total_ms']:.0f}×",
                          f"{row['block_kept']}/{subjects}", f"{row['worst_converged_abs_delta_vs_joint']:.4f}"]
        rows.append(cells)
    return table(["treatment", "as is: total", "vs joint", "block kept", "worst error", "resimulated: total", "vs joint", "block kept", "worst error"],
                 ["---"] + ["---:"] * 8, rows)


def g1_tolerance_reading():
    full = large("full")
    st = {key: full["variants"][key]["summary"]["ALL"]["strategies"] for key, _ in VARIANTS}
    absolute = {k: st[k]["composed_lookahead_check_jacobian"] for k in st}
    per = {k: st[k]["composed_per_switch_tolerance"] for k in st}
    gate = {k: st[k]["composed_gate1_default"] for k in st}
    joint = {k: st[k]["joint_laplace"] for k in st}
    worst = [per[k]["worst_converged_abs_delta_vs_joint"] for k in st]
    groups = max(c["groups"] for c in full["variants"]["as_is"]["cases"])
    more = absolute["as_is"]["block_kept"] - 0
    kept_diff = per["as_is"]["block_kept"] - gate["as_is"]["block_kept"]
    medians = [st[k][n]["median_ms"] for k in st
               for n in ("composed_lookahead_check_jacobian", "composed_per_switch_tolerance", "composed_gate1_default")]
    return "\n".join(
        [
            "- **The per-switch tolerance is what makes the block carrier pay off at this `K`.** An absolute 0.01 nats rejects the subjects "
            "whose error accumulated over the most switches — exactly the richly sampled ones the full-width fallback costs most on, which "
            "then pay for the block attempt *and* the full pass. Moving to a per-switch allowance takes the population from "
            f"{absolute['as_is']['total_ms'] / 1000:.0f} s to {per['as_is']['total_ms'] / 1000:.0f} s (as is) and "
            f"{absolute['resimulated']['total_ms'] / 1000:.0f} s to {per['resimulated']['total_ms'] / 1000:.0f} s (resimulated), against "
            f"`joint_laplace`'s {joint['as_is']['total_ms'] / 1000:.0f} s and {joint['resimulated']['total_ms'] / 1000:.0f} s.",
            f"- **It buys that with {min(worst):.2f}–{max(worst):.2f} nats on the worst subject**, i.e. under {max(worst) / groups:.1e} nats per switch, "
            "against a population objective of order a thousand.",
            "- **The mode guard's cost is visible and small.** The Gate 1 default is "
            f"{'slower' if gate['as_is']['total_ms'] > per['as_is']['total_ms'] else 'not slower'} than the per-switch tolerance alone on the as-is "
            f"data ({gate['as_is']['total_ms'] / 1000:.0f} s against {per['as_is']['total_ms'] / 1000:.0f} s) because it sends {kept_diff} more "
            "subjects to the exact carrier. That is the guard doing its job at a price worth paying.",
            f"- Median per-subject time is {joint['as_is']['median_ms'] / 1000:.1f} s under `joint_laplace` and "
            f"{span_values(medians, 0)} ms under each composed variant in the table — a "
            f"{absolute['as_is']['median_speedup_vs_joint']:.0f}× median speed-up. The population totals differ from that ratio because they "
            "are dominated by whichever subjects fell back.",
        ]
    )


BLOCKS_6 = {
    "g1-smoke-note": g1_smoke_note,
    "g1-screening-intro": g1_screening_intro,
    "g1-screening-table": g1_screening_table,
    "g1-screening-reading": g1_screening_reading,
    "g1-guard-intro": g1_guard_intro,
    "g1-guard-table": g1_guard_table,
    "g1-guard-reading": g1_guard_reading,
    "g1-cohort-intro": g1_cohort_intro,
    "g1-cohort-table": g1_cohort_table,
    "g1-cohort-summary": g1_cohort_summary,
    "g1-cohort-reading": g1_cohort_reading,
    "g1-tolerance-intro": g1_tolerance_intro,
    "g1-tolerance-table": g1_tolerance_table,
    "g1-tolerance-reading": g1_tolerance_reading,
}


# --------------------------------------------------------------------------------------------
# §9 Shrinkage and EBE diagnostics
# --------------------------------------------------------------------------------------------


def shrinkage(mode):
    return report(f"shrinkage_{mode}.json")["designs"]


def sh_sweep_table():
    sweep = shrinkage("full")["threshold_sweep"]["sweep"]
    groups = []
    for row in sweep:
        key = (row["provenance_summary"]["estimated"], row["provenance_summary"]["pinned"], row["provenance_summary"]["marginalized"],
               round(row["filtered_sd_shrinkage_percent"], 6), round(row["naive_unfiltered_sd_shrinkage_percent"], 6))
        if groups and groups[-1][0] == key:
            groups[-1][1].append(row["threshold"])
        else:
            groups.append((key, [row["threshold"]]))
    rows = []
    for (estimated, pinned, marginalized, filtered, naive), thresholds in groups:
        label = format(thresholds[0], "g") if len(thresholds) == 1 else f"{thresholds[0]:g} – {thresholds[-1]:g}"
        rows.append([label, f"{estimated} / {pinned}", f"{filtered:.1f}%", f"{naive:.1f}%"])
    return table(["threshold", "estimated / pinned", "Pooled (filtered) SD shrinkage", "naive (unfiltered) SD shrinkage"],
                 ["---:", "---", "---:", "---:"], rows)


def sh_sweep_reading():
    sweep = shrinkage("full")["threshold_sweep"]["sweep"]
    first = sweep[0]
    flat = [row for row in sweep if row["provenance_summary"] == first["provenance_summary"]]
    gap = first["naive_unfiltered_sd_shrinkage_percent"] - first["filtered_sd_shrinkage_percent"]
    need(gap > 0, "naive pooling no longer overstates shrinkage")
    need(len(flat) >= 2, "the threshold sweep no longer has a flat range")
    return (
        "Naive pooling — folding the pinned occasion's conditional-prior-mean value into the same pool as the three freely estimated "
        f"ones — overstates shrinkage by {gap:.1f} percentage points here, exactly the direction `SHRINKAGE.md`'s Pooled section "
        "predicts: a value pinned at its conditional mean adds no spread, so including it makes the pool look more concentrated than "
        "the estimated coordinates alone actually are. This design's information gap is wide enough that no threshold between "
        f"`{flat[0]['threshold']:g}` and `{flat[-1]['threshold']:g}` changes which occasion gets pinned; a sweep with a graded information profile "
        "(more than one pinned coordinate crossing at different thresholds) is not built."
    )


def sh_placement_table():
    placements = shrinkage("full")["coupled_vs_decoupled"]["placements"]
    value = lambda key: placements[key]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]["mean_individual_shrinkage_percent"]
    need(value("kappa_on_cl") < value("kappa_on_v"), "a coupled kappa no longer shrinks less than a decoupled one")
    return table(["placement", "shrinkage"], ["---", "---:"],
                 [["kappa on CL (coupled)", f"{value('kappa_on_cl'):.1f}%"], ["kappa on V (decoupled)", f"{value('kappa_on_v'):.1f}%"]])


def sh_placement_reading():
    placements = shrinkage("full")["coupled_vs_decoupled"]["placements"]
    value = lambda key: placements[key]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]["mean_individual_shrinkage_percent"]
    return (
        "Consistent with Stage 2's own RQ3 finding: a coupled kappa borrows posterior curvature from eta's own estimation and shrinks "
        f"measurably less ({value('kappa_on_v') - value('kappa_on_cl'):.1f} points here) than a decoupled one, even though both sit under the same `Π`."
    )


def sh_per_index():
    buckets = shrinkage("full")["heterogeneous_k"]["candidates"]["per_index"]["kappa_shrinkage"][0]["buckets"]
    kept = [b for b in buckets if not b["low_n"]]
    low = [b for b in buckets if b["low_n"]]
    need(all(b["sd_shrinkage_percent"] is not None for b in kept) and all(b["sd_shrinkage_percent"] is None for b in low),
         "the low-n guard no longer suppresses exactly the low-n buckets")
    counts = sorted({b["estimated_count"] for b in kept})
    low_counts = sorted({b["estimated_count"] for b in low})
    span = lambda items: f"{items[0]['index']}–{items[-1]['index']}"
    return (
        "5 subjects at K = 6, 1 subject at K = 9, `joint_laplace` (isolates the guard from screening): "
        f"indices {span(kept)} ({', '.join(map(str, counts))} contributing subjects each) all report a shrinkage percentage; indices {span(low)} "
        f"(the one K = 9 subject only, {', '.join(map(str, low_counts))} contributor) all report `low_n: true` and `None`, never a spurious percentage "
        "from a one-point sample."
    )


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den


def sh_recovery():
    full = shrinkage("full")["iov_rich"]["recovery"]
    smoke = shrinkage("smoke")["iov_rich"]["recovery"]
    pv = [r["posterior_variance"] for r in full]
    se = [r["squared_error"] for r in full]
    rho = spearman(pv, se)
    rho_smoke = spearman([r["posterior_variance"] for r in smoke], [r["squared_error"] for r in smoke])
    need(rho < 0.2, "the recovery correlation is now clearly positive; rewrite the negative-result paragraph")
    order = sorted(range(len(pv)), key=lambda i: pv[i])
    size = len(order) // 4
    quartile = [mean([se[i] for i in order[q * size:(q + 1) * size if q < 3 else len(order)]]) for q in range(4)]
    need(quartile[0] < quartile[1] < quartile[2] and quartile[3] < quartile[2], "the quartile pattern changed")
    return (
        "**Negative result.** The Spearman rank correlation between `PosteriorVariance`'s reported value and the actual squared "
        f"recovery error against the known draws is **{signed(rho, 3)}** at n = {len(full)} ({signed(rho_smoke, 3)} at the smoke scale, "
        f"n = {len(smoke)}) — not the positive, meaningfully-sized correlation a well-calibrated uncertainty should show. Binning by "
        f"posterior variance quartile shows a partial signal (mean squared error rises from {quartile[0]:.5f} to {quartile[2]:.5f} across "
        f"the first three quartiles) that breaks in the fourth ({quartile[3]:.5f}) rather than continuing to rise. The design's "
        f"per-occasion posterior variance only spans a narrow range here ({min(pv):.4f}–{max(pv):.4f}, about {max(pv) / min(pv):.0f}×), and each "
        "(subject, occasion) has exactly one simulated noise draw — posterior variance predicts the *expected* squared error over "
        "repeated draws, not any single realization's, so a single-draw check at this narrow an information range is dominated by "
        "Monte Carlo noise rather than by genuine miscalibration. This is a validation *methodology* finding, not a candidate finding: "
        "checking recovery-quality correlation properly needs either repeated draws averaged per occasion or a design with a much wider "
        "information range; neither is built. `verify_iov_shrinkage.py` reports this correlation but does not hard-fail on it for exactly "
        "this reason (it only guards against a sign flip large enough to suggest the formula itself is backwards)."
    )


def cohort_report():
    return report("shrinkage_cohort.json")["cohort"]


def failures_text(evaluation):
    """The subjects an evaluation could not complete, each with what it said (issue #276 names a block with no Laplace term)."""
    failures = evaluation["failures"]
    need(len(failures) == evaluation["failed_subjects"], "a failed subject is not named in the report")
    if not failures:
        return ""
    return " (" + "; ".join(f"`{f['subject']}`: \"{f['message']}\"" for f in failures) + ")"


def sh_cohort_intro():
    c = cohort_report()
    e = c["evaluation"]
    summary = c["candidates"]["posterior_variance"]["provenance_summary"]
    total = sum(summary.values())
    return (
        f"The #16 cohort (300 subjects), resimulated with every-dose `KAPPA_KA` at `π = 0.3`, evaluated under "
        f"`ComposedLatentTreatmentPolicy::production()` (Gate 1's default) plus the population carry-over budget — {e['seconds']:.1f} s, "
        f"{'no objective' if e['objective'] is None else 'objective ' + format(e['objective'], '.2f')}, {e['failed_subjects']} failed subjects"
        f"{failures_text(e)}, {e['non_converged_subjects']} non-converged, "
        f"{e['fallback_subjects']} fallback-to-joint. Of {total:,} subject × occasion-group kappa coordinates: {summary['estimated']:,} "
        f"`Estimated`, {summary['pinned']:,} `Pinned`, {summary['marginalized']:,} `Marginalized`."
    )


def sh_cohort_table():
    c = cohort_report()
    cands = c["candidates"]
    others = [cands[n]["seconds"] for n in cands if n != "geometry_first"]
    ratio = cands["geometry_first"]["seconds"] / mean(others)
    low = cands["per_index"]["degeneracy"]
    estimated = cands["per_index"]["provenance_summary"]["estimated"]
    rows = []
    for name in ("posterior_variance", "pooled", "per_index", "stratified", "geometry_first"):
        item = cands[name]
        if name == "posterior_variance":
            note = "reads substrate fields already computed by the evaluation above"
        elif name == "per_index":
            note = (f"same; {low['per_index_low_n_buckets']} of {low['per_index_total_buckets']} index buckets "
                    f"({100 * low['per_index_low_n_buckets'] / low['per_index_total_buckets']:.0f}%) are `low_n` (< 5 `Estimated` contributors) — "
                    f"expected given only {estimated:,} `Estimated` coordinates spread over up to {low['per_index_total_buckets']} indices, and the "
                    "guard correctly suppresses rather than fabricates a number for them, but it means raw occasion-ordinal indexing gives a "
                    "mostly-suppressed profile at this scale; a coarser index key (e.g. by study or dose-count bucket) may serve this cohort's "
                    "Gate 2 default better than the ordinal position `PerIndex` currently uses")
        elif name == "geometry_first":
            share = item["seconds"] / c["evaluation"]["seconds"]
            need(share > 0.5, "geometry_first is no longer more than half the evaluation's cost")
            note = (f"re-derives the data-only Fisher information per subject (its one documented departure from \"read the substrate, never "
                    f"re-evaluate\") — **≈{round(ratio, -2):,.0f}× the other four candidates**, and more than half the cost of the underlying "
                    "population evaluation itself")
        else:
            note = "same"
        seconds = f"{item['seconds']:.3f} s" if name != "geometry_first" else f"**{item['seconds']:.1f} s**"
        rows.append([f"`{name}`", seconds, note])
    return table(["candidate", "wall time", "notes"], ["---", "---:", "---"], rows)


def sh_cohort_reading():
    c = cohort_report()
    cands = c["candidates"]
    need(all(v["degeneracy"]["unexpected_nan_posterior_variance_entries"] == 0 for v in cands.values()), "an unexpected NaN posterior variance appeared")
    sizes = [v["report_bytes"] for v in cands.values()]
    cheap = max(v["seconds"] for n, v in cands.items() if n != "geometry_first")
    extra = cands["geometry_first"]["seconds"] / c["evaluation"]["seconds"]
    return (
        "No defects: `unexpected_nan_posterior_variance_entries` is `0` for every candidate (every `None` is an expected `Marginalized` "
        f"coordinate, never a fabricated number). Each candidate's own in-memory report is large at this scale (~{mean(sizes) / 1e6:.0f} MB, one entry "
        "per subject × occasion-group), while the population-level rollups are far smaller, which is why the schema makes per-subject detail "
        "optional (§10).\n\n"
        f"**This decides Gate 2's opt-in-vs-default question**: `geometry_first` computed by default would add about {100 * extra:.0f}% to a "
        f"diagnostics call's wall time on a cohort this size, while the other four are effectively free (at most {cheap:.3f} s; they read fields "
        "the evaluation already computed), so `geometry_first` is opt-in, mirroring `DiagnosticsConfig::enable_shash`. `posterior_variance` is cheap "
        "here only *because* the composed policy's block-elimination carrier already computes the arrow posterior-variance extraction in its own "
        "search; a `joint_laplace`-only population pays a real, if smaller, dense-extraction cost per subject."
    )


BLOCKS_7 = {
    "sh-sweep-table": sh_sweep_table,
    "sh-sweep-reading": sh_sweep_reading,
    "sh-placement-table": sh_placement_table,
    "sh-placement-reading": sh_placement_reading,
    "sh-per-index": sh_per_index,
    "sh-recovery": sh_recovery,
    "sh-cohort-intro": sh_cohort_intro,
    "sh-cohort-table": sh_cohort_table,
    "sh-cohort-reading": sh_cohort_reading,
}


# --------------------------------------------------------------------------------------------
# Regenerating
# --------------------------------------------------------------------------------------------


def regen_timing():
    smoke = vc("smoke")
    large_smoke = large("smoke")
    full = vc("full")
    cohort = vc("cohort")
    large_full = large("full")
    return (
        "Recorded run times (each report's `wall_time_s`): the variance-component smoke slice "
        f"{smoke['wall_time_s']:.0f} s and the large-scale Ka smoke slice {large_smoke['total_wall_time_s']:.0f} s inline; on demand, the "
        f"K = 181 Ka cohort run {large_full['total_wall_time_s'] / 60:.0f} minutes on {large_full['settings']['threads']} threads, the full "
        f"variance-component grid {full['wall_time_s'] / 60:.0f} minutes and the K = 181 profiles {cohort['wall_time_s'] / 60:.0f} minutes."
    )


BLOCKS_8 = {
    "regen-timing": regen_timing,
}


# --------------------------------------------------------------------------------------------


def all_blocks():
    blocks = {}
    for group in ("BLOCKS_1",):
        blocks.update(globals()[group])
    for group in ("BLOCKS_2", "BLOCKS_3", "BLOCKS_4", "BLOCKS_5", "BLOCKS_6", "BLOCKS_7", "BLOCKS_8"):
        blocks.update(globals().get(group, {}))
    return {name: build() for name, build in blocks.items()}


def main():
    global LAYER
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    LAYER = Path(args.root) / "validation" / "iov"
    render(LAYER / "README.md", all_blocks(), args.check, "python3 validation/scripts/render_iov.py")


if __name__ == "__main__":
    main()
