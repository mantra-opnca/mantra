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
    return (
        "`block_elimination` is the only strategy whose sensitivity width stays flat (`q + r = 2`) as `K` "
        f"grows; it is no faster than `joint_laplace` below K = {min(faster)}, and at "
        f"K={last['occasions']} it is {j / b:.1f}× faster. Both `linearized_kappa` variants "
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


def all_blocks():
    blocks = {}
    for group in ("BLOCKS_1",):
        blocks.update(globals()[group])
    for group in ("BLOCKS_2", "BLOCKS_3", "BLOCKS_4", "BLOCKS_5"):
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
