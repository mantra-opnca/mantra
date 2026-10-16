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
        "`joint_laplace`; force-accepting a ~1e-8 step 100 times costs about two orders of magnitude more "
        "(measured once while building the guard; no report holds it)."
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
                           f"full-width estimate {item[5]:.4f}, Newton decrement {item[4]:.4f})"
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
