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
