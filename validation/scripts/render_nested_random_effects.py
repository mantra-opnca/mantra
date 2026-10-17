#!/usr/bin/env python3
"""Render the nested-random-effects page's report-backed numbers into
`validation/nested_random_effects/README.md` (issue #174): the oracle and profiled rows of Studies A
and B from `reports/group_hub_scaling_evidence_full.json` (seed 0 of the `N_GROUPS = 4` point, the
seed the standalone spikes use), the joint penalized-MAP estimate on that data from
`reports/group_hub_joint_map_spike.json` (`nested_group_hub_spike.rs`), the RQ6 six-seed table from
`reports/group_hub_multi_tier_spike.json` (`nested_group_hub_multi_tier_spike.rs`), the RQ6 extension
table and reading from `reports/group_hub_multi_tier_scaling_evidence_full.json`, and the metric
fields' per-call cost from `reports/group_metric_profile.json` (`group_metric_profile.rs`). The
renderer fails when a report contradicts a reading the prose states. The blocks the plot scripts own
(`evidence:*`, `group-hub-evidence`, `group-occasion-evidence`, `residual-effect-binding-evidence`)
are left alone. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_nested_random_effects.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def signed(value, reference):
    return f"{100 * (value - reference) / reference:+.1f}%"


def first_point(scaling):
    point = scaling["points"][0]
    if point["n_groups"] != 4:
        raise SystemExit("the first sweep point is no longer N_GROUPS = 4")
    return point


def study_a_table(scaling):
    point, truth = first_point(scaling), scaling["truth"]
    rows = [
        ["`CL_pop`", f"{truth['cl_pop']:.4f}", f"{point['oracle']['cl_pop'][0]:.4f}"],
        ["`omega_g`", f"{truth['omega_g']:.4f}", f"{point['oracle']['omega_g'][0]:.4f}"],
        ["`omega_s`", f"{truth['omega_s']:.4f}", f"{point['oracle']['omega_s'][0]:.4f}"],
    ]
    cl = point["oracle"]["cl_pop"][0]
    return (
        table(["Quantity", "True", "Oracle (marginal MLE)"], ["---", "---", "---"], rows)
        + f"\n\nThe oracle's `CL_pop` is {abs(cl - truth['cl_pop']) / truth['cl_pop'] * 100:.1f}% from the truth."
    )


def study_b_table(scaling):
    point, truth = first_point(scaling), scaling["truth"]
    oracle, profiled = point["oracle"], point["profiled"]
    rows = [
        [
            "oracle (exact marginal)",
            f"{oracle['cl_pop'][0]:.4f}",
            f"{oracle['omega_g'][0]:.4f}",
            "—",
            f"{oracle['omega_s'][0]:.4f}",
            "—",
        ],
        [
            "**profiled two-level Laplace**",
            f"{profiled['cl_pop'][0]:.4f}",
            f"{profiled['omega_g'][0]:.4f}",
            signed(profiled["omega_g"][0], oracle["omega_g"][0]),
            f"{profiled['omega_s'][0]:.4f}",
            f"**{signed(profiled['omega_s'][0], oracle['omega_s'][0])}**",
        ],
    ]
    return table(
        [
            f"model", f"$CL_{{pop}}$ (truth {truth['cl_pop']})", f"$\\omega_g$ (truth {truth['omega_g']:.2f})",
            "rel. err vs. oracle", f"$\\omega_s$ (truth {truth['omega_s']:.2f})", "rel. err vs. oracle",
        ],
        ["---", "--:", "--:", "--:", "--:", "--:"],
        rows,
    )


PARAMETERS = [("omega_study", "omega_study"), ("omega_site", "omega_site"),
              ("omega_subject", "omega_subject"), ("cl_pop", "cl_pop")]


def cell(stats):
    return f"{100 * stats['mean']:.1f}% ({100 * stats['min']:.1f}-{100 * stats['max']:.1f}%)"


def rq6_extension_table(multi):
    rows = []
    for point in multi["points"]:
        rows.append(
            [str(point["n_studies"])]
            + [cell(point["parameters"][name]["profiled_vs_oracle_relative_error"]) for name, _ in PARAMETERS]
        )
    head = (
        f"{multi['repeats_per_point']} seeded repeats per point, "
        f"`N_SITES_PER_STUDY = {multi['points'][0]['n_sites_per_study']}`, "
        f"`N_SUBJECTS_PER_SITE = {multi['points'][0]['n_subjects_per_site']}`; relative error of the profiled "
        "estimate against the oracle (`reports/group_hub_multi_tier_scaling_evidence_full.json`, which also "
        "holds the comparison against truth):\n\n"
    )
    return head + table(
        ["`N_STUDIES`"] + [f"`{name}` vs-oracle (mean, min-max)" for name, _ in PARAMETERS],
        ["---", "--:", "--:", "--:", "--:"],
        rows,
    )


def rq6_extension_reading(multi):
    points = multi["points"]
    site = [p["parameters"]["omega_site"]["profiled_vs_oracle_relative_error"]["mean"] for p in points]
    subject = [p["parameters"]["omega_subject"]["profiled_vs_oracle_relative_error"]["mean"] for p in points]
    first, last = points[0]["n_studies"], points[-1]["n_studies"]
    monotonic = all(b <= a for a, b in zip(site, site[1:])) or all(b >= a for a, b in zip(site, site[1:]))
    shrinks = site[-1] < site[0] and monotonic
    if shrinks:
        raise SystemExit("omega_site's bias now shrinks monotonically with N_STUDIES; rewrite the RQ6 finding")
    trend = "with no monotonic trend" if not monotonic else "increasing monotonically"
    return (
        f"`omega_site` is {100 * site[0]:.1f}% at `N_STUDIES={first}` and {100 * site[-1]:.1f}% at "
        f"`N_STUDIES={last}`, {'flat to slightly increasing' if site[-1] >= site[0] else 'not shrinking steadily'} "
        f"over a {last // first}-fold increase, {trend}. `omega_subject` stays low "
        f"({100 * min(subject):.1f}-{100 * max(subject):.1f}%)."
    )


def below(value, reference):
    """`"44.8% below"` or `"3.0% above"`, the distance of `value` from `reference` as a share of it."""
    percent = 100 * (value - reference) / reference
    return f"{abs(percent):.1f}% {'below' if percent < 0 else 'above'}"


def study_a_joint_map(scaling, joint):
    point, truth = first_point(scaling), scaling["truth"]
    oracle = {name: point["oracle"][name][0] for name in ("cl_pop", "omega_g", "omega_s")}
    if joint["truth"] != truth or any(abs(joint["oracle"][k] - oracle[k]) > 1e-9 * abs(oracle[k]) for k in oracle):
        raise SystemExit("group_hub_joint_map_spike.json is not on the data the scaling report's first point holds")
    estimate = joint["joint_map"]
    if not (estimate["omega_g"] < oracle["omega_g"] and estimate["omega_s"] < oracle["omega_s"]):
        raise SystemExit("the joint penalized-MAP variances are no longer below the oracle's; rewrite Study A's reading")
    return (
        "The joint penalized-MAP estimate on the same data (`reports/group_hub_joint_map_spike.json`, written "
        f"by the test) is `CL_pop` {estimate['cl_pop']:.4f}, `omega_g` {estimate['omega_g']:.4f} and "
        f"`omega_s` {estimate['omega_s']:.4f}, i.e. `omega_g` {below(estimate['omega_g'], oracle['omega_g'])} "
        f"and `omega_s` {below(estimate['omega_s'], oracle['omega_s'])} the oracle's."
    )


RQ6_TIERS = [("cl_pop", "`CL_pop`"), ("omega_study", "`omega_study` (outermost)"),
             ("omega_site", "`omega_site` (middle)"), ("omega_subject", "`omega_subject` (innermost)")]


def rq6_rows(spike):
    names = [name.lower() for name in spike["parameters"]]
    truth = dict(zip(names, spike["truth"]))
    seeds = spike["seeds"]
    rows = {}
    for index, name in enumerate(names):
        oracle = [(s["oracle"][index] - truth[name]) / truth[name] for s in seeds]
        profiled = [(s["profiled"][index] - truth[name]) / truth[name] for s in seeds]
        first_positive = profiled[0] - oracle[0] >= 0
        rows[name] = {
            "oracle_abs": sum(abs(x) for x in oracle) / len(oracle),
            "oracle_signed": sum(oracle) / len(oracle),
            "profiled_abs": sum(abs(x) for x in profiled) / len(profiled),
            "profiled_signed": sum(profiled) / len(profiled),
            "same_direction": sum((p - o >= 0) == first_positive for o, p in zip(oracle, profiled)),
            "first_positive": first_positive,
            "n": len(seeds),
        }
    return rows


def rq6_spike_table(spike):
    rows = rq6_rows(spike)
    if sorted(rows) != sorted(name for name, _ in RQ6_TIERS):
        raise SystemExit("group_hub_multi_tier_spike.json: unexpected parameters")
    site, study, subject = rows["omega_site"], rows["omega_study"], rows["omega_subject"]
    if not (site["same_direction"] == site["n"] and not site["first_positive"]
            and site["profiled_abs"] > site["oracle_abs"]):
        raise SystemExit("omega_site's extra bias is no longer below the oracle in every seed and further from truth; "
                         "rewrite the RQ6 finding")
    if not (2 * study["same_direction"] > study["n"] and abs(study["profiled_signed"]) < abs(study["oracle_signed"])):
        raise SystemExit("omega_study no longer leans one way with the profiled estimate less biased; rewrite the RQ6 finding")
    if not 2 * subject["same_direction"] <= subject["n"]:
        raise SystemExit("omega_subject's direction now agrees in a majority of seeds; rewrite the RQ6 finding")
    body = [
        [
            label,
            f"{100 * rows[name]['oracle_abs']:.1f}%",
            f"{100 * rows[name]['oracle_signed']:+.1f}%",
            f"{100 * rows[name]['profiled_abs']:.1f}%",
            f"{100 * rows[name]['profiled_signed']:+.1f}%",
            f"{rows[name]['same_direction']}/{rows[name]['n']}",
        ]
        for name, label in RQ6_TIERS
    ]
    return table(
        ["tier", "mean abs. error vs. truth (oracle)", "signed (oracle)", "mean abs. error vs. truth (profiled)",
         "signed (profiled)", "same direction vs. oracle"],
        ["---", "--:", "--:", "--:", "--:", "--:"],
        body,
    )


def seconds(value):
    if value < 120:
        return f"{value:.1f} s"
    if value < 7200:
        return f"{value / 60:.1f} min"
    return f"{value / 3600:.1f} h"


def metric_profile_cost(profile):
    cases = {c["case"]: c for c in profile["cases"]}
    single, chain = cases["mbma_trial_nested_single_tier"], cases["group_chain_two_tier"]
    draws = 200
    return (
        f"- `GroupMetricField::laplace_nll_at` costs {seconds(single['mean_seconds'])} per call on the real MBMA "
        f"trial-nested fixture (mean of {profile['samples']} calls, {seconds(single['min_seconds'])}"
        f"–{seconds(single['max_seconds'])}), so {draws} `dOFV` draws cost about "
        f"{seconds(single['mean_seconds'] * draws)}; `GroupChainMetricField::laplace_nll_at` costs "
        f"{seconds(chain['mean_seconds'])} per call on the 2-tier chain fixture (4 studies x 3 sites x 4 subjects), "
        f"{single['mean_seconds'] / chain['mean_seconds']:.0f}x less "
        "(`reports/group_metric_profile.json`, `just group-metric-profile`)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "nested_random_effects"
    scaling = json.loads((layer / "reports" / "group_hub_scaling_evidence_full.json").read_text())
    multi = json.loads((layer / "reports" / "group_hub_multi_tier_scaling_evidence_full.json").read_text())
    joint = json.loads((layer / "reports" / "group_hub_joint_map_spike.json").read_text())
    spike = json.loads((layer / "reports" / "group_hub_multi_tier_spike.json").read_text())
    profile = json.loads((layer / "reports" / "group_metric_profile.json").read_text())
    render(
        layer / "README.md",
        {
            "study-a-table": study_a_table(scaling),
            "study-a-joint-map": study_a_joint_map(scaling, joint),
            "study-b-table": study_b_table(scaling),
            "rq6-spike-table": rq6_spike_table(spike),
            "rq6-extension-table": rq6_extension_table(multi),
            "rq6-extension-reading": rq6_extension_reading(multi),
            "metric-profile-cost": metric_profile_cost(profile),
        },
        args.check,
        "python3 validation/scripts/render_nested_random_effects.py",
    )


if __name__ == "__main__":
    main()
