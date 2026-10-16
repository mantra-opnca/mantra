#!/usr/bin/env python3
"""Render the nested-random-effects page's report-backed numbers into
`validation/nested_random_effects/README.md` (issue #174): the oracle and profiled rows of Studies A
and B from `reports/group_hub_scaling_evidence_full.json` (seed 0 of the `N_GROUPS = 4` point, the
seed the standalone spikes use) and the RQ6 extension table and reading from
`reports/group_hub_multi_tier_scaling_evidence_full.json`. The blocks the plot scripts own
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "nested_random_effects"
    scaling = json.loads((layer / "reports" / "group_hub_scaling_evidence_full.json").read_text())
    multi = json.loads((layer / "reports" / "group_hub_multi_tier_scaling_evidence_full.json").read_text())
    render(
        layer / "README.md",
        {
            "study-a-table": study_a_table(scaling),
            "study-b-table": study_b_table(scaling),
            "rq6-extension-table": rq6_extension_table(multi),
            "rq6-extension-reading": rq6_extension_reading(multi),
        },
        args.check,
        "python3 validation/scripts/render_nested_random_effects.py",
    )


if __name__ == "__main__":
    main()
