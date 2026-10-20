"""Renders the issue #81 axis 1 RQ3 (group-count scaling) figure and README section.

Usage: plot_nested_group_hub_scaling.py ROOT --mode smoke|full

Reads `validation/nested_random_effects/reports/group_hub_scaling_evidence_{mode}.json` (written by
`crates/mantra-fit/examples/nested_group_hub_scaling_evidence.rs --mode {mode}`) and, in `--mode
full` only, writes:

  validation/nested_random_effects/assets/group-hub-scaling.{png,svg}

and splices the generated evidence block into `validation/nested_random_effects/README.md` under
its own `<!-- evidence:group-hub-scaling:start/end -->` markers — distinct from the markers
`plot_nested_period_recovery.py` owns, so the two evidence generators never clobber each other.
`--mode smoke` (what `just validation` runs inline) only checks basic sanity on the fast smoke
slice — it never touches the figure or the README.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import argparse
import json
import pathlib
import re

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
args = parser.parse_args()

import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(args.root)
DIR = ROOT / "validation/nested_random_effects"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

EVIDENCE = json.loads((DIR / f"reports/group_hub_scaling_evidence_{args.mode}.json").read_text())

# Tolerances. The oracle must land in the right regime relative to the truth (loose: at small
# N_GROUPS a 4-group MLE has real sampling spread, this is a generator/oracle sanity check, not a
# recovery claim). The profiled estimator's own values must stay finite and positive at every
# scale. omega_s (subject tier) must stay well-recovered at every N_GROUPS, per phase 4a's own
# finding — a regression here would mean the shared estimator code broke, not that the subject-tier
# story changed. omega_g (group tier) is the open question itself: no tolerance is asserted on its
# value, only that it is finite and positive, since the point of this evidence is reporting the
# trend, not gating on a pre-decided threshold.
ORACLE_TRUTH_TOL = 1.0
OMEGA_S_TOL = 0.25


def pct(value):
    return f"{100.0 * value:+.1f}%"


points = EVIDENCE["points"]
truth = EVIDENCE["truth"]

for point in points:
    n_groups = point["n_groups"]
    for key in ("cl_pop", "omega_g", "omega_s"):
        for value in point["oracle"][key] + point["profiled"][key]:
            assert value > 0.0 and value < float("inf"), (
                f"N_GROUPS={n_groups}: non-finite/non-positive {key} estimate {value}"
            )
    oracle_og_mean = sum(point["oracle"]["omega_g"]) / len(point["oracle"]["omega_g"])
    oracle_rel_err = abs(oracle_og_mean - truth["omega_g"]) / truth["omega_g"]
    assert oracle_rel_err < ORACLE_TRUTH_TOL, (
        f"N_GROUPS={n_groups}: oracle mean omega_g={oracle_og_mean:.4f} is {pct(oracle_rel_err)} "
        f"from the truth {truth['omega_g']:g} — outside the loose sanity band, the generator or "
        "oracle itself looks broken, not merely small-sample noisy"
    )
    os_mean_err = point["profiled_omega_s_relative_error_vs_oracle"]["mean"]
    assert os_mean_err < OMEGA_S_TOL, (
        f"N_GROUPS={n_groups}: profiled omega_s mean relative error {pct(os_mean_err)} exceeds "
        f"{OMEGA_S_TOL:.0%} — phase 4a's own finding is that the subject tier's log-determinant "
        "correction pays off cleanly (~3-10% at N_GROUPS=4); a regression here means the shared "
        "estimator code broke, not that the story changed"
    )

if args.mode != "full":
    print(
        f"smoke slice sane ({len(points)} N_GROUPS points, "
        f"{EVIDENCE['repeats_per_point']} repeats each); figure and README untouched "
        "(run --mode full to render those)"
    )
    raise SystemExit(0)

# ---- figure: omega_g / omega_s relative bias vs. N_GROUPS --------------------------------------

fig, ax = plt.subplots(figsize=(7.0, 4.6))

n_groups_list = [point["n_groups"] for point in points]
og_mean = [100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["mean"] for point in points]
og_min = [100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["min"] for point in points]
og_max = [100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["max"] for point in points]
os_mean = [100.0 * point["profiled_omega_s_relative_error_vs_oracle"]["mean"] for point in points]
os_min = [100.0 * point["profiled_omega_s_relative_error_vs_oracle"]["min"] for point in points]
os_max = [100.0 * point["profiled_omega_s_relative_error_vs_oracle"]["max"] for point in points]

og_err = [[m - lo for m, lo in zip(og_mean, og_min)], [hi - m for m, hi in zip(og_mean, og_max)]]
os_err = [[m - lo for m, lo in zip(os_mean, os_min)], [hi - m for m, hi in zip(os_mean, os_max)]]

ax.errorbar(
    n_groups_list, og_mean, yerr=og_err, fmt="o-", color=ds.PINK, capsize=4, lw=1.8,
    markersize=6, label=r"$\omega_g$ (group tier)", zorder=3,
)
ax.errorbar(
    n_groups_list, os_mean, yerr=os_err, fmt="s-", color=ds.TEAL, capsize=4, lw=1.8,
    markersize=6, label=r"$\omega_s$ (subject tier)", zorder=3,
)
ax.axhline(0.0, color=ds.TEXT_MUTED, lw=1.0)
ax.set_xscale("log", base=2)
ax.set_xticks(n_groups_list)
ax.set_xticklabels([str(n) for n in n_groups_list])
ax.set_xlabel("N_GROUPS")
ax.set_ylabel("profiled two-level Laplace relative bias vs. oracle (%)")
ax.set_title(
    "Issue #81 RQ3: does the group-tier bias shrink with more groups?\n"
    f"(subjects_per_group={points[0]['subjects_per_group']}, "
    f"{EVIDENCE['repeats_per_point']} repeats/point, min–max whiskers)",
    fontsize=10,
)
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"group-hub-scaling.{ext}", dpi=140)
plt.close(fig)

# ---- the README block ---------------------------------------------------------------------------

# The two figures the opening sentence compares: the profiled estimator's `omega_g` against the
# oracle on the first point's first repeat (Study B's row), and the joint penalized-MAP's against the
# same oracle on the same data (Study A, `reports/group_hub_joint_map_spike.json`, written by
# `crates/mantra-fit/tests/nested_group_hub_spike.rs`).
JOINT_MAP = json.loads((DIR / "reports/group_hub_joint_map_spike.json").read_text())
phase_4a_point = points[0]
assert phase_4a_point["n_groups"] == 4, "the first sweep point is no longer N_GROUPS = 4"
phase_4a_oracle = phase_4a_point["oracle"]["omega_g"][0]
assert abs(JOINT_MAP["oracle"]["omega_g"] - phase_4a_oracle) <= 1e-9 * phase_4a_oracle, (
    "the joint-MAP report is not on the data the sweep's first repeat holds"
)
profiled_vs_oracle = (phase_4a_point["profiled"]["omega_g"][0] - phase_4a_oracle) / phase_4a_oracle
joint_vs_oracle = (JOINT_MAP["joint_map"]["omega_g"] - phase_4a_oracle) / phase_4a_oracle

lines = []
lines.append("## Phase 4a-ii evidence: does the group-tier bias shrink with more groups?")
lines.append("")
lines.append(
    "Phase 4a checked exactly one `(N_GROUPS, seed)` combination and found the profiled two-level "
    "Laplace estimator's group-tier bias (`omega_g`, "
    f"{pct(profiled_vs_oracle)} at `N_GROUPS=4`) barely moved relative "
    f"to the joint-MAP estimator's own {pct(joint_vs_oracle)}, unlike the subject tier's bias, which "
    "resolved almost entirely. This generalizes that spike one degree: the same generator, exact nested "
    "Gauss-Hermite oracle and profiled-Laplace estimator "
    "(`crates/mantra-fit/tests/support/nested_group_hub.rs`), swept over "
    f"`N_GROUPS ∈ {{{', '.join(str(n) for n in n_groups_list)}}}` at "
    f"`subjects_per_group={points[0]['subjects_per_group']}` (unchanged, so every point stays "
    "directly comparable to the phase 4a row), with "
    f"{EVIDENCE['repeats_per_point']} independently-seeded repeats per `N_GROUPS` value — a single "
    "seed cannot distinguish a real trend from where one seed happened to land. Deliberately "
    "excludes the RQ2 joint-MAP estimator: its cost grows roughly cubically in `N_GROUPS` (a dense "
    "finite-difference Newton solve over a `3 + N_GROUPS + N_SUBJECTS`-dimensional stacked vector), "
    "and RQ2's own finding is already answered and committed."
)
lines.append("")
lines.append(
    "| N_GROUPS | omega_g rel. bias (mean) | min–max | omega_s rel. bias (mean) | min–max |"
)
lines.append("|--:|--:|--:|--:|--:|")
for point in points:
    og = point["profiled_omega_g_relative_error_vs_oracle"]
    os_ = point["profiled_omega_s_relative_error_vs_oracle"]
    lines.append(
        "| {} | {} | {} – {} | {} | {} – {} |".format(
            point["n_groups"],
            pct(og["mean"]),
            pct(og["min"]),
            pct(og["max"]),
            pct(os_["mean"]),
            pct(os_["min"]),
            pct(os_["max"]),
        )
    )
lines.append("")
lines.append("![Group-tier bias vs. N_GROUPS](assets/group-hub-scaling.png)")
lines.append("")

worst_large_n = max(n for n in n_groups_list if n >= 32)
worst_point = next(point for point in points if point["n_groups"] == worst_large_n)
worst_mean = worst_point["profiled_omega_g_relative_error_vs_oracle"]["mean"]
first_point = points[0]
first_mean = first_point["profiled_omega_g_relative_error_vs_oracle"]["mean"]

if worst_mean < 0.15:
    lines.append(
        f"**The bias shrinks meaningfully with more groups.** At `N_GROUPS={first_point['n_groups']}` "
        f"the profiled estimator's `omega_g` mean relative bias is {pct(first_mean)}; by "
        f"`N_GROUPS={worst_large_n}` it has dropped to {pct(worst_mean)}, within the ~10-15% band "
        "this document treats as acceptable for a production path. This supports building phase "
        "4b-ii+'s production population-objective/`Sigma_latent`/Schur/information path on plain "
        "per-tier Laplace, with a documented caveat that small study counts (single digits) still "
        "carry a substantial group-level variance bias."
    )
else:
    lines.append(
        f"**The bias does not shrink to an acceptable level at realistic group counts.** At "
        f"`N_GROUPS={first_point['n_groups']}` the profiled estimator's `omega_g` mean relative "
        f"bias is {pct(first_mean)}; even by `N_GROUPS={worst_large_n}` it remains {pct(worst_mean)}"
        ", still substantial. This means phase 4b-ii+'s production path cannot rely on plain "
        "per-tier Laplace alone for the group-tier variance component — it needs a higher-order "
        "group-tier correction (e.g. adaptive Gauss-Hermite specifically at the group tier, since "
        "the subject tier's simpler Laplace already works well and does not need replacing) before "
        "a production `Sigma_latent`/Schur/information path can trust its own group-level variance "
        "estimate."
    )
lines.append("")

block = (
    "<!-- evidence:group-hub-scaling:start -->\n"
    + "\n".join(lines)
    + "\n<!-- evidence:group-hub-scaling:end -->"
)
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- evidence:group-hub-scaling:start -->" in text:
    text = re.sub(
        r"<!-- evidence:group-hub-scaling:start -->.*<!-- evidence:group-hub-scaling:end -->",
        lambda _m: block,
        text,
        flags=re.S,
    )
else:
    marker = "## Phase 4b-i evidence: stochastic simulation with a genuine per-group draw"
    assert marker in text, f"expected to find {marker!r} to insert the new section before it"
    text = text.replace(marker, block + "\n\n" + marker, 1)
readme.write_bytes(text.encode())

print(
    f"wrote figure and README evidence ({len(points)} N_GROUPS points, "
    f"omega_g bias {pct(first_mean)} -> {pct(worst_mean)} from N_GROUPS={first_point['n_groups']} "
    f"to N_GROUPS={worst_large_n})"
)
