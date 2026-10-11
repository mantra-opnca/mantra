#!/usr/bin/env python3
"""Figure and README for validation/positive_definiteness (issue #278).

Reads reports/positive_definiteness.json (the `positive_definiteness_evidence` example) and, where
present, reports/stage1_account.json (the results the relative pivot test moved, recorded when it
landed; history, not regenerated), enforces the gate below, and regenerates
assets/positive-definiteness.{png,svg} and README.md. Exit status is non-zero when the gate fails.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation" / "positive_definiteness"
(OUT / "assets").mkdir(parents=True, exist_ok=True)
report = json.loads((OUT / "reports" / "positive_definiteness.json").read_text())
account_path = OUT / "reports" / "stage1_account.json"
account = json.loads(account_path.read_text()) if account_path.exists() else None

FLOOR = report["relative_pivot_floor"]
EPS = 2.220446049250313e-16

# Declared before the run.
# A matrix's verdict may not depend on the units of the data: the three scales are the same draws
# in power-of-two units, the same matrices exactly rescaled, so production must accept the same
# number at each (the same ones).
# The naive control must show the defect it stands for, or the study discriminates nothing.
CONTROL_SPREAD_AT_LEAST = 0.20
# Every matrix called rank deficient is, by an independent singular-value decomposition.
SINGULAR_RATIO_BOUND = 1e-10
# The pivot recovered from `L L^T` is good to about eps over its fraction of the diagonal entry.
RECOVERY_FACTOR = 10.0


def md(header, rows, text=False):
    """A markdown table; a `|` inside a cell would split it. Numeric columns are right-aligned
    unless the table is one of `text`."""
    def cell(value):
        return str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(cell(h) for h in header) + " |",
             "|" + "|".join("---:" if i and not text else "---" for i in range(len(header))) + "|"]
    for row in rows:
        assert len(row) == len(header), (header, row)
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(lines)


def pct(count, trials):
    return f"{100.0 * count / trials:.1f}%"


def sci(x, digits=1):
    return "n/a" if x is None else f"{x:.{digits}e}"


problems = []

deficient = report["rank_deficient"]
full = report["full_rank"]
for shape in deficient:
    n = shape["observations"]
    production = [s["accepted_by_production"] for s in shape["by_scale"]]
    control = [s["accepted_by_absolute_rule"] / s["trials"] for s in shape["by_scale"]]
    if len(set(production)) != 1 or len({s["non_positive_pivot"] for s in shape["by_scale"]}) != 1:
        problems.append(f"rank-deficient {n}x{n}: production accepts {production} of the same "
                        f"matrices in three units")
    if max(control) - min(control) < CONTROL_SPREAD_AT_LEAST:
        problems.append(f"rank-deficient {n}x{n}: the absolute rule's acceptance does not depend on "
                        f"units, so the control shows nothing")
    for s in shape["by_scale"]:
        if s["singular_value_ratio"]["largest"] > SINGULAR_RATIO_BOUND:
            problems.append(f"rank-deficient {n}x{n} at scale {s['matrix_scale']}: a matrix with "
                            f"singular-value ratio {s['singular_value_ratio']['largest']:.1e}")
for shape in full:
    n = shape["observations"]
    for s in shape["by_scale"]:
        if s["accepted_by_production"] != s["trials"]:
            problems.append(f"full-rank {n}x{n} at scale {s['matrix_scale']}: production refuses "
                            f"{s['trials'] - s['accepted_by_production']} of {s['trials']}")
    if all(s["accepted_by_absolute_rule"] == s["trials"] for s in shape["by_scale"]):
        problems.append(f"full-rank {n}x{n}: the absolute rule accepts every matrix at every scale")

grid = report["verdict_grid"]
control_depends_on_scale = False
for row in grid["rows"]:
    production = {cell["production"] for cell in row["cells"]}
    if len(production) != 1:
        problems.append(f"verdict grid, fraction {row['intended_fraction']:.0e}: production's verdict "
                        f"depends on the scale")
    expected = row["stored_fraction_above_floor"]
    if production != {expected}:
        problems.append(f"verdict grid, fraction {row['intended_fraction']:.0e}: production's verdict is "
                        f"not the stored fraction against the floor")
    if len({cell["absolute_rule"] for cell in row["cells"]}) != 1:
        control_depends_on_scale = True
if not control_depends_on_scale:
    problems.append("verdict grid: the absolute rule's verdict never depends on the scale")

fixtures = report["recovered_pivot"]["fixtures"]
recovered = fixtures[0]["rows"]
for fixture in fixtures:
    for row in fixture["rows"]:
        if row["accepted_by_production"] != (row["fraction_of_factor"] is not None):
            problems.append("recovered pivot: inconsistent row")
        error = row["relative_error_of_recovered_pivot"]
        if error is not None and error > RECOVERY_FACTOR * row["eps_over_fraction"]:
            problems.append(f"recovered pivot of {fixture['lower']} at p = {row['pivot']:.0e}: error "
                            f"{error:.1e} against eps / fraction {row['eps_over_fraction']:.1e}")

damping = report["damping"]
if len({row["damping_over_scale"] for row in damping["rows"]}) != 1:
    problems.append("damping: the damping of an indefinite matrix is not the same fraction of it in every unit")
if not all(row["factored"] for row in damping["rows"]):
    problems.append("damping: a damped matrix did not factor")
singular = damping["singular_at_1e12"]
if singular["production"]["attempts"] != 2 or not singular["production"]["factored"]:
    problems.append("damping: the singular matrix at 1e12 did not factor at its first damped attempt")

# Figure.
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
colors = [ds.TEAL, ds.ORANGE, ds.PURPLE]

ax = axes[0]
for shape, color in zip(deficient, colors):
    unit_scale = next(s for s in shape["by_scale"] if s["matrix_scale"] == "1")
    xs = [t["threshold"] for t in unit_scale["accepted_by_fraction_threshold"]]
    ys = [100.0 * t["accepted"] / unit_scale["trials"]
          for t in unit_scale["accepted_by_fraction_threshold"]]
    ax.plot(xs, ys, marker="o", color=color,
            label=f"{shape['observations']}x{shape['observations']}, rank {shape['rank_at_most']}")
ax.axvline(FLOOR, color=ds.TEXT_MUTED, linestyle="--", linewidth=1)
ax.text(FLOOR * 1.4, ax.get_ylim()[1] * 0.92, "floor", color=ds.TEXT_MUTED, fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("threshold on the pivot as a fraction of its diagonal entry")
ax.set_ylabel("rank-deficient matrices accepted (%)")
ax.set_title("No threshold near rounding is a rank test")
ax.grid(True, alpha=0.6)
ax.legend(fontsize=8)

ax = axes[1]
shape = next(s for s in deficient if s["observations"] == 12)
labels = [s["matrix_scale"] for s in shape["by_scale"]]
width = 0.38
positions = range(len(labels))
ax.bar([p - width / 2 for p in positions],
       [100.0 * s["accepted_by_absolute_rule"] / s["trials"] for s in shape["by_scale"]],
       width, color=ds.PINK, label="pivot > 1e-14 (before)")
ax.bar([p + width / 2 for p in positions],
       [100.0 * s["accepted_by_production"] / s["trials"] for s in shape["by_scale"]],
       width, color=ds.TEAL, label="pivot > 1e-14 of its diagonal entry (now)")
ax.set_xticks(list(positions))
ax.set_xticklabels(labels)
ax.set_xlabel("scale of the matrix")
ax.set_ylabel("rank-deficient 12x12 matrices accepted (%)")
ax.set_title("The verdict by the units of the data")
ax.grid(True, axis="y", alpha=0.6)
ax.legend(fontsize=8)

ax = axes[2]
accepted = [r for r in recovered if r["relative_error_of_recovered_pivot"]]
ax.plot([r["exact_fraction"] for r in accepted],
        [r["relative_error_of_recovered_pivot"] for r in accepted],
        marker="o", color=ds.TEAL, label="pivot recovered from L L^T (2x2 fixture)")
ax.plot([r["exact_fraction"] for r in recovered],
        [r["eps_over_fraction"] for r in recovered],
        linestyle="--", color=ds.ORANGE, label="eps / fraction")
ax.axvspan(min(r["exact_fraction"] for r in recovered) / 3, FLOOR, color=ds.PINK, alpha=0.12)
ax.text(FLOOR / 2.5, 1e-13, "refused", color=ds.PINK, fontsize=9, ha="right")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("pivot as a fraction of its diagonal entry")
ax.set_ylabel("relative error of the recovered pivot")
ax.set_title("What an accepted factor is good for")
ax.grid(True, alpha=0.6)
ax.legend(fontsize=8)

for ax in axes:
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "assets" / "positive-definiteness.png", dpi=150)
fig.savefig(OUT / "assets" / "positive-definiteness.svg")

# README.
lines = []
a = lines.append
a("# Positive definiteness is a property of the matrix, not of its units (issue #278)\n")
a("Generated by `just positive-definiteness` (part of `just validation`) from "
  "`crates/mantra-engine/examples/positive_definiteness_evidence.rs` and "
  "`validation/scripts/plot_positive_definiteness.py`. Do not edit by hand.\n")
a("`mantra_model::cholesky` is under every fit: it factors Omega and Pi, conditional Hessians, "
  "information matrices and metrics. It decided positive definiteness with `pivot <= 1e-14`, an "
  "absolute constant, so its verdict depended on the units the matrix was written in: it refused "
  "`1e-20 * I`, and it accepted a singular matrix of scale `1e6` on its rounding noise.\n")
a("## What changed\n")
a(f"Each pivot is tested as a fraction of its own diagonal entry, `pivot <= {FLOOR:.0e} * A_ii`. That "
  "fraction is the pivot of the correlation matrix: the share of a coordinate's variance that the "
  "coordinates before it do not explain. It has no units, and a power-of-two rescaling of any "
  "coordinate leaves it unchanged to the bit. The factor of a matrix that is still accepted is the "
  "one the old test returned, bit for bit, so a result can move only where a verdict does.\n")
a("The fallback that damps a matrix which does not factor (`cholesky_with_damping_floor`, and the "
  "arrow-structured copy of it in `mantra-engine`, now one schedule: "
  "`mantra_model::factor_with_damping_floor`) added an absolute `1e-8` above the Gershgorin shift. "
  "The margin is now `1e-8` in the matrix's own unit: one for a whitened "
  "Hessian `I + L^T A L` (unchanged there), the largest diagonal entry for a matrix in raw units (a "
  "data covariance, a block in chart units). The checks that a declared covariance is symmetric, that "
  "a `same` replica repeats its source and that a held group is uncorrelated with the rest are "
  "tolerances on the correlation, `1e-12 * sqrt(v_i v_j)`, where they were an absolute `1e-12`.\n")
a("![Acceptance of rank-deficient matrices by threshold and by units, and the accuracy of an accepted "
  "factor](assets/positive-definiteness.png)\n")
a("## Gate\n")
a(f"Declared before the run: production accepts the same number of rank-deficient matrices in each of "
  f"three power-of-two units (they are the same matrices, exactly rescaled), and the absolute rule kept "
  f"here as a control must differ by "
  f"at least {CONTROL_SPREAD_AT_LEAST:.0%} (otherwise the study discriminates nothing); every matrix "
  f"called rank deficient has singular-value ratio at most `{SINGULAR_RATIO_BOUND:.0e}` by an independent "
  "decomposition; every full-rank matrix factors at every scale; the verdict on a matrix of known pivot "
  "fraction is the same at every power-of-two scale and is that fraction against the floor; a recovered "
  f"pivot is within {RECOVERY_FACTOR:.0f} times `eps / fraction`; the damping of an indefinite matrix is "
  "the same fraction of it in every unit, and a singular matrix of scale `1e12` factors at its first "
  "damped attempt.\n")
a("**Result: " + ("passed." if not problems else "FAILED: " + "; ".join(problems)) + "**\n")
a("## It is not a rank test\n")
a(f"Sample covariances of `n` observations from `n` replicates: rank at most `n - 1` by construction, "
  f"{deficient[0]['by_scale'][0]['trials']} of each shape, the same draws in three power-of-two units "
  f"of the data. About half "
  "have a vanishing pivot that rounds to zero or below and are refused by any rule. The rest have one "
  "that rounds positive, and its size is set by the rounding of the matrix's own construction, not of "
  "the factorization: far above machine epsilon.\n")
rows = []
for shape in deficient:
    for s in shape["by_scale"]:
        rows.append([
            f"{shape['observations']}x{shape['observations']}",
            s["matrix_scale"],
            pct(s["non_positive_pivot"], s["trials"]),
            pct(s["accepted_by_absolute_rule"], s["trials"]),
            pct(s["accepted_by_production"], s["trials"]),
            sci(s["positive_pivot_fraction"]["median"]),
            sci(s["positive_pivot_fraction"]["p99"]),
            sci(s["positive_pivot_fraction"]["largest"]),
        ])
a(md(["Matrix", "Scale", "Pivot not positive", "Accepted before (pivot > 1e-14)",
      "Accepted now", "Positive pivot fraction: median", "99th percentile", "largest"], rows))
a("")
a("Before, the verdict was the units: nothing accepted at a scale of `2^-66` (`1.4e-20`), about half at "
  "`2^20` (`1.0e6`). Now it is the same in every unit, matrix for matrix, and it is still not zero. No "
  "threshold near rounding makes it zero:\n")
header = ["Matrix"] + [f"{t:.0e}" for t in report["thresholds"]]
rows = []
for shape in deficient:
    unit_scale = next(s for s in shape["by_scale"] if s["matrix_scale"] == "1")
    rows.append([f"{shape['observations']}x{shape['observations']}"]
                + [pct(t["accepted"], unit_scale["trials"])
                   for t in unit_scale["accepted_by_fraction_threshold"]])
a("Rank-deficient matrices accepted at unit scale, by the threshold on the pivot fraction:\n")
a(md(header, rows))
a("")
a("So an `Ok` from `cholesky` says the stored matrix is numerically positive definite. It does not say "
  "the matrix it was computed from has full rank. A caller that needs that decides it from the "
  "construction (NPDE refuses on the replicate count, `mantra-design` on an eigenvalue floor) or holds "
  "the pivot fraction to a floor of its own: `CovarianceWhitening` (CWRES, NPDE) and the fixed-effect "
  "metric's rank test both require `1e-10`, and both are compile-time asserted to be stricter than the "
  "factorization's.\n")
a("The control the other way, full-rank covariances of the same shapes from four times as many "
  "replicates:\n")
rows = []
for shape in full:
    for s in shape["by_scale"]:
        rows.append([
            f"{shape['observations']}x{shape['observations']}",
            s["matrix_scale"],
            pct(s["accepted_by_absolute_rule"], s["trials"]),
            pct(s["accepted_by_production"], s["trials"]),
            sci(s["positive_pivot_fraction"]["smallest"]),
        ])
a(md(["Matrix", "Scale", "Accepted before", "Accepted now", "Smallest pivot fraction"], rows))
a("")
a("## The verdict by scale\n")
a("`[[1, r], [r, 1]]` with `1 - r^2` as intended, at scales that are even powers of two (the square of "
  "a power-of-two unit, an exact rescaling of the factor). `+` accepted, `-` refused; before / now.\n")
header = ["Intended fraction", "Fraction as stored"] + [f"2^{e}" for e in grid["scale_exponents_of_two"]]
rows = []
for row in grid["rows"]:
    rows.append([f"{row['intended_fraction']:.0e}",
                 "not positive" if row["stored_fraction"] is None else sci(row["stored_fraction"], 2)]
                + [("+" if c["absolute_rule"] else "-") + " / " + ("+" if c["production"] else "-")
                   for c in row["cells"]])
a(md(header, rows))
a("")
a("Below a fraction of about `1e-16` the stored matrix no longer holds it: `1 - r^2` is rounding. The "
  "old rule called those singular matrices positive definite at a large scale and called the "
  "well-conditioned ones at the top of the table indefinite at a small one.\n")
a("## What an accepted factor is good for\n")
a("The factors of the #280 conditioning tests (`crates/mantra-fit/src/tests/omega_conditioning.rs`) and "
  "study (`validation/omega_conditioning`): Omega is formed as `L L^T` and factored again.\n")
for fixture in fixtures:
    a(f"`L = {fixture['lower']}`\n")
    rows = []
    for row in fixture["rows"]:
        rows.append([
            f"{row['pivot']:.0e}",
            sci(row["exact_fraction"], 2),
            "yes" if row["accepted_by_absolute_rule"] else "no",
            "yes" if row["accepted_by_production"] else "no",
            sci(row["relative_error_of_recovered_pivot"]),
            sci(row["eps_over_fraction"]),
        ])
    a(md(["Pivot p", "Fraction of its diagonal entry", "Accepted before", "Accepted now",
          "Relative error of the recovered pivot", "eps / fraction"], rows))
    a("")
a("The matrix form has lost the pivot to `eps` over its fraction: ten digits at a fraction of `1e-6`, "
  "none at the floor. That is the accuracy contract of the routine, stated in its documentation. A "
  "caller that already holds the factor, a point of the log-Cholesky chart above all, should hand it "
  "on and not ask for it back from `L L^T`.\n")
a("## The damping floor\n")
a(f"`{damping['indefinite']}`: the damping the schedule arrives at, as a multiple of the matrix's scale.\n")
rows = []
for row in damping["rows"]:
    rows.append([f"2^{row['scale_exponent_of_two']}", sci(row["scale"], 2),
                 f"{row['absolute_margin_damping_over_scale']:.6g}",
                 f"{row['damping_over_scale']:.10g}"])
a(md(["Units", "Scale", "Damping / scale before (shift + 1e-8)", "Damping / scale now"], rows))
a("")
a(f"`{singular['matrix']}`, singular: its floor is `{singular['floor']:.3g}`, ten times what the pivot "
  f"test asks of the damped matrix, and it factors after {singular['production']['attempts']} attempts "
  f"(the undamped one, then the floor). With the absolute margin alone, `1e12 + 1e-8` is `1e12` and the "
  f"schedule takes {singular['absolute_margin']['attempts']} attempts to reach a damping of "
  f"`{singular['absolute_margin']['damping']:.0e}`.\n")
if account is not None:
    a("## What the change moved\n")
    a(f"Recorded when the change landed (`reports/stage1_account.json`; history, not regenerated). "
      f"Method: {account['method']}. The factor of a matrix accepted under both rules is the same bit "
      f"for bit, so a case can differ between the last two builds only where a verdict flipped.\n")
    a(f"Of {account['cases_compared']} cases (every fit path, and every `mantra` command of "
      f"`just validation`), {account['identical']} are bit-identical to before, "
      f"{account['moved_by_the_pivot_test']} moved because of the pivot test, "
      f"{account['moved_by_the_damping_margin']} because of the damping margin and "
      f"{account['moved_by_the_warm_start_reach']} because of the warm-start reach (below). None moved "
      f"because of the covariance-cell tolerance, the held-group zero test, the transport guard or the "
      f"shared damping schedule.\n")
    a(md(["Case", "What flipped", "Before", "Now", "Why"],
         [[c["case"], c["flip"], c["before"], c["now"], c["reason"]] for c in account["cases"]],
         text=True))
    a("")
    for note in account.get("notes", []):
        a(note + "\n")
a("## Also gated in the crates\n")
a("- `crates/mantra-model/src/lib.rs`: a well-conditioned matrix factors at scales from `1e-300` to "
  "`1e150` and matches an independent factor; a power-of-two congruence gives the scaled factor bit for "
  "bit; an exactly collinear matrix at scale `1e5` (last pivot `+2.3e-10`, accepted before at x1 and x4 "
  "and refused at x2) is refused at each; the verdict at pivot fractions of `2^-33` and `2^-49` in four "
  "unit systems; the damping floor and schedule in the matrix's own unit; a model compiles with an Omega "
  "of scale `1e-24` and not with a singular one of scale `1e5`; symmetry at the scale of the variances. "
  "Each fails with the corresponding absolute constant restored.")
a("- `crates/mantra-engine/src/lib.rs`, `a_tight_prior_is_a_small_variance_at_any_scale`: a prior "
  "standard deviation from `1e-7` to `1e-100` evaluates, the mode goes to zero and the Laplace term "
  "stops moving.")
a("- `crates/mantra-information/src/lib.rs`, "
  "`variance_component_information_does_not_depend_on_the_units_of_the_data`: the information of a "
  "variance component, bit for bit, with the data in units of `2^-40`, damped or not.")
a("- `crates/mantra-fit/src/tests/omega_conditioning.rs`, "
  "`a_small_variance_is_a_point_of_the_omega_chart`: log-Cholesky coordinates down to `-200` apply and "
  "evaluate.")
a("")
(OUT / "README.md").write_text("\n".join(lines))
print(f"wrote {OUT / 'README.md'} and assets/positive-definiteness.png")
if problems:
    sys.exit("positive definiteness gate FAILED: " + "; ".join(problems))
