#!/usr/bin/env python3
"""Figure and README for validation/positive_definiteness (issue #278).

Reads reports/positive_definiteness.json (the `positive_definiteness_evidence` example),
reports/unit_scaling.json (the `unit_scaling_evidence` example: fits and a diagnostic under exact
changes of units) and, where present, reports/stage1_account.json, reports/stage2_account.json and
reports/stage3_account.json (what each stage moved, recorded when it landed) and
reports/unit_scaling_baseline.json (the unit-scaling study at the commit before the third stage);
those four are history, not regenerated. Enforces the gates below and regenerates assets/positive-definiteness.{png,svg},
assets/unit-scaling.{png,svg} and README.md. Exit status is non-zero when a gate fails.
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
factor_account_path = OUT / "reports" / "stage2_account.json"
factor_account = json.loads(factor_account_path.read_text()) if factor_account_path.exists() else None
units_account_path = OUT / "reports" / "stage3_account.json"
units_account = json.loads(units_account_path.read_text()) if units_account_path.exists() else None

units = json.loads((OUT / "reports" / "unit_scaling.json").read_text())
units_before_path = OUT / "reports" / "unit_scaling_baseline.json"
units_before = json.loads(units_before_path.read_text()) if units_before_path.exists() else None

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

# A covariance declared by its factor (the second stage of the issue). Declared before the run:
# the factor form compiles at every pivot of the sweep, the plan carries the declared pivot to the
# bit, and the model written out and read back is the same model to the bit; the matrix form is
# refused wherever the pivot is at most the floor's share of its variance, and where it is
# accepted the pivot its plan carries is within RECOVERY_FACTOR times eps over that share of the
# declared one (and is not the declared one below a share of FACTOR_LOSS_VISIBLE_BELOW).
FACTOR_LOSS_VISIBLE_BELOW = 1e-6
factor_form = report["factor_form"]
for row in factor_form["rows"]:
    at = f"pivot {row['pivot']:.0e}"
    by_factor, by_matrix = row["by_factor"], row["by_matrix"]
    share = row["pivot_share_of_its_variance"]
    if not by_factor["compiled"]:
        problems.append(f"{at}: the factor form does not evaluate ({by_factor['failure']})")
    else:
        if by_factor["carried_pivot"] != row["pivot"]:
            problems.append(f"{at}: the plan carries {by_factor['carried_pivot']!r}, not the declared pivot")
        if not by_factor["round_trip_exact"]:
            problems.append(f"{at}: the factor-declared model written out and read back is another model")
    if share <= FLOOR and by_matrix["compiled"]:
        problems.append(f"{at}: the matrix form is accepted with a pivot at {share:.1e} of its variance")
    if by_matrix["compiled"]:
        error = abs(by_matrix["carried_pivot"] - row["pivot"]) / row["pivot"]
        if error > RECOVERY_FACTOR * EPS / share:
            problems.append(f"{at}: the matrix form's pivot is off by {error:.1e}, beyond eps over its share")
        if share < FACTOR_LOSS_VISIBLE_BELOW and error == 0.0:
            problems.append(f"{at}: the matrix form recovers the pivot exactly, so the control shows nothing")
for entry in factor_form["fixtures"]:
    declared_by_factor = ".factor." in entry["fixture"]
    if declared_by_factor != entry["outcome"]["compiled"]:
        problems.append(f"{entry['fixture']}: "
                        + ("does not evaluate" if declared_by_factor else "is accepted, and should be refused"))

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

# A fit under an exact change of units (the third stage of the issue). Declared before the run.
# The optimizers that step in a metric, and whose constants are therefore comparable across units:
METRIC_OPTIMIZERS = ["rtr", "rbfgs", "natural-gradient", "fisher"]
# The two the request names: the default and its quasi-Newton sibling give the same fit.
GATED_OPTIMIZERS = ["rtr", "rbfgs"]
OPTIMIZER_NAMES = {"rtr": "Rtr (default)", "rbfgs": "Rbfgs", "natural-gradient": "NaturalGradient",
                   "fisher": "Fisher", "bfgs": "Bfgs", "lbfgs": "Lbfgs"}
# A real-domain coefficient written in units from 2^-30 to 2^30 is the same model to the bit: the
# same iterations and an objective within this of the one at unit scale.
REAL_UNITS_OBJECTIVE = 1e-9
# Random effects written in smaller units, down to 2^-30, likewise, to the rounding of the mode
# searches (whose tolerance is in the effects' own units).
ETA_UNITS_OBJECTIVE = 1e-6
# In larger units the engine's conventions bound the range (see the README): to 2^10 the fit
# converges and its objective is within this.
ETA_UNITS_LARGE_EXPONENT = 10
ETA_UNITS_LARGE_OBJECTIVE = 1e-4
# The study must show the defect: before the change the default optimizer was off by at least
# this, or unconverged, somewhere in each sweep.
UNITS_CONTROL_OBJECTIVE = 1.0
# An occasion-level variance the data inform is the same estimate in any units of its effect.
COLLAPSE_OBJECTIVE = 1e-6
OLD_COLLAPSE_LINE = "Pi has collapsed toward zero"


def unit_rows(document, section, optimizer):
    return sorted((row for row in document[section]["rows"] if row["optimizer"] == optimizer),
                  key=lambda row: row["exponent_of_two"])


def objective_shift(rows):
    """Each row's objective minus the one at unit scale; None for a fit that failed."""
    reference = next(row for row in rows if row["exponent_of_two"] == 0)
    return [None if row.get("failure") else row["objective"] - reference["objective"] for row in rows]


def same_fit(rows, bound, exponents):
    """The rows at `exponents` that are not the fit at unit scale to within `bound`."""
    reference = next(row for row in rows if row["exponent_of_two"] == 0)
    off = []
    for row in rows:
        if row["exponent_of_two"] not in exponents:
            continue
        if row.get("failure"):
            off.append(f"2^{row['exponent_of_two']} failed")
        elif (row["converged"] != reference["converged"]
              or abs(row["objective"] - reference["objective"]) > bound):
            off.append(f"2^{row['exponent_of_two']} off by {row['objective'] - reference['objective']:.1e}")
    return off


unit_exponents = units["exponents_of_two"]
for optimizer in GATED_OPTIMIZERS:
    rows = unit_rows(units, "real_units", optimizer)
    off = same_fit(rows, REAL_UNITS_OBJECTIVE, unit_exponents)
    if len({row.get("iterations") for row in rows}) != 1:
        off.append("the iteration count depends on the units")
    if off:
        problems.append(f"units of a real coefficient, {optimizer}: " + ", ".join(off))
    rows = unit_rows(units, "eta_units", optimizer)
    off = same_fit(rows, ETA_UNITS_OBJECTIVE, [e for e in unit_exponents if e <= 0])
    if len({row.get("iterations") for row in rows if row["exponent_of_two"] <= 0}) != 1:
        off.append("the iteration count depends on the units")
    off += same_fit(rows, ETA_UNITS_LARGE_OBJECTIVE,
                    [e for e in unit_exponents if 0 < e <= ETA_UNITS_LARGE_EXPONENT])
    if off:
        problems.append(f"units of the random effects, {optimizer}: " + ", ".join(off))
if units_before is not None:
    for section in ("real_units", "eta_units"):
        if not same_fit(unit_rows(units_before, section, "rtr"), UNITS_CONTROL_OBJECTIVE,
                        unit_exponents if section == "real_units" else [e for e in unit_exponents if e <= 0]):
            problems.append(f"{section}: the default optimizer did not depend on the units before the "
                            f"change either, so the study shows nothing")

collapse = units["collapse_report"]
collapse_cohorts = []
for row in collapse["rows"]:
    if row["cohort"] not in collapse_cohorts:
        collapse_cohorts.append(row["cohort"])
INFORMED, UNINFORMED = collapse_cohorts


def collapse_rows(document, cohort):
    return sorted((row for row in document["collapse_report"]["rows"] if row["cohort"] == cohort),
                  key=lambda row: row["exponent_of_two"])


for cohort, expected in ((INFORMED, False), (UNINFORMED, True)):
    rows = collapse_rows(units, cohort)
    reference = next(row for row in rows if row["exponent_of_two"] == 0)
    for row in rows:
        at = f"collapse report, {cohort}, 2^{row['exponent_of_two']}"
        if row.get("failure"):
            problems.append(f"{at}: the fit failed ({row['failure']})")
            continue
        if row["metric_reports_an_uninformed_pi_coordinate"] != expected:
            problems.append(f"{at}: the metric " + ("does not report" if expected else "reports")
                            + " an uninformed Pi coordinate")
        if any("collapsed toward zero" in line for line in row["boundary_diagnostics"]):
            problems.append(f"{at}: a diagnostic still reads a variance's own number")
        if abs(row["objective"] - reference["objective"]) > COLLAPSE_OBJECTIVE:
            problems.append(f"{at}: the objective is off by {row['objective'] - reference['objective']:.1e}")
if not any(row["absolute_threshold_control_says_collapsed"] for row in collapse_rows(units, INFORMED)):
    problems.append("collapse report: the absolute threshold never calls an informed variance collapsed, "
                    "so the control shows nothing")

# Figure: a fit under a change of units.
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
EXACT = 1e-17


def plot_shift(ax, section, title, xlabel):
    for optimizer, color in zip(GATED_OPTIMIZERS, (ds.TEAL, ds.ORANGE)):
        for document, style, when in ((units_before, "--", "before"), (units, "-", "now")):
            if document is None:
                continue
            rows = unit_rows(document, section, optimizer)
            shifts = objective_shift(rows)
            xs = [row["exponent_of_two"] for row, shift in zip(rows, shifts) if shift is not None]
            ys = [max(abs(shift), EXACT) for shift in shifts if shift is not None]
            ax.plot(xs, ys, linestyle=style, marker="o", color=color, alpha=0.55 if when == "before" else 1.0,
                    label=f"{OPTIMIZER_NAMES[optimizer]}, {when}")
            failed = [row["exponent_of_two"] for row, shift in zip(rows, shifts) if shift is None]
            ax.scatter(failed, [30.0] * len(failed), marker="x", color=color, zorder=3,
                       alpha=0.55 if when == "before" else 1.0)
    ax.set_yscale("log")
    ax.set_ylim(EXACT / 3, 300.0)
    ax.axhline(EXACT, color=ds.TEXT_MUTED, linestyle=":", linewidth=1)
    ax.text(unit_exponents[0], EXACT * 2.0, "the same to the bit", color=ds.TEXT_MUTED, fontsize=8)
    ax.set_xticks(unit_exponents)
    ax.set_xticklabels([f"2^{e}" for e in unit_exponents])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("objective at the fit, difference from unit scale (nats)")
    ax.set_title(title)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="center left")


plot_shift(axes[0], "real_units", "A real coefficient in other units", "units of the coefficient")
plot_shift(axes[1], "eta_units", "The random effects in other units (x: the fit fails)",
           "units of the random effects")
ax = axes[2]
for cohort, color in ((INFORMED, ds.TEAL), (UNINFORMED, ds.PURPLE)):
    rows = [row for row in collapse_rows(units, cohort) if not row.get("failure")]
    ax.plot([row["exponent_of_two"] for row in rows], [max(row["pi_as_written"], 1e-210) for row in rows],
            marker="o", color=color, label=cohort)
    called = [row for row in rows if row["absolute_threshold_control_says_collapsed"]]
    ax.scatter([row["exponent_of_two"] for row in called],
               [max(row["pi_as_written"], 1e-210) for row in called],
               s=150, facecolors="none", edgecolors=ds.PINK, linewidths=1.6, zorder=3,
               label='"collapsed" by the number (before)' if cohort == INFORMED else None)
    said = [row for row in rows if row["metric_reports_an_uninformed_pi_coordinate"]]
    ax.scatter([row["exponent_of_two"] for row in said], [max(row["pi_as_written"], 1e-210) for row in said],
               marker="s", s=28, color=ds.ORANGE, zorder=4,
               label="uninformed by the metric (now)" if cohort == UNINFORMED else None)
ax.axhline(collapse["absolute_threshold_control"], color=ds.PINK, linestyle="--", linewidth=1)
ax.set_yscale("log")
ax.set_xticks(collapse["exponents_of_two"])
ax.set_xticklabels([f"2^{e}" for e in collapse["exponents_of_two"]])
ax.set_xlabel("units of the occasion effect")
ax.set_ylabel("fitted occasion-level variance, as written")
ax.set_title("When is a variance collapsed?")
ax.grid(True, alpha=0.6)
ax.legend(fontsize=8, loc="center right")
for ax in axes:
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "assets" / "unit-scaling.png", dpi=150)
fig.savefig(OUT / "assets" / "unit-scaling.svg")
plt.close(fig)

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
  "`crates/mantra-engine/examples/positive_definiteness_evidence.rs`, "
  "`crates/mantra-fit/examples/unit_scaling_evidence.rs` and "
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
a(f"For a fit under a change of units, declared before the run: `Rtr` and `Rbfgs` give the same fit "
  f"(the same convergence and iteration count, the objective within `{REAL_UNITS_OBJECTIVE:.0e}`) with a "
  f"real-domain coefficient written in units from `2^{unit_exponents[0]}` to `2^{unit_exponents[-1]}`, "
  f"and with the random effects written in units from `2^{unit_exponents[0]}` to one (within "
  f"`{ETA_UNITS_OBJECTIVE:.0e}`); to `2^{ETA_UNITS_LARGE_EXPONENT}` the fit converges within "
  f"`{ETA_UNITS_LARGE_OBJECTIVE:.0e}`; before the change the default optimizer was off by more than "
  f"`{UNITS_CONTROL_OBJECTIVE:.0f}` nat or unconverged somewhere in each sweep (otherwise the study shows "
  f"nothing); an occasion-level variance the data inform is never reported as uninformed and one they "
  f"do not always is, in every unit, with the objective within `{COLLAPSE_OBJECTIVE:.0e}`, and no "
  f"diagnostic reads a variance's own number.\n")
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
a("## A covariance carried by its factor\n")
a("The table above is why the test alone was not enough. A plan held a covariance as a matrix and "
  "factored it wherever it was needed, a fit moved it on its log-Cholesky chart by forming `L L^T` "
  "and factoring that again, and a fitted model was written as the matrix. Each of those is the "
  "recovery the table measures: a pivot good to `eps` over its share of its diagonal entry, and none "
  "below the floor. Of the 48 \"log-Cholesky retraction failed\" rows in the committed reports when the "
  "issue was opened, 47 were refused under any relative threshold for that reason.\n")
a("A covariance is now carried by its factor. The grammar may declare a block by `covariance_cholesky` "
  "(an additive v1alpha5 field; `docs/model-ir.md`), the plan holds one factor per prior block and "
  "everything that whitens a random effect reads it, a chart move hands its factor to the plan, and a "
  "fit writes the factor of the point it reached. The matrix is still declared, written and read; it "
  "is no longer the source of the factor.\n")
a(f"`{factor_form['model']}`, {factor_form['subjects']} subjects: the same covariance declared by the "
  f"factor and, as the control, by the matrix `L L^T`.\n")
rows = []
for row in factor_form["rows"]:
    by_factor, by_matrix = row["by_factor"], row["by_matrix"]
    if by_matrix["compiled"]:
        error = abs(by_matrix["carried_pivot"] - row["pivot"]) / row["pivot"]
        matrix_cells = [sci(error), f"{by_matrix['objective']:.10f}"]
    else:
        matrix_cells = ["refused", "refused"]
    rows.append([f"{row['pivot']:.0e}", sci(row["pivot_share_of_its_variance"]),
                 "yes" if by_factor["carried_pivot"] == row["pivot"] else "no",
                 f"{by_factor['objective']:.10f}" if by_factor["compiled"] else "refused",
                 "yes" if by_factor["round_trip_exact"] else "no",
                 *matrix_cells])
a(md(["Last pivot", "Its share of its variance", "By factor: the plan carries it to the bit",
      "By factor: objective", "By factor: written and read back to the bit",
      "By matrix: relative error of the carried pivot", "By matrix: objective"], rows))
a("")
refused_from = next((row["pivot"] for row in factor_form["rows"] if not row["by_matrix"]["compiled"]), None)
differs_from = next(
    (row["pivot"] for row in factor_form["rows"]
     if row["by_matrix"]["compiled"] and row["by_matrix"]["carried_pivot"] != row["pivot"]), None)
a("The objective barely depends on a variance that small, and the two forms agree where both exist. "
  "What differs is the model: the matrix form's plan holds another pivot"
  + (f" from a pivot of `{differs_from:.0e}` on" if differs_from else "")
  + (f", and from `{refused_from:.0e}` it holds none" if refused_from else "")
  + ". A derivative with respect to that pivot, and a fit that moves it, need the pivot itself "
  "(`validation/omega_conditioning/README.md` takes the Laplace objective's derivatives to `1e-12` "
  "this way).\n")
a("Two checked-in packages at a pivot of `1e-9`, a worked example of each form:\n")
a(md(["Package", "Compiles", "Objective or refusal"],
     [[f"`{entry['fixture']}`", "yes" if entry["outcome"]["compiled"] else "no",
       f"{entry['outcome']['objective']:.10f}" if entry["outcome"]["compiled"] else entry["outcome"]["failure"]]
      for entry in factor_form["fixtures"]], text=True))
a("")
a("With the factor carried, the refusal that used to stop a fit following a variance to zero is "
  "gone. That stop was never declared, and it is now: a fitter refuses a trial at or below "
  "`FitConfig::covariance_pivot_floor` (default `1e-14` of the variance, `--covariance-pivot-floor`, "
  "`0` for none), by name, and counts the refusals in its boundary diagnostics. At the default the "
  "fits that used to meet the wall stop where they did.\n")
a("## A fit does not depend on the units of its parameters\n")
a("The pivot test was one absolute constant of several. The others sat in the fitters, each comparing "
  "a number in the model's units with one:\n")
a(md(["Where", "Before", "Now"], [
    ["The metric ridge of every metric-based optimizer and of the reported uncertainty "
     "(`add_relative_ridge`, the natural-gradient and Fisher directions)",
     "`ridge * max(abs(a_ii), 1)`", "`ridge * max(abs(a_ii), 1 / s_i^2)`, `s_i` the coordinate's chart unit"],
    ["The uninformed-coordinate rule of a metric block and the fixed-effect rank test",
     "an entry at most `1e-10` of the block's largest, or of one",
     "the same comparison on `s_i^2 a_ii`"],
    ["The design optimizer's ridge (`rtr_core`, used by `mantra-design`)", "`ridge` added to the diagonal",
     "the same on a logged, logit or simplex coordinate, whose unit is one; `ridge` times its own metric "
     "entry on an identity-chart coordinate"],
    ["The damping of a joint estimating-equation step", "`1e-8 * max(scale, 1)`", "`1e-8 * scale`"],
    ["The agreement ratio of a mode-search step", "formed where the predicted decrease exceeds `1e-14`",
     "formed where it exceeds the objective's resolution at the step"],
    ["\"Pi has collapsed toward zero\", \"residual-error scale has collapsed toward zero\"",
     "the fitted number below `1e-6`",
     "a coordinate the fit's metric finds uninformed, in chart units"],
], text=True))
a("")
a("A chart unit is what one unit of a coordinate means. A logged quantity (a positive or bounded fixed "
  "effect on its chart, a logged Cholesky diagonal, a log residual scale, a mixture logit) is in units "
  "of one: its step is a ratio. A strict-lower coordinate of a log-Cholesky chart is in the units of "
  "its row's effect, so its unit is that effect's prior standard deviation. A `real`-domain fixed "
  "effect on the identity chart has no unit a fitter can know, so nothing absolute is compared with "
  "it: its ridge is relative to its own entry, and a metric that carries exactly no information on it "
  "is refused by name where the `1` used to lift it by `1e-6` "
  "(`crates/mantra-fit/src/chart_units.rs`).\n")
a("![The objective at the fit under a change of units, before and now, and when an occasion-level "
  "variance is reported as collapsed](assets/unit-scaling.png)\n")
a("Two exact symmetries of a model, each by a power of two, so the rescaled model is the same model to "
  "the bit wherever its numbers enter the likelihood. Each is fitted from the same start by every "
  f"population optimizer at default settings.\n")


def fit_cell(row, reference):
    if row.get("failure"):
        return "fails"
    shift = row["objective"] - reference["objective"]
    return (f"{row['iterations']}" + ("" if row["converged"] else " (not converged)") + ", "
            + ("0" if shift == 0.0 else f"{shift:+.0e}"))


def unit_table(document, section):
    header = ["Optimizer"] + [f"2^{e}" for e in unit_exponents]
    rows = []
    for optimizer in OPTIMIZER_NAMES:
        fits = unit_rows(document, section, optimizer)
        reference = next(row for row in fits if row["exponent_of_two"] == 0)
        rows.append([OPTIMIZER_NAMES[optimizer]] + [fit_cell(row, reference) for row in fits])
    return md(header, rows)


before_commit = units_before["commit"][:8] if units_before is not None else None
for section, title, what in (
        ("real_units", "### A real-domain coefficient",
         "Each cell: iterations, and the objective at the fit minus the one at unit scale (nats; `0` is "
         "the same to the bit)."),
        ("eta_units", "### The random effects",
         "The same cells. Omega is declared by its factor, off the axes, so the strict-lower coordinates "
         "carry the units.")):
    a(title + "\n")
    a(f"`{units[section]['model']}`, {units[section]['subjects']} subjects. {what}\n")
    a("Now:\n")
    a(unit_table(units, section))
    a("")
    if units_before is not None:
        a(f"Before (`{before_commit}`, `reports/unit_scaling_baseline.json`; history, not regenerated):\n")
        a(unit_table(units_before, section))
        a("")
    if section == "real_units":
        a("The four optimizers that step in a metric give the same fit in every unit, iteration for "
          "iteration. `Bfgs` and `Lbfgs` step in the chart's own coordinates, from the gradient scaled "
          "to at most one chart unit and then a scaled identity (issue #331), so "
          "their path depends on the units by construction; that is what a Euclidean quasi-Newton "
          "method is, and it is shown here, not gated.\n")
evaluations = units["eta_units"]["evaluation_at_the_start"]
reference = next(row for row in evaluations if row["exponent_of_two"] == 0)
a("The random effects' own units are not free in the same way, by decision (issue #280): a mode "
  "search stops on the gradient with respect to the effects themselves, so `eta_tolerance` is in "
  "their units, and its coordinates are the whitened ones rescaled only along a prior direction "
  "looser than one. The fitters above no longer add anything to that. What remains is the "
  "evaluation's, measured here on the same model at its start, with no fitter involved:\n")
rows = []
for row in evaluations:
    if row.get("failure"):
        rows.append([f"2^{row['exponent_of_two']}", "fails: " + row["failure"].split(" (hint")[0], "", ""])
    else:
        shift = row["objective"] - reference["objective"]
        rows.append([f"2^{row['exponent_of_two']}", "0" if shift == 0.0 else f"{shift:+.1e}",
                     row["modes_stopped_at_the_objective_s_resolution"], row["modes_not_converged"]])
a(md(["Units of the random effects", "Objective minus the one at unit scale",
      "Modes stopped at the objective's resolution", "Modes not converged"], rows))
a("")
a("In smaller units the objective is the same to the tolerance of the mode searches, down to where "
  "`eta_tolerance` is below what the gradient resolves; there every search stops at the objective's "
  "rounding, is reported as converged at its resolution, and the fit's diagnostics count it. In larger "
  "units the same tolerance is looser in the effects' own terms and the objective drifts with it, then "
  "modes stop converging and are counted, and then the evaluation fails by name. A model whose random "
  "effects are of order one, which is every model in this repository, is in the middle of the table; "
  "one that writes an effect in units thousands of times larger needs `eta_tolerance` set for it.\n")
a("### When is a variance collapsed?\n")
a(f"`{collapse['model']}`, {collapse['subjects']} subjects, two cohorts simulated from the same truth: "
  f"one with occasion-to-occasion variability and one with none. A fit reported \"Pi has collapsed "
  f"toward zero\" where the fitted variance's number was below "
  f"`{collapse['absolute_threshold_control']:.0e}`. That is a statement about the units of the occasion "
  "effect. What is collapsed is a variance the data do not inform, and the fit already has a rule for "
  "that: a coordinate whose expected information is negligible beside the block's largest, in chart "
  "units, which is what the single-level fitters report for Omega and the residual block. The occasion "
  "fitter now applies it to Omega, Pi and Rho, gives such a coordinate the information its effects "
  "would carry if observed (as the single-level Omega block has since issue #280), and reports it.\n")
before_rows = {}
if units_before is not None:
    for row in units_before["collapse_report"]["rows"]:
        before_rows[(row["cohort"], row["exponent_of_two"])] = row
rows = []
for cohort in collapse_cohorts:
    for row in collapse_rows(units, cohort):
        before = before_rows.get((cohort, row["exponent_of_two"]))
        if before is None or before.get("failure"):
            said_before = "n/a"
        else:
            said_before = ("collapsed" if any(OLD_COLLAPSE_LINE in line for line in before["boundary_diagnostics"])
                           else "nothing")
        rows.append([cohort, f"2^{row['exponent_of_two']}", sci(row["pi_as_written"], 2),
                     sci(row["pi_in_original_units"], 2), f"{row['objective']:.6f}", row["iterations"],
                     said_before,
                     "uninformed" if row["metric_reports_an_uninformed_pi_coordinate"] else "nothing"])
a(md(["Cohort", "Units of the occasion effect", "Fitted Pi as written", "In the original units", "Objective",
      "Iterations", f"Reported before ({before_commit})", "Reported now"], rows))
a("")
a("The estimate, the objective and the path are the same in every unit, before and now; what the fit "
  "said about it was not. At the smallest unit the mode searches do not reach `eta_tolerance` (the "
  "convention above) and the fit says that instead. A variance that goes to zero is followed as far as "
  "the trust region takes it, in either units, and is reported from its information. The model-only "
  "diagnostics that remain are ratios (an eigenvalue ratio, a correlation, a `bounded` residual "
  "parameter within `1e-6` of its declared width of an end). The optimizers that assemble no "
  "expected-information block while they run (`Bfgs`, `Lbfgs`, the Euclidean and the diagonal "
  "natural-gradient descents) and the identity-metric group fitters have no rule that could find a "
  "coordinate uninformed on the way: each assembles its "
  "expected-information blocks once, at the point it reports, and reads them by the same rule "
  "(\"at the fitted point k of the n coordinates of the Pi expected-information block have negligible "
  "information in chart units\"), and says so when that assembly could not be made.\n")
if units_account is not None:
    a("### What the chart-unit rules moved\n")
    a(f"Recorded when the third stage landed (`reports/stage3_account.json`; history, not "
      f"regenerated). {units_account['method']}\n")
    a(md(["What", "Before", "Now"],
         [[c["what"], c["before"], c["now"]] for c in units_account["counts"]], text=True))
    a("")
    a(md(["Case", "Before", "Now", "Why"],
         [[c["case"], c["before"], c["now"], c["reason"]] for c in units_account["cases"]], text=True))
    a("")
    for note in units_account.get("notes", []):
        a(note + "\n")
if factor_account is not None:
    a("## What carrying the factor moved\n")
    a(f"Recorded when the second stage landed (`reports/stage2_account.json`; history, not "
      f"regenerated). {factor_account['method']}\n")
    a(md(["What", "Before", "Now"],
         [[c["what"], c["before"], c["now"]] for c in factor_account["counts"]], text=True))
    a("")
    for note in factor_account.get("notes", []):
        a(note + "\n")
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
  "evaluate; `a_chart_move_hands_its_factor_to_the_plan`: the plan a chart move arrives at carries the "
  "chart's own factor, the model written from it compiles to that factor, and a coordinate of `-800` "
  "is refused as a pivot that is not a positive number; "
  "`a_trial_point_at_the_covariance_pivot_floor_is_refused_by_name`.")
a("- `crates/mantra-model/src/lib.rs`: a covariance declared by its factor is carried and not factored "
  "again, every plan setter keeps it and a matrix setter replaces it, it survives the wire and must "
  "agree with a matrix declared beside it, it is checked as a factor, and a principal sub-block's "
  "factor comes from the rows of the factor.")
a("- `crates/mantra-fit/tests/population_mixture_rbfgs.rs`, "
  "`a_fit_that_follows_a_variance_to_zero_stops_at_its_declared_floor_and_says_so`.")
a("- `crates/mantra-fit/tests/unit_scaling.rs`: `Rtr` and `Rbfgs` give the same fit, bit for bit, with "
  "a real-domain coefficient in units of `2^-30` and `2^30`, and the same fit with the random effects "
  "in units of `2^-10` and `2^-20`.")
a("- `crates/mantra-fit/src/occasion_fit.rs`, "
  "`a_collapsed_pi_is_what_the_data_do_not_inform_whatever_its_units` and "
  "`an_uninformed_pi_coordinate_takes_its_effects_information`; `crates/mantra-fit/src/tests/`: the "
  "model-only diagnostics flag the same things with a covariance and a residual scale in units from "
  "`2^-60` to `2^60`, and the closed-form effect information of a factor is the Omega block's and is "
  "unit-free in chart units. Each fails with the thresholds restored. "
  "`an_optimizer_with_no_metric_reports_a_collapsed_variance_from_the_fitted_point`: `Bfgs` and `Lbfgs` "
  "report a collapsed variance from the expected information at the point they stop.")
a("- `crates/mantra-fit/src/rtr_core.rs`, `the_search_does_not_depend_on_the_units_of_its_coordinates` "
  "(a real coordinate) and `a_search_that_runs_into_a_bound_stops_there` (a logit one, where a ridge "
  "that is a fraction of the metric vanishes with it and the search never stops); "
  "`crates/mantra-engine/src/block_elimination.rs`, "
  "`the_damped_estimating_equation_step_does_not_depend_on_the_jacobian_s_units`; "
  "`crates/mantra-engine/src/lib.rs`, "
  "`the_agreement_ratio_is_formed_where_the_objective_resolves_the_prediction`. Each fails with its "
  "absolute constant restored.")
a("- `adapters/pharmpy/tests/test_roundtrip.py`: a factor-declared block round-trips through the "
  "adapter as declared, is exported to PharmPy as the cells of its product with the rewrite named, and "
  "stops export where the cells cannot hold a pivot.")
a("")
(OUT / "README.md").write_bytes("\n".join(lines).encode())
print(f"wrote {OUT / 'README.md'}, assets/positive-definiteness.png and assets/unit-scaling.png")
if problems:
    sys.exit("positive definiteness gate FAILED: " + "; ".join(problems))
