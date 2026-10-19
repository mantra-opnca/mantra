#!/usr/bin/env python3
"""Which AGQ grid orientation is better, and should the default change? (issue #252). Usage: agq_grid_factor.py REPO_ROOT

Reads, all committed:
  validation/agq/reports/agq_grid_factor.json   paired values against the true integral (random q = 2 regimes) and a paired
                                                weak/sparse two-effect calibration (`agq_grid_factor_benchmark.rs`)
  validation/agq/reports/factor_audit.json      MANTRA with the other factor against FeRx's own n_agq values, per subject
                                                (`agq_factor_audit.py`)
  validation/agq/reports/agq_calibration.json, agq_benchmark.json
                                                what regenerating the existing evidence costs

and applies the decision rule fixed *before* the data were produced (it is repeated in the output):

  The other factor (`inverse_transpose_cholesky`, FeRx's `L_H^-T`) is considered for the default only if
    (V) at EVERY node count n >= 3 of the random q = 2 regimes it has the smaller absolute error in at least 70% of the paired
        subject comparisons with a two-sided exact sign-test p < 0.01, and its median absolute-error ratio (other / default)
        is below 1; AND
    (C) in the paired calibration it does not worsen any parameter's |relative bias| or its unconditional 95% Wald coverage
        by more than two Monte Carlo standard errors, and no RMSE by more than 5%.
  Otherwise the default stays. Even if both hold, changing the default is a separate decision: this script prices it.

Writes validation/agq/grid_factor.md, assets/agq_grid_factor.png and reports/agq_grid_factor_decision.json.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
agq = root / "validation/agq"
reports = agq / "reports"
bench = json.loads((reports / "agq_grid_factor.json").read_text())
audit = json.loads((reports / "factor_audit.json").read_text())
calibration_old = json.loads((reports / "agq_calibration.json").read_text())
cost_bench = json.loads((reports / "agq_benchmark.json").read_text())

TIE = 1e-12
MAJORITY = 0.70
ALPHA = 0.01


def md(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def sign_test(wins, trials):
    """Two-sided exact binomial p-value for `wins` of `trials` under p = 1/2."""
    if trials == 0:
        return 1.0
    probabilities = [math.comb(trials, k) for k in range(trials + 1)]
    observed = probabilities[wins]
    return min(1.0, sum(p for p in probabilities if p <= observed) / 2**trials)


def wilson(wins, trials, z=1.96):
    if trials == 0:
        return (float("nan"), float("nan"))
    p = wins / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return centre - half, centre + half


def compare(pairs):
    """pairs: list of (|error default|, |error other|). Returns the paired summary."""
    decided = [(d, o) for d, o in pairs if abs(d - o) > TIE * max(1.0, abs(d))]
    wins = sum(1 for d, o in decided if o < d)
    ratios = [o / d for d, o in pairs if d > 1e-14 and o > 1e-14]
    lo, hi = wilson(wins, len(decided))
    return {
        "pairs": len(pairs), "ties": len(pairs) - len(decided), "other_lower": wins,
        "fraction_other_lower": wins / len(decided) if decided else float("nan"),
        "wilson_95": [lo, hi], "sign_test_p": sign_test(wins, len(decided)),
        "median_error_ratio_other_over_default": float(np.median(ratios)) if ratios else float("nan"),
        "geometric_mean_ratio": float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan"),
        "worst_ratio": float(max(ratios)) if ratios else float("nan"),
        "best_ratio": float(min(ratios)) if ratios else float("nan"),
    }


# ---- 1. does the option reproduce FeRx? ------------------------------------------------------------------
reproduction_rows = []
for case in dict.fromkeys(r["case"] for r in audit["rows"]):
    sel = [r for r in audit["rows"] if r["case"] == case]
    reproduction_rows.append([
        f"`{case}`", sel[0]["q"], len(sel),
        f"{max(abs(r['gap_default_vs_ferx']) for r in sel):.2e}", f"{max(abs(r['gap_other_factor_vs_ferx']) for r in sel):.2e}",
        f"{max(abs(r['gap_default_vs_ferx']) for r in sel if r['nodes_per_dimension'] == 9):.2e}",
        f"{max(abs(r['gap_other_factor_vs_ferx']) for r in sel if r['nodes_per_dimension'] == 9):.2e}",
    ])

# ---- 2. paired value comparisons -------------------------------------------------------------------------
values = bench["values"]
node_counts = values["node_counts"]
by_n = {n: [(abs(r["error_default"]), abs(r["error_other"])) for r in values["rows"] if r["nodes_per_dimension"] == n] for n in node_counts}
value_summaries = {n: compare(pairs) for n, pairs in by_n.items()}
value_rows = []
for n in node_counts:
    s = value_summaries[n]
    value_rows.append([n, s["pairs"], s["ties"], s["other_lower"], f"{s['fraction_other_lower']:.1%}",
                       f"{s['wilson_95'][0]:.0%}-{s['wilson_95'][1]:.0%}", f"{s['sign_test_p']:.2g}",
                       f"{s['median_error_ratio_other_over_default']:.2f}", f"{s['geometric_mean_ratio']:.2f}",
                       f"{s['best_ratio']:.2g} / {s['worst_ratio']:.2g}"])

regime_rows = []
for regime in sorted({r["regime"] for r in values["rows"]}):
    sel = [r for r in values["rows"] if r["regime"] == regime and r["nodes_per_dimension"] in (3, 5)]
    pairs = [(abs(r["error_default"]), abs(r["error_other"])) for r in sel]
    s = compare(pairs)
    first = sel[0]
    regime_rows.append([f"omega x{first['omega_scale']:g}, sigma {first['sigma_add']:g}, {first['observations']} obs", s["pairs"],
                        f"{s['fraction_other_lower']:.0%}", f"{s['median_error_ratio_other_over_default']:.2f}"])

audit_summaries = {}
audit_rows = []
for case in dict.fromkeys(r["case"] for r in audit["rows"]):
    for n in (3, 5, 9):
        pairs = []
        for r in audit["rows"]:
            if r["case"] != case or r["nodes_per_dimension"] != n:
                continue
            for sid, d in r["subject_errors_default"].items():
                if sid in r["subject_errors_other_factor"]:
                    pairs.append((abs(d), abs(r["subject_errors_other_factor"][sid])))
        s = compare(pairs)
        audit_summaries[f"{case} n={n}"] = s
        audit_rows.append([f"`{case}`", n, s["pairs"], s["other_lower"], f"{s['fraction_other_lower']:.0%}", f"{s['sign_test_p']:.2g}",
                           f"{s['median_error_ratio_other_over_default']:.2f}"])

# ---- 3. calibration ---------------------------------------------------------------------------------------
cal = bench["calibration"]
names = ["KE", "K12", "K21", "omega_KE", "omega_K12", "omega_cov", "SIGMA"]
cal_rows = []
violations = []
for name in names:
    d, o, lap = (cal["fits"][k]["parameters"][name] for k in ("default_factor", "other_factor", "laplace"))
    se_bias = math.hypot(d["relative_bias_mc_se"], o["relative_bias_mc_se"])
    worse_bias = abs(o["relative_bias"]) - abs(d["relative_bias"]) > 2 * se_bias
    se_cov = math.hypot(d["coverage_95_unconditional_mc_se"], o["coverage_95_unconditional_mc_se"])
    worse_cov = d["coverage_95_unconditional"] - o["coverage_95_unconditional"] > 2 * se_cov
    worse_rmse = o["relative_rmse"] > 1.05 * d["relative_rmse"]
    for flag, what in ((worse_bias, "bias"), (worse_cov, "coverage"), (worse_rmse, "RMSE")):
        if flag:
            violations.append(f"{name} {what}")
    cal_rows.append([name, f"{d['truth']:g}",
                     f"{lap['relative_bias'] * 100:+.1f}%", f"{d['relative_bias'] * 100:+.1f}%", f"{o['relative_bias'] * 100:+.1f}% ({o['relative_bias_mc_se'] * 100:.1f}%)",
                     f"{lap['relative_rmse']:.3f}", f"{d['relative_rmse']:.3f}", f"{o['relative_rmse']:.3f}",
                     f"{lap['coverage_95_unconditional'] * 100:.1f}%", f"{d['coverage_95_unconditional'] * 100:.1f}%", f"{o['coverage_95_unconditional'] * 100:.1f}%"])
paired_rows = [[name, v["pairs"], f"{v['mean_relative_difference_other_minus_default'] * 100:+.2f}% ({v['mean_relative_difference_mc_se'] * 100:.2f}%)",
                f"{v['max_abs_relative_difference'] * 100:.1f}%"] for name, v in cal["paired_other_minus_default"].items()]
fit_rows = [[label, f["converged_fits"], f["degenerate_fits"], f["replicates"], f"{f['wall_seconds']:.0f}"] for label, f in cal["fits"].items()]
robust_rows = []
for name in names:
    row = [name]
    cells = {k: cal["fits"][k]["excluding_degenerate"]["parameters"][name] for k in ("laplace", "default_factor", "other_factor")}
    row += [f"{cells[k]['median_relative_bias'] * 100:+.1f}%" for k in cells]
    row += [f"{cells[k]['relative_rmse']:.3f}" for k in cells]
    row += [f"{cells[k]['coverage_95_successful_only'] * 100:.1f}%" for k in cells]
    row += [cells["other_factor"]["successful_fits"]]
    robust_rows.append(row)

# ---- 4. the decision --------------------------------------------------------------------------------------
value_ok = all(value_summaries[n]["fraction_other_lower"] >= MAJORITY and value_summaries[n]["sign_test_p"] < ALPHA
               and value_summaries[n]["median_error_ratio_other_over_default"] < 1.0 for n in node_counts if n >= 3)
calibration_ok = not violations
decision = "keep_default" if not (value_ok and calibration_ok) else "other_factor_qualifies_for_a_default_decision"

# ---- 5. what flipping the default would cost --------------------------------------------------------------
calibration_seconds = sum(f["wall_seconds"] for s in calibration_old["scenarios"] for f in s["fits"].values())
regeneration_rows = [
    ["`validation/agq/README.md` ladders, identities, mutants, adequacy", "`just agq-evidence`", "about 2 minutes (release)", "every AGQ number and figure"],
    ["`validation/agq/reports/agq_calibration.json`", "`just agq-calibration`", f"{calibration_seconds / 60:.0f} minutes of fit wall time at the recorded thread count", "bias, RMSE and coverage at n = 5 and 9"],
    ["`validation/agq/consumers.md`, `validation/explore/agq.md`", "`just agq-consumers`, `just explore-agq`", "about a minute each", "geometry, identifiability, explore surfaces"],
    ["`validation/agq/reports/default_invariance.json`", "consolidation-invariance gate", "a full gate run", "the proof that the default Laplace path is untouched"],
    ["`validation/ferx` n_agq ladder and the orientation section", "`just agq-ferx` (needs the FeRx harness)", "minutes", "which tool is 'ahead' at each n would swap"],
    ["`agq_benchmark.json`, `agq_parallel_scaling.json`, `agq_efficiency.md`", "`just agq-benchmark`, `just agq-parallel-scaling`", "about 7 minutes on an idle machine", "timings are unchanged in kind (the work per node is the same), but the files carry the factor"],
    ["every stored fit result, request and report", "none: not regenerable", "-", "documents omit `grid_factor` when it is the default, so their meaning would silently flip with the default; a flip needs a schema version bump and a migration, not a regeneration"],
]

out = {
    "schema": "agq-grid-factor-decision/v1",
    "rule": {"majority": MAJORITY, "sign_test_alpha": ALPHA, "node_counts_required": [n for n in node_counts if n >= 3], "calibration_tolerance": "2 Monte Carlo SE on |bias| and coverage; 5% on RMSE"},
    "reproduces_ferx": {"max_abs_gap_default": audit["max_abs_gap_default_vs_ferx"], "max_abs_gap_other": audit["max_abs_gap_other_factor_vs_ferx"]},
    "values_random_q2": {str(n): s for n, s in value_summaries.items()},
    "values_ferx_audit_fixtures": audit_summaries,
    "calibration_violations": violations,
    "value_criterion_met": value_ok, "calibration_criterion_met": calibration_ok, "decision": decision,
}
(reports / "agq_grid_factor_decision.json").write_bytes((json.dumps(out, indent=2, sort_keys=True) + "\n").encode())

# ---- figure ----------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axes[0]
ns = list(node_counts)
frac = [value_summaries[n]["fraction_other_lower"] for n in ns]
err_lo = [value_summaries[n]["fraction_other_lower"] - value_summaries[n]["wilson_95"][0] for n in ns]
err_hi = [value_summaries[n]["wilson_95"][1] - value_summaries[n]["fraction_other_lower"] for n in ns]
ax.errorbar(ns, frac, yerr=[err_lo, err_hi], fmt="o-", color=ds.TEAL, capsize=3, label="random q = 2 subjects (Simpson truth)")
ax.axhline(MAJORITY, color=ds.ORANGE, ls="--", lw=1, label=f"decision threshold {MAJORITY:.0%}")
ax.axhline(0.5, color=ds.TEXT_MUTED, ls=":", lw=1)
ax.set_xlabel("nodes per dimension n")
ax.set_ylabel("fraction of subjects where the other factor has the smaller error")
ax.set_ylim(0, 1)
ax.set_title("paired value comparison", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)
ax = axes[1]
ax.plot(ns, [value_summaries[n]["median_error_ratio_other_over_default"] for n in ns], "o-", color=ds.TEAL, label="median ratio (random q = 2)")
ax.plot(ns, [value_summaries[n]["geometric_mean_ratio"] for n in ns], "s--", color=ds.PURPLE, label="geometric mean")
cases = list(dict.fromkeys(r["case"] for r in audit["rows"]))
for color, case in zip((ds.ORANGE, ds.PINK, ds.BLUE), cases):
    pts = [(n, audit_summaries[f"{case} n={n}"]["median_error_ratio_other_over_default"]) for n in (3, 5, 9)]
    ax.plot(*zip(*pts), "^:", color=color, label=f"{case} (FeRx fixtures)")
ax.axhline(1.0, color=ds.TEXT_MUTED, lw=1)
ax.set_yscale("log")
ax.set_xlabel("nodes per dimension n")
ax.set_ylabel("absolute error, other / default")
ax.set_title("which orientation is closer to the true integral", fontsize=9)
ax.legend(fontsize=6)
ax.grid(True)
ax = axes[2]
width = 0.27
xs = np.arange(len(names))
for offset, (key, color, label) in enumerate((("laplace", ds.TEXT_MUTED, "Laplace"), ("default_factor", ds.TEAL, "default factor"), ("other_factor", ds.ORANGE, "other factor"))):
    ax.bar(xs + (offset - 1) * width, [cal["fits"][key]["parameters"][n]["coverage_95_unconditional"] * 100 for n in names], width, color=color, label=label)
ax.axhline(95, color=ds.TEXT_LIGHT, lw=0.8, ls=":")
ax.set_xticks(xs)
ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel("95% Wald coverage, unconditional (%)")
ax.set_ylim(0, 100)
ax.set_title(f"weak/sparse two-effect calibration, n = {cal['nodes_per_dimension']}", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True, axis="y")
fig.tight_layout()
fig.savefig(agq / "assets/agq_grid_factor.png", dpi=140)
plt.close(fig)

# ---- the document ----------------------------------------------------------------------------------------
verdict = {
    "keep_default": "**The default stays `lower_cholesky_of_inverse`.** The pre-registered rule was not met"
                    + (f" (calibration: {', '.join(violations)})" if violations else "") + ".",
    "other_factor_qualifies_for_a_default_decision": "**The other factor met the pre-registered rule**; that makes it eligible for a default decision, which is separate and priced below.",
}[decision]
text = f"""# The grid factor: `lower_cholesky_of_inverse` (default) and `inverse_transpose_cholesky` (FeRx's `L_H^-T`)

Generated by `validation/scripts/agq_grid_factor.py` from `reports/agq_grid_factor.json` and `reports/factor_audit.json` (`just agq-grid-factor`).

The adaptive grid is `eta_k = eta_hat + sqrt(2) A x_k` with `A A^T = H^-1`. Two factors satisfy that: the lower Cholesky factor of `H^-1` (the default, lower
triangular) and `A = L_H^-T` with `H = L_H L_H^T` (upper triangular, the convention of FeRx). A tensor Gauss-Hermite grid is not rotation-invariant, so they are
different finite-`n` objectives that coincide at `n = 1` and in the limit. `mantra fit --agq-grid-factor inverse-transpose-cholesky` (or `grid_factor` in a request) selects the
second; both depend on the order of the random effects, so values, likelihood-ratio statistics and differences of objective values are comparable only at the same
`(n, grid factor, eta order)`.

![Grid factor](assets/agq_grid_factor.png)

## Decision

{verdict}

The rule was fixed before the data were produced: the other factor is considered for the default only if (V) at every `n >= 3` it has the smaller absolute error in at least
{MAJORITY:.0%} of the paired subject comparisons with a two-sided exact sign-test p < {ALPHA} and a median error ratio below 1, and (C) in the paired calibration it
does not worsen any parameter's |bias| or unconditional coverage by more than two Monte Carlo SE, nor any RMSE by more than 5%. Criterion (V): {'met' if value_ok else 'not met'}.
Criterion (C): {'met' if calibration_ok else 'not met'}. Changing a default is a separate decision even when both hold (see "What a different default would cost").

## 1. With the option, MANTRA reproduces FeRx

MANTRA run with `MANTRA_AGQ_GRID_FACTOR=inverse_transpose_cholesky` at the identical parameters and conditional modes as the committed FeRx audit, against FeRx's own
`n_agq` values (`validation/ferx/reports/agq_audit.json`, not re-run). Gaps are in nats of total `-log marginal`. Largest gap over every regime and `n = 3, 5, 9`:
default **{audit['max_abs_gap_default_vs_ferx']:.3g}**, with the option **{audit['max_abs_gap_other_factor_vs_ferx']:.3g}**.

{md(['case', 'q', 'cells', 'max gap, default', 'max gap, option', 'max gap at n = 9, default', 'max gap at n = 9, option'], reproduction_rows)}

The `mm_oral_ode` gap of 1e-5 is the `generic_ode` solver tolerance (`validation/agq/README.md`, "Grid orientation"), not the grid: the same rows agree to 1e-13 to 1e-6 on the two closed-form kernels.
The whole MANTRA-versus-FeRx difference at `n > 1` is the orientation.

## 2. Which orientation is closer to the true integral?

{values['regimes']} regimes of the two-effect model (random-effect scale x residual SD x observations per subject, 8 subjects each; `q = 2`), error of each factor against the unwindowed
full-domain Simpson integral, paired by subject. `ratio` is the other factor's absolute error divided by the default's.

{md(['n', 'pairs', 'ties', 'other lower', 'fraction other lower', 'Wilson 95%', 'sign-test p', 'median ratio', 'geometric mean ratio', 'best / worst ratio'], value_rows)}

By regime (n = 3 and 5 pooled):

{md(['regime', 'pairs', 'other lower', 'median ratio'], regime_rows)}

The FeRx audit fixtures (three kernels, `q = 2` and `q = 3`, three regimes each) give a second, independent set of paired subject errors (the oracle there is the audit's own):

{md(['case', 'n', 'pairs', 'other lower', 'fraction other lower', 'sign-test p', 'median ratio'], audit_rows)}

## 3. Does it matter for an estimate?

Weak/sparse two-effect simulation-estimation: {cal['replicates']} datasets ({cal['design']['subjects']} subjects x {cal['design']['observations_per_subject']} late sparse observations, truth KE {cal['design']['true']['KE']}, K12 {cal['design']['true']['K12']},
SIGMA {cal['design']['true']['SIGMA']}, Omega {cal['design']['true']['omega']}), each fitted by `rtr` under `LaplaceContinuous`, the default grid and the other grid at n = {cal['nodes_per_dimension']} on the same data.
Coverage is the 95% Wald interval from each fit's own declared observed-Hessian report, unconditional (a failed fit or report is a miss).

{md(['parameter', 'truth', 'bias, Laplace', 'bias, default', 'bias, option (MC SE)', 'RMSE, Laplace', 'RMSE, default', 'RMSE, option', 'coverage, Laplace', 'coverage, default', 'coverage, option'], cal_rows)}

Paired difference (option - default)/truth on identical datasets:

{md(['parameter', 'pairs', 'mean difference (MC SE)', 'largest absolute difference'], paired_rows)}

{md(['fit', 'converged', 'of which degenerate', 'replicates', 'wall seconds'], fit_rows)}

A *degenerate* fit is one that reports `converged` with a positive parameter more than ten times, or less than a tenth of, its truth: a ridge of the likelihood (here `K12` and `K21` trading off), not an estimate.
They stay in the as-run table above (the pre-registered rule reads that one) and are what makes the as-run `K12` and `K21` bias and RMSE meaningless. Excluding them, and
using the median bias and the coverage among converged fits, the same comparison is:

{md(['parameter', 'median bias, Laplace', 'median bias, default', 'median bias, option', 'RMSE, Laplace', 'RMSE, default', 'RMSE, option', 'coverage (converged), Laplace', 'coverage (converged), default', 'coverage (converged), option', 'fits kept (option)'], robust_rows)}

## What a different default would cost

Nothing about the default changed: documents that omit `grid_factor` mean the default, the default's arithmetic is the pre-existing code path (`default_invariance.json`, the
consolidation-invariance gate), and every earlier AGQ number stands. Were the default to move, these artifacts would have to be regenerated or versioned:

{md(['artifact', 'how', 'cost', 'what changes'], regeneration_rows)}

## Reading it

- The two factors are the same objective at `q = 1` and in the limit, so this question only exists for `q >= 2`; no fixture here has `q = 1` in a comparison.
- Neither factor is "the right one": each is a finite-`n` approximation to the same integral. What is measured is which is closer, in these regimes, and what that does to an estimate.
- Both factors depend on the random-effect order (a Cholesky factor of `H` or of `H^-1`); a rotation-invariant factor (the symmetric square root of `H^-1`) is not implemented and was not benchmarked.
- The calibration is one two-effect design; it bounds what this evidence can say about fits, not what every model would do.
"""
(agq / "grid_factor.md").write_bytes(text.encode())
print("decision:", decision, "value_ok", value_ok, "calibration_ok", calibration_ok, "violations", violations)
