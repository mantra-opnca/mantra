#!/usr/bin/env python3
"""Writes validation/generic_ode_stepper_default/README.md (issue #251) from the checked-in reports.

Usage: write_generic_ode_stepper_default_readme.py REPO_ROOT [--check]
Every number on the page, in its tables and in its prose, is read from reports/*.json; the prose
states the findings and the decision, and the claims it makes about the arms (which order's swap
reproduces which arm) are asserted here, so a rerun that moves one fails instead of leaving the page
stale. `--check` writes nothing and fails when the README is not what the reports render to.
"""
import json
import sys
from pathlib import Path

CHECK = "--check" in sys.argv[1:]
root = Path(next(a for a in sys.argv[1:] if not a.startswith("--"))).resolve()
out = root / "validation/generic_ode_stepper_default"
grid = json.loads((out / "reports/stepper_grid.json").read_text())["rows"]
mode = json.loads((out / "reports/mode_accuracy.json").read_text())
fit = json.loads((out / "reports/stepper_fit_cost.json").read_text())["rows"]


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def e(x):
    return "-" if x is None else f"{x:.1e}"


def worst(case, method, rtol, order, key):
    vals = [r[key] for r in grid if r["case"] == case and r["method"] == method and r["rtol"] == rtol and r["order"] == order
            and r["ok"] and r.get(key) is not None]
    return max(vals) if vals else None


def median_ms(case, method, rtol, order):
    vals = sorted(r["wall_ms"] for r in grid if r["case"] == case and r["method"] == method and r["rtol"] == rtol and r["order"] == order and r["ok"])
    return vals[len(vals) // 2] if vals else None


def status(case, method, rtol, order):
    rs = [r for r in grid if r["case"] == case and r["method"] == method and r["rtol"] == rtol and r["order"] == order]
    if not rs:
        return "-"
    if all(r["ok"] for r in rs):
        return f"{median_ms(case, method, rtol, order):.1f} ms"
    kind = next(r["error"] for r in rs if not r["ok"])
    short = kind.split("(")[1].split(")")[0] if "(" in kind else kind.split(" after")[0]
    return f"FAIL: {short}"


# --- raw-solve accuracy, non-stiff
acc_rows = []
key_of = {"value_only": "err_prediction", "first_order": "err_gradient", "second_order": "err_hessian", "higher_order": "err_hessian"}
for case in ("mm_oral_ode", "warfarin_ode_laplace"):
    for order in ("value_only", "first_order", "second_order", "higher_order"):
        key = key_of[order]
        acc_rows.append([f"`{case}`", order, key.replace("err_", ""),
                         e(worst(case, "bdf", 1e-8, order, key)), e(worst(case, "tsit45", 1e-8, order, key)),
                         e(worst(case, "bdf", 1e-10, order, key)),
                         status(case, "bdf", 1e-8, order), status(case, "tsit45", 1e-8, order), status(case, "bdf", 1e-10, order)])
acc_table = table(["case", "order", "scored quantity", "bdf err @1e-8", "tsit45 err @1e-8", "bdf err @1e-10", "bdf ms @1e-8", "tsit45 ms @1e-8", "bdf ms @1e-10"], acc_rows)

# --- mode accuracy
mode_rows = []
for arm, spec in mode["arms"].items():
    sub = [r for r in mode["rows"] if r["arm"] == arm]
    mode_rows.append([f"`{arm}`", f"`{spec}`", f"{sum(r['converged'] for r in sub)}/{len(sub)}"]
                     + [e(max(r[k] for r in sub)) for k in ("mode_distance", "true_score_at_mode", "q_error_at_mode", "logdet_error")])
mode_table = table(["arm", "policy (method:rtol:atol[:order=method])", "converged", "mode distance", "true score at mode", "Q error at mode", "log-det error"], mode_rows)

# --- stiffness ladder
ladder = sorted({float(r["case"].split("_")[-1]) for r in grid if r["case"].startswith("tmdd_kon_")})
lad_rows = []
for kon in ladder:
    case = f"tmdd_kon_{kon:g}"
    row = [f"{kon:g}"]
    for order in ("value_only", "second_order"):
        for method in ("bdf", "tsit45", "auto"):
            row.append(status(case, method, 1e-8, order))
    lad_rows.append(row)
lad_table = table(["kon"] + [f"{o} {m}" for o in ("value", "second") for m in ("bdf", "tsit45", "auto")], lad_rows)

# --- fit cost
fit_rows = []
for r in fit:
    fit_rows.append([f"`{r['case']}`", f"`{r['arm']}`", "no" if r["failed"] else ("yes" if r["converged"] else "no"),
                     "-" if r["failed"] else f"{r['wall_seconds']:.0f}", r.get("iterations", "-"),
                     e(r.get("max_rel_parameter_deviation_vs_reference")), e(abs(r["objective_minus_reference"]) if r.get("objective_minus_reference") is not None else None)])
fit_table = table(["case", "policy", "converged", "wall (s)", "iterations", "max rel. parameter deviation", "abs objective difference"], fit_rows)

# --- numbers the prose quotes
def arm_max(arm, key):
    return max(r[key] for r in mode["rows"] if r["arm"] == arm)


def x(value):
    return f"{value:.0f}x" if value >= 10 else f"{value:.1f}x"


MODE_KEYS = ("mode_distance", "true_score_at_mode", "q_error_at_mode", "logdet_error")
q_bdf, q_tsit = arm_max("bdf_default", "q_error_at_mode"), arm_max("tsit45_default", "q_error_at_mode")
s_bdf, s_tsit = arm_max("bdf_default", "true_score_at_mode"), arm_max("tsit45_default", "true_score_at_mode")
q_bdf10 = arm_max("bdf_rtol_1e-10", "q_error_at_mode")
# the swap claims of result 2: only the second-order solve carries the conditional mode's solver error
for arm in ("bdf+tsit45_second", "bdf+tsit45_value_second"):
    for key in MODE_KEYS:
        if arm_max(arm, key) != arm_max("tsit45_default", key):
            raise SystemExit(f"{arm} does not reproduce tsit45_default on {key}")
for arm in ("bdf+tsit45_value", "bdf+tsit45_first", "bdf+tsit45_higher"):
    for key in MODE_KEYS:
        if arm_max(arm, key) != arm_max("bdf_default", key):
            raise SystemExit(f"{arm} does not reproduce bdf_default on {key}")
atol_change = max(max(arm_max("bdf_default", k), arm_max("bdf_atol_1e-14", k)) / min(arm_max("bdf_default", k), arm_max("bdf_atol_1e-14", k))
                  for k in MODE_KEYS)
ratio_text = {}
for case in ("mm_oral_ode", "warfarin_ode_laplace"):
    ratios = [worst(case, "bdf", 1e-8, o, key_of[o]) / worst(case, "tsit45", 1e-8, o, key_of[o]) for o in key_of]
    ratio_text[case] = f"{x(min(ratios))} to {x(max(ratios))}"


def fit_row(case, arm):
    return next(r for r in fit if r["case"] == case and r["arm"] == arm)


mm_bdf, mm_def = fit_row("mm_oral_ode", "bdf_everywhere"), fit_row("mm_oral_ode", "default")
mm_auto = fit_row("mm_oral_ode", "auto_second_and_higher")
wf_auto, wf_def = fit_row("warfarin_ode_laplace", "auto_second_and_higher"), fit_row("warfarin_ode_laplace", "default")
mm_b10, wf_b10 = fit_row("mm_oral_ode", "bdf_rtol_1e-10"), fit_row("warfarin_ode_laplace", "bdf_rtol_1e-10")
wf_bdf = fit_row("warfarin_ode_laplace", "bdf_everywhere")


def rung_time(case, method, order, rtol=1e-8):
    rs = [r for r in grid if r["case"] == case and r["method"] == method and r["rtol"] == rtol and r["order"] == order]
    return None if not rs or not all(r["ok"] for r in rs) else median_ms(case, method, rtol, order)


def ok_all(case, method, order):
    rs = [r for r in grid if r["case"] == case and r["method"] == method and r["rtol"] == 1e-8 and r["order"] == order]
    return bool(rs) and all(r["ok"] for r in rs)


rungs = sorted({r["case"] for r in grid if r["case"].startswith("tmdd_kon_")}, key=lambda c: float(c.split("_")[-1]))
tsit_fails = [c for c in rungs if not ok_all(c, "tsit45", "value_only") and not ok_all(c, "tsit45", "second_order")]
first_tsit, first_bdf = rung_time(tsit_fails[0], "tsit45", "first_order"), rung_time(tsit_fails[0], "bdf", "first_order")
auto_over_bdf = {c.split("_")[-1]: rung_time(c, "auto", "second_order") / rung_time(c, "bdf", "second_order") for c in rungs
                 if rung_time(c, "auto", "second_order") and rung_time(c, "bdf", "second_order")}
esdirk = [rung_time(c, "esdirk34", o) / rung_time(c, "bdf", o) for c in ["mm_oral_ode", "warfarin_ode_laplace"] + rungs
          for o in ("value_only", "first_order", "second_order") if rung_time(c, "esdirk34", o) and rung_time(c, "bdf", o)]
esdirk_stops = [c for c in rungs if not ok_all(c, "esdirk34", "higher_order")]
rodas_all_timeout = all((not r["ok"]) and "timeout" in r["error"] for r in grid if r["method"] == "rodas4")
rodas_cap = sorted({r["error"] for r in grid if r["method"] == "rodas4"})
if not rodas_all_timeout or len(rodas_cap) != 1:
    raise SystemExit("the page says rodas4 times out on every case at one cap")
fit_minutes = sum(r["wall_seconds"] for r in fit if not r["failed"]) / 60

text = f"""# `generic_ode` stepper default and the accuracy gap (issue #251)

Issue #251 found that on the FeRx Michaelis-Menten model the default `bdf` stepper was far less accurate than
`tsit45`: at the reported conditional mode `bdf`'s worst Q error is {q_bdf:.1e} against `tsit45`'s {q_tsit:.1e} ({x(q_bdf / q_tsit)}) and the true score
there is {s_bdf:.1e} against {s_tsit:.1e} ({x(s_bdf / s_tsit)}; the mode table below). Its first half, a tolerance
knob, landed with issue #253. This directory answers the second half: **why is `bdf` that much worse, and what should
the default be?** Everything below is scored against an independent oracle (SciPy DOP853 at rtol 1e-12, atol 1e-14, which
shares no code with MANTRA), and accuracy is judged first; wall time only breaks ties and bounds the damage on stiff models.

## Result

1. **The confounder is `bdf`'s error per `rtol`, not an absolute-tolerance floor.** At `rtol` 1e-8, `bdf`'s global
   error is {ratio_text["mm_oral_ode"]} `tsit45`'s on `mm_oral_ode` (over the four scored quantities) and {ratio_text["warfarin_ode_laplace"]} on
   `warfarin_ode_laplace` (the first table), so `bdf` at `rtol` 1e-10 lands where `tsit45` does at 1e-8: Q error at the mode {q_bdf10:.1e} against {q_tsit:.1e}
   (the mode table). Shrinking `atol` from 1e-10 to 1e-14 changes no column of the conditional-mode error by more than {atol_change:.1f}x (it only matters for predictions below `atol`, which carry no
   weight in the mode).
2. **All of the conditional mode's solver error enters through the second-order solve.** Swapping *only* `second_order` to `tsit45`
   reproduces every `tsit45`-default number in the mode table to the last digit; swapping value-only, first order or higher order alone reproduces
   every `bdf`-default number (the script asserts both). In the fits, the shipped default (`auto` at second order) moves the fitted parameters from a
   {mm_bdf["max_rel_parameter_deviation_vs_reference"]:.1e} relative deviation from the reference to {mm_def["max_rel_parameter_deviation_vs_reference"]:.1e} on `mm_oral_ode`
   ({wf_bdf["max_rel_parameter_deviation_vs_reference"]:.1e} to {wf_def["max_rel_parameter_deviation_vs_reference"]:.1e} on `warfarin_ode_laplace`) at wall times of
   {mm_bdf["wall_seconds"]:.0f} s and {mm_def["wall_seconds"]:.0f} s (the fit table).
3. **The shipped default is now `second_order = auto`**: `GenericOdeSolverMethod::Auto` runs `tsit45` and falls back to `bdf`
   when `tsit45` fails with a typed stiffness symptom (`StepBudgetExceeded` or `MinimumStepSizeReached`). Everything else stays `bdf`.
   `tsit45` is not safe as an unconditional default: on a TMDD binding-rate ladder it exceeds its step budget from kon = {tsit_fails[0].split("_")[-1]} at value-only and
   second order, and at first order it succeeds but crawls ({first_tsit / 1000:.1f} s against {first_bdf:.0f} ms). `auto` recovers (the stiffness table); its
   second-order wall time over `bdf`'s is {", ".join(f"{x(v)} at kon = {k}" for k, v in auto_over_bdf.items())}.
4. **The population gradient still differs from FeRx with the shipped default**, and this is by decision; the size of the difference and which orders it needs are
   the FeRx study's, in [`validation/ferx/README.md`](../ferx/README.md) and the known finding `mantra-default-higher-order-bdf-population-gradient`
   in `validation/ferx/known_findings.json`. Making `higher_order` `auto` too (`auto_second_and_higher`, the fit table) costs {mm_auto["wall_seconds"] / mm_def["wall_seconds"]:.2f}x the default's fit wall time on
   `mm_oral_ode` and {wf_auto["wall_seconds"] / wf_def["wall_seconds"]:.2f}x on `warfarin_ode_laplace` and leaves the maximum relative parameter deviation at {mm_auto["max_rel_parameter_deviation_vs_reference"]:.1e}
   ({mm_def["max_rel_parameter_deviation_vs_reference"]:.1e} for the default) and {wf_auto["max_rel_parameter_deviation_vs_reference"]:.1e} ({wf_def["max_rel_parameter_deviation_vs_reference"]:.1e}), so it
   was not made the default; `--generic-ode-solver-higher-order auto` selects it.

## Raw-solve accuracy against the oracle (non-stiff cases)

Worst relative error over subjects, one stepper applied at every order. Value-only is scored on the prediction, first order on the gradient,
second and higher order on the Hessian (the higher-order solve's Hessian block); the oracle's gradient is by complex step and its Hessian by a
4th-order difference of that gradient. Predictions that have decayed far below `atol` are excluded from scoring only in the engine unit test; here
they are included, which is why the late-time `atol` floor shows up at value-only.

![accuracy vs rtol](accuracy_vs_rtol.png)

{acc_table}

Reproduce: `just generic-ode-stepper-grid` (`reports/stepper_grid.json`).

## Where the conditional mode lands (`mm_oral_ode`, 21 subjects, 2 points)

For each policy MANTRA finds every subject's conditional mode; the oracle finds the true mode by Newton on its own score and Hessian. "True score" is the
oracle's score at MANTRA's reported mode, which is what a "converged" mode with a wrong stationary point looks like.

![mode accuracy](mode_accuracy.png)

{mode_table}

The log-determinant column is the oracle's own finite-difference Hessian floor (identical across every arm that resolves the mode), not solver error.
Reproduce: `just generic-ode-mode-accuracy`.

## Stiffness (TMDD ladder, rtol 1e-8)

Full target-mediated drug disposition (free drug, free target, complex; amounts, with IIV on elimination and target synthesis); `kon` is the stiffness knob.
Rungs up to kon = 100 are scored against the SciPy oracle; 1000 and 10000 are cost-only (no oracle at that stiffness, scored against `bdf` at rtol 1e-12 where it
completes). A failure is a result, not a harness error.

![stiffness ladder](stiffness_ladder.png)

{lad_table}

`esdirk34` is {x(min(esdirk))} to {x(max(esdirk))} slower than `bdf` at value-only, first and second order wherever both complete, and stops at higher order from kon = {esdirk_stops[0].split("_")[-1]}; `rodas4` times out ({rodas_cap[0].removeprefix("timeout after ")} cap) on every case, including the non-stiff ones
(`reports/stepper_grid.json`). Neither is a candidate default. The grid reports `esdirk34`'s stop as `NonlinearSolverDiverged`; it was diffsol's limit of 50 Newton
retries over a whole solve, lifted since (issue #270), and the grid has not been re-run with it lifted.

## Whole fits

`mantra fit` (one thread, default `rtr`), reference = `tsit45` at every order and rtol 1e-10 (the `bdf` optimum is itself solver-error-shifted, so it cannot be the
yardstick). `default` is the shipped policy (`auto` at second order); `bdf_everywhere` is the previous default.

![fit cost](fit_cost.png)

{fit_table}

Tightening `bdf`'s rtol (`bdf_rtol_1e-10`) costs {mm_b10["wall_seconds"] / mm_def["wall_seconds"]:.1f}x (`mm_oral_ode`) and {wf_b10["wall_seconds"] / wf_def["wall_seconds"]:.1f}x (`warfarin_ode_laplace`) the wall time of the shipped default and is mixed on accuracy
({mm_b10["max_rel_parameter_deviation_vs_reference"] / mm_def["max_rel_parameter_deviation_vs_reference"]:.1f}x the default's parameter deviation on `mm_oral_ode`, {wf_b10["max_rel_parameter_deviation_vs_reference"] / wf_def["max_rel_parameter_deviation_vs_reference"]:.2f}x on warfarin); `tsit45` at every order (`tsit45_all_orders`) costs
{fit_row("mm_oral_ode", "tsit45_all_orders")["wall_seconds"] / mm_def["wall_seconds"]:.1f}x and {fit_row("warfarin_ode_laplace", "tsit45_all_orders")["wall_seconds"] / wf_def["wall_seconds"]:.1f}x the shipped default's wall time for the same deviation at the optimum.
Reproduce: `just generic-ode-stepper-fit-cost` (the arms' fit wall times sum to {fit_minutes:.0f} minutes).

## What is not covered

- A nonlinear stiff model with an independent oracle beyond the TMDD ladder's kon = 100, and models with more than three states.
- First-order `auto`: it is accepted (and tested to fall back) but crawls on stiff models rather than failing, so it is not a default. The checkpointed adjoint
  still requires `bdf` at first order and is unaffected by the new default.
- `auto` inside window-integral and output-integral solves is rejected explicitly (those paths accumulate into a caller-owned integral and cannot retry).

## Evidence in the test suite

`ode.rs`: `auto_runs_tsit45_first_and_falls_back_to_bdf_only_on_stiffness_symptoms` (fallback only on the two typed symptoms, other failures propagate),
`default_second_order_policy_is_more_accurate_than_bdf_against_the_lambert_w_oracle` (second-order prediction, gradient and Hessian against the closed-form
Lambert-W solution; fails if `auto` is not actually `tsit45`), `auto_second_order_falls_back_to_bdf_bitwise_on_a_stiff_system` (explicit `tsit45` hits
`StepBudgetExceeded` and `auto` equals `bdf` bit for bit). `mantra-model`: `generic_ode_solver_policy_defaults_to_auto_at_second_order_only`. `mantra-cli`:
`omitted_generic_ode_solver_flags_keep_the_per_order_default`. The FeRx cross-validation gates the shipped default through `mm_oral_ode_default_solver`.

## History

- 2026-10-02 (`e31d099e`, #251): a temporary patch tested whether the dense-output interpolation causes `bdf`'s error: on `mm_oral_ode`, a final
  observation reached by a direct step to the stop time had the same error as one reached by interpolation, so it does not; no report, and the
  patch is not in the tree.
- 2026-10-03 (`e31d099e`, #251): the change of `second_order` to `auto`. Every analytical, matrix-exponential and mammillary fixture was
  checked byte-identical against a binary from the commit before it with `validation/scripts/noise_floor_analytical_invariance.py` (the `generic_ode`
  controls differing, as they must for the comparison to detect anything), and the bitwise occasion/IOV golden
  (`crates/mantra-engine/tests/golden/occasion_dose_paths.json`) changed only in its second-order `generic_ode_bolus` entries; those runs wrote no report
  and are not repeated here. The full `just validation` and `just ferx-optimizer-benchmark` were scheduled after #254.
"""
if CHECK:
    if (out / "README.md").read_text() != text:
        raise SystemExit(f"{out / 'README.md'} is not what its reports render to; run write_generic_ode_stepper_default_readme.py")
else:
    (out / "README.md").write_bytes(text.encode())
    print("wrote", out / "README.md")
