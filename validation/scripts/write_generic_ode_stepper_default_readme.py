#!/usr/bin/env python3
"""Writes validation/generic_ode_stepper_default/README.md (issue #251) from the checked-in reports.

Usage: write_generic_ode_stepper_default_readme.py REPO_ROOT
Every number in the tables is read from reports/*.json; the prose states the findings and the decision.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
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

text = f"""# `generic_ode` stepper default and the accuracy gap (issue #251)

Issue #251 found that on the FeRx Michaelis-Menten model the default `bdf` stepper was 100-200x less accurate than
`tsit45` (Q off by 3.3e-5 at the reported conditional mode, true score at that mode 7e-3). Its first half, a tolerance
knob, landed with issue #253. This directory answers the second half: **why is `bdf` that much worse, and what should
the default be?** Everything below is scored against an independent oracle (SciPy DOP853 at rtol 1e-12, atol 1e-14, which
shares no code with MANTRA), and accuracy is judged first; wall time only breaks ties and bounds the damage on stiff models.

## Result

1. **The confounder is `bdf`'s error per `rtol`, not an absolute-tolerance floor.** At the same `rtol`, `bdf`'s global
   error is about 100x `tsit45`'s on non-stiff models (the first table), so `bdf` at `rtol` 1e-10 reproduces `tsit45` at 1e-8
   (the mode table). Dense-output interpolation is not responsible (on `mm_oral_ode`, a final observation reached by a direct step to the stop time has the same error as one reached by interpolation), and
   shrinking `atol` from 1e-10 to 1e-14 changes the conditional-mode error by under 2x (it only matters for predictions below `atol`, which carry no
   weight in the mode).
2. **All of the conditional mode's solver error enters through the second-order solve.** Swapping *only* `second_order` to `tsit45`
   reproduces every `tsit45`-everywhere number; swapping value-only, first order or higher order alone changes nothing (the mode table).
   The objective follows (the second-order swap alone brings the objective difference to 0.0), and fitted parameters move from a 3.5e-4
   relative error to 1.5e-6 at unchanged wall time (the fit table).
3. **The shipped default is now `second_order = auto`**: `GenericOdeSolverMethod::Auto` runs `tsit45` and falls back to `bdf`
   when `tsit45` fails with a typed stiffness symptom (`StepBudgetExceeded` or `MinimumStepSizeReached`). Everything else stays `bdf`.
   `tsit45` is not safe as an unconditional default: on a TMDD binding-rate ladder it exceeds its step budget from kon = 1000 at value-only and
   second order, and at first order it succeeds but crawls (2.4 s against 49 ms). `auto` recovers (the stiffness table) at about 3x `bdf`'s cost on the
   stiffest rungs and about 2x on moderately stiff ones.
4. **The population gradient still differs from FeRx by 4.8e-3 relative with the shipped default**, and this is by decision. Its error needs the
   higher-order solve as well: swapping second and higher order to `tsit45` reproduces the `tsit45`-everywhere gradient exactly, either alone leaves the error,
   and value-only and first order are irrelevant. Making `higher_order` `auto` too costs about 60% more fit wall time and does not move the fitted optimum, so it
   was not made the default; `--generic-ode-solver-higher-order auto` closes the gap, and it is recorded as the known finding
   `mantra-default-higher-order-bdf-population-gradient` in `validation/ferx/known_findings.json`.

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

`esdirk34` is 5-8x slower than `bdf` and stops at higher order from kon = 10; `rodas4` times out (240 s cap) on every case, including the non-stiff ones
(`reports/stepper_grid.json`). Neither is a candidate default. The grid reports `esdirk34`'s stop as `NonlinearSolverDiverged`; it was diffsol's limit of 50 Newton
retries over a whole solve, lifted since (issue #270), and the grid has not been re-run with it lifted.

## Whole fits

`mantra fit` (one thread, default `rtr`), reference = `tsit45` at every order and rtol 1e-10 (the `bdf` optimum is itself solver-error-shifted, so it cannot be the
yardstick). `default` is the shipped policy (`auto` at second order); `bdf_everywhere` is the previous default.

![fit cost](fit_cost.png)

{fit_table}

Tightening `bdf`'s rtol (`bdf_rtol_1e-10`) costs about twice the wall time of the shipped default and is mixed on accuracy (7x further from the reference on `mm_oral_ode`, 3x closer on warfarin); `tsit45` at every order costs
more than the shipped default for no further gain at the optimum. Reproduce: `just generic-ode-stepper-fit-cost` (about 25 minutes).

## Other kernels are untouched

`validation/scripts/noise_floor_analytical_invariance.py` (built from #253) run against a binary from the commit before this change: every analytical,
matrix-exponential and mammillary fixture (`evaluate-population`, with and without the identifiability subspace, and a short `lbfgs` fit) is byte-identical,
and the `generic_ode` controls differ, as they must for the comparison to be able to detect anything. The bitwise occasion/IOV golden
(`crates/mantra-engine/tests/golden/occasion_dose_paths.json`) changed only in the five second-order `generic_ode_bolus` entries.

## What is not covered

- A nonlinear stiff model with an independent oracle beyond the TMDD ladder's kon = 100, and models with more than three states.
- First-order `auto`: it is accepted (and tested to fall back) but crawls on stiff models rather than failing, so it is not a default. The checkpointed adjoint
  still requires `bdf` at first order and is unaffected by the new default.
- `auto` inside window-integral and output-integral solves is rejected explicitly (those paths accumulate into a caller-owned integral and cannot retry).
- The full `just validation` and `just ferx-optimizer-benchmark` have not been rerun for this change (they are scheduled after #254).

## Evidence in the test suite

`ode.rs`: `auto_runs_tsit45_first_and_falls_back_to_bdf_only_on_stiffness_symptoms` (fallback only on the two typed symptoms, other failures propagate),
`default_second_order_policy_is_more_accurate_than_bdf_against_the_lambert_w_oracle` (second-order prediction, gradient and Hessian against the closed-form
Lambert-W solution; fails if `auto` is not actually `tsit45`), `auto_second_order_falls_back_to_bdf_bitwise_on_a_stiff_system` (explicit `tsit45` hits
`StepBudgetExceeded` and `auto` equals `bdf` bit for bit). `mantra-model`: `generic_ode_solver_policy_defaults_to_auto_at_second_order_only`. `mantra-cli`:
`omitted_generic_ode_solver_flags_keep_the_per_order_default`. The FeRx cross-validation gates the shipped default through `mm_oral_ode_default_solver`.
"""
(out / "README.md").write_text(text)
print("wrote", out / "README.md")
