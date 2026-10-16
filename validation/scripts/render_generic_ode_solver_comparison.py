#!/usr/bin/env python3
"""Render the cost tables, accuracy summary, decision and decision-gate answers of
`validation/generic_ode_solver_comparison/README.md` from `reports/generic_ode_solver_comparison.json`
and its verification summary (issue #174; the study is issue #137). The qualitative answers the page
gives are checked against the report here: when a rerun moves one (a method that was slower than
`bdf` becomes faster, say), rendering fails and names the claim, so the prose is rewritten rather
than left describing an older run. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_generic_ode_solver_comparison.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

FIXTURES = ["linear_twin", "mm_stiff", "wide_carrier"]
ORDERS = ["value_only", "first_order", "second_order", "higher_order"]
METHODS = ["tsit45", "esdirk34", "rodas4"]
LINEAR = ("linear_twin", "wide_carrier")


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


class Matrix:
    def __init__(self, report):
        self.runs = {(r["fixture"], r["order"], r["method"]): r for r in report["runs"]}
        failed = [k for k, r in self.runs.items() if not r["ok"]]
        if failed:
            raise SystemExit(f"failed runs the page does not describe: {failed}")

    def ms(self, fixture, order, method="bdf"):
        return self.runs[(fixture, order, method)]["wall_time_ms_median"]

    def ratio(self, fixture, order, method):
        return self.ms(fixture, order, method) / self.ms(fixture, order)

    def x(self, fixture, order, method, bold=True):
        r = self.ratio(fixture, order, method)
        text = f"{r:.2f}x" if r < 10 else f"{r:.1f}x"
        return f"**{text}**" if bold and r < 1 else text

    def ratios(self, method, fixtures=FIXTURES, orders=ORDERS):
        return [self.ratio(f, o, method) for f in fixtures for o in orders]

    def field(self, methods, key, fixtures=FIXTURES):
        return [r[key] for (f, _, m), r in self.runs.items()
                if m in methods and f in fixtures and r.get(key) is not None]


def span(values):
    lo, hi = sci(min(values)), sci(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def xr(lo, hi):
    return f"{lo:.2f}x to {hi:.2f}x" if hi < 10 else f"{lo:.2f}x to {hi:.1f}x"


def require(condition, claim):
    if not condition:
        raise SystemExit(f"the README says {claim}; the report no longer does: rewrite that prose")


def fixture_block(m, fixture):
    rows = [[o, f"{m.ms(fixture, o):.3f}"] + [m.x(fixture, o, meth) for meth in METHODS] for o in ORDERS]
    return table(["order", "bdf (ms)"] + METHODS, ["---", "---:", "---:", "---:", "---:"], rows)


def accuracy_block(m):
    pred = m.field(("tsit45", "esdirk34"), "prediction_max_abs_diff_vs_bdf")
    grad = m.field(("tsit45", "esdirk34"), "gradient_max_abs_diff_vs_bdf")
    hess = m.field(("tsit45", "esdirk34"), "hessian_max_abs_diff_vs_bdf")
    r_pred = m.field(("rodas4",), "prediction_max_abs_diff_vs_bdf")
    r_grad_lin = m.field(("rodas4",), "gradient_max_abs_diff_vs_bdf", LINEAR)
    r_grad_mm = m.field(("rodas4",), "gradient_max_abs_diff_vs_bdf", ("mm_stiff",))
    r_hess_lin = m.field(("rodas4",), "hessian_max_abs_diff_vs_bdf", LINEAR)
    r_hess_mm = m.field(("rodas4",), "hessian_max_abs_diff_vs_bdf", ("mm_stiff",))
    require(max(grad) < min(r_grad_mm + r_grad_lin), "rodas4's gradient is looser than tsit45's and esdirk34's")
    return "\n".join([
        f"- `tsit45`/`esdirk34`: prediction {span(pred)}, gradient {span(grad)}, Hessian {span(hess)}.",
        f"- `rodas4` prediction (physical-state) accuracy: {span(r_pred)} on every fixture/order.",
        f"- `rodas4` gradient accuracy: {span(r_grad_lin)} on the linear fixtures (`linear_twin`/"
        f"`wide_carrier`, every order), {span(r_grad_mm)} on `mm_stiff`. Hessian accuracy is looser "
        f"still ({span(r_hess_lin)} on the linear fixtures, {span(r_hess_mm)} on `mm_stiff`).",
    ])


def first_order_rodas4(m):
    faster = [f for f in FIXTURES if m.ratio(f, "first_order", "rodas4") < 1]
    slower_elsewhere = all(m.ratio(f, o, "rodas4") > 1 for f in FIXTURES for o in ORDERS if o != "first_order")
    require(faster == ["wide_carrier"] and slower_elsewhere,
            "rodas4 beats bdf only at first order on wide_carrier")
    return faster


def decision_block(m):
    first_order_rodas4(m)
    worst_never_bdf = all(any(m.ratio(f, o, meth) > 1 for meth in METHODS) for f in FIXTURES for o in ORDERS)
    require(worst_never_bdf, "bdf is never the worst method")
    return "\n".join([
        "- **`bdf` stays the conservative fallback.** It is never the worst method in any fixture/order",
        "  combination here, and every alternative has at least one regime where it is dramatically worse.",
        "- **Static per-order selection is the right shape**; automatic stiffness detection is not motivated",
        "  by this evidence. `GenericOdeSolverPolicy` carries one method per derivative order.",
        "- **Defaults today:** `bdf` at every order except `second_order`, which defaults to `auto`",
        "  (`tsit45` with a `bdf` fallback) since issue #251, on an independent-oracle comparison of the",
        "  two steppers' error per `rtol` and of where the conditional mode's error comes from",
        "  ([generic_ode_stepper_default](../generic_ode_stepper_default/README.md)). This study's",
        "  measurements compare methods against `bdf` only; its harness's `second_order` baselines run",
        "  `auto` unless an arm sets `bdf` explicitly.",
        "- **No first-order Rodas4 dispatch is warranted by this report.** `rodas4` is faster than `bdf`",
        f"  at first order only on `wide_carrier` ({m.x('wide_carrier', 'first_order', 'rodas4', False)}); it is",
        f"  {m.x('linear_twin', 'first_order', 'rodas4', False)} `bdf`'s time on `linear_twin` and",
        f"  {m.x('mm_stiff', 'first_order', 'rodas4', False)} on the nonlinear `mm_stiff`, the case an opt-in for",
        "  nonlinear models would be for. Second/higher-order dispatch would first need the Jacobian-cost",
        "  tradeoff of gate 5 resolved (an analytic, sparsity-respecting Faà-di-Bruno Jacobian for the",
        "  augmented paths, instead of the forward-differenced one used here to get a *correct* answer).",
        "  Jet-valued Rodas4 propagation was studied separately under #145",
        "  ([rodas4_jet_comparison](../rodas4_jet_comparison/README.md)).",
    ])


def gates_block(m, verification):
    t = {f: [m.ratio(f, o, "tsit45") for o in ORDERS] for f in FIXTURES}
    e = {f: [m.ratio(f, o, "esdirk34") for o in ORDERS] for f in FIXTURES}
    tsit_faster = [(f, o) for f in FIXTURES for o in ORDERS if m.ratio(f, o, "tsit45") < 1]
    tsit_slower = [m.ratio(f, o, "tsit45") for f in FIXTURES for o in ORDERS if m.ratio(f, o, "tsit45") >= 1]
    require(min(t["mm_stiff"]) > 1, "tsit45 is slower than bdf at every order of mm_stiff")
    require(t["linear_twin"][-1] > t["linear_twin"][0] and e["linear_twin"][-1] > e["linear_twin"][0],
            "tsit45's and esdirk34's cost relative to bdf rises with derivative order on linear_twin")
    esd = m.ratios("esdirk34")
    require(min(esd) > 1, "esdirk34 is never faster than bdf")
    require(all(m.ratio("mm_stiff", o, "esdirk34") > m.ratio("mm_stiff", o, "tsit45") for o in ORDERS),
            "esdirk34 is slower than tsit45 at every order of mm_stiff")
    slowest = [(f, o) for f in FIXTURES for o in ORDERS
               if m.ratio(f, o, "esdirk34") == max(m.ratio(f, o, meth) for meth in METHODS)]
    rodas_slower = [(f, o) for f in FIXTURES for o in ORDERS if (f, o) not in slowest]
    require(all(m.ratio(f, o, "rodas4") > m.ratio(f, o, "esdirk34") for f, o in rodas_slower),
            "where esdirk34 is not the slowest, rodas4 is")
    first_order_rodas4(m)
    check = next(c for c in verification["checks"] if c["name"].startswith("wide_carrier higher-order"))
    require(verification["all_passed"], "every verification check passed")
    cost = check["cost_ratio"]
    seq = lambda values: " -> ".join(f"{v:.2f}x" if v < 10 else f"{v:.1f}x" for v in values)
    where = lambda pairs: ", ".join(f"`{f}` {o}" for f, o in pairs)
    faster_text = " and ".join(f"`{f}`'s {o} solve ({m.x(f, o, 'tsit45', False)})" for f, o in tsit_faster)
    return f"""1. **Does TSIT45 materially outperform BDF on Tier-6-style nonlinear fixtures at any/all
   derivative orders?** No. On the nonlinear `mm_stiff` fixture it is {xr(min(t['mm_stiff']), max(t['mm_stiff']))}
   *slower* than `bdf` at every order. It is at or below `bdf`'s time only on {faster_text};
   everywhere else it is {xr(min(tsit_slower), max(tsit_slower))} slower.

2. **Are augmented derivative systems stiff even when the physical model is not?** Yes. On
   `linear_twin` (linear physical dynamics, non-stiff by construction), the cost of `tsit45` and
   `esdirk34` *relative to `bdf`* is higher at higher order than at value-only (`tsit45`:
   {seq(t['linear_twin'])}; `esdirk34`: {seq(e['linear_twin'])}). The physical model never changes; only the
   augmented state does. Augmentation itself behaves like added stiffness for methods without BDF's
   history-based implicit step, much more so for `esdirk34` than for `tsit45`.

3. **Does ESDIRK offer a useful middle regime?** No, as measured here. `esdirk34` is never faster
   than `bdf` ({xr(min(esd), max(esd))} its time), it is slower than `tsit45` at every order of the stiff
   fixture it should in principle suit best, and it is the slowest of the four methods in
   {len(slowest)} of the {len(FIXTURES) * len(ORDERS)} fixture/order combinations (only `rodas4` is slower,
   in {where(rodas_slower)}). A DIRK tableau's per-stage implicit solve does not amortize the way
   BDF's multistep history does for these short, frequently restarted `generic_ode` segments.

4. **Does Rodas4 demonstrate a reproducible regime where avoiding Newton iteration/BDF history
   regrowth improves complete cost?** Not on the nonlinear fixture. Its one win over `bdf` is the
   first-order solve of `wide_carrier` ({m.x('wide_carrier', 'first_order', 'rodas4', False)}), the linear fixture of joint
   dimension 7; at first order it is {m.x('linear_twin', 'first_order', 'rodas4', False)} `bdf`'s time on `linear_twin` and
   {m.x('mm_stiff', 'first_order', 'rodas4', False)} on `mm_stiff`, and it is slower than `bdf` at every other order of every
   fixture. Its first-order prediction accuracy is indistinguishable from `bdf`'s (see Accuracy).

5. **Does Rodas4 retain its advantage with sparse wide augmented carriers and frequent event
   boundaries?** No, the most decisive negative result. `rodas4`'s second/higher-order paths need
   the true (non-block-diagonal) Jacobian to get usable derivative accuracy (the cheaper
   block-diagonal Jacobian `bdf`/`esdirk34` use as a Newton preconditioner left several percent of
   gradient/Hessian error; measured once at `4c6f17e3`, not regenerated; producer change pending),
   and the only implementation available here, forward-differencing the augmented right-hand side,
   pays with `n` extra RHS evaluations per step and no sparsity exploitation. On `wide_carrier`
   (joint dimension 7) that reaches **{cost:.1f}x `bdf`'s wall time** at higher order, precisely
   because the joint dimension is wide, the regime this question asks about. Event-boundary
   frequency is not independently varied (see [Scope limits](#scope-limits)); the dimension-driven
   cost answers the question in the negative regardless.

6. **Is a static per-model/per-order selection adequate, or is robust automatic stiffness
   detection required?** Static, informed selection. Every result in this benchmark is a property
   knowable *before* a fit: physical-model nonlinearity is visible in the compiled `generic_ode`
   expression tree, and joint dimension is a compile-time count. Nothing observed suggests
   stiffness or augmentation cost changes *dynamically* within one model's trajectory in a way a
   fixed per-order choice could not anticipate. `GenericOdeSolverPolicy`'s per-order static knob is
   the right shape; a heavier automatic-detection layer is not motivated by this evidence.

7. **Which solver should remain the conservative fallback?** `bdf`. It is never the worst method in
   any fixture/order combination tested, and every alternative has at least one regime where it is
   dramatically worse (`tsit45` on the stiff fixture, `esdirk34` almost everywhere, `rodas4`
   catastrophically on the wide augmented carrier). `rodas4`'s single first-order win does not
   motivate a new default."""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "generic_ode_solver_comparison"
    report = json.loads((layer / "reports" / "generic_ode_solver_comparison.json").read_text())
    verification = json.loads(
        (layer / "reports" / "generic_ode_solver_comparison_verification_summary.json").read_text())
    m = Matrix(report)
    blocks = {f"cost-{f}": fixture_block(m, f) for f in FIXTURES}
    blocks.update({"accuracy": accuracy_block(m), "decision": decision_block(m),
                   "gates": gates_block(m, verification)})
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_generic_ode_solver_comparison.py")


if __name__ == "__main__":
    main()
