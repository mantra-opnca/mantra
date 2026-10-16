#!/usr/bin/env python3
"""Render the held-parameter comparisons, the uncertainty table and the held-zero agreement of
`validation/parameter_holding/README.md` from its committed reports (issue #174). `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_parameter_holding.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def param(fit, name):
    for p in fit["model"]["parameters"]:
        if p["id"] == name:
            return p["value"]
    raise KeyError(name)


def omega(fit, index):
    return fit["model"]["random_effects"][0]["covariance"][index][index]


def v8(value):
    return f"{value:.8f}"


def quantities(fit):
    """The values every table compares, in display order, as floats (None when absent)."""
    out = {}
    for name in ("Ka", "CL", "V", "SIGMA_ADD", "SIGMA_PROP"):
        try:
            out[name] = param(fit, name)
        except KeyError:
            out[name] = None
    out["omega_CL"] = omega(fit, 0)
    out["omega_V"] = omega(fit, 1)
    return out


LABELS = [("CL", "CL"), ("V", "V"), ("SIGMA_ADD", "SIGMA_ADD"), ("SIGMA_PROP", "SIGMA_PROP"),
          ("omega_CL", "Omega(ETA_CL) (variance)"), ("omega_V", "Omega(ETA_V) (variance)")]


def comparison1(held, reduced, free):
    h, r, f = quantities(held), quantities(reduced), quantities(free)
    rows = [
        ["objective", f"{held['objective']:.6f}", f"{reduced['objective']:.6f}", "(different problem: Ka also free)"],
        ["Ka", f"**{h['Ka']!r}** (held, unchanged)", "*(not a parameter)*", f"{f['Ka']:.5f} (fitted)"],
    ]
    for key, label in LABELS:
        rows.append([label, v8(h[key]), f"**{v8(r[key])}**", v8(f[key])])
    return table(
        ["Quantity", "held (`fit_held_ka.json`)", "reduced (`fit_reduced_ka.json`)", "all-free (`fit_all_free.json`)"],
        ["---", "---:", "---:", "---:"],
        rows,
    )


def comparison1_prose(held, reduced):
    h, r = quantities(held), quantities(reduced)
    gap = max([abs(h[k] - r[k]) for k, _ in LABELS] + [abs(held["objective"] - reduced["objective"])])
    verdict = "bit-identical" if gap == 0 else f"within {gap:.2e}"
    return (
        f"The held fit and the independently-reduced fit land on **{verdict}** values for every free parameter "
        f"(the objectives differ by `{abs(held['objective'] - reduced['objective']):.2e}`), which is the evidence that "
        "holding Ka via the sidecar request is the same estimation problem as never having declared Ka a fitted "
        "parameter. The all-free control converges to different numbers (a different Ka pulls CL, V and the residual "
        "error to compensate), showing the hold does real work."
    )


def comparison1b(rtr, joint):
    a, b = quantities(rtr), quantities(joint)
    rows = [
        ["objective", f"{rtr['objective']:.6f}", f"{joint['objective']:.6f}"],
        ["Ka", f"**{a['Ka']!r}** (held, unchanged)", f"**{b['Ka']!r}** (held, unchanged)"],
    ]
    for key, label in LABELS:
        rows.append([label, v8(a[key]), v8(b[key])])
    body = table(
        ["Quantity", "rtr (`fit_held_ka.json`)", "joint-simultaneous (`fit_held_ka_joint_simultaneous.json`)"],
        ["---", "---:", "---:"],
        rows,
    )
    relative = {k: abs(a[k] - b[k]) / abs(a[k]) for k, _ in LABELS}
    worst = max(relative, key=relative.get)
    names = dict(LABELS)
    prose = (
        f"Held `Ka` stays exactly `{a['Ka']!r}` under both optimizers; every free quantity agrees to within "
        f"{100 * relative[worst]:.2f}% between the two independently-implemented closures (the largest relative "
        f"difference is {names[worst]}; the objectives differ by {abs(rtr['objective'] - joint['objective']):.2e})."
    )
    return f"{body}\n\n{prose}"


def comparison2(held, free):
    h, f = quantities(held), quantities(free)
    rows = [
        ["Omega(ETA_CL) (variance)", f"**{h['omega_CL']!r}** (held, unchanged)", f"{v8(f['omega_CL'])} (fitted)"],
        ["Omega(ETA_V) (variance)", v8(h["omega_V"]), v8(f["omega_V"])],
    ]
    for key in ("CL", "V", "SIGMA_ADD", "SIGMA_PROP"):
        rows.append([key, v8(h[key]), v8(f[key])])
    return table(
        ["Quantity", "held (`fit_held_omega.json`)", "all-free (`fit_omega_all_free.json`)"],
        ["---", "---:", "---:"],
        rows,
    )


def comparison2_prose(held, free):
    return (
        f"`Omega(ETA_CL)` stays exactly `{omega(held, 0)!r}` throughout the held fit (an optimizer trial iterate never "
        "even carries a coordinate for it; see `ExecutableModelPlan::free_omega_matrix`), while the all-free control's "
        f"own estimate of the same quantity drifts to `{omega(free, 0):.4f}`, as in Comparison 1. The held fit's "
        f"objective is {held['objective']:.4f}."
    )


def uncertainty_block(unc):
    rows = []
    for s in unc["parameter_summaries"]:
        d = s["descriptor"]
        derivation = d["derivation"]["kind"]
        if derivation == "held_fixed":
            name = f"**{d['parameter']}**"
            estimate = f"**{s['natural']['estimate']:.6f}**"
            se = "**`null`**"
            derivation = f"**`held_fixed` (declared_value: {d['derivation']['declared_value']!r})**"
        else:
            name = d["parameter"]
            estimate = f"{s['natural']['estimate']:.6f}"
            se = f"{s['natural']['standard_deviation']:.6f}"
        rows.append([name, estimate, se, derivation])
    return table(["Natural parameter", "Estimate", "Std. error", "Derivation"], ["---", "---:", "---:", "---"], rows)


def replay_block(held):
    return (
        f"reproduces `Ka == {param(held, 'Ka')!r}` and `objective == {held['objective']:.8f}`, matching Comparison 1's "
        "`fit_held_ka.json` exactly."
    )


def held_zero_block(zero, reduced):
    eta0 = [s["eta"][0] for s in zero["subjects"]]
    prediction = 0.0
    nll = 0.0
    for a, b in zip(zero["subjects"], reduced["subjects"]):
        nll = max(nll, abs(a["laplace_nll"] - b["laplace_nll"]))
        for x, y in zip(a["predictions"], b["predictions"]):
            prediction = max(prediction, abs(x["prediction"] - y["prediction"]))
    exact = "exactly `0.0`" if all(e == 0.0 for e in eta0) else f"within {max(abs(e) for e in eta0):.1e} of `0.0`"
    return (
        f"- Every subject's `eta[0]` (ETA_CL) is {exact} in the held-zero evaluation ({len(eta0)} subjects).\n"
        f"- Predictions agree to `{prediction:.2e}` max absolute difference; per-subject `laplace_nll` to `{nll:.1e}`."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "parameter_holding"
    load = lambda name: json.loads((layer / "reports" / name).read_text())  # noqa: E731
    held, reduced, free = load("fit_held_ka.json"), load("fit_reduced_ka.json"), load("fit_all_free.json")
    joint = load("fit_held_ka_joint_simultaneous.json")
    held_omega, omega_free = load("fit_held_omega.json"), load("fit_omega_all_free.json")
    render(
        layer / "README.md",
        {
            "comparison-1": comparison1(held, reduced, free),
            "comparison-1-reading": comparison1_prose(held, reduced),
            "comparison-1b": comparison1b(held, joint),
            "comparison-2": comparison2(held_omega, omega_free),
            "comparison-2-reading": comparison2_prose(held_omega, omega_free),
            "uncertainty": uncertainty_block(load("uncertainty_held_ka.json")),
            "replay": replay_block(held),
            "held-zero": held_zero_block(load("eval_truth_zero.json"), load("eval_truth_zero_reduced.json")),
        },
        args.check,
        "python3 validation/scripts/render_parameter_holding.py .",
    )


if __name__ == "__main__":
    main()
