#!/usr/bin/env python3
"""The evidence of validation/model_events (issue #194): model-triggered events against independent
closed forms.

`crates/mantra-engine/examples/model_events_evidence.rs` writes what the engine computes
(`reports/engine.json`): predictions and their `eta` derivatives on the observation grid, each
fixed-time scenario beside its explicit event table, and the refusal messages. This script computes
every expected value itself, with no MANTRA code: the closed forms of the page's systems,
differentiated to second order in `eta` by a truncated Taylor series in two variables (`Jet`). It
writes the comparison (`reports/agreement.json`), the figure and the README's generated blocks.

`--check` writes nothing: it fails if the README is not what the reports render to, or if a report
breaks a tolerance the README states.

Usage: model_events_evidence.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/model_events")
ENGINE = LAYER / "reports" / "engine.json"
AGREEMENT = LAYER / "reports" / "agreement.json"
FIGURE = LAYER / "assets" / "model_events_timing.svg"

# Tolerances, relative to the largest |quantity| on the grid (the README states them).
TOLERANCE = {"value": 2e-6, "d1": 5e-5, "d2": 5e-4}

K0, TRES0, C0 = 0.3, 6.0, 1.0
DOSE0, RESCUE = 10.0, 5.0


class Jet:
    """A value with its gradient and Hessian in two variables (`eta_K`, `eta_T`)."""

    def __init__(self, value, grad=(0.0, 0.0), hess=((0.0, 0.0), (0.0, 0.0))):
        self.v = value
        self.g = list(grad)
        self.h = [list(row) for row in hess]

    @staticmethod
    def variable(value, index):
        grad = [0.0, 0.0]
        grad[index] = 1.0
        return Jet(value, grad)

    def _lift(self, other):
        return other if isinstance(other, Jet) else Jet(float(other))

    def __add__(self, other):
        o = self._lift(other)
        return Jet(self.v + o.v, [a + b for a, b in zip(self.g, o.g)],
                   [[self.h[i][j] + o.h[i][j] for j in range(2)] for i in range(2)])

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, [-a for a in self.g], [[-x for x in row] for row in self.h])

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) + (-self)

    def __mul__(self, other):
        o = self._lift(other)
        return Jet(self.v * o.v,
                   [self.g[i] * o.v + self.v * o.g[i] for i in range(2)],
                   [[self.h[i][j] * o.v + self.g[i] * o.g[j] + self.g[j] * o.g[i] + self.v * o.h[i][j]
                     for j in range(2)] for i in range(2)])

    __rmul__ = __mul__

    def exp(self):
        e = math.exp(self.v)
        return Jet(e, [e * a for a in self.g],
                   [[e * (self.h[i][j] + self.g[i] * self.g[j]) for j in range(2)] for i in range(2)])


def parameters(eta, c=C0):
    ek, et = Jet.variable(eta[0], 0), Jet.variable(eta[1], 1)
    return K0 * ek.exp(), TRES0 * et.exp(), c


def rescue_closed_form(t, eta):
    """`dA/dt = -k A`, 10 at 0, 5 at `tau`: `A = 10 e^{-kt} + H(t - tau) 5 e^{-k(t - tau)}`."""
    k, tau, _ = parameters(eta)
    value = DOSE0 * (-k * t).exp()
    if t >= tau.v:
        value = value + RESCUE * (-k * (Jet(t) - tau)).exp()
    return value


def reached_closed_form(t, eta):
    """`dA/dt = -k (1 + C H(t - tau)) A`: the elimination rate doubles at the rescue dose."""
    k, tau, c = parameters(eta)
    if t < tau.v:
        return DOSE0 * (-k * t).exp()
    before = DOSE0 * (-k * tau).exp() + RESCUE
    return before * (-(k * (1.0 + c)) * (Jet(t) - tau)).exp()


def decay(k, doses, t):
    """A sum of decaying doses `(time, amount)` that have occurred by `t`."""
    return sum(a * math.exp(-k * (t - td)) for td, a in doses if td <= t)


def compare_jets(engine_block, closed_form, eta):
    times = engine_block["time"]
    out = {"time": times, "value": [], "d1": [], "d2": []}
    errors = {"value": 0.0, "d1": 0.0, "d2": 0.0}
    scale = {"value": 0.0, "d1": 1e-300, "d2": 1e-300}
    for index, t in enumerate(times):
        expected = closed_form(t, eta)
        got = {
            "value": engine_block["value"][index],
            "d1": engine_block["gradient"][index][1],
            "d2": engine_block["hessian"][index][1][1],
        }
        want = {"value": expected.v, "d1": expected.g[1], "d2": expected.h[1][1]}
        for key in errors:
            scale[key] = max(scale[key], abs(want[key]))
            errors[key] = max(errors[key], abs(got[key] - want[key]))
        for key in ("value", "d1", "d2"):
            out[key].append([got[key], want[key]])
    out["max_abs_error"] = errors
    out["scale"] = scale
    out["relative_error"] = {key: errors[key] / scale[key] for key in errors}
    # The eta_K direction, too: a closed form's derivative in the rate.
    ek = max(abs(engine_block["gradient"][i][0] - closed_form(t, eta).g[0])
             for i, t in enumerate(times))
    out["d1_eta_k_max_abs_error"] = ek
    return out


def compare(engine):
    eta = engine["eta"]
    agreement = {}
    agreement["timing"] = compare_jets(engine["timing"], rescue_closed_form, eta)
    agreement["reached"] = compare_jets(engine["reached"], reached_closed_form, eta)

    k, _, _ = parameters(eta)
    twins = []
    for twin in engine["twins"]:
        got, explicit = twin["generated"], twin["explicit"]
        extras = {
            "chain": [(2.5, 5.0), (6.5, 2.0)],
            "each_dose": [(9.0, 4.0), (2.5, 1.0), (11.5, 1.0)],
            "series": [(2.5, 1.0), (6.5, 1.0), (10.5, 1.0)],
        }[twin["id"]]
        closed = [decay(k.v, [(0.0, DOSE0)] + extras, t) for t in observation_times(engine)]
        twins.append({
            "id": twin["id"],
            "description": twin["description"],
            "bitwise_equal": got == explicit,
            "max_relative_error_to_closed_form": max(
                abs(a - b) / abs(b) for a, b in zip(got, closed)),
        })
    agreement["twins"] = twins

    priorities = {}
    for name, block in engine["priorities"].items():
        kk = k.v
        closed = []
        for t, value in zip(block["time"], block["value"]):
            if t < 7.5:
                want = DOSE0 * math.exp(-kk * t)
            elif name == "reset_first":
                want = 20.0 * math.exp(-kk * (t - 7.5))
            else:
                want = 0.0
            closed.append(abs(value - want))
        priorities[name] = {"max_abs_error": max(closed)}
    agreement["priorities"] = priorities

    horizon = engine["beyond_horizon"]
    agreement["beyond_horizon"] = {
        "emitted": horizon["emitted"],
        "applied": horizon["applied"],
        "beyond_horizon": horizon["beyond_horizon"],
        "values_bitwise_equal_without_the_rule": horizon["values"] == horizon["without_rule"],
    }
    agreement["refusals"] = engine["refusals"]
    return agreement


def observation_times(engine):
    return engine["timing"]["time"]


def verify(engine, agreement):
    for name in ("timing", "reached"):
        for key, bound in TOLERANCE.items():
            error = agreement[name]["relative_error"][key]
            if error > bound:
                raise SystemExit(f"{name}: {key} relative error {error:.3e} breaks {bound:g}")
        if agreement[name]["d1_eta_k_max_abs_error"] > 5e-5 * max(1.0, agreement[name]["scale"]["value"]):
            raise SystemExit(f"{name}: the eta_K derivative disagrees with the closed form")
    for twin in agreement["twins"]:
        if not twin["bitwise_equal"]:
            raise SystemExit(f"{twin['id']}: generated and explicit values differ")
        if twin["max_relative_error_to_closed_form"] > TOLERANCE["value"]:
            raise SystemExit(f"{twin['id']}: disagrees with its closed form")
    for name, block in agreement["priorities"].items():
        if block["max_abs_error"] > 1e-6:
            raise SystemExit(f"priorities {name}: disagrees with its closed form")
    horizon = agreement["beyond_horizon"]
    if not (horizon["emitted"] == 1 and horizon["beyond_horizon"] == 1 and horizon["applied"] == 0
            and horizon["values_bitwise_equal_without_the_rule"]):
        raise SystemExit("an event after the last record changed the solve")
    refusals = agreement["refusals"]
    if "whether that record sees the state" not in refusals["tie_with_record"]:
        raise SystemExit("the tie with a record is not refused by name")
    if "share priority" not in refusals["two_rules_one_priority"]:
        raise SystemExit("two rules at one time and priority are not refused by name")


def sci(x):
    return f"{x:.2e}"


def block_agreement(engine, agreement):
    rows = []
    for name, label in (("timing", "rescue dose at `TRES * exp(ETA_T)`"),
                        ("reached", "`model_event_reached` switch at the same instant")):
        rel = agreement[name]["relative_error"]
        rows.append([label, sci(rel["value"]), sci(rel["d1"]), sci(rel["d2"]),
                     sci(agreement[name]["d1_eta_k_max_abs_error"])])
    return table(
        ["scenario", "value", "d/dETA_T", "d2/dETA_T2", "d/dETA_K (abs)"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    ) + (
        "\n\nRelative to the largest magnitude on the grid; the tolerances are "
        f"{TOLERANCE['value']:g}, {TOLERANCE['d1']:g} and {TOLERANCE['d2']:g}."
    )


def block_twins(engine, agreement):
    rows = [[t["id"], t["description"], "yes" if t["bitwise_equal"] else "NO",
             sci(t["max_relative_error_to_closed_form"])] for t in agreement["twins"]]
    return table(["scenario", "events", "bitwise equal to the explicit table",
                  "error to closed form"], ["---", "---", ":---:", "---:"], rows)


def block_order(engine, agreement):
    rows = [[name.replace("_", " "), sci(block["max_abs_error"])]
            for name, block in agreement["priorities"].items()]
    horizon = agreement["beyond_horizon"]
    text = table(["a reset and a 20 mg dose at 7.5 h, applied", "max abs error"], ["---", "---:"], rows)
    text += (
        f"\n\nA generated event after the last record: {horizon['emitted']} emitted, "
        f"{horizon['applied']} applied, {horizon['beyond_horizon']} beyond the horizon, and the "
        "solve is bitwise the one without the rule."
    )
    return text


def block_refusals(engine, agreement):
    rows = [[name.replace("_", " "), msg] for name, msg in agreement["refusals"].items()]
    return table(["case", "message"], ["---", "---"], rows)


BLOCKS = {
    "model-events-agreement": block_agreement,
    "model-events-twins": block_twins,
    "model-events-order": block_order,
    "model-events-refusals": block_refusals,
}


def plot(root, engine, agreement):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    eta = engine["eta"]
    _, tau, _ = parameters(eta)
    fine = [0.05 + i * 0.05 for i in range(0, 400)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fine, [rescue_closed_form(t, eta).v for t in fine], color=dashboard_style.TEAL,
                 linewidth=1.6, label="closed form")
    axes[0].plot(engine["timing"]["time"], engine["timing"]["value"], "o",
                 color=dashboard_style.PURPLE, markersize=4, label="MANTRA")
    axes[0].axvline(tau.v, color=dashboard_style.ORANGE, linewidth=0.9, linestyle="--",
                    label="generated dose")
    axes[0].set_xlabel("time (h)")
    axes[0].set_ylabel("amount (mg)")
    axes[0].set_title("A rescue dose at a model-computed time", fontsize=10)
    axes[0].legend(fontsize=7)
    axes[0].grid(True)
    axes[1].plot(fine, [rescue_closed_form(t, eta).g[1] for t in fine], color=dashboard_style.TEAL,
                 linewidth=1.6, label="closed form")
    axes[1].plot(engine["timing"]["time"], [g[1] for g in engine["timing"]["gradient"]], "o",
                 color=dashboard_style.PURPLE, markersize=4, label="MANTRA")
    axes[1].axvline(tau.v, color=dashboard_style.ORANGE, linewidth=0.9, linestyle="--")
    axes[1].set_xlabel("time (h)")
    axes[1].set_ylabel("dA / dETA_T (mg)")
    axes[1].set_title("The timing derivative: zero before the dose", fontsize=10)
    axes[1].legend(fontsize=7)
    axes[1].grid(True)
    figure.tight_layout()
    path = root / FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    engine = json.loads((root / ENGINE).read_text())
    agreement = compare(engine)
    verify(engine, agreement)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in BLOCKS.items():
        rendered = replace_block(rendered, name, block(engine, agreement), readme)
    if args.check:
        committed = json.loads((root / AGREEMENT).read_text())
        if committed != json.loads(json.dumps(agreement)):
            raise SystemExit(f"{AGREEMENT} is not what {ENGINE} compares to; run model_events_evidence.py")
        if rendered != text:
            raise SystemExit(f"{readme} is not what its reports render to; run model_events_evidence.py")
        return
    (root / AGREEMENT).write_bytes((json.dumps(agreement, indent=2) + "\n").encode())
    readme.write_bytes(rendered.encode())
    plot(root, engine, agreement)


if __name__ == "__main__":
    main()
