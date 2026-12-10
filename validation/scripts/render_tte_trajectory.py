#!/usr/bin/env python3
"""Render the trajectory-driven hazard section of validation/tte/README.md (issue #387) from its
report, failing when a statement of the section no longer holds.

    python3 validation/scripts/render_tte_trajectory.py [ROOT] [--check]

Reads `validation/tte/reports/trajectory_hazard.json` (written by the `tte_trajectory_evidence`
example). The oracle is independent of the production path: each subject's event time is solved
again here from the uniform the simulator drew, with the cumulative hazard taken by adaptive
quadrature of the hazard (`scipy.integrate.quad`) and the root by `scipy.optimize.brentq`, where
the production path integrates the hazard as a state of the subject's ODE and locates the crossing
on the solver's dense output. The marginal survival is the same quadrature averaged over the random
effect by a Gauss-Hermite rule, compared with the Kaplan-Meier estimate of the draws.

Write mode also draws `assets/tte-trajectory.{png,svg}`.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/tte")
REPORT = LAYER / "reports/trajectory_hazard.json"
RENDERER = "render_tte_trajectory.py"
# Criteria stated before the run.
TIME_TOLERANCE = 1e-6  # relative, against the oracle's event time
ALPHA = 1e-3  # the DKW bound's confidence 1 - ALPHA
Z_LIMIT = 4.0
RECOVERY_TOLERANCE = {"K": 0.10, "PROP": 0.10, "H0": 0.25, "B": 0.25}
CONTROL_NATS = 5.0
# The simulator clamps its uniform away from 0 and 1 before taking -ln U.
UNIFORM_CLAMP = (1e-300, 1.0 - 1e-16)


def fail(message):
    raise SystemExit(f"tte trajectory: {message}")


class Model:
    def __init__(self, model):
        self.dose = model["dose"]
        self.follow_up = model["follow_up"]
        self.omega = model["omega"]
        truth = model["truth"]
        self.k, self.h0, self.b = truth["K"], truth["H0"], truth["B"]

    def hazard(self, t, eta):
        return self.h0 + self.b * self.dose * math.exp(-self.k * math.exp(eta) * t)

    def cumulative(self, t, eta):
        value, _ = quad(self.hazard, 0.0, t, args=(eta,), epsabs=1e-13, epsrel=1e-13, limit=200)
        return value

    def event_time(self, uniform, eta):
        """The oracle's event time and whether it is an event (else censored at follow-up)."""
        target = -math.log(min(max(uniform, UNIFORM_CLAMP[0]), UNIFORM_CLAMP[1]))
        if self.cumulative(self.follow_up, eta) < target:
            return self.follow_up, False
        root = brentq(lambda t: self.cumulative(t, eta) - target, 0.0, self.follow_up,
                      xtol=1e-13, rtol=1e-14, maxiter=200)
        return root, True

    def marginal_survival(self, times, nodes=60):
        x, w = np.polynomial.hermite_e.hermegauss(nodes)
        w = w / w.sum()
        sd = math.sqrt(self.omega)
        return np.array([sum(wi * math.exp(-self.cumulative(t, sd * xi)) for xi, wi in zip(x, w))
                         for t in times])


def kaplan_meier(time, event):
    """Event times and the product-limit estimate just after each."""
    time = np.asarray(time)
    event = np.asarray(event, dtype=bool)
    steps, surv = [], 1.0
    values = []
    for t in np.unique(time[event]):
        at_risk = np.count_nonzero(time >= t)
        deaths = np.count_nonzero((time == t) & event)
        surv *= 1.0 - deaths / at_risk
        steps.append(t)
        values.append(surv)
    return np.array(steps), np.array(values)


def sup_gap(steps, values, survival_at):
    """The largest distance between a step function and a continuous decreasing curve, taken at
    each step on both sides of its jump."""
    model = survival_at(steps)
    before = np.concatenate([[1.0], values[:-1]])
    return float(max(np.max(np.abs(values - model)), np.max(np.abs(before - model))))


def analyse(report):
    model = Model(report["model"])
    subjects = report["draws"]["subjects"]
    n = len(subjects)
    mismatched, worst = [], 0.0
    for s in subjects:
        time, event = model.event_time(s["uniform"], s["eta"])
        if event != s["event"]:
            mismatched.append(s["subject"])
            continue
        worst = max(worst, abs(time - s["time"]) / max(1.0, time))
    if mismatched:
        fail(f"{len(mismatched)} subjects' event/censoring disagrees with the oracle: "
             f"{mismatched[:5]}")
    if worst > TIME_TOLERANCE:
        fail(f"largest relative event-time error {worst:.3g} exceeds {TIME_TOLERANCE:g}")

    times = np.array([s["time"] for s in subjects])
    events = np.array([s["event"] for s in subjects])
    steps, values = kaplan_meier(times, events)
    bound = math.sqrt(math.log(2.0 / ALPHA) / (2.0 * n))
    gap = sup_gap(steps, values, model.marginal_survival)
    if gap > bound:
        fail(f"Kaplan-Meier gap {gap:.4f} exceeds the DKW bound {bound:.4f}")
    constant = sup_gap(steps, values, lambda t: np.exp(-model.h0 * np.asarray(t)))
    if constant < 2.0 * bound:
        fail(f"the constant-hazard control's gap {constant:.4f} is under twice the bound")
    s_end = float(model.marginal_survival([model.follow_up])[0])
    censored = float(np.mean(~events))
    z = (censored - s_end) / math.sqrt(s_end * (1.0 - s_end) / n)
    if abs(z) > Z_LIMIT:
        fail(f"censored fraction {censored:.4f} vs S(F) {s_end:.4f}: z = {z:.2f}")

    recovery = report["recovery"]
    truth = report["model"]["truth"]
    for fit in recovery["fits"]:
        seed = fit["seed"]
        if not fit["converged"] or not fit["control_converged"]:
            fail(f"seed {seed}: a fit did not converge")
        if not fit["metric_is_monte_carlo_score"]:
            fail(f"seed {seed}: the fit's metric was not the Monte Carlo score outer product")
        if fit["objective"] > fit["objective_at_truth"]:
            fail(f"seed {seed}: the fit ended above the objective at the truth")
        for name, value in fit["estimates"].items():
            if abs(value / truth[name] - 1.0) > RECOVERY_TOLERANCE[name]:
                fail(f"seed {seed}, {name}: {value:.4g} against truth {truth[name]:.4g}")
        if fit["control_objective"] - fit["objective"] < CONTROL_NATS:
            fail(f"seed {seed}: the constant-hazard control is within {CONTROL_NATS} nats")
    return {
        "model": model, "n": n, "events": int(events.sum()), "worst": worst, "steps": steps,
        "values": values, "bound": bound, "gap": gap, "constant": constant, "s_end": s_end,
        "censored": censored, "z": z,
    }


def g(value, spec=".3g"):
    return format(value, spec)


def block(report, a):
    model = a["model"]
    recovery = report["recovery"]
    truth = report["model"]["truth"]
    fits = recovery["fits"]
    draws = table(
        ["check", "value", "criterion"], ["---", "--:", "---"],
        [["subjects simulated (seed " + str(report["draws"]["seed"]) + ")", str(a["n"]), "—"],
         ["events / censored at follow-up", f"{a['events']} / {a['n'] - a['events']}", "—"],
         ["subjects whose event or censoring the oracle reproduces", f"{a['n']}/{a['n']}", "all"],
         ["largest relative event-time error against the oracle", f"{a['worst']:.1e}",
          f"at most {TIME_TOLERANCE:g}"],
         ["Kaplan-Meier gap to the marginal survival", f"{a['gap']:.4f}",
          f"below the DKW bound {a['bound']:.4f}"],
         ["the same gap to a constant hazard `H0` (negative control)", f"{a['constant']:.3f}",
          f"above twice the bound, {2 * a['bound']:.4f}"],
         [f"censored fraction / marginal S({model.follow_up:g} h)",
          f"{a['censored']:.4f} / {a['s_end']:.4f}", "—"],
         ["binomial z of the censored fraction", f"{a['z']:+.2f}", f"within ±{Z_LIMIT:g}"]])
    rows = []
    for name in ["K", "H0", "B", "PROP"]:
        estimates = [f["estimates"][name] for f in fits]
        rows.append([f"`{name}`", g(truth[name]), g(recovery["start"][name]),
                     g(float(np.median(estimates))) + f" ({float(np.median(estimates)) / truth[name] - 1:+.1%})",
                     f"{g(min(estimates))} to {g(max(estimates))}",
                     f"±{RECOVERY_TOLERANCE[name]:.0%}"])
    estimates_table = table(
        ["parameter", "truth", "start", "median estimate", "range", "criterion"],
        ["---", "--:", "--:", "--:", "---", "--:"], rows)
    fit_rows = [[str(f["seed"]), str(f["events"]), "yes" if f["converged"] else "no",
                 f"{f['objective'] - f['objective_at_truth']:+.2f}",
                 f"{f['control_objective'] - f['objective']:.1f}"] for f in fits]
    fit_table = table(
        ["seed", "events", "converged", "objective minus objective at the truth",
         "constant-hazard control minus fit (nats)"],
        ["--:", "--:", ":-:", "--:", "--:"], fit_rows)
    return "\n".join([
        "### Event times against an independent oracle",
        "",
        f"One replicate of {a['n']} subjects is simulated by the production simulator: a "
        f"{model.dose:g} mg bolus eliminating at `K exp(eta)` (`omega` = {model.omega:g}), the "
        f"hazard `H0 + B A(t)`, follow-up to {model.follow_up:g} h. The oracle solves each "
        "subject's event time again from the uniform the simulator drew, by quadrature of the "
        "hazard and a bracketing root (SciPy), and averages the survival over the random effect "
        "by a 60-node Gauss-Hermite rule. Censoring is administrative at one time, so before it "
        f"the Kaplan-Meier estimate is the empirical survival and the DKW bound (confidence "
        f"`1 - {ALPHA:g}`) applies.",
        "",
        draws,
        "",
        "### Recovery through the default optimizer",
        "",
        f"{len(fits)} data sets of {recovery['subjects']} subjects (amounts at 0.5 to 8 h with a "
        "proportional error, and the event endpoint), each fitted with the default `rtr` from the "
        "start shown, on the Monte Carlo score metric, whose replicates draw event times through "
        "the same simulator. The control fits the same data with the hazard held at `H0` (no `B`).",
        "",
        estimates_table,
        "",
        fit_table,
        "",
        "![Kaplan-Meier against the marginal survival, and recovery](assets/tte-trajectory.png)",
    ])


def figure(root, report, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    model = a["model"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.linspace(0.0, model.follow_up, 121)
    marginal = model.marginal_survival(grid)
    km_t = np.concatenate([[0.0], a["steps"], [model.follow_up]])
    km_s = np.concatenate([[1.0], a["values"], [a["values"][-1]]])
    left.fill_between(grid, marginal - a["bound"], marginal + a["bound"], color=ds.TEAL,
                      alpha=0.18, linewidth=0, label=f"DKW band (1 - {ALPHA:g})")
    left.plot(grid, marginal, color=ds.TEAL, label="marginal survival (oracle)")
    left.step(km_t, km_s, where="post", color=ds.ORANGE, linewidth=1.2,
              label="Kaplan-Meier of the simulated times")
    left.plot(grid, np.exp(-model.h0 * grid), color=ds.PURPLE, linestyle="--",
              label="constant hazard H0 (control)")
    left.set_xlabel("time (h)")
    left.set_ylabel("survival")
    left.set_title("Simulated event times")
    left.legend(fontsize=8, loc="upper right")
    left.grid(True)

    truth = report["model"]["truth"]
    names = ["K", "H0", "B", "PROP"]
    for i, name in enumerate(names):
        ratios = [f["estimates"][name] / truth[name] for f in report["recovery"]["fits"]]
        tol = RECOVERY_TOLERANCE[name]
        right.plot([1 - tol, 1 + tol], [i, i], color=ds.TEXT_MUTED, linewidth=6, alpha=0.3,
                   solid_capstyle="butt", label="criterion" if i == 0 else None)
        right.scatter(ratios, [i] * len(ratios), color=ds.ORANGE, zorder=3,
                      label="estimate per data set" if i == 0 else None)
    right.axvline(1.0, color=ds.TEAL, linewidth=1, label="truth")
    right.set_yticks(range(len(names)), names)
    right.set_xlabel("estimate / truth")
    right.set_title("Recovery with rtr")
    right.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    right.grid(True, axis="x")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(root / LAYER / "assets" / f"tte-trajectory.{ext}",
                    dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads((root / REPORT).read_text())
    a = analyse(report)
    blocks = {"trajectory": block(report, a)}
    layer = root / LAYER
    if args.check:
        check_readme_blocks(layer, "full", blocks, None, None, RENDERER)
        return
    splice_readme_blocks(layer, "full", blocks, None, None)
    figure(root, report, a)


if __name__ == "__main__":
    main()
