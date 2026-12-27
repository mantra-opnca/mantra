#!/usr/bin/env python3
"""Can a prediction far below a solve's absolute tolerance be scored, and by what (issue #454)?

One Poisson count of rate `A(t)`, `dA/dt = -Vmax A / (Km + A)` from a bolus `D`, read at the time
`A` reaches each of a list of amounts. The record's term is `A - y ln A + ln y!`, so it reads the
prediction's logarithm. `mantra evaluate-point` gives the term, its score and its Hessian in the
random effect on `Vmax`; the exact ones come from the implicit solution
`Km ln A + A = Km ln D + D - Vmax t`, solved here for `ln A`.

Arms: every `generic_ode` method at the default absolute tolerance and at lower ones, and the
substitution rules issue #454 proposed, which are computed here on the exact solution, so what
is left is the rule's own bias: a log-linear continuation from a floor, and the floor itself. The
matrix exponential, which has a rerun in binary units, is held to its closed form below `f64`'s
range.

Usage: ode_resolution.py ROOT [--binary PATH] [--output DIR] [--check]
`--check` re-renders the README from the committed report and compares.
"""

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

VMAX, KM, DOSE, OMEGA2 = 40.0, 80.0, 100.0, 0.09
AMOUNTS = [1e-5, 1e-9, 1e-11, 1e-13, 1e-20, 1e-100, 1e-290]
METHODS = ["default", "bdf", "esdirk34", "rodas4_jet", "tsit45_jet", "vern7_jet"]
TOLERANCES = ["1e-10", "1e-20", "1e-60", "1e-300"]
FLOOR = 1e-7
DECAY, DECAY_TIMES = 2.0, [100.0, 460.0, 2000.0]


def time_of(amount):
    """The time `A` reaches `amount`."""
    return (KM * math.log(DOSE / amount) + DOSE - amount) / VMAX


def exact(t):
    """`ln A(t)` and its first two derivatives in the random effect, at zero."""
    c = KM * math.log(DOSE) + DOSE - VMAX * t
    log_a = c / KM
    for _ in range(200):
        a = math.exp(log_a)
        log_a -= (KM * log_a + a - c) / (KM + a)
    a = math.exp(log_a)
    d1 = -VMAX * t / (KM + a)
    return log_a, d1, d1 + VMAX * t * a * d1 / (KM + a) ** 2


def term(log_a, d1, d2):
    """A count of one's term, score and Hessian from its log rate's (`ln 1! = 0`)."""
    rate = math.exp(log_a)
    return [rate - log_a, (rate - 1.0) * d1, (rate - 1.0) * d2 + rate * d1 * d1]


def continued(t):
    """The log-linear rule: from the time `A` is `FLOOR`, `ln A` continues at its rate there."""

    def log_a(eta):
        vmax = VMAX * math.exp(eta)
        crossing = (KM * math.log(DOSE / FLOOR) + DOSE - FLOOR) / vmax
        return math.log(FLOOR) - vmax / (KM + FLOOR) * (t - crossing)

    h = 1e-3
    low, mid, high = log_a(-h), log_a(0.0), log_a(h)
    return mid, (high - low) / (2 * h), (high - 2 * mid + low) / (h * h)


def model(kind):
    effect = {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}
    rate = {"mm": ("VMAX", VMAX, "mg/h"), "linear": ("K", DECAY, "1/h")}[kind]
    parameters = [rate] + ([("KM", KM, "mg")] if kind == "mm" else [])
    individual = [
        {"id": f"{name}_i", "unit": {"symbol": unit}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": name}, effect]} if name == rate[0] else {"op": "fixed", "id": name}}
        for name, _, unit in parameters
    ]
    state = {"op": "state", "id": "Central"}
    leaf = lambda name: {"op": "individual", "id": name}  # noqa: E731
    component = {
        "mm": {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
               "derivatives": [{"op": "negate", "arg": {"op": "divide",
                   "numerator": {"op": "multiply", "args": [leaf("VMAX_i"), state]},
                   "denominator": {"op": "add", "args": [leaf("KM_i"), state]}}}],
               "dosing": {"mode": "direct", "dose_compartment": "Central"}},
        "linear": {"kind": "matrix_exponential", "id": "PK", "compartments": ["Central"],
                   "transfers": [], "eliminations": [{"compartment": "Central", "rate": "K_i"}],
                   "dose_compartment": "Central"},
    }[kind]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"ode-resolution-{kind}",
            "parameters": [{"id": name, "value": value, "unit": {"symbol": unit},
                            "domain": "positive", "role": "structural"}
                           for name, value, unit in parameters],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[OMEGA2]]}],
            "individual_parameters": individual,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "poisson"}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


def evaluate(binary, folder, kind, t, method, atol):
    """The record's term, score and Hessian as `mantra` gives them, or the failure's text."""
    stem = folder / f"{kind}-{t!r}-{method}-{atol}"
    paths = {part: stem.with_name(f"{stem.name}.{part}.json") for part in ("model", "events", "point")}
    paths["model"].write_bytes(json.dumps(model(kind)).encode())
    paths["events"].write_bytes(json.dumps({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg"},
        "records": [
            {"subject": "s", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "iv", "amount": DOSE},
            {"subject": "s", "time": t, "order": None, "source_row": 1, "kind": "observation",
             "value": 1.0}]}).encode())
    paths["point"].write_bytes(json.dumps({
        "schema_version": "mantra.evaluation-point/v1alpha1", "parameters": {}, "eta": "zero"}).encode())
    command = [binary, "evaluate-point", paths["model"], paths["events"], "--point", paths["point"],
               "--chart", "fit", "--generic-ode-atol", atol]
    if method != "default":
        for order in ("value-only", "first-order", "second-order", "higher-order"):
            command += [f"--generic-ode-solver-{order}", method]
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=120)
    if done.returncode:
        return done.stderr.split(" (hint:")[0].removeprefix("Error: ").strip()
    subject = json.loads(done.stdout)["subjects"][0]
    prior = 0.5 * math.log(2 * math.pi * OMEGA2)
    return [subject["conditional_nll"] - prior, subject["eta_score"][0],
            subject["eta_hessian"][0][0] - 1.0 / OMEGA2]


def errors(got, want):
    return [abs(g / w - 1.0) for g, w in zip(got, want)]


def study(binary):
    with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(4) as pool:
        folder = pathlib.Path(scratch)
        jobs = [(m, a, x) for m in METHODS for a in TOLERANCES for x in AMOUNTS]
        results = list(pool.map(
            lambda j: evaluate(binary, folder, "mm", time_of(j[2]), j[0], j[1]), jobs))
        solves = []
        for (method, atol, amount), got in zip(jobs, results):
            row = {"method": method, "atol": atol, "amount": amount}
            if isinstance(got, str):
                row["failure"] = got
            else:
                row["relative_error"] = errors(got, term(*exact(time_of(amount))))
            solves.append(row)
        linear = []
        for t in DECAY_TIMES:
            log_a = math.log(DOSE) - DECAY * t
            got = evaluate(binary, folder, "linear", t, "default", "1e-10")
            row = {"log_prediction": log_a}
            if isinstance(got, str):
                row["failure"] = got
            else:
                row["relative_error"] = errors(got, term(log_a, -DECAY * t, -DECAY * t))
            linear.append(row)
    rules = []
    for amount in [x for x in AMOUNTS if x < FLOOR]:
        want = term(*exact(time_of(amount)))
        rules.append({
            "amount": amount,
            "log_linear": errors(term(*continued(time_of(amount))), want),
            "floor": errors(term(math.log(FLOOR), 0.0, 0.0), want),
        })
    return {"schema": "mantra.ode-resolution-study/v1", "issue": 454,
            "model": {"vmax": VMAX, "km": KM, "dose": DOSE, "omega_variance": OMEGA2},
            "entries": ["term", "score", "hessian"], "rule_floor": FLOOR,
            "solves": solves, "rules": rules, "matrix_exponential": linear}


def cell(row):
    if "failure" in row:
        text = row["failure"]
        for name, short in (("StepBudgetExceeded", "step budget"), ("NonFiniteState", "non-finite"),
                            ("MinimumStepSizeReached", "minimum step"), ("non-positive", "refused")):
            if name in text:
                return short
        return "failed"
    return f"{max(row['relative_error']):.0e}"


def verify(report):
    """What the page states, asserted on the report."""
    solves = {(r["method"], r["atol"], r["amount"]): r for r in report["solves"]}
    tight = [solves["vern7_jet", "1e-300", x] for x in AMOUNTS]
    assert all("failure" not in r and max(r["relative_error"]) < 1e-7 for r in tight), tight
    noisy = solves["default", "1e-10", 1e-11]
    assert max(noisy["relative_error"]) > 0.1, noisy
    assert "non-positive" in solves["default", "1e-10", 1e-20]["failure"]
    for row in report["matrix_exponential"]:
        assert max(row["relative_error"]) < 1e-11, row
    assert all(max(r["floor"]) >= 1.0 - 1e-12 for r in report["rules"])


def render(report):
    head = lambda names: ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]  # noqa: E731
    amounts = [f"{x:.0e}" for x in AMOUNTS]
    solves = {(r["method"], r["atol"], r["amount"]): r for r in report["solves"]}
    lines = [
        "# Predictions below a solve's absolute tolerance (issue #454)", "",
        "<!-- Rendered by validation/scripts/ode_resolution.py from reports/ode_resolution.json. "
        "Do not edit by hand. -->", "",
        "A Poisson count reads the logarithm of its predicted rate. When an integrated "
        "`generic_ode` drives that rate near or below the solver's absolute tolerance, the solver "
        "returns its own noise. This study asks what can score such a record: a tighter solve, or "
        "one of the substitution rules issue #454 proposed.", "",
        "**Result.** A tighter solve can, and no substitution is needed. With "
        "`--generic-ode-atol 1e-300` and `vern7_jet` at every order, the term, its score and its "
        "Hessian match the exact solution at every amount down to `1e-290`. No substitution rule "
        "was built. `vern7_jet` is an explicit method. For a stiff model `rodas4_jet` is the one "
        "that takes such a tolerance, and it resolves less far before its step budget ends.", "",
        "**A warning about the defaults.** At the default absolute tolerance (`1e-10`), a "
        "prediction a little above or below it is scored without any message. The relative error "
        "is about the tolerance divided by the prediction, and it is largest in the Hessian. A "
        "model whose likelihood reads the logarithm of a prediction that small should declare a "
        "tolerance far below it.", "",
        "## Solvers", "",
        "Michaelis-Menten elimination from a bolus, against its implicit solution. Each cell is "
        "the largest relative error of the record's term, score and Hessian, by the amount "
        "predicted. A word is a named failure: `refused` is the likelihood meeting a prediction "
        "that is not positive.", "",
        *head(["method", "absolute tolerance", *amounts]),
    ]
    for method in METHODS:
        for atol in TOLERANCES:
            name = "default (`bdf`, `auto` at second order)" if method == "default" else f"`{method}`"
            cells = [cell(solves[method, atol, x]) for x in AMOUNTS]
            lines.append(f"| {name} | {atol} | " + " | ".join(cells) + " |")
    lines += ["", "## Substitution rules", "",
              f"Each rule applied to the exact solution below a floor of `{FLOOR:.0e}`, so the error "
              "is the rule's own. The log-linear rule continues `ln A` at its rate where it crosses "
              "the floor. It is close here because Michaelis-Menten elimination is first-order at "
              "small amounts; a system with a slower phase below the floor would not be. The floor "
              "itself has no derivative, so its score and Hessian are lost.", "",
              *head(["amount", "log-linear: term", "score", "Hessian", "floor: term", "score", "Hessian"])]
    for row in report["rules"]:
        lines.append(f"| {row['amount']:.0e} | "
                     + " | ".join(f"{e:.0e}" for e in row["log_linear"] + row["floor"]) + " |")
    lines += ["", "## The matrix exponential", "",
              "First-order elimination as a `matrix_exponential` component, against its closed form. "
              "Below `f64`'s range the subject is taken again in binary units "
              "(`docs/log-space-predictions.md`), so the prediction's logarithm is exact there.", "",
              *head(["ln prediction", "term", "score", "Hessian"])]
    for row in report["matrix_exponential"]:
        lines.append(f"| {row['log_prediction']:.0f} | "
                     + " | ".join(f"{e:.0e}" for e in row["relative_error"]) + " |")
    lines += ["", "Run it with `just on-demand ode-resolution` (a few seconds after the build).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    folder = options.output or options.root / "validation/ode_resolution"
    path = folder / "reports/ode_resolution.json"
    if options.check:
        report = json.loads(path.read_text())
        verify(report)
        if (folder / "README.md").read_text() != render(report):
            sys.exit("validation/ode_resolution/README.md is not what its report renders")
        return
    report = study((options.binary or options.root / "target/release/mantra").resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    (folder / "README.md").write_bytes(render(report).encode())
    verify(report)


if __name__ == "__main__":
    main()
