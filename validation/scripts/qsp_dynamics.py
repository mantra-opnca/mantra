#!/usr/bin/env python3
"""QSP dynamics against an independent reference (issue #329, slice 3: the acceptance list).

Every case runs `mantra qsp simulate --states --fluxes` (predictions, states and declared reaction
fluxes) and `mantra explore-sensitivity` (first-order forward sensitivities of the endpoint, in
the natural chart) on a model package and protocol written here, and compares them with a
reference written here by hand from the same reactions: the right-hand side in NumPy, solved by
scipy's DOP853 at rtol 1e-13, derivatives by the complex step (the whole solve run with one
parameter moved by `i h`), an equilibrium by scipy's root finder polished by Newton steps, and its
sensitivities by the implicit function theorem (`dx*/dp = -f_x^-1 f_p`, both Jacobians by the
complex step). No reference reads MANTRA's code or output.

The cases (the issue's acceptance list):

1. conservation: `L + R <-> C` closed (`fixtures/reactions/binding.model.json`) from its declared
   state: the totals `L + C` and `R + C` stay where they started;
2. network: an open receptor network (ligand input and elimination, receptor synthesis and
   degradation, internalization of the complex) from its declared state, every reaction's flux;
3. positive equilibrium: the same network started at its Newton root, which is nonsingular;
4. conserved equilibrium: the closed binding started at its Newton root, the conservation rows in
   place of the dependent ones, against the closed form;
5. reset: the closed binding with a declared state assignment (a wash sets `L` to 0) at 2 h;
6. repeated doses: the closed binding with three doses of ligand, 8 h apart.

Tolerances, stated before the first run (`TOLERANCES`): relative deviation, floored at the
quantity's own absolute floor. MANTRA runs under `FLAGS`.

    qsp_dynamics.py [ROOT]            run the study and write the report and figures
    qsp_dynamics.py [ROOT] --check    check the README against the report only
"""

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/qsp_dynamics")
REPORT = LAYER / "reports" / "qsp_dynamics.json"
ASSETS = LAYER / "assets"
BINDING = Path("fixtures/reactions/binding.model.json")
FLAGS = ["--generic-ode-rtol", "1e-11", "--generic-ode-atol", "1e-14"]

# Stated before the first run.
TOLERANCES = {
    # Predictions, states and fluxes against the reference solve (relative, floor 1e-12).
    "values": 1e-7,
    # First-order sensitivities against the complex step (relative to the largest of the
    # parameter's column, so a sensitivity that crosses zero is not divided by itself).
    "sensitivities": 1e-6,
    # The largest relative drift of a conserved total from its start.
    "conservation": 1e-9,
    # An equilibrium's states against the reference root.
    "roots": 1e-9,
    # An equilibrium's sensitivities against the implicit function theorem.
    "root_sensitivities": 1e-7,
}
FLOOR = 1e-12
STEP = 1e-30  # the complex step

# ---- the model packages ------------------------------------------------------------------------


def fixed(name):
    return {"op": "fixed", "id": name}


def state(name):
    return {"op": "state", "id": name}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def network_package(root_dir):
    """The binding fixture opened: ligand input and elimination, receptor turnover,
    internalization of the complex."""
    package = json.loads((root_dir / BINDING).read_text())
    model = package["scientific_model"]
    model["id"] = "open-receptor-network"
    for pid, value, unit in [("KIN", 0.3, "nmol/(L.h)"), ("KEL", 0.15, "1/h"),
                             ("KSYN", 0.2, "nmol/(L.h)"), ("KDEG", 0.1, "1/h"), ("KINT", 0.05, "1/h")]:
        model["parameters"].append({"id": pid, "value": value, "unit": {"symbol": unit},
                                    "domain": "positive", "role": "structural"})
    component = model["components"][0]
    binding = {"op": "divide", "numerator": mul(fixed("KON"), state("L"), state("R")), "denominator": fixed("V")}
    unbinding = mul(fixed("KOFF"), state("C"))
    net = {"op": "subtract", "left": unbinding, "right": binding}
    derivatives = {
        "L": {"op": "add", "args": [net, mul(fixed("KIN"), fixed("V")), {"op": "negate", "arg": mul(fixed("KEL"), state("L"))}]},
        "R": {"op": "add", "args": [net, mul(fixed("KSYN"), fixed("V")), {"op": "negate", "arg": mul(fixed("KDEG"), state("R"))}]},
        "C": {"op": "add", "args": [{"op": "subtract", "left": binding, "right": unbinding},
                                     {"op": "negate", "arg": mul(fixed("KINT"), state("C"))}]},
    }
    component["derivatives"] = [derivatives[s] for s in component["compartments"]]
    component["reactions"] += [
        {"id": "ligand_input", "rate": {"kind": "expression", "expression": mul(fixed("KIN"), fixed("V"))},
         "stoichiometry": {"L": 1}},
        {"id": "ligand_elimination", "rate": {"kind": "mass_action", "forward": fixed("KEL")},
         "stoichiometry": {"L": -1}},
        {"id": "synthesis", "rate": {"kind": "expression", "expression": mul(fixed("KSYN"), fixed("V"))},
         "stoichiometry": {"R": 1}},
        {"id": "degradation", "rate": {"kind": "mass_action", "forward": fixed("KDEG")},
         "stoichiometry": {"R": -1}},
        {"id": "internalization", "rate": {"kind": "mass_action", "forward": fixed("KINT")},
         "stoichiometry": {"C": -1}},
    ]
    return package


def wash_package(root_dir):
    package = json.loads((root_dir / BINDING).read_text())
    package["scientific_model"]["components"][0]["assignments"] = [
        {"id": "wash", "values": {"L": {"source": "literal", "value": 0.0}}}]
    return package


def parameters_of(package):
    return {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}


# ---- the reference -----------------------------------------------------------------------------

STATES = ["L", "R", "C"]


def rhs(p, open_network):
    def f(_t, y):
        l, r, c = y
        bind = p["KON"] * l * r / p["V"]
        unbind = p["KOFF"] * c
        if not open_network:
            return np.array([unbind - bind, unbind - bind, bind - unbind])
        return np.array([
            unbind - bind + p["KIN"] * p["V"] - p["KEL"] * l,
            unbind - bind + p["KSYN"] * p["V"] - p["KDEG"] * r,
            bind - unbind - p["KINT"] * c,
        ])
    return f


def fluxes(p, y, open_network):
    l, r, c = y
    out = {"binding": p["KON"] * l * r / p["V"] - p["KOFF"] * c}
    if open_network:
        out.update({"ligand_input": p["KIN"] * p["V"] + 0 * l, "ligand_elimination": p["KEL"] * l,
                    "synthesis": p["KSYN"] * p["V"] + 0 * r, "degradation": p["KDEG"] * r,
                    "internalization": p["KINT"] * c})
    return out


def gross(p, y, open_network):
    """Each flux's gross rate, forward plus reverse: the scale its net value is conditioned on."""
    l, r, c = y
    out = {"binding": abs(p["KON"] * l * r / p["V"]) + abs(p["KOFF"] * c)}
    if open_network:
        out.update({"ligand_input": p["KIN"] * p["V"] + 0 * l, "ligand_elimination": p["KEL"] * l,
                    "synthesis": p["KSYN"] * p["V"] + 0 * r, "degradation": p["KDEG"] * r,
                    "internalization": p["KINT"] * c})
    return out


def solve(p, open_network, times, jumps=()):
    """States at `times` from the declared start (`L0 V`, `R0 V`, 0), with each `(time, kind,
    value)` jump applied at its time: `set_L` or `add_L`."""
    y = np.array([p["L0"] * p["V"], p["R0"] * p["V"], 0.0 * p["L0"]], dtype=complex)
    t = 0.0
    out = {}
    stops = sorted({*times, *(j[0] for j in jumps)})
    for stop in stops:
        if stop > t:
            sol = solve_ivp(rhs(p, open_network), (t, stop), y, method="DOP853", rtol=1e-13, atol=1e-16)
            y = sol.y[:, -1]
            t = stop
        for when, kind, value in jumps:
            if when == stop:
                if kind == "set_L":
                    y = np.array([value + 0 * y[0], y[1], y[2]])
                else:
                    y = np.array([y[0] + value, y[1], y[2]])
        if stop in times:
            out[stop] = y.copy()
    return [out[s] for s in times]


def equilibrium(p, open_network):
    """The root: the network's (nonsingular), or the closed binding's on its totals."""
    if open_network:
        f = rhs(p, True)
        guess = np.array([1.0, 1.0, 1.0])
        found = root(lambda y: f(0, y).real, guess, method="hybr", tol=1e-14).x.astype(complex)
        for _ in range(8):  # Newton polish, in the parameters' own (possibly complex) algebra
            jac = np.array([[(f(0, found + 1j * STEP * np.eye(3)[k])[i]).imag / STEP for k in range(3)]
                            for i in range(3)])
            found = found - np.linalg.solve(jac, f(0, found))
        return found
    a, b = p["L0"], p["R0"]
    kd = p["KOFF"] / p["KON"]
    s = a + b + kd
    c = (s - np.sqrt(s * s - 4 * a * b)) / 2
    return np.array([(a - c) * p["V"], (b - c) * p["V"], c * p["V"]])


def complex_step(p, names, value):
    """`value(p)` and its derivative in each named parameter by the complex step."""
    base = value({k: complex(v) for k, v in p.items()})
    derivatives = []
    for name in names:
        moved = {k: complex(v) for k, v in p.items()}
        moved[name] += 1j * STEP
        derivatives.append(np.imag(value(moved)) / STEP)
    return np.real(base), np.array(derivatives).T


def root_sensitivity(p, names, output):
    """The root's output and its derivatives by the implicit function theorem."""
    y = equilibrium(p, True).real
    f = lambda q, x: rhs(q, True)(0, x)  # noqa: E731
    fx = np.array([[f(p, y + 1j * STEP * np.eye(3)[k])[i].imag / STEP for k in range(3)] for i in range(3)])
    fp = []
    for name in names:
        moved = dict(p)
        moved[name] = p[name] + 1j * STEP
        fp.append(f(moved, y.astype(complex)).imag / STEP)
    dy = -np.linalg.solve(fx, np.array(fp).T)  # states by parameters
    value, partial = complex_step(p, names, lambda q: output(q, y.astype(complex)))
    gradient = np.array([output_gradient(p, y, output) @ dy[:, j] for j in range(len(names))]) + partial
    return y, value, gradient


def output_gradient(p, y, output):
    return np.array([output(p, y + 1j * STEP * np.eye(3)[k]).imag / STEP for k in range(3)])


def complex_conc(q, y):
    return y[2] / q["V"]


# ---- MANTRA ------------------------------------------------------------------------------------


def run(args, what):
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{what} failed:\n{done.stderr}")
    return done


def protocol(experiments):
    return {
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "qsp-dynamics",
        "context_of_use": {"question": "Do MANTRA's QSP dynamics match an independent reference?",
                           "intended_outputs": ["complex concentration", "states", "fluxes"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": experiments,
    }


def experiment(eid, times, initial=None, interventions=()):
    return {"id": eid, "condition": "baseline", "split": "calibration",
            "initial_state": initial or {"policy": "declared"},
            "interventions": list(interventions),
            "outputs": [{"endpoint": "COMPLEX", "times": list(times)}]}


NEWTON = {"policy": "equilibrated", "method": "newton", "residual_tolerance": 1e-13,
          "absolute_floor": 1e-12, "max_iterations": 100}


def mantra_case(mantra, work, name, package, proto, names, grid=None):
    """MANTRA's trajectories (with states and fluxes) and sensitivities of one case."""
    case = work / name
    case.mkdir()
    (case / "model.json").write_bytes(json.dumps(package).encode())
    (case / "protocol.json").write_bytes(json.dumps(proto).encode())
    reactions = bool(package["scientific_model"]["components"][0].get("reactions"))
    simulate = [mantra, "qsp", "simulate", str(case / "model.json"), str(case / "protocol.json"),
                *FLAGS, "--states", "--output", str(case / "trajectories.json")]
    if reactions:
        simulate.append("--fluxes")
    if grid:
        simulate += ["--grid", str(grid)]
    run(simulate, f"{name}'s simulation")
    rows = [{"experiment": e["id"], "replicate": "1", "endpoint": o["endpoint"], "time": t,
             "record": {"kind": "missing_observation"}}
            for e in proto["experiments"] for o in e["outputs"] for t in o["times"]]
    (case / "measurements.json").write_bytes(json.dumps(
        {"schema_version": "mantra.qsp-measurements/v1alpha1", "protocol": proto["id"], "rows": rows}).encode())
    run([mantra, "qsp", "compile", str(case / "model.json"), str(case / "protocol.json"),
         "--measurements", str(case / "measurements.json"), "--out-dir", str(case / "compiled")],
        f"{name}'s compile")
    request = {"schema_version": "mantra.local-sensitivity-request/v1alpha1", "anchor": {"kind": "model"},
               "target": {"kind": "trajectory", "trace": {
                   "schema_version": "mantra.output-trace-request/v1alpha1",
                   "context": {"kind": "typical_for_subject"},
                   "schedule": {"kind": "events", "selector": {"record_classes": ["missing"]},
                                "record_side": "after"}}},
               "parameters": names, "definition": {"kind": "absolute"}, "chart": "natural"}
    (case / "sensitivity.json").write_bytes(json.dumps(request).encode())
    run([mantra, "explore-sensitivity", str(case / "model.json"), str(case / "compiled" / "events.json"),
         str(case / "sensitivity.json"), *FLAGS, "--output", str(case / "sensitivities.json")],
        f"{name}'s sensitivities")
    return (json.loads((case / "trajectories.json").read_text()),
            json.loads((case / "sensitivities.json").read_text()))


def deviation(mine, reference, floor=FLOOR):
    mine, reference = np.asarray(mine, dtype=float), np.asarray(reference, dtype=float)
    return float(np.max(np.abs(mine - reference) / np.maximum(np.abs(reference), floor))) if mine.size else 0.0


def column_deviation(mine, reference):
    """Each parameter's column against the largest of its reference column; a column the
    reference holds at zero (an invariance, such as a concentration's to the volume) against the
    largest entry of the whole matrix."""
    mine, reference = np.asarray(mine, dtype=float), np.asarray(reference, dtype=float)
    columns = np.max(np.abs(reference), axis=0)
    whole = max(float(np.max(columns)), FLOOR)
    scale = np.where(columns > 1e-8 * whole, columns, whole)
    return float(np.max(np.abs(mine - reference) / scale))


def quantity(experiment_result, quantity_id):
    for group in ("states", "fluxes"):
        for q in experiment_result.get(group, []):
            if q["id"] == quantity_id:
                return q
    raise KeyError(quantity_id)


def sensitivity_rows(report, experiment_id):
    rows = [r for r in report["trajectory_rows"] if r["subject"].split("#")[0] == experiment_id]
    return sorted(rows, key=lambda r: r["time"])


def at(trace, times):
    """A trace's values at the requested times (a grid adds others)."""
    index = {t: k for k, t in enumerate(trace["times"])}
    missing = [t for t in times if t not in index]
    if missing:
        raise SystemExit(f"{trace.get('id') or trace.get('endpoint')} has no value at {missing}")
    return [trace["values"][index[t]] for t in times]


def check_trajectory(p, open_network, traj, sens, eid, times, names, jumps=(), conserved=False):
    """Predictions, states, fluxes and sensitivities of one declared-start experiment."""
    result = next(e for e in traj["experiments"] if e["id"] == eid)
    endpoint = result["endpoints"][0]
    reference = solve({k: complex(v) for k, v in p.items()}, open_network, list(times), jumps)
    ref_pred = [y[2].real / p["V"] for y in reference]
    out = {"experiment": eid, "times": list(times)}
    out["prediction"] = deviation(at(endpoint, times), ref_pred)
    state_dev = 0.0
    for k, s in enumerate(STATES):
        q = quantity(result, s)
        state_dev = max(state_dev, deviation(at(q, times), [y[k].real for y in reference]))
    out["states"] = state_dev
    flux_names = list(fluxes(p, reference[0].real, open_network))
    flux_dev = 0.0
    for name in flux_names:
        q = quantity(result, name)
        ref = np.array([fluxes(p, y.real, open_network)[name] for y in reference])
        scale = np.array([gross(p, y.real, open_network)[name] for y in reference])
        flux_dev = max(flux_dev, float(np.max(np.abs(np.array(at(q, times)) - ref) / np.maximum(scale, FLOOR))))
    out["fluxes"] = flux_dev
    out["flux_count"] = len(flux_names)
    if conserved:
        l, c, r = (np.array(quantity(result, s)["values"]) for s in ("L", "C", "R"))  # every traced time
        tl, tr = p["L0"] * p["V"], p["R0"] * p["V"]
        out["conservation"] = float(max(np.max(np.abs(l + c - tl)) / tl, np.max(np.abs(r + c - tr)) / tr))
    rows = sensitivity_rows(sens, eid)
    _, reference_sens = complex_step(
        p, names, lambda q: np.array([y[2] / q["V"] for y in solve(q, open_network, list(times), jumps)]))
    out["sensitivities"] = column_deviation([r["sensitivities"] for r in rows], reference_sens)
    out["sensitivity_rows"] = len(rows)
    out["flux_unit"] = quantity(result, flux_names[0]).get("unit")
    out["state_unit"] = quantity(result, "L").get("unit")
    out["mantra"] = {"times": quantity(result, "L")["times"], "prediction": endpoint["values"],
                     "states": {s: quantity(result, s)["values"] for s in STATES},
                     "fluxes": {n: quantity(result, n)["values"] for n in flux_names}}
    out["reference"] = {"prediction": ref_pred}
    return out


def check_root(p, open_network, traj, sens, eid, names):
    certificate = next(c for c in traj["equilibria"] if c["experiment"] == eid)
    amounts = np.array([next(s["amount"] for s in certificate["states"] if s["state"] == name) for name in STATES])
    if open_network:
        y, value, gradient = root_sensitivity(p, names, complex_conc)
    else:
        y = equilibrium(p, False).real
        value, gradient = complex_step(p, names, lambda q: equilibrium(q, False)[2] / q["V"])
    rows = sensitivity_rows(sens, eid)
    at_start = next(r for r in rows if r["time"] == 0.0)
    return {
        "experiment": eid,
        "root": deviation(amounts, y),
        "root_value": float(value),
        "prediction": deviation([at_start["value"]], [value]),
        "root_sensitivities": column_deviation([at_start["sensitivities"]], [gradient]),
        "certificate_residual": certificate.get("residual"),
        "certificate_passed": certificate.get("passed"),
        "class": (certificate.get("root") or {}).get("class"),
    }


def run_study(root_dir, mantra):
    binding = json.loads((root_dir / BINDING).read_text())
    network = network_package(root_dir)
    times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0]
    closed_names = ["KON", "KOFF", "V", "L0", "R0"]
    open_names = closed_names + ["KIN", "KEL", "KSYN", "KDEG", "KINT"]
    report_cases = []
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        # 1 and 4: the closed binding, from its declared state and at its Newton root.
        p = parameters_of(binding)
        proto = protocol([experiment("closed", times),
                          experiment("closed_root", [0.0, 1.0], NEWTON)])
        traj, sens = mantra_case(mantra, work, "binding", binding, proto, closed_names, grid=60)
        conservation = check_trajectory(p, False, traj, sens, "closed", times, closed_names, conserved=True)
        conserved_root = check_root(p, False, traj, sens, "closed_root", closed_names)
        approach = next(e for e in traj["experiments"] if e["id"] == "closed")["endpoints"][0]
        report_cases.append({"case": "conservation", **conservation})
        report_cases.append({"case": "conserved equilibrium", **conserved_root})
        # 2 and 3: the open network, from its declared state and at its Newton root.
        q = parameters_of(network)
        proto = protocol([experiment("open", times), experiment("open_root", [0.0, 1.0], NEWTON)])
        traj, sens = mantra_case(mantra, work, "network", network, proto, open_names, grid=60)
        report_cases.append({"case": "network fluxes", **check_trajectory(q, True, traj, sens, "open", times, open_names)})
        report_cases.append({"case": "positive equilibrium", **check_root(q, True, traj, sens, "open_root", open_names)})
        # 5: a wash at 2 h sets the free ligand to zero.
        wash_times = [0.5, 1.0, 1.5, 2.5, 3.0, 4.0, 8.0]
        proto = protocol([experiment("washed", wash_times, interventions=[
            {"time": 2.0, "order": 1, "action": {"kind": "reset", "assignment": "wash"}}])])
        traj, sens = mantra_case(mantra, work, "wash", wash_package(root_dir), proto, closed_names)
        report_cases.append({"case": "reset", **check_trajectory(p, False, traj, sens, "washed", wash_times, closed_names,
                                                                    jumps=[(2.0, "set_L", 0.0)])})
        # 6: three doses of ligand, 8 h apart.
        dose_times = [1.0, 4.0, 8.5, 12.0, 16.5, 20.0, 24.0]
        doses = [{"time": t, "order": 0, "action": {"kind": "dose", "administration": "iv", "amount": 2.0}}
                 for t in (0.0, 8.0, 16.0)]
        proto = protocol([experiment("dosed", dose_times, interventions=doses)])
        traj, sens = mantra_case(mantra, work, "doses", binding, proto, closed_names)
        report_cases.append({"case": "repeated doses", **check_trajectory(
            p, False, traj, sens, "dosed", dose_times, closed_names,
            jumps=[(t, "add_L", 2.0) for t in (0.0, 8.0, 16.0)])})
        # The approach to the closed binding's root: integrate runs of increasing length.
        durations = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
        proto = protocol([experiment(f"integrate_{d:g}", [0.0], {
            "policy": "equilibrated", "method": "integrate", "duration": d,
            "residual_tolerance": 1e-13, "absolute_floor": 1e-12}) for d in durations])
        case = work / "approach"
        case.mkdir()
        (case / "protocol.json").write_bytes(json.dumps(proto).encode())
        run([mantra, "qsp", "simulate", str(root_dir / BINDING), str(case / "protocol.json"), *FLAGS,
             "--output", str(case / "trajectories.json")], "the integrate runs")
        integrated = json.loads((case / "trajectories.json").read_text())
    runs = []
    for d in durations:
        certificate = next(c for c in integrated["equilibria"] if c["experiment"] == f"integrate_{d:g}")
        value = next(e for e in integrated["experiments"] if e["id"] == f"integrate_{d:g}")["endpoints"][0]["values"][0]
        runs.append({"duration": d, "residual": certificate.get("residual"), "passed": certificate.get("passed"),
                     "complex": value})
    report = {
        "schema": "mantra.validation.qsp-dynamics/v1",
        "issue": 329,
        "flags": FLAGS,
        "tolerances": TOLERANCES,
        "reference": "NumPy right-hand sides, scipy DOP853 at rtol 1e-13 and atol 1e-16, complex-step derivatives "
                     "(h = 1e-30), scipy root with Newton polish, implicit-function sensitivities",
        "cases": report_cases,
        "approach": {"times": approach["times"], "values": approach["values"],
                     "root": conserved_root["root_value"], "integrate": runs,
                     "newton_residual": conserved_root["certificate_residual"],
                     "tolerance": NEWTON["residual_tolerance"]},
    }
    report["holds"] = verdicts(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(root_dir, report)
    if not all(report["holds"].values()):
        print(f"checks that do not hold: {[k for k, v in report['holds'].items() if not v]}", file=sys.stderr)


CHECKS = [("prediction", "values"), ("states", "values"), ("fluxes", "values"),
          ("sensitivities", "sensitivities"), ("conservation", "conservation"), ("root", "roots"),
          ("root_sensitivities", "root_sensitivities")]


def verdicts(report):
    t = report["tolerances"]
    out = {}
    for case in report["cases"]:
        for field, tolerance in CHECKS:
            if field in case:
                out[f"{case['case']}: {field}"] = case[field] <= t[tolerance]
        if "certificate_passed" in case:
            out[f"{case['case']}: certificate"] = bool(case["certificate_passed"])
    return out


# ---- figures and README ------------------------------------------------------------------------


def figures(root_dir, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    assets = root_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)
    cases = {c["case"]: c for c in report["cases"]}

    conservation = cases["conservation"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    t = conservation["mantra"]["times"]
    for colour, s in zip(style.SERIES, STATES):
        left.plot(t, conservation["mantra"]["states"][s], "o-", color=colour, label=s, ms=3)
    left.set_xlabel("time (h)")
    left.set_ylabel(f"amount ({conservation['state_unit']})")
    left.set_title("L + R <-> C, closed")
    left.legend(fontsize=8)
    st = conservation["mantra"]["states"]
    p_total_l = np.array(st["L"]) + np.array(st["C"])
    p_total_r = np.array(st["R"]) + np.array(st["C"])
    right.plot(t, np.abs(p_total_l - p_total_l[0]) / p_total_l[0] + 1e-18, "o-", color=style.TEAL, label="L + C", ms=4)
    right.plot(t, np.abs(p_total_r - p_total_r[0]) / p_total_r[0] + 1e-18, "s-", color=style.ORANGE, label="R + C", ms=4)
    right.axhline(report["tolerances"]["conservation"], color=style.TEXT_MUTED, ls="--", lw=1,
                  label="tolerance")
    right.set_yscale("log")
    right.set_xlabel("time (h)")
    right.set_ylabel("relative drift from the first output (+1e-18)")
    right.set_title("Conserved totals")
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "conservation.svg")
    plt.close(fig)

    network = cases["network fluxes"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = style.SERIES + [style.TEXT_LIGHT]
    for colour, (name, values) in zip(palette, network["mantra"]["fluxes"].items()):
        ax.plot(network["mantra"]["times"], values, "-", color=colour, label=name)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("time (h; linear to 1 h, logarithmic after)")
    ax.set_ylabel(f"flux ({network['flux_unit']})")
    ax.set_title(f"Open receptor network: every reaction's flux (largest deviation {network['fluxes']:.1e})")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(assets / "fluxes.svg")
    plt.close(fig)

    approach = report["approach"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(approach["times"], approach["values"], color=style.TEAL, label="from the declared state")
    left.axhline(approach["root"], color=style.ORANGE, ls="--", label="Newton root")
    left.plot([r["duration"] for r in approach["integrate"]], [r["complex"] for r in approach["integrate"]], "o",
              color=style.PURPLE, label="end of an integrate run", ms=5)
    left.set_xscale("symlog", linthresh=1.0)
    left.set_xlabel("time or run length (h)")
    left.set_ylabel("COMPLEX (nmol/L)")
    left.set_title("Approach to the binding root")
    left.legend(fontsize=8)
    durations = [r["duration"] for r in approach["integrate"]]
    residuals = [r["residual"] for r in approach["integrate"]]
    right.plot(durations, residuals, "-", color=style.PURPLE)
    passed = [r["passed"] for r in approach["integrate"]]
    right.plot([d for d, ok in zip(durations, passed) if ok], [r for r, ok in zip(residuals, passed) if ok], "o",
               color=style.PURPLE, label="integrate run: passes")
    right.plot([d for d, ok in zip(durations, passed) if not ok], [r for r, ok in zip(residuals, passed) if not ok],
               "o", mfc="none", color=style.PURPLE, label="integrate run: fails")
    right.axhline(approach["tolerance"], color=style.TEXT_MUTED, ls="--", lw=1, label="residual tolerance")
    right.text(0.03, 0.05, f"Newton root: residual {approach['newton_residual']:.1e}", transform=right.transAxes,
               color=style.ORANGE, fontsize=9)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("integrate run length (h)")
    right.set_ylabel("largest scaled rate")
    right.set_title("Residual at the state start")
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "equilibrium.svg")
    plt.close(fig)


def block(report):
    t = report["tolerances"]
    rows = []
    for case in report["cases"]:
        for field, tolerance in CHECKS:
            if field in case:
                rows.append([case["case"], field.replace("_", " "), f"{case[field]:.1e}", f"{t[tolerance]:.0e}",
                             "yes" if case[field] <= t[tolerance] else "no"])
        if "certificate_passed" in case:
            rows.append([case["case"], f"certificate ({case['class']})",
                         f"{case['certificate_residual']:.1e}", "its own test",
                         "yes" if case["certificate_passed"] else "no"])
    lines = [
        f"Recorded at {describe(report)}, MANTRA under `{' '.join(report['flags'])}`; the reference: "
        f"{report['reference']}.",
        "",
        table(["case", "quantity", "largest relative deviation", "tolerance", "holds"],
              ["---", "---", "---:", "---:", "---"], rows),
        "",
        "![Conserved totals](assets/conservation.svg)",
        "",
        "![Every reaction's flux](assets/fluxes.svg)",
        "",
        "![The approach to the root](assets/equilibrium.svg)",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "qsp-dynamics:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand qsp-dynamics`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    rendered = replace_block(text, "qsp-dynamics", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra", help="the binary to run")
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    if not args.check:
        run_study(root_dir, str((root_dir / args.mantra).resolve()))
    render(root_dir, args.check)


if __name__ == "__main__":
    main()
