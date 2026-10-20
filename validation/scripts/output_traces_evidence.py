#!/usr/bin/env python3
"""Evidence for declarative output traces (issue #100).

`python3 validation/scripts/output_traces_evidence.py .` authors the requests, runs each through the
real `mantra outputs` CLI, compares every value with an independent numpy closed form (Bateman and
Erlang-stage solutions, written here, sharing nothing with the engine), then regenerates the
figures and `validation/output_traces/README.md` so the tables cannot drift from the numbers.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation/output_traces"
MANTRA = ROOT / "target/release/mantra"
SCHEMA = "mantra.output-trace-request/v1alpha1"

CL, V, KA, D = 4.0, 20.0, 1.2, 100.0
KTR, NT = 1.5, 3


def bateman_gut(t):
    return D * np.exp(-KA * t)


def bateman_conc(t):
    k = CL / V
    return D * KA / (V * (KA - k)) * (np.exp(-k * t) - np.exp(-KA * t))


def erlang_stages(t, dose_times):
    stages = np.zeros(NT)
    for td in dose_times:
        if td > t:
            continue
        x = KTR * (t - td)
        term = np.exp(-x)
        for j in range(NT):
            stages[j] += D * term
            term *= x / (j + 1)
    return stages


IOV_CL, IOV_V = 4.3, 44.0
IOV_ETA_V = 0.1
IOV_KAPPA = [0.3, -0.2, 0.05]
IOV_DOSES = [0.0, 12.0, 24.0]


def iov_amount(t):
    """Piecewise-constant clearance per dose-opened occasion, state carried across boundaries."""
    v = IOV_V * np.exp(IOV_ETA_V)
    amount, clock, k = 0.0, 0.0, IOV_CL * np.exp(IOV_KAPPA[0]) / v
    for g, td in enumerate(IOV_DOSES):
        if td > t:
            break
        amount = amount * np.exp(-k * (td - clock)) + D
        clock, k = td, IOV_CL * np.exp(IOV_KAPPA[g]) / v
    return amount * np.exp(-k * (t - clock)), v


def write_iov_events():
    records = []
    for row, (time, kind) in enumerate(
        [(0.0, "dose"), (6.0, "observation"), (12.0, "dose"), (18.0, "observation"), (24.0, "dose"), (30.0, "observation")]
    ):
        record = {"subject": "iov-1", "time": time, "order": 0, "source_row": row, "kind": kind}
        if kind == "dose":
            record.update({"administration": "iv", "amount": D})
        else:
            record["value"] = 1.0
        records.append(record)
    doc = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    path = OUT / "fixtures/iov.events.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(doc, indent=2) + "\n").encode())
    return path.relative_to(ROOT).as_posix()


# ---------------------------------------------------------------- new kernels under occasion draws
K_ETA, K_KAPPA, K_DOSES, K_DOSE = 0.1, [0.3, -0.4, 0.2], [0.0, 12.0, 24.0], 400.0


def rk4(rhs, x, t0, t1, h=0.002):
    """Classical RK4 with a fixed fine step: the independent integrator behind the closed forms."""
    n = max(1, int(np.ceil((t1 - t0) / h)))
    h = (t1 - t0) / n
    x = np.array(x, dtype=float)
    for _ in range(n):
        k1 = rhs(x)
        k2 = rhs(x + h / 2 * k1)
        k3 = rhs(x + h / 2 * k2)
        k4 = rhs(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def kernel_rhs(kind, mult):
    if kind == "michaelis_menten":
        vmax, km = 40.0 * mult, 80.0
        return lambda s: np.array([-vmax * s[0] / (km + s[0])])
    if kind == "mammillary":
        cl, v, q, v2 = 1.0 * mult, 10.0, 2.0, 5.0
        return lambda s: np.array(
            [-(cl / v + q / v) * s[0] + q / v2 * s[1], q / v * s[0] - q / v2 * s[1]]
        )
    if kind == "matrix_exponential":
        k10, k12, k21 = 4.0 * mult / 20.0, 8.0 / 20.0, 8.0 / 40.0
        return lambda s: np.array([-(k10 + k12) * s[0] + k21 * s[1], k12 * s[0] - k21 * s[1]])
    raise ValueError(kind)


def occasion_central(kind, t):
    """Central amount at `t`, state carried across the boundaries at 0, 12 and 24."""
    width = 1 if kind == "michaelis_menten" else 2
    x, clock = np.zeros(width), 0.0
    for g, td in enumerate(K_DOSES):
        if td > t:
            break
        if g > 0:
            x = rk4(kernel_rhs(kind, np.exp(K_ETA + K_KAPPA[g - 1])), x, clock, td)
        clock = td
        x[0] += K_DOSE
    g = sum(1 for td in K_DOSES if td <= t) - 1
    return rk4(kernel_rhs(kind, np.exp(K_ETA + K_KAPPA[g])), x, clock, t)[0]


def zero_order_central(t):
    rate = lambda g: 20.0 * np.exp(K_ETA + K_KAPPA[g])
    a, clock, g = 0.0, 0.0, 0
    for i, td in enumerate(K_DOSES):
        if td > t:
            break
        a = max(a - rate(g) * (td - clock), 0.0) + K_DOSE
        clock, g = td, i
    return max(a - rate(g) * (t - clock), 0.0)


def write_kernel_model(name, fixture, individual, base, eta, kappa):
    package = json.loads((ROOT / "fixtures" / f"{fixture}.model.json").read_text())
    sm = package["scientific_model"]
    sm["random_effects"].append(
        {
            "id": "IOV",
            "effects": [kappa],
            "covariance": [[0.04]],
            "level": {
                "occasion": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion",
                }
            },
        }
    )
    for p in sm["individual_parameters"]:
        if p["id"] == individual:
            p["expression"] = {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": base},
                    {
                        "op": "exp",
                        "arg": {
                            "op": "add",
                            "args": [
                                {"op": "random_effect", "id": eta},
                                {"op": "random_effect", "id": kappa},
                            ],
                        },
                    },
                ],
            }
    path = OUT / "fixtures" / f"{name}.model.json"
    path.write_bytes((json.dumps(package, indent=2) + "\n").encode())
    return path.relative_to(ROOT).as_posix()


def write_kernel_events():
    records = []
    for row, (time, kind) in enumerate(
        [(0.0, "dose"), (6.0, "observation"), (12.0, "dose"), (18.0, "observation"), (24.0, "dose"), (30.0, "observation")]
    ):
        record = {"subject": "k-1", "time": time, "order": 0, "source_row": row, "kind": kind}
        if kind == "dose":
            record.update({"administration": "iv", "amount": K_DOSE})
        else:
            record["value"] = 1.0
        records.append(record)
    doc = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    path = OUT / "fixtures/kernels.events.json"
    path.write_bytes((json.dumps(doc, indent=2) + "\n").encode())
    return path.relative_to(ROOT).as_posix()


KERNEL_CASES = [
    # name, fixture, individual parameter, base, eta, kappa, state id, closed form
    ("michaelis_menten", "one_compartment_michaelis_menten_multi_dose", "Vmax_i", "VMAX", "ETA_VMAX", "KAPPA_VMAX", "central"),
    ("mammillary", "mammillary_two_compartment", "CL_i", "CL", "ETA_CL", "KAPPA_CL", "central"),
    ("matrix_exponential", "two_compartment_matrix_exponential", "CL_i", "CL", "ETA_CL", "KAPPA_CL", "Central"),
    ("zero_order", "one_compartment_zero_order_elimination_multi_dose", "K0_i", "K0", "ETA_K0", "KAPPA_K0", "central"),
]


def kernel_cases(events):
    """Each new kernel under three occasion draws against an independent integrator."""
    times = [round(x, 3) for x in np.linspace(0.5, 38.0, 46) if min(abs(x - td) for td in K_DOSES) > 1e-6]
    results = {}
    for name, fixture, individual, base, eta, kappa, state in KERNEL_CASES:
        model = write_kernel_model(f"{name}_occasion", fixture, individual, base, eta, kappa)
        values_ = [{"level": "subject", "effect": eta, "value": K_ETA}] + [
            {"level": "occasion", "effect": kappa, "value": k, "index": g} for g, k in enumerate(K_KAPPA)
        ]
        report = run(
            model,
            events,
            {
                "schema_version": SCHEMA,
                "context": {"kind": "explicit_latents", "subjects": [{"subject": "k-1", "values": values_}]},
                "schedule": {"kind": "times", "values": times, "event_side": "after"},
                "row_quantities": [{"id": "amount", "source": {"kind": "state", "compartment": state}}],
            },
            f"{name}_occasion",
        )
        rows = report["rows"]
        got = np.array([values(r)["amount"] for r in rows])
        want = np.array(
            [zero_order_central(r["time"]) if name == "zero_order" else occasion_central(name, r["time"]) for r in rows]
        )
        err = float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))))
        results[name] = (np.array([r["time"] for r in rows]), got, want, err)
    return results


# ---------------------------------------------------------------- derived sources
SIG_ADD, SIG_PROP = 0.05, 0.1


def bateman_auc(t):
    k = CL / V
    return D * KA / (V * (KA - k)) * ((1.0 - np.exp(-k * t)) / k - (1.0 - np.exp(-KA * t)) / KA)


def derived_sources(grid):
    """Opt-in derived values of the oral model against textbook closed forms."""
    flow = lambda kind, **kw: {"kind": "component_flow", "flow": {"flow": kind, **kw}}
    report = run(
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        {
            "schema_version": SCHEMA,
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": grid, "event_side": "after"},
            "row_quantities": [
                {"id": "elimination", "source": flow("elimination", **{"from": "central"})},
                {"id": "absorption", "source": flow("transfer", **{"from": "depot", "to": "central"})},
                {"id": "net_central", "source": flow("net_internal_rate", compartment="central")},
                {"id": "central", "source": {"kind": "state", "compartment": "central"}},
                {"id": "auc", "source": {"kind": "cumulative_integral", "endpoint": "DV"}},
                {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
                {"id": "sd", "source": {"kind": "residual_scale", "endpoint": "DV", "form": "standard_deviation"}},
                {"id": "omega_cl", "source": {"kind": "covariance_cell", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "sd"}},
                {"id": "corr", "source": {"kind": "covariance_cell", "block": "IIV", "row": "ETA_CL", "col": "ETA_V", "form": "sd"}},
            ],
        },
        "oral_derived",
    )
    rows = [r for r in report["rows"] if r["subject"] == report["rows"][0]["subject"]]
    t = np.array([r["time"] for r in rows])
    got = {k: np.array([values(r)[k] for r in rows]) for k in ("elimination", "absorption", "net_central", "auc", "sd")}
    k = CL / V
    conc = bateman_conc(t)
    want = {
        "elimination": k * conc * V,
        "absorption": KA * D * np.exp(-KA * t),
        "net_central": KA * D * np.exp(-KA * t) - k * conc * V,
        "auc": bateman_auc(t),
        "sd": np.sqrt(SIG_ADD**2 + (SIG_PROP * conc) ** 2),
    }
    err = {n: float(np.max(np.abs(got[n] - want[n]) / np.maximum(1e-3, np.abs(want[n])))) for n in got}
    cells = values(rows[0])
    # Omega = [[0.09, 0.01], [0.01, 0.09]] in (CL, V): sd form is sqrt(variance) and correlation.
    cell_err = max(abs(cells["omega_cl"] - 0.3), abs(cells["corr"] - 0.01 / 0.09))
    # The net internal rate is d(central)/dt: a central difference of the state read, which shares
    # nothing with the flow definitions.
    h = 1e-4
    fd_rows = run(
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        {
            "schema_version": SCHEMA,
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": [1.37 - h, 1.37 + h], "event_side": "after"},
            "row_quantities": [{"id": "central", "source": {"kind": "state", "compartment": "central"}}],
        },
        "oral_fd",
    )["rows"][:2]
    fd = (values(fd_rows[1])["central"] - values(fd_rows[0])["central"]) / (2 * h)
    flow_at = KA * D * np.exp(-KA * 1.37) - k * bateman_conc(1.37) * V
    fd_err = abs(fd - flow_at) / abs(flow_at)
    return t, got, want, err, cell_err, fd_err


# ---------------------------------------------------------------- fit-time trace
def fit_time_trace():
    """`mantra fit --output-trace-request` into a hash-verified bundle, read back."""
    model = "validation/basic/fixtures/simple_initial.model.json"
    events = "validation/basic/fixtures/simple_population.events.json"
    request = {
        "schema_version": SCHEMA,
        "context": {"kind": "conditional_modes", "source": "population_evaluation"},
        "schedule": {"kind": "times", "values": [2.0], "event_side": "after"},
        "row_quantities": [
            {"id": "cl", "source": {"kind": "population_parameter", "parameter": "CL"}},
            {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
        ],
        "subject_quantities": [{"id": "laplace_nll", "source": {"kind": "laplace_nll"}}],
        "run_quantities": [{"id": "objective", "source": {"kind": "population_objective"}}],
    }
    path = OUT / "fixtures/fit_time.output-trace-request.json"
    path.write_bytes((json.dumps(request, indent=2) + "\n").encode())
    bundle = ROOT / "target/output-trace-fit-bundle"
    subprocess.run(
        [str(MANTRA), "fit", str(ROOT / model), str(ROOT / events), "--max-iterations", "30",
         "--no-uncertainty", "--output-trace-request", str(path), "--bundle", str(bundle), "--overwrite"],
        check=True, stdout=subprocess.DEVNULL,
    )
    verified = subprocess.run([str(MANTRA), "verify-bundle", str(bundle)], capture_output=True, text=True)
    manifest = json.loads((bundle / "run-bundle-manifest.json").read_text()) if (bundle / "run-bundle-manifest.json").exists() else {}
    estimates = json.loads((bundle / "estimates.json").read_text())
    trace = json.loads((bundle / "output-traces.json").read_text())
    source = json.loads((ROOT / model).read_text())["scientific_model"]
    initial_cl = next(p["value"] for p in source["parameters"] if p["id"] == "CL")
    fitted_cl = next(p["value"] for p in estimates["model"]["parameters"] if p["id"] == "CL")
    subjects = {s["subject"]: s for s in estimates["population_evaluation"]["subjects"]}
    rows = []
    for row in trace["rows"][:4]:
        v = values(row)
        ev = subjects[row["subject"]]
        rows.append((row["subject"], v["cl"], v["eta_cl"], ev["eta"][0], v["conc"]))
    trace_subject = {sv["subject"]: {q["id"]: q["value"] for q in sv["values"]} for sv in trace["subject_values"]}
    nll_err = max(abs(trace_subject[k]["laplace_nll"] - subjects[k]["laplace_nll"]) for k in subjects)
    objective = {q["id"]: q["value"] for q in trace["run_values"]}["objective"]
    return {
        "verified": verified.returncode == 0,
        "initial_cl": initial_cl,
        "fitted_cl": fitted_cl,
        "trace_cl": values(trace["rows"][0])["cl"],
        "rows": rows,
        "nll_err": nll_err,
        "objective": objective,
        "fit_objective": estimates["objective"],
        "request_hash": trace["request_hash"],
        "model_hash": trace["model_hash"],
        "converged": estimates["converged"],
        "artifacts": sorted(p.name for p in bundle.iterdir()),
    }


# ---------------------------------------------------------------- transit carry-over
T_DOSES, T_ETA, T_KAPPA, T_DOSE = [0.0, 1.5, 3.0], 0.1, [0.3, -0.4, 0.2], 100.0
T_KTR, T_CL, T_V = 1.5, 4.0, 1.0


def transit_chain(t):
    """Stage amounts and central at `t`: RK4 on the explicit chain, ktr switched at each dose."""
    x, clock = np.zeros(4), 0.0
    for g, td in enumerate(T_DOSES):
        if td > t:
            break
        if g > 0:
            x = rk4(chain_rhs(T_KTR * np.exp(T_ETA + T_KAPPA[g - 1])), x, clock, td, 0.001)
        clock = td
        x[0] += T_DOSE
    g = sum(1 for td in T_DOSES if td <= t) - 1
    return rk4(chain_rhs(T_KTR * np.exp(T_ETA + T_KAPPA[g])), x, clock, t, 0.001)


def chain_rhs(ktr):
    return lambda s: np.array([-ktr * s[0], ktr * (s[0] - s[1]), ktr * (s[1] - s[2]), ktr * s[2] - T_CL / T_V * s[3]])


def transit_carry_over():
    """Transit absorption under three occasion draws, doses still in flight at each boundary."""
    package = json.loads((ROOT / "fixtures/one_compartment_transit_fixed_n.model.json").read_text())
    sm = package["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] == "V":
            p["value"] = T_V
    sm["random_effects"] = [
        {"id": "IIV", "effects": ["ETA_KTR"], "covariance": [[0.09]]},
        {
            "id": "IOV",
            "effects": ["KAPPA_KTR"],
            "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}},
        },
    ]
    for p in sm["individual_parameters"]:
        if p["id"] == "KTR_i":
            p["expression"] = {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "KTR"},
                    {"op": "exp", "arg": {"op": "add", "args": [{"op": "random_effect", "id": "ETA_KTR"}, {"op": "random_effect", "id": "KAPPA_KTR"}]}},
                ],
            }
        elif p["id"] in ("CL_i", "V_i"):
            p["expression"] = {"op": "fixed", "id": p["id"][:-2]}
    model = OUT / "fixtures/transit_occasion.model.json"
    model.write_bytes((json.dumps(package, indent=2) + "\n").encode())
    records = []
    for row, (time, kind) in enumerate([(0.0, "dose"), (0.7, "observation"), (1.5, "dose"), (2.2, "observation"), (3.0, "dose"), (5.0, "observation")]):
        record = {"subject": "t-1", "time": time, "order": 0, "source_row": row, "kind": kind}
        if kind == "dose":
            record.update({"administration": "iv", "amount": T_DOSE})
        else:
            record["value"] = 1.0
        records.append(record)
    events = OUT / "fixtures/transit.events.json"
    events.write_bytes((json.dumps({"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}, indent=2) + "\n").encode())
    times = [round(x, 3) for x in np.linspace(0.2, 9.0, 40) if min(abs(x - td) for td in T_DOSES) > 1e-6]
    latents = [{"level": "subject", "effect": "ETA_KTR", "value": T_ETA}] + [
        {"level": "occasion", "effect": "KAPPA_KTR", "value": k, "index": g} for g, k in enumerate(T_KAPPA)
    ]
    ids = ["transit_1", "transit_2", "transit_3", "central"]
    report = run(
        model.relative_to(ROOT).as_posix(),
        events.relative_to(ROOT).as_posix(),
        {
            "schema_version": SCHEMA,
            "context": {"kind": "explicit_latents", "subjects": [{"subject": "t-1", "values": latents}]},
            "schedule": {"kind": "times", "values": times, "event_side": "after"},
            "row_quantities": [{"id": name, "source": {"kind": "state", "compartment": name}} for name in ids],
        },
        "transit_occasion",
    )
    rows = report["rows"]
    t = np.array([r["time"] for r in rows])
    got = np.array([[values(r)[name] for name in ids] for r in rows])
    want = np.array([transit_chain(x) for x in t])
    err = float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))))
    return t, got, want, err


def run(model, events, request, name):
    path = OUT / "fixtures" / f"{name}.output-trace-request.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(request, indent=2) + "\n").encode())
    report = OUT / "reports" / f"{name}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(MANTRA), "outputs", str(ROOT / model), str(ROOT / events), str(path), "--output", str(report)],
        check=True,
    )
    return json.loads(report.read_text())


def values(row):
    return {v["id"]: v["value"] for v in row["values"]}


def main():
    grid = [round(x, 4) for x in np.linspace(0.1, 24.0, 48)]
    oral = run(
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        {
            "schema_version": SCHEMA,
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": grid, "event_side": "after"},
            "row_quantities": [
                {"id": "gut", "source": {"kind": "state", "compartment": "depot"}},
                {"id": "central", "source": {"kind": "state", "compartment": "central"}},
                {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            ],
        },
        "oral_typical",
    )
    rows = [r for r in oral["rows"] if r["subject"] == oral["rows"][0]["subject"]]
    t = np.array([r["time"] for r in rows])
    got = {k: np.array([values(r)[k] for r in rows]) for k in ("gut", "central", "conc")}
    want = {"gut": bateman_gut(t), "central": bateman_conc(t) * V, "conc": bateman_conc(t)}
    oral_err = {k: float(np.max(np.abs(got[k] - want[k]) / np.maximum(1.0, np.abs(want[k])))) for k in got}

    dose_times = [12.0 * k for k in range(10)]
    times = [0.7, 2.0, 5.0, 11.9, 12.1, 13.0, 20.0, 30.5]
    transit = run(
        "fixtures/one_compartment_transit_fixed_n.model.json",
        "fixtures/transit_multi_dose.events.json",
        {
            "schema_version": SCHEMA,
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": times, "event_side": "after"},
            "row_quantities": [
                {"id": f"s{j}", "source": {"kind": "state", "compartment": f"transit_{j}"}}
                for j in range(1, NT + 1)
            ]
            + [{"id": "unabsorbed", "source": {"kind": "state", "compartment": "unabsorbed"}}],
        },
        "transit_stages",
    )
    trows = [r for r in transit["rows"] if r["subject"] == transit["rows"][0]["subject"]]
    tab = []
    worst = 0.0
    for r in trows:
        w = erlang_stages(r["time"], dose_times)
        g = values(r)
        err = max(abs(g[f"s{j + 1}"] - w[j]) / max(1.0, abs(w[j])) for j in range(NT))
        err = max(err, abs(g["unabsorbed"] - w.sum()) / max(1.0, w.sum()))
        worst = max(worst, err)
        tab.append((r["time"], [g[f"s{j + 1}"] for j in range(NT)], g["unabsorbed"], float(w.sum()), err))

    iov_events = write_iov_events()
    iov_times = [round(x, 3) for x in np.linspace(0.5, 35.0, 40)]
    latents = [{"level": "subject", "effect": "ETA_V", "value": IOV_ETA_V}] + [
        {"level": "occasion", "effect": "KAPPA_CL", "value": k, "index": g} for g, k in enumerate(IOV_KAPPA)
    ]
    iov = run(
        "validation/iov_lumped_eta/fixtures/initial_occasion.model.json",
        iov_events,
        {
            "schema_version": SCHEMA,
            "context": {"kind": "explicit_latents", "subjects": [{"subject": "iov-1", "values": latents}]},
            "schedule": {"kind": "times", "values": iov_times, "event_side": "after"},
            "row_quantities": [
                {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
                {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
                {"id": "kappa", "source": {"kind": "random_effect", "effect": "KAPPA_CL", "level": "occasion"}},
            ],
        },
        "iov_occasion",
    )
    lumped_latents = [{"level": "subject", "effect": "ETA_V", "value": IOV_ETA_V}] + [
        {"level": "subject", "effect": f"ETA_CL_OCC{g + 1}", "value": k} for g, k in enumerate(IOV_KAPPA)
    ]
    lumped = run(
        "validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json",
        iov_events,
        {
            "schema_version": SCHEMA,
            "context": {"kind": "explicit_latents", "subjects": [{"subject": "iov-1", "values": lumped_latents}]},
            "schedule": {"kind": "times", "values": iov_times, "event_side": "after"},
            "row_quantities": [{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
        },
        "iov_lumped",
    )
    iov_err, lumped_err, iov_table = 0.0, 0.0, []
    for r, rl in zip(iov["rows"], lumped["rows"]):
        amount, v = iov_amount(r["time"])
        closed = amount / v
        g = values(r)
        iov_err = max(iov_err, abs(g["conc"] - closed) / max(1.0, closed))
        lumped_err = max(lumped_err, abs(values(rl)["conc"] - closed) / max(1.0, closed))
        iov_table.append((r["time"], r["occasion_group"], g["kappa"], g["cl"], g["conc"], closed))

    kernel_events = write_kernel_events()
    kernels = kernel_cases(kernel_events)
    transit_t, transit_got, transit_want, transit_err = transit_carry_over()
    d_t, d_got, d_want, d_err, cell_err, fd_err = derived_sources(grid)
    fit = fit_time_trace()

    assert max(oral_err.values()) < 1e-8, oral_err
    assert worst < 1e-8, worst
    assert iov_err < 1e-8 and lumped_err < 1e-8, (iov_err, lumped_err)
    # MM and the two-compartment kernels are compared against fixed-step RK4 (h = 0.002), the
    # zero-order kernel against an exact piecewise closed form.
    for name, (_, _, _, err) in kernels.items():
        assert err < (1e-12 if name == "zero_order" else 1e-7), (name, err)
    assert transit_err < 1e-7, transit_err
    assert max(d_err.values()) < 1e-6, d_err
    assert cell_err < 1e-12 and fd_err < 1e-6, (cell_err, fd_err)
    assert fit["verified"] and fit["converged"], fit
    assert abs(fit["trace_cl"] - fit["fitted_cl"]) == 0.0 and fit["trace_cl"] != fit["initial_cl"], fit
    assert max(abs(r[2] - r[3]) for r in fit["rows"]) == 0.0, fit["rows"]
    assert fit["nll_err"] == 0.0 and fit["objective"] == fit["fit_objective"], fit

    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(t, got["gut"], "o", ms=4, label="depot (MANTRA)")
    axes[0].plot(t, want["gut"], "-", lw=1, label="depot (closed form)")
    axes[0].plot(t, got["central"], "o", ms=4, label="central (MANTRA)")
    axes[0].plot(t, want["central"], "-", lw=1, label="central (closed form)")
    axes[0].set(xlabel="time (h)", ylabel="amount (mg)", title="Between-event reads, oral 1-cmt")
    axes[0].legend(fontsize=7)
    axes[0].grid(True)
    dense = np.linspace(0.0, 36.0, 400)
    for j in range(NT):
        axes[1].plot(dense, [erlang_stages(x, dose_times)[j] for x in dense], lw=1, label=f"stage {j + 1}")
    for r in trows:
        for j in range(NT):
            axes[1].plot(r["time"], values(r)[f"s{j + 1}"], "o", ms=4, color="white")
    axes[1].set(xlabel="time (h)", ylabel="amount (mg)", title="Transit stage amounts (dots: MANTRA)")
    axes[1].legend(fontsize=7)
    axes[1].grid(True)
    dense = np.linspace(0.0, 35.0, 400)
    axes[2].plot(dense, [iov_amount(x)[0] / iov_amount(x)[1] for x in dense], lw=1, label="closed form")
    axes[2].plot([r["time"] for r in iov["rows"]], [values(r)["conc"] for r in iov["rows"]], "o", ms=4, label="occasion kappa (MANTRA)")
    axes[2].plot([r["time"] for r in lumped["rows"]], [values(r)["conc"] for r in lumped["rows"]], "x", ms=4, label="iov_lumped (MANTRA)")
    for td in IOV_DOSES:
        axes[2].axvline(td, color="0.6", lw=0.6)
    axes[2].set(xlabel="time (h)", ylabel="concentration (mg/L)", title="Occasion draws (dose-opened groups)")
    axes[2].legend(fontsize=7)
    axes[2].grid(True)
    fig.tight_layout()
    (OUT / "assets").mkdir(exist_ok=True)
    fig.savefig(OUT / "assets/output_trace_reads.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5))
    for ax, (name, (kt, kg, kw, _)) in zip(axes[0], kernels.items()):
        fine = np.linspace(0.3, 38.0, 300)
        fine_closed = [zero_order_central(x) if name == "zero_order" else occasion_central(name, x) for x in fine]
        ax.plot(fine, fine_closed, lw=1, label="independent integrator")
        ax.plot(kt, kg, "o", ms=3, label="MANTRA")
        for td in K_DOSES:
            ax.axvline(td, color="0.6", lw=0.6)
        ax.set(xlabel="time (h)", ylabel="central amount (mg)", title=f"{name}, 3 occasion draws")
        ax.legend(fontsize=7)
        ax.grid(True)
    axes[1][0].plot(d_t, d_want["elimination"], "-", lw=1, label="elimination (closed form)")
    axes[1][0].plot(d_t, d_got["elimination"], "o", ms=3, label="elimination (MANTRA)")
    axes[1][0].plot(d_t, d_want["absorption"], "-", lw=1, label="absorption (closed form)")
    axes[1][0].plot(d_t, d_got["absorption"], "o", ms=3, label="absorption (MANTRA)")
    axes[1][0].set(xlabel="time (h)", ylabel="flux (mg/h)", title="Component flows, oral 1-cmt")
    axes[1][0].legend(fontsize=6)
    axes[1][0].grid(True)
    axes[1][1].plot(d_t, d_want["auc"], "-", lw=1, label="closed form")
    axes[1][1].plot(d_t, d_got["auc"], "o", ms=3, label="cumulative_integral")
    axes[1][1].set(xlabel="time (h)", ylabel="AUC (mg h/L)", title="Cumulative integral of DV")
    axes[1][1].legend(fontsize=7)
    axes[1][1].grid(True)
    axes[1][2].plot(d_t, d_want["sd"], "-", lw=1, label="closed form")
    axes[1][2].plot(d_t, d_got["sd"], "o", ms=3, label="residual_scale (SD)")
    axes[1][2].set(xlabel="time (h)", ylabel="residual SD (mg/L)", title="Combined error model")
    axes[1][2].legend(fontsize=7)
    axes[1][2].grid(True)
    axes[1][3].bar(["initial CL", "fitted CL", "trace CL"], [fit["initial_cl"], fit["fitted_cl"], fit["trace_cl"]])
    axes[1][3].set(ylabel="CL (L/h)", title="Fit-time trace reads the fitted model")
    axes[1][3].grid(True, axis="y")
    fine = np.linspace(0.2, 9.0, 300)
    fine_chain = np.array([transit_chain(x) for x in fine])
    for j, name in enumerate(["stage 1", "stage 2", "stage 3", "central"]):
        axes[2][j].plot(fine, fine_chain[:, j], lw=1, label="explicit chain (RK4)")
        axes[2][j].plot(transit_t, transit_got[:, j], "o", ms=3, label="MANTRA")
        for td in T_DOSES:
            axes[2][j].axvline(td, color="0.6", lw=0.6)
        axes[2][j].set(xlabel="time (h)", ylabel="amount (mg)", title=f"Transit {name} (doses in flight)")
        axes[2][j].legend(fontsize=7)
        axes[2][j].grid(True)
    fig.tight_layout()
    fig.savefig(OUT / "assets/output_trace_derived.png", dpi=130)
    plt.close(fig)

    lines = [
        "# Declarative output traces (issue #100)",
        "",
        "Generated by `just output-traces` (`validation/scripts/output_traces_evidence.py`); do not edit.",
        "",
        "A request (`mantra.output-trace-request/v1alpha1`) names a schedule (source records and/or",
        "arbitrary times, with explicit before/after sides), quantities (state amounts, endpoint",
        "predictions, parameters, latent values, record log-likelihoods, closed expressions) and an",
        "evaluation context. `mantra outputs MODEL EVENTS REQUEST` returns typed rows with provenance.",
        "Changing only the request never changes the model hash or the event fingerprint.",
        "",
        "## Reads against independent closed forms",
        "",
        "Each value is regenerated through the real CLI and compared with a numpy closed form that",
        "shares no code with the engine.",
        "",
        "| case | quantity | max relative error |",
        "| --- | --- | --- |",
    ]
    for k, e in oral_err.items():
        lines.append(f"| oral 1-cmt, 48 between-event times | `{k}` vs Bateman | {e:.2e} |")
    lines.append(f"| 3-stage transit, 10 doses | stages + `unabsorbed` vs Erlang | {worst:.2e} |")
    lines.append(f"| occasion-level kappa, 3 dose-opened groups, 40 times | `conc` vs piecewise closed form | {iov_err:.2e} |")
    lines.append(f"| `iov_lumped` etas, same scenario | `conc` vs the same closed form | {lumped_err:.2e} |")
    lines += [
        "",
        "![reads](assets/output_trace_reads.png)",
        "",
        "## Transit stage amounts (subject 1)",
        "",
        "| t (h) | stage 1 | stage 2 | stage 3 | unabsorbed | closed form | rel. error |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for time, stages, un, exp, err in tab:
        lines.append(
            f"| {time:g} | " + " | ".join(f"{s:.6g}" for s in stages) + f" | {un:.6g} | {exp:.6g} | {err:.1e} |"
        )
    lines += [
        "",
        "## Occasion draws in force at each row",
        "",
        "Each row carries the occasion group in force at its own position in the event order; the",
        "clearance and `KAPPA_CL` it reads are that group's, and state carries across each boundary.",
        "",
        "| t (h) | occasion group | kappa | CL_i | conc | closed form |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for time, group, kappa, cl, conc, want in iov_table[::3]:
        lines.append(f"| {time:g} | {group} | {kappa:g} | {cl:.5g} | {conc:.6g} | {want:.6g} |")
    lines += [
        "",
        "## More kernels under occasion draws",
        "",
        "Michaelis-Menten, zero-order elimination, `mammillary_linear` and `matrix_exponential` run",
        "their own forward loop under an occasion drive (issue #100), reseeding parameters at each",
        "dose-opened boundary and carrying state across it. Values come back through `mantra outputs`",
        "under explicit latents (`ETA = 0.1`, `KAPPA = 0.3, -0.4, 0.2`) and are compared with an",
        "independent integrator written here: fixed-step RK4 (h = 0.002) for the nonlinear and",
        "two-compartment kernels, an exact piecewise closed form for zero-order elimination.",
        "",
        "| kernel | rows | max relative error of the state amount |",
        "| --- | --- | --- |",
    ] + [f"| `{name}` | {len(kt)} | {err:.2e} |" for name, (kt, _, _, err) in kernels.items()] + [
        "",
        "`transit_absorption_linear` with three stages keeps no absorption state in its ordinary",
        "closed form, so under occasion draws it runs as an explicit stage chain whose amounts carry",
        "across each boundary and follow the incoming occasion's `ktr` (docs/model-ir.md). Doses 1.5 h",
        "apart leave amounts in the chain at both boundaries; the stage amounts and central read",
        "through `mantra outputs` agree with an RK4 integration of the same chain to",
        f"{transit_err:.2e} (max relative error over {len(transit_t)} times x 4 amounts).",
        "",
        "Because the same loop answers the second-order pass, these kernels also run the Laplace",
        "objective, the joint Jacobian and fitted `conditional_modes`: gradients, Hessians and Laplace",
        "objectives are checked against the `generic_ode` model of the same dynamics, finite",
        "differences and a hand-derived zero-order closed form",
        "(`cargo test -p mantra-engine --test occasion_kernel_derivatives`), and parameters are",
        "recovered through the occasion-aware fit with a naive control that has no occasion effect",
        "(`cargo test -p mantra-fit --release --test occasion_kernel_recovery -- --ignored`).",
        "",
        "## Opt-in derived values",
        "",
        "Computed only when a request names them (`component_flow`, `residual_scale`,",
        "`residual_parameter`, `covariance_cell`, `cumulative_integral`; `docs/output-traces.md`).",
        "On the oral one-compartment fixture, every value below is regenerated through the real CLI",
        "and compared with a closed form that shares no code with the engine:",
        "",
        "| quantity | closed form | max relative error |",
        "| --- | --- | --- |",
        f"| `component_flow` elimination | `(CL/V) * A_central` | {d_err['elimination']:.2e} |",
        f"| `component_flow` transfer depot to central | `Ka * D * exp(-Ka t)` | {d_err['absorption']:.2e} |",
        f"| `component_flow` net internal rate of central | absorption minus elimination | {d_err['net_central']:.2e} |",
        f"| `cumulative_integral` of `DV` from the first dose | Bateman AUC | {d_err['auc']:.2e} |",
        f"| `residual_scale` SD | `sqrt(sigma_add^2 + (sigma_prop * pred)^2)` | {d_err['sd']:.2e} |",
        f"| `covariance_cell` SD / correlation | `sqrt(0.09)`, `0.01 / 0.09` | {cell_err:.2e} |",
        f"| net internal rate vs a central difference of the state read | `dA/dt` at t = 1.37 h | {fd_err:.2e} |",
        "",
        "![kernels and derived values](assets/output_trace_derived.png)",
        "",
        "## Fit-time trace in the run bundle",
        "",
        "`mantra fit MODEL EVENTS --bundle DIR --output-trace-request REQUEST` evaluates the request on",
        "the fitted model, with the fit's own conditional modes as the `conditional_modes` context, and",
        "writes the request and the report into the hash-verified bundle. On",
        "`validation/basic/fixtures` (30 iterations): "
        f"`verify-bundle` {'passes' if fit['verified'] else 'FAILS'}; the bundle holds "
        + ", ".join(f"`{a}`" for a in fit["artifacts"] if a.startswith("output-trace"))
        + f"; `CL` starts at {fit['initial_cl']:g}, is fitted to {fit['fitted_cl']:.6g}, and the trace reads "
        f"{fit['trace_cl']:.6g} (the fitted value, not the starting one). The objective read from the trace "
        f"({fit['objective']:.8g}) and each subject's `laplace_nll` equal the fit's own evaluation exactly "
        f"(difference {fit['nll_err']:g}). The report records request hash `{fit['request_hash'][:16]}...` and the "
        f"fitted package's model hash `{fit['model_hash'][:16]}...`.",
        "",
        "| subject | `CL` in the trace | trace `eta_cl` | fit's conditional mode | `DV` at t = 2 |",
        "| --- | --- | --- | --- | --- |",
    ] + [f"| {sub} | {cl:.6g} | {e:.6g} | {ev:.6g} | {c:.6g} |" for sub, cl, e, ev, c in fit["rows"]] + [
        "",
        "## Covered by `cargo test -p mantra-engine --test output_trace`",
        "",
        "Every observation-class record (observed, censored, aggregate, missing, excluded) is a row and",
        "repeats are kept; before/after a dose, a reset-then-dose boundary, an infusion and a series",
        "covariate change at a shared timestamp; state-reading event-scoped parameters freshly",
        "evaluated per row; multi-endpoint isolation; typical vs fitted-mode traces differing on",
        "nonzero EBEs; subject/run objective values equal to the supplied evaluation; record",
        "log-likelihood vs the closed-form density and its rejection on a hidden-Markov endpoint;",
        "expression cycle, unknown-id and unit rejection; every executable kernel reproducing the",
        "ordinary prediction path at its observation rows; a `has_covariate_occurred` marker and a",
        "series-backed categorical covariate read as of each row and side; byte-identical reports for 1,",
        "2, 4 and 8 threads; smooth-imputed covariates read continuously, with the closed-form kernels'",
        "event-time resampling named in the report's provenance; occasion, period and group levels including group-only models (and",
        "`generic_ode` under occasion draws) against independent closed forms, with a missing supplied",
        "value an error rather than a zero; and refusal of an evaluation stamped with another model hash",
        "or event fingerprint, plus fitted-mode reads for occasion, group-bearing and `iov_lumped` models",
        "(`cargo test -p mantra-cli --test outputs_cli`).",
        "",
    ]
    (OUT / "README.md").write_bytes("\n".join(lines).encode())
    print("output traces: oral", oral_err, "transit", worst)


main()
