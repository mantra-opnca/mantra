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
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path.relative_to(ROOT).as_posix()


def run(model, events, request, name):
    path = OUT / "fixtures" / f"{name}.output-trace-request.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request, indent=2) + "\n")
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

    assert max(oral_err.values()) < 1e-8, oral_err
    assert worst < 1e-8, worst
    assert iov_err < 1e-8 and lumped_err < 1e-8, (iov_err, lumped_err)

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
    (OUT / "README.md").write_text("\n".join(lines))
    print("output traces: oral", oral_err, "transit", worst)


main()
