"""Exploratory joint constant-rate baseline for the Huang pilot (#448)."""
import json
import subprocess
from pathlib import Path

import neural_published_huang as h
import neural_huang_comparison as comparison
import numpy as np
from neural_published_models import fixed, individual, minus, number, over, plus, times
from scipy.integrate import solve_ivp

# Two antibody locations, conjugated and deconjugated in each, plus released payload.
STATES = ["Central", "Peripheral", "BareC", "BareP", "Free"]
START = dict(K12=.35, K21=.5, KE=.3, KDC=.4, KDP=.15, KF=1., V=3.126, VF=160.)
NMOL = 70. * 1e6 / 150000.  # antibody nmol per mg/kg at 70 kg
ERRORS = {"fixed": (1., 0.), "relative": (.1, .2)}


def package(error, start=START, central_only=False):
    def parameter(name, value, unit, role="structural"):
        return dict(id=name, value=value, unit=dict(symbol=unit), domain="positive", role=role)

    params = [parameter(k, v, "L" if k.startswith("V") else "1/d") for k, v in start.items()
              if not (central_only and k == "KDP")]
    c, p, b, q, f = [dict(op="state", id=s) for s in STATES]
    adc_flow = minus(times(fixed("K12"), c), times(fixed("K21"), p))
    bare_flow = minus(times(fixed("K12"), b), times(fixed("K21"), q))
    dc, dp = times(fixed("KDC"), c), times(fixed("KDP"), p)
    # Free is in equivalents of the original ADC dose. DAR enters only at readout.
    derivatives = [minus(times(number(-1), adc_flow), plus(times(fixed("KE"), c), dc)),
                   adc_flow if central_only else minus(adc_flow, dp),
                   minus(dc, plus(bare_flow, times(fixed("KE"), b))),
                   bare_flow if central_only else plus(bare_flow, dp),
                   minus(dc if central_only else plus(dc, dp), times(fixed("KF"), f))]
    component = dict(kind="generic_ode", id="PK", compartments=STATES,
                     state_units={s: dict(symbol="mg/kg") for s in STATES}, derivatives=derivatives,
                     dosing=dict(mode="routes", iv=dict(compartment="Central")))
    outputs, endpoints = [], []
    add, prop = ERRORS[error]
    for s, amount in (("TAb", plus(c, b)), ("fMMAE", times(number(h.DAR), f)), ("ADC", c)):
        mu = over(times(amount, individual("CONVERT")), fixed("VF" if s == "fMMAE" else "V"))
        outputs.append(dict(id="Y_" + s, expression=mu, unit=dict(symbol="nmol/L")))
        params.append(parameter("ADD_" + s, add, "nmol/L", "residual"))
        law = dict(kind="additive_normal", sigma_add="ADD_" + s)
        if prop:
            params.append(parameter("PROP_" + s, prop, "1", "residual"))
            law.update(kind="combined_normal", sigma_prop="PROP_" + s)
        endpoints.append(dict(id=s, component="PK", prediction={"output": {"id": "Y_" + s}}, likelihood=law))
    model = dict(id="huang-pk-" + error + ("-central" if central_only else ""),
                 parameters=params, random_effects=[], components=[component],
                 individual_parameters=[dict(id="CONVERT", unit=dict(symbol="nmol.kg/mg"), expression=number(NMOL))],
                 interface=dict(outputs=outputs), endpoints=endpoints)
    return comparison.cli_inputs(dict(schema_version="mantra.model-package/v1alpha5", data_bindings=[],
                                      extensions={}, capability_requirements=["pk.generic_ode", "route.iv_bolus"],
                                      scientific_model=model))


def write(path, obj):
    path.write_bytes((json.dumps(obj, indent=1, allow_nan=False) + "\n").encode())


def fit(folder, binary, data, error, mode="full", start=START, central_only=False):
    folder.mkdir(exist_ok=True, parents=True)
    model, held = package(error, start, central_only)
    write(folder / "cli.json", model)
    write(folder / "held.json", held)
    write(folder / "training.json", comparison.events(data, "joint"))
    args = [binary.resolve(), "fit", "cli.json", "training.json", "--optimizer", "lbfgs", "--threads", "2",
            "--no-uncertainty", "--held-request", "held.json", "--max-iterations", "500" if mode == "full" else "2"]
    with (folder / "fit.json").open("wb") as output:
        subprocess.run(args, cwd=folder, stdout=output, check=True)
    result = json.loads((folder / "fit.json").read_text())
    model["scientific_model"] = result["model"]
    write(folder / "fitted.json", model)
    return result


def reference(values, dose, times):
    """Independent solve in total and intact antibody coordinates, per unit dose.

    Keep cumulative eliminated antibody and payload in the balance. Superpose the
    three responses to a single dose rather than restarting an event integrator.
    """
    def rhs(t, y):
        total, tissue, intact, conjugated, free, _, _ = y
        distribution = values["K12"] * total - values["K21"] * tissue
        transfer = values["K12"] * intact - values["K21"] * conjugated
        loss = values["KE"] * intact
        release = values["KDC"] * intact
        peripheral = values.get("KDP", 0.) * conjugated
        cleared = values["KF"] * free
        return [-distribution - values["KE"] * total, distribution, -transfer-loss-release,
                transfer-peripheral, release+peripheral-cleared, values["KE"] * total, loss+cleared]

    result = solve_ivp(rhs, (0., max(times)), [1., 0., 1., 0., 0., 0., 0.],
                       method="DOP853", dense_output=True, atol=1e-12, rtol=1e-11)
    if not result.success:
        raise ValueError(result.message)
    y = np.zeros((7, len(times)))
    for day in h.DOSE_DAYS:
        mask = times >= day
        y[:, mask] += dose * result.sol(times[mask] - day)
    cumulative = np.searchsorted(h.DOSE_DAYS, times, side="right") * dose
    np.testing.assert_allclose(y[0] + y[1] + y[5], cumulative, rtol=1e-10)
    np.testing.assert_allclose(y[2] + y[3] + y[4] + y[6], cumulative, rtol=1e-10)
    return dict(TAb=NMOL*y[0]/values["V"], ADC=NMOL*y[2]/values["V"],
                fMMAE=NMOL*h.DAR*y[4]/values["VF"])


def evaluate(folder, binary, data, error, result, grid):
    evaluation = result["population_evaluation"]
    if evaluation["objective_name"] != "FixedEffectsLikelihood" or evaluation["failed_subjects"]:
        raise ValueError(f"Unexpected evaluation in {folder}")
    parameters = {p["id"]: p["value"] for p in result["model"]["parameters"] if p["role"] == "structural"}
    records = {r["source_row"]: r for r in comparison.events(data, "joint")["records"]
               if r["kind"] == "aggregate_observation"}
    rows = [r for arm in evaluation["subjects"] for r in arm["predictions"]]
    if sorted(r["source_row"] for r in rows) != sorted(records):
        raise ValueError("missing or duplicated training mean")
    add, prop = ERRORS[error]
    nll = 0.
    for r in rows:
        record = records[r["source_row"]]
        if (r["record_state"], r["subject"], r["time"], r["observation"]) != (
                "aggregate", record["subject"], record["time"], record["value"]):
            raise ValueError("training data mismatch")
        variance = add**2 + (prop * r["prediction"])**2
        nll += .5 * (np.log(2*np.pi*variance) + (record["value"] - r["prediction"])**2 / variance)
    np.testing.assert_allclose(nll, result["objective"], rtol=1e-10)
    path = folder / "prediction.json"
    write(path, comparison.events(data, "joint", grid, reset_latent=False))
    rows = comparison.simulate(binary, folder / "fitted.json", path, len(grid)*6)
    curves, discrepancies = {}, []
    for arm, info in data["design"]["arms"].items():
        ref = reference(parameters, info["dose_mg_per_kg"], grid)
        for s, expected in ref.items():
            y, err = comparison.checked_curve(rows, arm, s, grid, expected, False)
            if err > 1e-8 or np.any(y < 0):
                raise ValueError(f"{arm} {s} failed independent trajectory check: {err}")
            discrepancies.append(err)
            curves[s + "/" + arm] = y.tolist()
    accepted = result["objective_decomposition"]["accepted"]
    return dict(parameters=parameters, nll_at_200=accepted[199]["point"]["population"]["total_nll"]
                if len(accepted) >= 200 else None, objective_name=evaluation["objective_name"], nll=result["objective"],
                iterations=len(result["iterations"]), converged=result["converged"],
                boundary_diagnostics=result["boundary_diagnostics"], failed_arms=evaluation["failed_subjects"],
                records=len(records), max_relative_discrepancy=max(discrepancies), curves=curves)


def scores(data, series):
    """All means in each window count, even with a nonpositive prediction."""
    out = {}
    for key, (times, values) in series.items():
        s, arm = key.split("/")
        windows = {}
        for name, lo, hi in (("first", h.START, 7.), ("later", 7., 99.)):
            t, observed = h.observed_nm(data, s, arm, lo, hi).T
            at = np.maximum(0., t)
            ix = np.searchsorted(times, at)
            np.testing.assert_array_equal(np.array(times)[ix], at)
            y = np.array(values)[ix]
            auc, predicted = float(np.trapz(observed, t)), float(np.trapz(y, t))
            near = np.abs(t-14.) <= .05
            windows[name] = dict(records=len(y), nonpositive=int(sum(y <= 0)),
                                 near_day14=int(sum(near)),
                                 near_day14_abs_error=float(np.sum(abs(y[near]-observed[near]))),
                                 abs_error=float(np.sum(abs(y-observed))),
                                 absolute_error_percent=float(100*np.sum(abs(y-observed))/np.sum(observed)),
                                 auc_error=h.percent_error(predicted, auc))
        out[key] = windows
    return out


def run(data, neural, binary, work, mode):
    grid = np.array(neural["fits"]["joint"]["curves"][0]["time"])
    report = dict(schema="mantra.huang-pk/v1", mode=mode, data_sha256=neural["data_sha256"],
                  exploratory=True, starts=START, working_sd_add_prop=ERRORS, dose_days=h.DOSE_DAYS,
                  optimizer="lbfgs", iterations=500 if mode == "full" else 2, time=grid.tolist(),
                  fits={}, scores={})
    for error in ERRORS:
        for central in (False, True):
            name = error + ("-central" if central else "")
            folder = work / mode / name
            result = fit(folder, binary, data, error, mode, central_only=central)
            entry = evaluate(folder, binary, data, error, result, grid)
            report["fits"][name] = entry
            report["scores"][name] = scores(data, {k: (grid, y) for k, y in entry["curves"].items()})
            print(name, entry["iterations"], entry["converged"], entry["nll"], flush=True)
    for architecture in ("joint", "separate"):
        for method in ("cli", "custom", "numpy"):
            series = {row["analyte"] + "/" + row["arm"]: (row["time"], row[method])
                      for a, f in neural["fits"].items() if a.startswith(architecture) for row in f["curves"]}
            report["scores"][architecture + "-" + method] = scores(data, series)
    for curves in report["scores"].values():
        for window, n in (("first", 46), ("later", 59)):
            if sum(c[window]["records"] for c in curves.values()) != n:
                raise ValueError("incomplete comparison")
    return report


def plot(data, report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import dashboard_style as ds

    ds.use()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey="col")
    for i, (arm, info) in enumerate(data["design"]["arms"].items()):
        for j, s in enumerate(("ADC", "TAb", "fMMAE")):
            ax = axes[i, j]
            ax.axvspan(0, 7, color=ds.BLUE, alpha=.08)
            for day in (7, 14):
                ax.axvline(day, color=ds.TEXT_MUTED, ls=":", lw=.9)
            for name, color, style in (("fixed", ds.ORANGE, "--"), ("relative", ds.TEAL, "-")):
                ax.plot(report["time"], report["fits"][name]["curves"][s + "/" + arm],
                        color=color, ls=style, lw=1.9)
            t, y = h.observed_nm(data, s, arm, h.START, 99.).T
            for mask, face in ((t < 7, ds.TEXT_LIGHT), (t >= 7, ds.BG_CARD)):
                ax.scatter(t[mask], y[mask], s=24, edgecolor=ds.TEXT_LIGHT, facecolor=face, zorder=4)
            ax.set_xlim(-.45, 21.45)
            if i == 1:
                ax.set_ylim(bottom=-.025*ax.get_ylim()[1])
            ax.grid(axis="y")
            ax.set_xticks([0, 3.5, 7, 10.5, 14, 17.5, 21])
            if not j:
                ax.set_ylabel(f"Arm {arm}  ·  {info['dose_mg_per_kg']:g} mg/kg\nConcentration (nM)")
            if not i:
                ax.set_title(s, weight="bold")
            else:
                ax.set_xlabel("Days since first dose")
    handles = [Line2D([], [], color=ds.ORANGE, ls="--", label="Fixed SD · 1 nM"),
               Line2D([], [], color=ds.TEAL, label="Combined SD · 0.1 nM and 20%"),
               Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", label="Dose 1 · training"),
               Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", markerfacecolor=ds.BG_CARD,
                      label="Doses 2–3 · exploratory")]
    fig.suptitle("Enfortumab vedotin  |  Joint eight-parameter PK model" +
                 ("  ·  smoke" if report["mode"] == "smoke" else ""), y=.98, fontsize=17)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .945), ncol=4, frameon=False)
    fig.text(.5, .018, "Takahashi et al. (2020), Fig. 1   •   Bolus approximation on days 0, 7 and 14"
             "   •   Last iterates shown regardless of convergence", ha="center", color=ds.TEXT_MUTED)
    fig.tight_layout(rect=(0., .05, 1., .90))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def render(report, check):
    from readme_blocks import render as render_blocks
    keys = ["TAb/A", "TAb/B", "ADC/A", "ADC/B", "fMMAE/A", "fMMAE/B"]
    labels = {"fixed": "PK, fixed", "relative": "PK, combined",
              "fixed-central": "Central only, fixed", "relative-central": "Central only, combined",
              "joint-cli": "Joint neural, CLI", "joint-custom": "Joint neural, Rust Eq. 7",
              "joint-numpy": "Joint neural, NumPy", "separate-cli": "Separate neural, CLI",
              "separate-custom": "Separate neural, Rust Eq. 7", "separate-numpy": "Separate neural, NumPy"}
    errors = ["| Model | " + " | ".join(keys) + " | Mean | Nonpositive |",
              "| --- |" + " ---: |" * 8]
    fits = ["| PK model | Parameters | Iterations | Converged | Final NLL | Peripheral release per day |",
            "| --- | ---: | ---: | --- | ---: | ---: |"]
    for key, label in labels.items():
        later = [report["scores"][key][k]["later"] for k in keys]
        values = [r["absolute_error_percent"] for r in later]
        counts = f"{sum(r['nonpositive'] for r in later)} of {sum(r['records'] for r in later)}"
        errors.append("| " + " | ".join([label, *[f"{v:.1f}" for v in values + [np.mean(values)]], counts]) + " |")
        if key in report["fits"]:
            entry = report["fits"][key]
            params = entry["parameters"]
            release = f"{params['KDP']:.3g}" if "KDP" in params else "omitted"
            fits.append(f"| {label} | {len(params)} | {entry['iterations']} | "
                        f"{'yes' if entry['converged'] else 'no'} | {entry['nll']:.4f} | {release} |")
    render_blocks(h.LAYER / "huang-pk.md", {"fits": "\n".join(fits), "errors": "\n".join(errors)}, check,
                  "python3 validation/scripts/huang_pk.py --mode full")


def main():
    import argparse
    from evidence_tier import add_mode_argument, asset_path, report_path
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="Verify the recorded comparison without fitting")
    parser.add_argument("--mantra", type=Path, default=h.ROOT / "target/release/mantra")
    parser.add_argument("--work", type=Path, default=h.ROOT / "target/huang-pk")
    args = parser.parse_args()
    source = h.LAYER / "data/huang_takahashi2020_fig1.json"
    data = json.loads(source.read_text())
    previous = report_path(h.LAYER / "reports", "huang_training", args.mode)
    neural = json.loads(previous.read_text())
    if neural["mode"] != args.mode or neural["data_sha256"] != h.sha256(source):
        raise ValueError("neural report and PK inputs differ")
    if args.check:
        recorded = json.loads(report_path(h.LAYER / "reports", "huang_pk", args.mode).read_text())
        if (recorded["mode"] != args.mode or recorded["neural_report_sha256"] != h.sha256(previous)
                or recorded["data_sha256"] != h.sha256(source)):
            raise ValueError("stale baseline inputs")
        if args.mode == "full":
            render(recorded, True)
        return
    report = run(data, neural, args.mantra, args.work, args.mode)
    report["neural_report_sha256"] = h.sha256(previous)
    write(report_path(h.LAYER / "reports", "huang_pk", args.mode), report)
    plot(data, report, asset_path(h.LAYER / "assets", "huang_pk", "png", args.mode))
    if args.mode == "full":
        render(report, False)


if __name__ == "__main__":
    main()
