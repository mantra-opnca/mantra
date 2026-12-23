"""Issue #448. Compare mantra fit, custom Rust training and the NumPy oracle on three doses."""
import json
import os
import subprocess
from pathlib import Path

import neural_published_huang as h
import numpy as np
from evidence_tier import asset_path, report_path


def events(data, arch, grid=None, *, reset_latent=True):
    records = []
    for arm in h.training_set(data, arch):
        def emit(t, order, kind, **fields):
            records.append(dict(subject=arm["arm"], source_row=len(records), time=float(t), order=order,
                                kind=kind, **fields))
        for day in ([0] if grid is None else h.DOSE_DAYS):
            if day and reset_latent:
                emit(day, 0, "reset", compartments=["S_" + s for s in h.ARCHITECTURES[arch]["states"]
                                                    if s.startswith("L")])
            emit(day, 1, "dose", administration="iv", amount=arm["dose"])
        for i, (s, curve) in enumerate(arm["curves"].items()):
            if grid is None:
                for t, y in curve:
                    emit(t, i + 2, "aggregate_observation", endpoint=s, value=float(y))
            else:
                for t in grid:
                    emit(t, i + 2, "missing_observation", endpoint=s)
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "d", "amount": "mg/kg", "concentration": "nmol/L"}, "records": records}


def request(params, arch, scale, epochs):
    """Affine change of coordinates for Adam in the original, unfolded weights."""
    chart = []
    c, d = h.SELU_LAMBDA * scale, -h.SELU_LAMBDA * h.SELU_ALPHA
    for i, (w, b) in enumerate(zip(params[::2], params[1::2], strict=True)):
        start = len(chart)
        divisor = scale if i < 2 else 1.
        chart.extend([[0., (c if i else 1.) / divisor, 0., 0, 0]] * w.size)
        for j in range(b.size):
            row = start + j * w.shape[1]
            chart.append([h.SELU_ALPHA / scale if i < 2 else 0., 1. / divisor,
                          d / divisor if i else 0., row, row + w.shape[1]])
    return dict(states=h.ARCHITECTURES[arch]["states"], gain=h.initial_state(arch, 1.).tolist(),
                step=h.STEP, epochs=epochs, raw=np.concatenate([p.ravel() for p in params]).tolist(),
                chart=chart)


def reshape(flat, template):
    arrays = np.split(np.asarray(flat), np.cumsum([p.size for p in template])[:-1])
    return [a.reshape(p.shape) for a, p in zip(arrays, template, strict=True)]


def check_loss(params, arch, data, scale, result):
    """Independent smooth oracle via the original NumPy loop with smooth activation and slope."""
    sets = h.training_set(data, arch)
    value, grads = h.loss_and_grad(params, arch, sets, h.STEP,
                                   act=lambda x: h.smooth_selu(x, scale),
                                   slope=lambda x: h.SELU_LAMBDA * np.exp(
                                       -h.softplus(-(x + h.SELU_ALPHA) / scale)))
    err = h.relative(np.array(result["initial_gradient"]), np.concatenate([g.ravel() for g in grads]))
    if not np.isfinite(err) or not np.isclose(value, result["history"][0], rtol=1e-9, atol=1e-10) or err > 1e-8:
        raise ValueError(f"{arch}: initial loss {result['history'][0]} vs {value}, gradient error {err}")
    return dict(loss_difference=result["history"][0] - value, gradient_relative=err)


def train(folder, trainer, data, arch, scale, params, epochs):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, obj in [("start", h.mantra_package(params, arch, scale)), ("training", events(data, arch)),
                      ("request", request(params, arch, scale, epochs))]:
        path = folder / (name + ".json")
        path.write_bytes(json.dumps(obj, allow_nan=False).encode())
        paths.append(path)
    result = json.loads(subprocess.check_output([trainer, *paths]))
    checks = check_loss(params, arch, data, scale, result)
    final = reshape(result["raw"], params)
    model = folder / "fitted.json"
    model.write_bytes(json.dumps(h.mantra_package(final, arch, scale), allow_nan=False).encode())
    history = result["history"]
    if len(history) != epochs + 1:
        raise ValueError(f"{arch}: incomplete MANTRA training")
    print(f"{arch} custom Rust {history[0]:.6g} -> {history[-1]:.6g}, {epochs} epochs", flush=True)
    return final, model, dict(initial_check=checks, initial=history[0], final=history[-1], epochs=epochs)


def cli_inputs(start):
    """One Gaussian term for the reported mean. Hold all SDs at the declared 1 nM."""
    science = start["scientific_model"]
    for e in science["endpoints"]:
        e["likelihood"] = dict(kind="aggregate_likelihood", terms=[
            dict(id="Mean", observation=dict(kind="value"), likelihood=e["likelihood"])])
    held = dict(schema_version="mantra.held-parameter-request/v1alpha1",
                held=[dict(kind="parameter", id=p["id"]) for p in science["parameters"]
                      if p["role"] == "residual"])
    return start, held


def fit_options(mode):
    return ["--optimizer", "lbfgs", "--ode-gradient", "checkpointed_adjoint", "--threads", "2",
            "--no-uncertainty", "--held-request", "held.json", "--generic-ode-rtol", "1e-6",
            "--max-iterations", "200" if mode == "full" else "2"]


def fit_cli(folder, binary, mode):
    package, held = cli_inputs(json.loads((folder / "start.json").read_text()))
    (folder / "cli.json").write_bytes(json.dumps(package).encode())
    (folder / "held.json").write_bytes(json.dumps(held).encode())
    with (folder / "fit.json").open("wb") as output, (folder / "fit.log").open("wb") as log:
        run = subprocess.run([binary.resolve(), "fit", "cli.json", "training.json", *fit_options(mode)],
                             cwd=folder, stdout=output, stderr=log)
    if run.returncode:
        raise RuntimeError(f"{folder}: mantra fit failed: {(folder / 'fit.log').read_text()}")
    return read_cli(folder, mode)


def read_cli(folder, mode):
    result = json.loads((folder / "fit.json").read_text())
    evaluation = result["population_evaluation"]
    initial = result["objective_decomposition"]["initial"]["population"]
    # Use the accepted-point decomposition. An iteration's own objective is
    # the value *before* that step, including for the last iteration.
    trace = [point["point"]["population"]["total_nll"]
             for point in result["objective_decomposition"]["accepted"]]
    by_endpoint = {e["endpoint"]: e["records"]["aggregate"] for e in initial["endpoints"]}
    summary = dict(options=fit_options(mode), optimizer=result["optimizer"],
                   records_by_endpoint=by_endpoint, accepted_nll=trace,
                   initial_nll=initial["total_nll"],
                   aggregate_records=sum(e["records"]["aggregate"] for e in initial["endpoints"]),
                   objective_name=evaluation["objective_name"], objective=result["objective"],
                   converged=result["converged"], iterations=len(result["iterations"]),
                   gradient_realization=result["gradient_realization"],
                   failed_arms=evaluation["failed_subjects"], arms=evaluation["total_subjects"],
                   boundary_diagnostics=result["boundary_diagnostics"],
                   held=result["held"], source=result["objective_decomposition"]["source"])
    if summary["objective_name"] != "FixedEffectsLikelihood" or summary["failed_arms"]:
        raise ValueError(f"unexpected CLI evaluation: {summary}")
    # Independently reconcile every reported mean, including simultaneous endpoints.
    training = json.loads((folder / "training.json").read_text())["records"]
    observed = {r["source_row"]: r for r in training if r["kind"] == "aggregate_observation"}
    predictions = [r for arm in evaluation["subjects"] for r in arm["predictions"]]
    if sorted(r["source_row"] for r in predictions) != sorted(observed):
        raise ValueError("CLI did not score every mean exactly once")
    nll = 0.
    for prediction in predictions:
        record = observed[prediction["source_row"]]
        if (record["subject"] != prediction["subject"] or record["time"] != prediction["time"]
                or record["value"] != prediction["observation"] or prediction["record_state"] != "aggregate"):
            raise ValueError("CLI mean mismatch")
        nll += 0.5 * ((prediction["prediction"] - record["value"])**2 + np.log(2 * np.pi))
    np.testing.assert_allclose(nll, result["objective"], rtol=1e-10)
    package = json.loads((folder / "cli.json").read_text())
    package["scientific_model"] = model = result["model"]
    path = folder / "cli_fitted.json"
    path.write_bytes(json.dumps(package, allow_nan=False).encode())
    # Read the fitted, already folded dense layers for an independent DOP853 check.
    values = {p["id"]: p["value"] for p in model["parameters"]}
    params = []
    for layer in model["networks"][0]["layers"]:
        weights, bias = [np.array([values[w["parameter"]] for w in layer[key]]) for key in ("weights", "bias")]
        params.extend([weights.reshape(layer["width"], -1), bias])
    return summary, path, params


def simulate(binary, model, path, count):
    rows = json.loads(subprocess.check_output([binary, "simulate", model, path],
                                              env=dict(os.environ, RAYON_NUM_THREADS="1")))
    if len(rows) != count:
        raise ValueError(f"{model}: prediction count mismatch")
    return rows


def checked_curve(rows, arm, endpoint, grid, ref, single):
    selected = [r for r in rows if r["subject"] == arm and r.get("endpoint", endpoint if single else None) == endpoint]
    np.testing.assert_allclose([r["time"] for r in selected], grid, rtol=0., atol=1e-12)
    pred = np.array([r["prediction"] for r in selected])
    error = h.relative(pred, ref)
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError(f"{arm} {endpoint}: MANTRA vs smooth oracle {error}")
    return pred, error


def predictions(binary, model, arch, data, params, oracle, scale, cli):
    spec = h.ARCHITECTURES[arch]
    # Include the left limit separately to avoid a sloping line into a bolus.
    grid = np.unique(np.r_[np.linspace(0., 21., 211), 7.-1e-6, 14.-1e-6,
                           [max(t, 0.) for s in spec["scored"] for arm in data["design"]["arms"]
                            for t, _ in h.observed_nm(data, s, arm, h.START, 99.)]])
    path = model.parent / "prediction.json"
    path.write_bytes(json.dumps(events(data, arch, grid)).encode())
    count = len(grid) * len(spec["scored"]) * len(data["design"]["arms"])
    rows = simulate(binary, model, path, count)
    cli_rows = simulate(binary, cli[1], path, count)
    series, scores = [], []
    for arm, info in data["design"]["arms"].items():
        dose = info["dose_mg_per_kg"]
        ref = h.solve(params, arch, dose, grid, act=lambda x: h.smooth_selu(x, scale))
        exact = h.solve(oracle, arch, dose, grid)
        cli_ref = h.solve(cli[2], arch, dose, grid, act=h.softplus)
        for s in spec["scored"]:
            j = spec["states"].index(s)
            single = len(spec["scored"]) == 1
            custom, error = checked_curve(rows, arm, s, grid, ref[:, j], single)
            fit, fit_error = checked_curve(cli_rows, arm, s, grid, cli_ref[:, j], single)
            series.append(dict(arm=arm, analyte=s, time=grid.tolist(), custom=custom.tolist(),
                               numpy=exact[:, j].tolist(), smooth_solve_relative=error,
                               cli=fit.tolist(), cli_solve_relative=fit_error))
            for lo, hi in ((h.START, 7.), (7., 99.)):
                obs = h.observed_nm(data, s, arm, lo, hi)
                ix = np.searchsorted(grid, np.maximum(0., obs[:, 0]))
                observed = float(np.trapz(obs[:, 1], obs[:, 0]))
                for name, values in (("custom", custom), ("numpy", exact[:, j]), ("cli", fit)):
                    auc = float(np.trapz(values[ix], obs[:, 0]))
                    scores.append(dict(arm=arm, analyte=s, trainer=name, window="fit" if lo < 7 else "held_out",
                                       records=len(obs), observed_auc=observed, predicted_auc=auc,
                                       percent_error=h.percent_error(auc, observed),
                                       nonpositive=int(sum(values[ix] <= 0))))
    return series, scores


def plot(data, report, path, joint_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import dashboard_style as ds

    ds.use()
    architectures = ["joint"] if joint_only else ["separate", "joint"]
    fig, axes = plt.subplots(2 * len(architectures), 3, figsize=(13, 7 if joint_only else 11), sharex=True)
    for row, (arm, info) in enumerate(data["design"]["arms"].items()):
        for col, s in enumerate(("ADC", "TAb", "fMMAE")):
            obs = h.observed_nm(data, s, arm, h.START, 99.)
            for kind, label in enumerate(architectures):
                arch = "joint" if label == "joint" else "separate/" + s
                ax = axes[len(architectures) * row + kind, col]
                series = next(x for x in report["fits"][arch]["curves"] if x["arm"] == arm and x["analyte"] == s)
                t = series["time"]
                ax.axvspan(0., 7., color=ds.BLUE, alpha=.08)
                for day in (7, 14):
                    ax.axvline(day, color=ds.TEXT_MUTED, lw=.8, ls=":")
                ax.plot(t, series["cli"], color=ds.PINK, lw=1.7)
                ax.plot(t, series["custom"], color=ds.TEAL, lw=2)
                ax.plot(t, series["numpy"], color=ds.ORANGE, lw=1.6, ls="--")
                for fitted in (True, False):
                    points = obs[(obs[:, 0] < 7) == fitted]
                    ax.scatter(*points.T, s=17, edgecolor=ds.TEXT_LIGHT,
                               facecolor=ds.TEXT_LIGHT if fitted else ds.BG_CARD, zorder=4)
                if row == 1:
                    ax.sharey(axes[kind, col])
                ax.set_yscale("symlog", linthresh=.1 if s == "fMMAE" else 1.)
                ax.grid(axis="y")
                ax.set_xlim(-.4, 21.4)
                ax.set_xticks([0, 3.5, 7, 10.5, 14, 17.5, 21])
                if col == 0:
                    ax.set_ylabel(f"{info['dose_mg_per_kg']:g} mg/kg  ·  {label.title()}\nConcentration (nM)")
                if row == kind == 0:
                    ax.set_title(s, weight="bold")
                if row == 1 and kind == len(architectures) - 1:
                    ax.set_xlabel("Days since dose 1")
    converged = sum(f["cli_fit"]["converged"] for f in report["fits"].values())
    status = f"{converged}/4 converged"
    if joint_only:
        joint = report["fits"]["joint"]["cli_fit"]
        status = "converged" if joint["converged"] else "unconverged"
        if joint["converged"] and any("plateau" in str(d) for d in joint["boundary_diagnostics"]):
            status = "plateau stop"
    handles = [Line2D([], [], color=ds.PINK, label=f"mantra fit · {status}"),
               Line2D([], [], color=ds.TEAL, lw=2, label="Custom Rust · smooth SELU"),
               Line2D([], [], color=ds.ORANGE, ls="--", label="NumPy · exact SELU")]
    for fitted in (True, False):
        handles.append(Line2D([], [], color=ds.TEXT_LIGHT, marker="o", ls="",
                              markerfacecolor=ds.TEXT_LIGHT if fitted else ds.BG_CARD,
                              label="Training mean · dose 1" if fitted else "Held-out mean · doses 2–3"))
    title = "Joint eight-state network" if joint_only else "Independent training on the first dose"
    fig.suptitle("Enfortumab vedotin  |  " + title +
                 ("  ·  smoke" if report["mode"] == "smoke" else ""), fontsize=17, y=.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94 if joint_only else .96), ncol=5, frameon=False,
               fontsize=9, columnspacing=1.3)
    fig.text(.5, .014, "Takahashi et al. (2020), Fig. 1   •   Doses on days 0, 7 and 14   •   "
             "Symmetric log scale, linear near zero", ha="center", color=ds.TEXT_MUTED)
    fig.tight_layout(rect=(0, .045 if joint_only else .03, 1, .89 if joint_only else .93))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def compare(data, mode, binary, fit_pair):
    scale, _ = h.fit_smooth_scale()
    report = dict(schema="mantra.huang-training-comparison/v1", mode=mode, seed=h.SEED,
                  cli="mantra fit, FixedEffectsLikelihood, Gaussian aggregate means, held SD 1 nM, smooth SELU",
                  custom_and_numpy_loss="Study means, Eq. 7 weighted data and temporal loss, no likelihood",
                  custom="Smooth SELU, custom Rust RK4 and training loop using MANTRA network pullback and Adam, then mantra simulate",
                  numpy="Exact SELU, NumPy discrete adjoint and Adam, then DOP853",
                  smooth_scale=scale, step_days=h.STEP, dose_days=h.DOSE_DAYS, fits={})
    for i, (arch, spec) in enumerate(h.ARCHITECTURES.items()):
        start = h.init_weights(len(spec["states"]), h.SEED+i)
        epochs = h.EPOCHS[mode][arch.split("/")[0]]
        params, model, result, oracle, cli = fit_pair(i, arch, start, scale, epochs)
        if result["epochs"] != epochs:
            raise ValueError("incomplete training")
        smooth_loss, _ = h.loss_and_grad(
            params, arch, h.training_set(data, arch), h.STEP,
            act=lambda x: h.smooth_selu(x, scale),
            slope=lambda x: h.SELU_LAMBDA * np.exp(-h.softplus(-(x + h.SELU_ALPHA) / scale)))
        np.testing.assert_allclose(result["final"], smooth_loss, rtol=1e-9, atol=1e-10)
        result["final_loss_difference"] = result["final"] - smooth_loss
        series, scores = predictions(binary, model, arch, data, params, oracle, scale, cli)
        result["numpy_final"] = h.loss_and_grad(oracle, arch, h.training_set(data, arch), h.STEP)[0]
        report["fits"][arch] = dict(training=result, cli_fit=cli[0], curves=series, scores=scores)
        print(arch, result, "CLI converged", cli[0]["converged"], flush=True)
    return report


def save(report, data, source):
    mode = report["mode"]
    report["data_sha256"] = h.sha256(source)
    path = report_path(h.LAYER / "reports", "huang_training", mode)
    path.write_bytes((json.dumps(report, indent=1, allow_nan=False) + "\n").encode())
    plot(data, report, asset_path(h.LAYER / "assets", "huang_training", "png", mode))
    if mode == "full":
        plot(data, report, asset_path(h.LAYER / "assets", "huang_joint", "png", mode), joint_only=True)
        h.render(check=False)
    print(path)


def main():
    import argparse
    import tempfile
    from evidence_tier import add_mode_argument
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument("--mantra", type=Path, default=h.ROOT / "target/release/mantra")
    parser.add_argument("--trainer", type=Path, default=h.ROOT / "target/release/examples/huang_training")
    parser.add_argument("--work", type=Path, help="Retain packages, requests and records here under MODE")
    args = parser.parse_args()
    source = h.LAYER / "data/huang_takahashi2020_fig1.json"
    data = json.loads(source.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        def fit_pair(i, arch, start, scale, epochs):
            folder = (args.work or Path(tmp)) / args.mode / arch
            final, model, result = train(folder, args.trainer, data, arch, scale, start, epochs)
            oracle, losses = h.adam_fit(start, arch, h.training_set(data, arch), epochs, h.STEP)
            if len(losses) != epochs or not np.isfinite(losses[-1]):
                raise ValueError(f"{arch}: NumPy training failed")
            return final, model, result, oracle, fit_cli(folder, args.mantra, args.mode)
        save(compare(data, args.mode, args.mantra, fit_pair), data, source)


if __name__ == "__main__":
    main()
