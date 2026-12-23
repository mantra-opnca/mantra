"""Post hoc: state-dependent positive rates in the Huang pilot's seven-parameter PK model (#448).

The central-release model keeps its mass balance. One or all of its rate constants become outputs of
a small network of the model's own amounts, each through the grammar's `positive` output transform,
so no amount can turn negative. Each network model starts as the fitted seven-parameter model.
"""
import json
import subprocess
import time
from pathlib import Path

import huang_pk as pk
import huang_sample_times as st
import neural_huang_comparison as comparison
import neural_published_huang as h
import numpy as np
from neural_published_models import fixed, individual, minus, number, over, plus, times
from scipy.integrate import solve_ivp

INPUTS = ["Central", "BareC", "Free"]  # the amounts behind the three measured concentrations
RATES = ["K12", "K21", "KE", "KDC", "KF"]
DESIGNS = {"single": ["KDC"], "all": RATES}
HIDDEN, HIDDEN_SD, SEED = 4, .5, 20261223
BASE = {"fixed": "fixed-central", "relative": "relative-central"}
ERROR_LABEL = {"fixed": "fixed", "relative": "combined"}
DESIGN_LABEL = {"pk": "Seven-parameter PK", "single": "Deconjugation network", "all": "All-rate network"}
EXISTING = {"fixed-central": "Seven-parameter PK, fixed", "relative-central": "Seven-parameter PK, combined",
            "joint-cli": "Joint neural, CLI", "joint-custom": "Joint neural, Rust Eq. 7",
            "joint-numpy": "Joint neural, NumPy", "separate-cli": "Separate neural, CLI",
            "separate-custom": "Separate neural, Rust Eq. 7", "separate-numpy": "Separate neural, NumPy"}
EXTRA_DRAWS = {"smoke": 1, "full": 4}
# Huang et al. (2026), doi:10.1007/s10928-026-10072-5, PMC13777853: the article's text, read and not
# committed. Each quote is a substring of that text with its whitespace collapsed.
ARTICLE = dict(url="https://pmc-oa-opendata.s3.amazonaws.com/PMC13777853.1/PMC13777853.1.txt",
               sha256="54da2f0776392f9b8bc5a1a5f8e3ab64ce485e6a87274037a429e7e913c90b64",
               not_read="the supplement, including Supplementary Table 2's list of data sets")
DIFFERENCES = [
    dict(topic="Positivity safeguard", section="Methods, Model structure and strategy",
         quote="which is the predicted dynamics",
         article="None is described. The output layer is linear and gives each state's derivative with either "
                 "sign. The states are concentrations, not logarithms. The only clamp is on the loss.",
         pilot="The same: nothing keeps a state positive in the NumPy, Rust or CLI networks."),
    dict(topic="Clamp", section="Methods, Model structure and strategy", quote="clamped at",
         article="The loss is clamped at 1e-9 for stability of backpropagation. It is not a clamp on a state.",
         pilot="No clamp on the loss. The loss divisor is floored at 10% of the observation."),
    dict(topic="Logarithmic loss", section="Discussion",
         quote="A log-transformed loss function was also evaluated (data not shown), which can also improve the "
               "training, but was excluded",
         article="Tried and set aside.", pilot="Not used."),
    dict(topic="Training data", section="Methods, Data structure and process",
         quote="only the first dosing cycle was used for model training",
         article="First-cycle means of four analytes from many studies, at five dose levels from 0.1 to "
                 "2.4 mg/kg, split at random into training and validation. The whole single-dose set has 1557 means.",
         pilot="One study, two dose levels (1 and 1.25 mg/kg), 46 means of three analytes."),
    dict(topic="Held out", section="Methods, Data structure and process",
         quote="All the multiple dose regimen PK data was assigned to test dataset",
         article="Every repeat-dose regimen, and single doses at the other levels up to 3.3 mg/kg.",
         pilot="Doses 2 and 3 of the same two arms."),
    dict(topic="Time after a dose in training", section="Methods, Data structure and process",
         quote="is between 0 and 21 days",
         article="Up to 21 days after a single dose. The Discussion says this length is what supports repeat-dose "
                 "prediction and advises at least five terminal half-lives.",
         pilot="7 days: the second dose arrives on day 7, so no training mean is later."),
    dict(topic="Why that length matters", section="Discussion",
         quote="the single-dose training data in this study covered a sufficiently long time after dosing to "
               "support this procedure",
         article="Extrapolation in time beyond the training range was \"suboptimal\".",
         pilot="Later doses add to carried-over amounts, so the states leave the region dose 1 covered."),
    dict(topic="Analytes required for training", section="Methods, Data structure and process",
         quote="any dose level that has completely missing data for any one of the four states (tmAbs, acMMAE, "
               "fMMAE, ADCs) was excluded from the training dataset and assigned to the test dataset",
         article="A dose level without all four analytes is test data only.",
         pilot="The study has no conjugated MMAE, and the joint network is trained on it with three analytes."),
    dict(topic="Checkpoint", section="Methods, Model structure and strategy",
         quote="the best model checkpoint with the lowest validation loss was saved",
         article="Lowest validation loss.", pilot="Last iterate: two curves leave no validation set."),
    dict(topic="Solver", section="Methods, Model structure and strategy",
         quote="to integrate through time with relative tolerance and absolute tolerance of 1e-6 and 1e-9",
         article="Adaptive dopri5 in torchdiffeq.",
         pilot="Fixed RK4 steps of at most 0.05 day in NumPy and Rust training; the CLI's integrator in `mantra fit`."),
    dict(topic="Activation", section="Methods, Model structure and strategy",
         quote="each hidden layer has 32 neurons with SELU activation function",
         article="SELU.", pilot="Exact SELU in NumPy; a smooth approximation in Rust and the CLI."),
    dict(topic="Loss normalization", section="Methods, Model structure and strategy",
         quote="the loss values were normalized not only by the observation values but also by administered the dose",
         article="Eq. 7 prints the divisor as the prediction; this sentence names the observation. The text does "
                 "not settle which.",
         pilot="Eq. 7 with the prediction as divisor, floored at 10% of the observation. The CLI fit uses a "
               "Gaussian likelihood instead."),
    dict(topic="Repeat dosing", section="Methods, Model structure and strategy",
         quote="the “latent states” were reset to zero before the addition",
         article="Observed states keep their values and gain the dose; latent states restart at zero.",
         pilot="The same."),
    dict(topic="Start and epochs", section="Methods, Model structure and strategy",
         quote="Training ran for 1000 epochs for the single-state NODE and 6000 epochs for the multiple-states NODE",
         article="Normal weights with SD 0.01, zero biases, Adam.",
         pilot="The same in NumPy and Rust; L-BFGS for at most 200 iterations in the CLI."),
]
TOLERANCE = 1e-4  # CLI integrator against DOP853, relative to each curve's largest value
# The equations keep every amount nonnegative. An integrator at a finite tolerance returns values
# within its absolute error of zero on either side once an amount has decayed away: a prediction
# below these floors fails the run, one above them is counted and reported.
FLOOR_NM, FLOOR_AMOUNT = -1e-6, -1e-6


def softplus_inverse(x):
    return float(np.log(np.expm1(x)))


def start_weights(start, design, draw=0):
    """Seeded hidden layer, zero output weights, output bias at each fitted rate: the PK model."""
    names = DESIGNS[design]
    rng = np.random.default_rng(SEED + 10 * draw + len(names))
    return [rng.normal(0., HIDDEN_SD, (HIDDEN, len(INPUTS))), np.zeros(HIDDEN),
            np.zeros((len(names), HIDDEN)), np.array([softplus_inverse(start[k]) for k in names])]


def package(error, start, design, weights=None):
    if design == "pk":
        return pk.package(error, start, central_only=True)
    names = DESIGNS[design]
    weights = weights or start_weights(start, design)

    def parameter(name, value, unit, domain="positive", role="structural"):
        return dict(id=name, value=float(value), unit=dict(symbol=unit), domain=domain, role=role)

    params = [parameter(k, v, "L" if k.startswith("V") else "1/d") for k, v in start.items() if k not in names]
    layers = []
    for li, (w, b, activation) in enumerate(((weights[0], weights[1], "tanh"), (weights[2], weights[3], "identity")), 1):
        slots = {"weights": [(f"R_L{li}_W{j}_{k}", w[j, k]) for j in range(w.shape[0]) for k in range(w.shape[1])],
                 "bias": [(f"R_L{li}_B{j}", b[j]) for j in range(len(b))]}
        for values in slots.values():
            params.extend(parameter(name, value, "1", "real") for name, value in values)
        layers.append(dict(kind="dense", width=w.shape[0], activation=activation,
                           **{key: [dict(parameter=name) for name, _ in values] for key, values in slots.items()}))
    network = dict(id="RATES", inputs=[dict(id="X_" + s, unit=dict(symbol="mg/kg"), center=0., scale=1.) for s in INPUTS],
                   layers=layers, outputs=[dict(id=k, unit=dict(symbol="1/d"), transform="positive", offset=0., scale=1.)
                                           for k in names])
    states = {s: dict(op="state", id=s) for s in pk.STATES}

    def rate(name):
        if name not in names:
            return fixed(name)
        return dict(op="network", network="RATES", output=name, inputs=[states[s] for s in INPUTS])

    c, p, b, q, f = [states[s] for s in pk.STATES]
    # Every loss is a positive rate times the compartment's own amount; every gain is another's loss.
    adc_flow = minus(times(rate("K12"), c), times(rate("K21"), p))
    bare_flow = minus(times(rate("K12"), b), times(rate("K21"), q))
    dc = times(rate("KDC"), c)
    derivatives = [minus(times(number(-1), adc_flow), plus(times(rate("KE"), c), dc)), adc_flow,
                   minus(dc, plus(bare_flow, times(rate("KE"), b))), bare_flow, minus(dc, times(rate("KF"), f))]
    component = dict(kind="generic_ode", id="PK", compartments=pk.STATES,
                     state_units={s: dict(symbol="mg/kg") for s in pk.STATES}, derivatives=derivatives,
                     dosing=dict(mode="routes", iv=dict(compartment="Central")))
    outputs, endpoints = [], []
    add, prop = pk.ERRORS[error]
    for s, amount in (("TAb", plus(c, b)), ("fMMAE", times(number(h.DAR), f)), ("ADC", c)):
        mu = over(times(amount, individual("CONVERT")), fixed("VF" if s == "fMMAE" else "V"))
        outputs.append(dict(id="Y_" + s, expression=mu, unit=dict(symbol="nmol/L")))
        params.append(parameter("ADD_" + s, add, "nmol/L", role="residual"))
        law = dict(kind="additive_normal", sigma_add="ADD_" + s)
        if prop:
            params.append(parameter("PROP_" + s, prop, "1", role="residual"))
            law.update(kind="combined_normal", sigma_prop="PROP_" + s)
        endpoints.append(dict(id=s, component="PK", prediction={"output": {"id": "Y_" + s}}, likelihood=law))
    model = dict(id=f"huang-positive-{design}-{error}", parameters=params, random_effects=[], networks=[network],
                 components=[component],
                 individual_parameters=[dict(id="CONVERT", unit=dict(symbol="nmol.kg/mg"), expression=number(pk.NMOL))],
                 interface=dict(outputs=outputs), endpoints=endpoints)
    return comparison.cli_inputs(dict(
        schema_version="mantra.model-package/v1alpha5", data_bindings=[], extensions={},
        capability_requirements=["pk.generic_ode", "route.iv_bolus", "model.neural_network"], scientific_model=model))


def training_events(data, rows, doses):
    """Dose 1: the PK driver's own records. Doses 1 and 2: also the day 8 end of infusion and the
    day 15 predose sample of each curve, by assigned side, at their digitized times."""
    if doses == 1:
        return comparison.events(data, "joint")
    late = {(r["curve"], r["index"]) for r in rows if r["time"] >= 7. and (
        r["dose_day"] == 7. or (r["dose_day"] == 14. and r["side"] == "pre"))}
    records = []
    for arm, info in data["design"]["arms"].items():
        def emit(t, order, kind, **fields):
            records.append(dict(subject=arm, source_row=len(records), time=float(t), order=order, kind=kind, **fields))
        for day in (0., 7.):
            emit(day, 1, "dose", administration="iv", amount=info["dose_mg_per_kg"])
        for i, s in enumerate(h.ARCHITECTURES["joint"]["scored"]):
            for n, (t, y) in enumerate(h.observed_nm(data, s, arm, h.START, 99.)):
                if t < 7. or (s + "/" + arm, n) in late:
                    emit(max(t, 0.), i + 2, "aggregate_observation", endpoint=s, value=float(y))
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "d", "amount": "mg/kg", "concentration": "nmol/L"}, "records": records}


def fit(folder, binary, model, held, events, mode, reuse):
    folder.mkdir(exist_ok=True, parents=True)
    options = ["--optimizer", "lbfgs", "--threads", "2", "--no-uncertainty", "--held-request", "held.json",
               "--max-iterations", "500" if mode == "full" else "2"]
    inputs = {name: (json.dumps(obj, indent=1, allow_nan=False) + "\n").encode()
              for name, obj in (("cli", model), ("held", held), ("training", events))}
    timing = folder / "timing.json"
    if reuse and timing.exists() and all((folder / (n + ".json")).exists() and
                                         (folder / (n + ".json")).read_bytes() == b for n, b in inputs.items()):
        # A finished fit of byte-identical inputs under the same options, with its own timing.
        kept = json.loads(timing.read_text())
        if kept["options"] == options:
            result = json.loads((folder / "fit.json").read_text())
            pk.write(folder / "fitted.json", dict(model, scientific_model=result["model"]))
            return result, options, kept["seconds"]
    timing.unlink(missing_ok=True)
    for name, content in inputs.items():
        (folder / (name + ".json")).write_bytes(content)
    began = time.monotonic()
    with (folder / "fit.json").open("wb") as output, (folder / "fit.log").open("wb") as log:
        run = subprocess.run([binary.resolve(), "fit", "cli.json", "training.json", *options], cwd=folder,
                             stdout=output, stderr=log)
    seconds = time.monotonic() - began
    if run.returncode:
        raise RuntimeError(f"{folder}: mantra fit failed: {(folder / 'fit.log').read_text()[-3000:]}")
    result = json.loads((folder / "fit.json").read_text())
    model = dict(model, scientific_model=result["model"])
    pk.write(folder / "fitted.json", model)
    pk.write(timing, dict(options=options, seconds=seconds))
    return result, options, seconds


def read_parameters(result, design):
    values = {p["id"]: p["value"] for p in result["model"]["parameters"] if p["role"] == "structural"}
    if design == "pk":
        return values, None
    names = DESIGNS[design]
    weights = [np.array([[values[f"R_L1_W{j}_{k}"] for k in range(len(INPUTS))] for j in range(HIDDEN)]),
               np.array([values[f"R_L1_B{j}"] for j in range(HIDDEN)]),
               np.array([[values[f"R_L2_W{j}_{k}"] for k in range(HIDDEN)] for j in range(len(names))]),
               np.array([values[f"R_L2_B{j}"] for j in range(len(names))])]
    return {k: v for k, v in values.items() if not k.startswith("R_L")}, weights


def rates_at(constants, weights, design, y):
    out = {k: constants[k] for k in RATES if k in constants}
    if weights is not None:
        hidden = np.tanh(weights[0] @ y[[0, 2, 4]] + weights[1])
        z = weights[2] @ hidden + weights[3]
        out.update(zip(DESIGNS[design], np.logaddexp(0., z)))
    return out


def reference(constants, weights, design, dose, grid, dose_days):
    """Independent DOP853 solve, restarted at each dose, with eliminated antibody and payload kept
    as two extra states so both balances can be checked."""
    def rhs(t, y):
        c, p, b, q, f = y[:5]
        k = rates_at(constants, weights, design, y)
        adc, bare, dc = k["K12"]*c - k["K21"]*p, k["K12"]*b - k["K21"]*q, k["KDC"]*c
        return [-adc - (k["KE"] + k["KDC"])*c, adc, dc - bare - k["KE"]*b, bare, dc - k["KF"]*f,
                k["KE"]*(c + b), k["KE"]*c + k["KF"]*f]

    grid = np.asarray(grid)
    y, out, state = np.zeros((7, len(grid))), [], np.zeros(7)
    edges = [*dose_days, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        state = state.copy()
        state[0] += dose
        mask = (grid >= lo) & (grid < hi)
        end = min(hi, grid[-1])
        if end > lo:
            solution = solve_ivp(rhs, (lo, end), state, method="DOP853", dense_output=True, atol=1e-12, rtol=1e-10)
            if not solution.success:
                raise ValueError(solution.message)
            y[:, mask] = solution.sol(grid[mask])
            state = solution.y[:, -1]
        else:
            y[:, mask] = state[:, None]
    given = np.searchsorted(dose_days, grid, side="right") * dose
    np.testing.assert_allclose(y[0] + y[1] + y[2] + y[3] + y[5], given, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(y[0] + y[1] + y[4] + y[6], given, rtol=1e-8, atol=1e-10)
    rates = np.array([[rates_at(constants, weights, design, col)[k] for k in RATES] for col in y.T])
    curves = dict(TAb=pk.NMOL*(y[0] + y[2])/constants["V"], ADC=pk.NMOL*y[0]/constants["V"],
                  fMMAE=pk.NMOL*h.DAR*y[4]/constants["VF"])
    return curves, float(y[:5].min()), rates


def evaluate(folder, binary, data, error, design, result, events, grid):
    evaluation = result["population_evaluation"]
    if evaluation["objective_name"] != "FixedEffectsLikelihood" or evaluation["failed_subjects"]:
        raise ValueError(f"Unexpected evaluation in {folder}")
    records = {r["source_row"]: r for r in events["records"] if r["kind"] == "aggregate_observation"}
    rows = [r for arm in evaluation["subjects"] for r in arm["predictions"]]
    if sorted(r["source_row"] for r in rows) != sorted(records):
        raise ValueError("missing or duplicated training mean")
    add, prop = pk.ERRORS[error]
    nll = 0.
    for r in rows:
        record = records[r["source_row"]]
        if (r["record_state"], r["subject"], r["time"], r["observation"]) != (
                "aggregate", record["subject"], record["time"], record["value"]):
            raise ValueError("training data mismatch")
        variance = add**2 + (prop * r["prediction"])**2
        nll += .5 * (np.log(2*np.pi*variance) + (record["value"] - r["prediction"])**2 / variance)
    np.testing.assert_allclose(nll, result["objective"], rtol=1e-8)
    constants, weights = read_parameters(result, design)
    path = folder / "prediction.json"
    pk.write(path, comparison.events(data, "joint", grid, reset_latent=False))
    out = comparison.simulate(binary, folder / "fitted.json", path, len(grid)*6)
    curves, discrepancies, lowest, ranges, lowest_nm, negative = {}, [], 0., {}, 0., 0
    for arm, info in data["design"]["arms"].items():
        ref, floor, rates = reference(constants, weights, design, info["dose_mg_per_kg"], grid, h.DOSE_DAYS)
        lowest = min(lowest, floor)
        for i, k in enumerate(RATES):
            first = rates[grid < 7., i]
            ranges.setdefault(k, {})[arm] = dict(dose_1=[float(first.min()), float(first.max())],
                                                 all=[float(rates[:, i].min()), float(rates[:, i].max())])
        for s, expected in ref.items():
            y = np.array([r["prediction"] for r in out if r["subject"] == arm and r["endpoint"] == s])
            np.testing.assert_allclose([r["time"] for r in out if r["subject"] == arm and r["endpoint"] == s],
                                       grid, rtol=0., atol=1e-12)
            err = h.relative(y, expected)
            if not err <= TOLERANCE or y.min() < FLOOR_NM:
                raise ValueError(f"{folder} {arm} {s}: trajectory check failed ({err}, minimum {y.min()})")
            lowest_nm, negative = min(lowest_nm, float(y.min())), negative + int(np.sum(y < 0))
            discrepancies.append(err)
            curves[s + "/" + arm] = y.tolist()
    if lowest < FLOOR_AMOUNT:
        raise ValueError(f"{folder}: negative amount {lowest}")
    decomposition = result["objective_decomposition"]
    return dict(constants=constants, weights=None if weights is None else [w.tolist() for w in weights],
                parameters=len(constants) + (0 if weights is None else sum(w.size for w in weights)),
                initial_nll=decomposition["initial"]["population"]["total_nll"], nll=result["objective"],
                iterations=len(result["iterations"]), converged=result["converged"],
                boundary_diagnostics=result["boundary_diagnostics"], optimizer=result["optimizer"],
                gradient_realization=result.get("gradient_realization"),
                laplace_gradient_backend=result.get("laplace_gradient_backend"),
                objective_name=evaluation["objective_name"], records=len(records),
                max_relative_discrepancy=max(discrepancies), lowest_amount=lowest, lowest_prediction_nM=lowest_nm,
                negative_grid_predictions=negative, grid_predictions=len(grid) * 6, rate_ranges_per_day=ranges,
                curves=curves)


def score_curves(data, rows, grid, curves, subset=None):
    """The sample-time page's metric at the digitized and at the assigned times. `subset` keeps the
    samples taken after the third dose."""
    out = {}
    for variant in ("original", "assigned"):
        entries = {}
        for key in st.KEYS:
            t, y, at = st.times_for(data, key, rows, variant)
            if subset == "dose_3":
                first = len(h.observed_nm(data, *key.split("/"), h.START, 7.))
                keep = np.array([n for n in range(len(t)) if not any(
                    r["curve"] == key and r["index"] == n + first and (r["dose_day"] == 7. or r["side"] == "pre")
                    for r in rows)])
                t, y, at = t[keep], y[keep], at[keep]
            predicted, _ = st.lookup(grid, curves[key], at)
            entries[key] = st.score(t, y, predicted)
        out[variant] = dict(curves=entries, mean=float(np.mean([e["absolute_error_percent"] for e in entries.values()])),
                            nonpositive=sum(e["nonpositive"] for e in entries.values()),
                            records=sum(e["records"] for e in entries.values()))
    return out


def run(data, pk_report, times_report, binary, work, mode, reuse=False):
    rows = st.assign(data)
    if rows != times_report["samples"]:
        raise ValueError("recorded sample assignment differs from the rule")
    extra = [st.times_for(data, key, rows, "assigned")[2] for key in st.KEYS]
    grid = np.unique(np.r_[pk_report["time"], *extra])
    report = dict(schema="mantra.huang-positive-network/v1", mode=mode, exploratory=True, post_hoc=True,
                  data_sha256=pk_report["data_sha256"], inputs=INPUTS, hidden=HIDDEN, hidden_sd=HIDDEN_SD, seed=SEED,
                  designs=DESIGNS, working_sd_add_prop=pk.ERRORS, optimizer="lbfgs",
                  iterations=500 if mode == "full" else 2, time=grid.tolist(), fits={}, scores={}, dose_3={},
                  draws={})
    began = time.monotonic()

    def one(name, error, design, start, doses, draw=0):
        folder = work / mode / name
        model, held = package(error, start, design, None if design == "pk" else start_weights(start, design, draw))
        events = training_events(data, rows, doses)
        result, options, seconds = fit(folder, binary, model, held, events, mode, reuse)
        entry = evaluate(folder, binary, data, error, design, result, events, grid)
        entry.update(options=options, seconds=seconds, error=error, design=design, trained_on_doses=doses,
                     start=BASE[error])
        if not draw:
            report["fits"][name] = entry
        print(f"{name:22s} {entry['iterations']:4d} {entry['converged']!s:5} {entry['initial_nll']:12.4f} -> "
              f"{entry['nll']:12.4f}  {seconds:6.1f} s", flush=True)
        return entry

    for error in pk.ERRORS:
        start = pk_report["fits"][BASE[error]]["parameters"]
        for design in DESIGNS:
            name = f"{design}-{error}"
            entry = one(name, error, design, start, 1)
            # The network model must begin as the fitted seven-parameter model.
            np.testing.assert_allclose(entry["initial_nll"], pk_report["fits"][BASE[error]]["nll"], rtol=1e-5)
            report["scores"][name] = score_curves(data, rows, grid, entry["curves"])
    for name in EXISTING:
        recorded = times_report["scores"][name]
        report["scores"][name] = {v: dict(curves=recorded[v]["curves"], mean=recorded[v]["mean"],
                                          nonpositive=recorded[v]["nonpositive"], records=recorded[v]["records"])
                                  for v in ("original", "assigned")}
    # Part 3. The better network model is the one with the lower mean error at the assigned times.
    best = min((n for n in report["fits"]), key=lambda n: report["scores"][n]["assigned"]["mean"])
    report["better_network"] = best
    design, error = best.split("-")
    for name, d, e, doses in ((best, design, error, 1), (f"{best}-two-doses", design, error, 2),
                              *[(f"pk-{e}{suffix}", "pk", e, doses) for e in pk.ERRORS
                                for suffix, doses in (("", 1), ("-two-doses", 2))]):
        if name == best:
            curves = report["fits"][name]["curves"]
        elif doses == 1:
            # The recorded seven-parameter fit, solved again on this grid.
            parameters = pk_report["fits"][BASE[e]]["parameters"]
            curves = {key: pk.reference(parameters, data["design"]["arms"][key.split("/")[1]]["dose_mg_per_kg"],
                                        grid)[key.split("/")[0]].tolist() for key in st.KEYS}
        else:
            curves = one(name, e, d, pk_report["fits"][BASE[e]]["parameters"], 2)["curves"]
        report["dose_3"][name] = dict(design=d, error=e, trained_on_doses=doses,
                                      **score_curves(data, rows, grid, curves, "dose_3"))
        if name.endswith("two-doses"):
            report["scores"][name] = score_curves(data, rows, grid, curves)
    # Other draws of the hidden layer, to see how far one seed carries the comparison.
    for error in pk.ERRORS:
        for design in DESIGNS:
            draws = []
            for draw in range(1, EXTRA_DRAWS[mode] + 1):
                entry = one(f"{design}-{error}-draw{draw}", error, design,
                            pk_report["fits"][BASE[error]]["parameters"], 1, draw)
                scores = score_curves(data, rows, grid, entry["curves"])
                draws.append(dict(draw=draw, nll=entry["nll"], iterations=entry["iterations"],
                                  converged=entry["converged"], seconds=entry["seconds"],
                                  max_relative_discrepancy=entry["max_relative_discrepancy"],
                                  lowest_amount=entry["lowest_amount"], design=design,
                                  lowest_prediction_nM=entry["lowest_prediction_nM"],
                                  negative_grid_predictions=entry["negative_grid_predictions"],
                                  **{v: dict(mean=scores[v]["mean"], nonpositive=scores[v]["nonpositive"])
                                     for v in scores}))
            report["draws"][f"{design}-{error}"] = draws
    report["seconds"] = time.monotonic() - began
    return report


def plot(data, report, pk_report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import dashboard_style as ds

    ds.use()
    error = report["better_network"].split("-")[1]
    grid = np.array(report["time"])
    series = [(DESIGN_LABEL["pk"], ds.ORANGE, "--", None),
              (DESIGN_LABEL["single"], ds.TEAL, "-", report["fits"][f"single-{error}"]["curves"]),
              (DESIGN_LABEL["all"], ds.PINK, "-", report["fits"][f"all-{error}"]["curves"])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey="col")
    for i, (arm, info) in enumerate(data["design"]["arms"].items()):
        for j, s in enumerate(("ADC", "TAb", "fMMAE")):
            ax = axes[i, j]
            ax.axvspan(0, 7, color=ds.BLUE, alpha=.08)
            for day in (7, 14):
                ax.axvline(day, color=ds.TEXT_MUTED, ls=":", lw=.9)
            for _, color, style, curves in series:
                y = (pk.reference(pk_report["fits"][BASE[error]]["parameters"], info["dose_mg_per_kg"], grid)[s]
                     if curves is None else curves[s + "/" + arm])
                ax.plot(grid, y, color=color, ls=style, lw=1.7)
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
    handles = [Line2D([], [], color=color, ls=style, label=label) for label, color, style, _ in series]
    handles += [Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", label="Dose 1 · training"),
                Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", markerfacecolor=ds.BG_CARD,
                       label="Doses 2–3 · exploratory")]
    fig.suptitle("Enfortumab vedotin  |  Positive network rates in the PK model" +
                 ("  ·  smoke" if report["mode"] == "smoke" else ""), y=.98, fontsize=17)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .945), ncol=5, frameon=False)
    sd = "Fixed 1 nM SD" if error == "fixed" else "Combined SD, 0.1 nM and 20%"
    fig.text(.5, .018, f"Takahashi et al. (2020), Fig. 1   •   {sd}, fitted to dose 1   •   "
             "Last iterates shown regardless of convergence", ha="center", color=ds.TEXT_MUTED)
    fig.tight_layout(rect=(0., .05, 1., .90))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def label(name):
    if name in EXISTING:
        return EXISTING[name]
    design, error = name.split("-")[:2]
    return f"{DESIGN_LABEL[design]}, {ERROR_LABEL[error]}"


def render(report, check):
    from readme_blocks import render as render_blocks
    fits = ["| Model | Trained on | Parameters | Iterations | Converged | NLL at start | Final NLL | Seconds |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for name, e in report["fits"].items():
        fits.append(f"| {label(name)} | {'dose 1' if e['trained_on_doses'] == 1 else 'doses 1 and 2'} | {e['parameters']} | "
                    f"{e['iterations']} | {'yes' if e['converged'] else 'no'} | {e['initial_nll']:.4f} | "
                    f"{e['nll']:.4f} | {e['seconds']:.0f} |")
    errors = ["| Model | " + " | ".join(st.KEYS) + " | Mean, digitized | Mean, assigned | Nonpositive |",
              "| --- |" + " ---: |" * 9]
    order = [n for n in report["fits"] if report["fits"][n]["trained_on_doses"] == 1] + list(EXISTING)
    for name in order:
        e = report["scores"][name]
        cells = [f"{e['original']['curves'][k]['absolute_error_percent']:.1f} → "
                 f"{e['assigned']['curves'][k]['absolute_error_percent']:.1f}" for k in st.KEYS]
        errors.append("| " + " | ".join([label(name), *cells, f"{e['original']['mean']:.1f}", f"{e['assigned']['mean']:.1f}",
                                         f"{e['assigned']['nonpositive']} of {e['assigned']['records']}"]) + " |")
    third = ["| Model | Trained on | " + " | ".join(st.KEYS) + " | Mean, digitized | Mean, assigned |",
             "| --- | --- |" + " ---: |" * 8]
    for name, e in report["dose_3"].items():
        cells = [f"{e['assigned']['curves'][k]['absolute_error_percent']:.1f}" for k in st.KEYS]
        third.append("| " + " | ".join([f"{DESIGN_LABEL[e['design']]}, {ERROR_LABEL[e['error']]}",
                                        "dose 1" if e["trained_on_doses"] == 1 else "doses 1 and 2", *cells,
                                        f"{e['original']['mean']:.1f}", f"{e['assigned']['mean']:.1f}"]) + " |")
    rates = ["| Model | Rate | Seven-parameter value | Range over dose 1 | Range over all three doses |",
             "| --- | --- | ---: | ---: | ---: |"]
    for name, e in report["fits"].items():
        if e["design"] == "pk" or e["trained_on_doses"] != 1:
            continue
        for k in DESIGNS[e["design"]]:
            lo1 = min(v["dose_1"][0] for v in e["rate_ranges_per_day"][k].values())
            hi1 = max(v["dose_1"][1] for v in e["rate_ranges_per_day"][k].values())
            lo, hi = [f(v["all"][n] for v in e["rate_ranges_per_day"][k].values()) for n, f in ((0, min), (1, max))]
            rates.append(f"| {label(name)} | {k} | {report['base'][e['start']][k]:.3f} | {lo1:.3f} to {hi1:.3f} | "
                         f"{lo:.3f} to {hi:.3f} |")
    draws = ["| Model | Draws | Final NLL | Mean, digitized | Mean, assigned | Below its seven-parameter PK, assigned | "
             "Below the fixed-SD seven-parameter PK, assigned |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lead = report["scores"]["fixed-central"]["assigned"]["mean"]
    extra = [d for v in report["draws"].values() for d in v]
    for name, others in report["draws"].items():
        every = [dict(nll=report["fits"][name]["nll"], **{v: report["scores"][name][v] for v in ("original", "assigned")}),
                 *others]
        base = report["scores"][report["fits"][name]["start"]]["assigned"]["mean"]

        def span(values, digits):
            return f"{min(values):.{digits}f} to {max(values):.{digits}f}"
        draws.append(f"| {label(name)} | {len(every)} | {span([d['nll'] for d in every], 1)} | "
                     f"{span([d['original']['mean'] for d in every], 1)} | {span([d['assigned']['mean'] for d in every], 1)} | "
                     f"{sum(d['assigned']['mean'] < base for d in every)} of {len(every)} | "
                     f"{sum(d['assigned']['mean'] < lead for d in every)} of {len(every)} |")
    count = len(report["fits"]) + len(extra)
    worst = max(e["max_relative_discrepancy"] for e in [*report["fits"].values(), *extra])
    everything = [*report["fits"].values(), *extra]
    dipped = [e for e in everything if e["negative_grid_predictions"]]
    lowest = min(e["lowest_prediction_nM"] for e in everything)
    scored = sum(d["assigned"]["nonpositive"] for d in extra) + sum(
        report["scores"][n]["assigned"]["nonpositive"] for n in report["fits"])
    stopped = sum(not e["converged"] for e in [*report["fits"].values(), *extra] if e.get("design") != "pk")
    networks = count - sum(e["design"] == "pk" for e in report["fits"].values())
    checks = (f"{stopped} of the {networks} network fits stopped at the iteration limit without converging. "
              f"Across the {count} fits, the largest difference between a `mantra simulate` curve and "
              f"the independent solve was {worst:.1e} of the curve's largest value. {len(dipped)} of them returned a "
              f"negative `mantra simulate` prediction somewhere on the grid, the lowest {lowest:.1e} nM, and "
              f"{scored} of their predictions at the scored times were nonpositive. The {count} fits took "
              f"{sum(e['seconds'] for e in everything) / 60:.1f} minutes in total on two threads of a machine "
              f"that was running other work.")
    article = ["| Topic | Article | This pilot | Where | Quote |", "| --- | --- | --- | --- | --- |"]
    article += [f"| {d['topic']} | {d['article']} | {d['pilot']} | {d['section']} | \"{d['quote']}\" |"
                for d in report["article"]["differences"]]
    render_blocks(h.LAYER / "huang-positive-network.md",
                  {"fits": "\n".join(fits), "errors": "\n".join(errors), "third": "\n".join(third),
                   "rates": "\n".join(rates), "draws": "\n".join(draws), "checks": checks,
                   "article": "\n".join(article)}, check,
                  "python3 validation/scripts/huang_positive_network.py --mode full")


def main():
    import argparse
    from evidence_tier import add_mode_argument, asset_path, report_path
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="Verify the recorded tables without fitting")
    parser.add_argument("--mantra", type=Path, default=h.ROOT / "target/release/mantra")
    parser.add_argument("--work", type=Path, default=h.ROOT / "target/huang-positive")
    parser.add_argument("--reuse", action="store_true", help="Keep a finished fit in the work folder whose "
                        "inputs and options are byte-identical, with the time it took")
    args = parser.parse_args()
    source = h.LAYER / "data/huang_takahashi2020_fig1.json"
    data = json.loads(source.read_text())
    inputs = {stem: report_path(h.LAYER / "reports", stem, args.mode) for stem in ("huang_pk", "huang_sample_times")}
    pk_report, times_report = [json.loads(p.read_text()) for p in inputs.values()]
    digests = {stem: h.sha256(p) for stem, p in inputs.items()}
    if pk_report["data_sha256"] != h.sha256(source) or times_report["inputs_sha256"]["huang_pk"] != digests["huang_pk"]:
        raise ValueError("reports and data differ")
    target = report_path(h.LAYER / "reports", "huang_positive_network", args.mode)
    if args.check:
        recorded = json.loads(target.read_text())
        if recorded["mode"] != args.mode or recorded["inputs_sha256"] != digests:
            raise ValueError("stale positive-network inputs")
        if args.mode == "full":
            render(recorded, True)
        return
    report = run(data, pk_report, times_report, args.mantra, args.work, args.mode, args.reuse)
    report["inputs_sha256"] = digests
    report["article"] = dict(ARTICLE, differences=DIFFERENCES)
    report["base"] = {name: pk_report["fits"][name]["parameters"] for name in BASE.values()}
    pk.write(target, report)
    plot(data, report, pk_report, asset_path(h.LAYER / "assets", "huang_positive_network", "png", args.mode))
    if args.mode == "full":
        render(report, False)


if __name__ == "__main__":
    main()
