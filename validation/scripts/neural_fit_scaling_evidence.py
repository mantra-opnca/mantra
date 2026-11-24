#!/usr/bin/env python3
"""Issue #103: the network-gradient scaling study, run as `validation/neural_fit_scaling/predeclared.json`
declares it.

Builds each tier's model through `mantra model add-network` and `set-expression`, simulates its
data with `mantra simulate`, times every gradient arm in its own process
(`crates/mantra-fit/examples/neural_gradient_scaling.rs`), runs the declared fits with
`mantra fit`, and writes `validation/neural_fit_scaling/reports/neural_fit_scaling.json` with each
gate's verdict computed from what ran. On demand (`just on-demand neural-fit-scaling`): about 2.5 hours.

`--in-rhs` runs `predeclared_in_rhs.json` instead: networks reading the state inside a `generic_ode`
right-hand side, where the gradient is the network_forward realization, into
`reports/neural_fit_scaling_in_rhs.json` (`just on-demand neural-fit-scaling-in-rhs`, about 3.5
hours). `--in-rhs --preview` runs it on 16 subjects, one repeat and no fits into
`target/neural_fit_scaling_in_rhs_preview.json` (never the committed report), for a look at the figure.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402

MANTRA = ROOT / "target/release/mantra"
EXAMPLE = ROOT / "target/release/examples/neural_gradient_scaling"
STUDY = ROOT / "validation/neural_fit_scaling"
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
MAX_ITERATIONS = 3000
COVARIATES = (("WT", "kg", 45.0, 115.0), ("AGE", "a", 20.0, 85.0),
              ("CRCL", "mL/min", 30.0, 150.0), ("ALB", "g/L", 28.0, 50.0))


def resident_bytes(pid):
    """The resident set of a running process, by `ps` (KiB on macOS and Linux); 0 once it is gone."""
    done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(done.stdout.strip() or 0) * 1024


def run(argv, timeout=None, memory_budget=None):
    """Run a process to completion, a timeout or a memory budget. Returns (stdout, seconds, error):
    error is None, "timeout", "memory_budget", or the reason a process failed (its last stderr line,
    or the signal or exit status when it wrote none, as a process the OS kills for memory does)."""
    start = time.monotonic()
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        process = subprocess.Popen([str(a) for a in argv], stdout=out, stderr=err, text=True)
        error = None
        while process.poll() is None:
            if timeout is not None and time.monotonic() - start > timeout:
                error = "timeout"
            elif memory_budget is not None and resident_bytes(process.pid) > memory_budget:
                error = "memory_budget"
            if error:
                process.kill()
                process.wait()
                return None, time.monotonic() - start, error
            time.sleep(0.2)
        seconds = time.monotonic() - start
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if process.returncode != 0:
        lines = stderr.strip().splitlines()
        if lines:
            return None, seconds, lines[-1]
        if process.returncode < 0:
            return None, seconds, f"killed by signal {-process.returncode}"
        return None, seconds, f"exit status {process.returncode}"
    return stdout, seconds, None


def mantra(*args):
    out, _, error = run([MANTRA, *args])
    if error:
        sys.exit(f"mantra {' '.join(map(str, args))}: {error}")
    return out


def write(path, document):
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def build_model(path, hidden, q, declared):
    base = json.loads((ROOT / declared["model"]["base"]).read_text())
    model = base["scientific_model"]
    if q == 1:
        model["random_effects"] = [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}]
        for entry in model["individual_parameters"][1:]:
            entry["expression"] = entry["expression"]["args"][0]
    write(path, base)
    inputs = [f"{name}:{unit}:{(lo + hi) / 2}:{(hi - lo) / 4}" for name, unit, lo, hi in COVARIATES]
    args = ["model", "add-network", path, "EFF", "--network-output", "EFFECT:1:positive",
            "--seed", declared["model"]["initialization"]["seed"]]
    for spec in inputs:
        args += ["--input", spec]
    for width in hidden:
        args += ["--hidden", f"{width}:tanh"]
    mantra(*args)
    reads = ", ".join(f"covariate({name})" for name, *_ in COVARIATES)
    mantra("model", "set-expression", path, "CL_i", "--expression",
           f"CL * network(EFF, [{reads}], EFFECT) * exp(ETA_CL)")


def design(subjects):
    records, row = [], 0
    for i in range(subjects):
        subject = f"s{i + 1:03d}"
        for c, (name, _, lo, hi) in enumerate(COVARIATES):
            u = math.fmod(0.5 + (i + 1) * GOLDEN * (c + 1.37), 1.0)
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": name,
                            "value": round(lo + (hi - lo) * u, 2)})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": 100.0})
        row += 1
        for t in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
            "covariates": [{"id": name, "value": {"type": "numeric", "unit": unit, "lower": 0.0,
                                                  "upper": 1000.0},
                            "missingness": {"policy": "forbidden"}}
                           for name, unit, *_ in COVARIATES]}


def simulate(model, events_path, subjects, seed):
    document = design(subjects)
    write(events_path, document)
    report = json.loads(mantra("simulate", model, events_path, "--seed", seed))
    values = {(r["subject"], r["source_row"]): r["simulated_observation"] for r in report["records"]}
    for record in document["records"]:
        if record["kind"] == "observation":
            record["value"] = round(values[(record["subject"], record["source_row"])], 6)
    write(events_path, document)


def gradient_arm(model, events, arm, budget, threads, label=None, extra=()):
    """One arm in its own process; `label` names it in the report where `extra` arguments (a
    higher-order stepper) make it another arm of the same realization."""
    out, seconds, error = run([EXAMPLE, "--model", model, "--events", events, "--arm", arm,
                               "--repeats", budget["repeats"], "--threads", threads, *extra],
                              timeout=budget["timeout_seconds"],
                              memory_budget=budget["memory_budget_bytes"])
    label = label or arm
    if error:
        return {"arm": label, "status": error if error in ("timeout", "memory_budget") else "failed",
                "error": error, "elapsed_seconds": round(seconds, 1), "threads": threads}
    result = json.loads(out)
    result["arm"] = label
    result["status"] = "ok"
    result["threads"] = threads
    result["median_seconds"] = sorted(result["seconds"])[len(result["seconds"]) // 2]
    return result


def weight_prior(model, path, sd, prefix="EFF_"):
    """The declared L2 penalty: an independent normal(0, sd) on every network weight's chart."""
    parameters = json.loads(model.read_text())["scientific_model"]["parameters"]
    write(path, {"schema_version": "mantra.population-prior/v1alpha1",
                 "description": "Issue #103 neural_fit_scaling: the L2 weight penalty of the fits",
                 "factors": [{"kind": "scalar", "parameter": p["id"], "measure": "chart",
                              "chart": "identity_euclidean",
                              "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": sd}}}
                             for p in parameters if p["id"].startswith(prefix)]})


def fit(model, events, extra, timeout, prior, memory_budget, max_iterations=MAX_ITERATIONS):
    out, seconds, error = run([MANTRA, "fit", model, events, "--optimizer", "lbfgs",
                               "--max-iterations", max_iterations, "--population-prior", prior,
                               *extra],
                              timeout=timeout, memory_budget=memory_budget)
    if error:
        return {"status": error if error in ("timeout", "memory_budget") else "failed",
                "error": error,
                "seconds": round(seconds, 1)}
    result = json.loads(out)
    diagnostics = " ".join(result.get("boundary_diagnostics", []))
    stop = (("noise_floor" if "resolution" in diagnostics else "converged")
            if result["converged"] else
            "budget" if len(result["iterations"]) >= max_iterations else
            "no_step" if "no_step" in diagnostics else "other")
    return {"status": "ok", "seconds": round(seconds, 2), "objective": result["objective"],
            "converged": result["converged"], "iterations": len(result["iterations"]),
            "stop": stop,
            "laplace_gradient_backend": result.get("laplace_gradient_backend"),
            "gradient_realization": result.get("gradient_realization")}


def worst(a, b):
    scale = max(1.0, max(abs(v) for v in b))
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def slope(points):
    xs = [math.log(w) for w, _ in points]
    ys = [math.log(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


class Checkpoint:
    """Each finished arm and fit, kept in `target/` under the revision and tree state that ran it,
    so a run that dies keeps what it did: a rerun at the same clean revision reads them back, and
    one at any other revision or a dirty tree starts afresh."""

    def __init__(self, stamp, name="neural_fit_scaling"):
        self.path = ROOT / f"target/{name}.checkpoint.json"
        self.stamp = stamp
        self.done = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved.get("stamp") == stamp and not stamp.get("working_tree_dirty", True):
                self.done = saved["done"]
                print(f"resuming {len(self.done)} finished arms and fits from {self.path}",
                      flush=True)

    def get(self, key, compute):
        if key not in self.done:
            self.done[key] = compute()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write(self.path, {"stamp": self.stamp, "done": self.done})
        return self.done[key]


def in_rhs_model(path, hidden, q, declared):
    """A tier of `predeclared_in_rhs.json`: the prediction study's dynamics base with the network
    added to the central balance, reading Central and RENAL."""
    import neural_prediction_evidence as prediction

    init = declared["model"]["initialization"]
    prediction.ode_base(path, {k: v for k, v in prediction.ODE_TRUTH.items()
                               if k not in ("VMAX", "KMA")})
    args = ["model", "add-network", path, "FLUX", "--input", "A1:mg:60:60",
            "--input", "RENAL:mL/min:60:30"]
    for width in hidden:
        args += ["--hidden", f"{width}:tanh"]
    mantra(*args, "--network-output", "RATE:mg/h:identity:0:4", "--seed", init["seed"],
           "--init-output-gain", init["output_gain"])
    document = json.loads(path.read_text())
    model = document["scientific_model"]
    derivatives = model["components"][0]["derivatives"]
    derivatives[1] = {"op": "add", "args": [derivatives[1], {
        "op": "network", "network": "FLUX",
        "inputs": [{"op": "state", "id": "Central"}, {"op": "covariate", "id": "RENAL"}],
        "output": "RATE"}]}
    if q == 1:
        model["random_effects"] = [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}]
        for entry in model["individual_parameters"]:
            if entry["id"] == "Ka_i":
                entry["expression"] = entry["expression"]["args"][0]
    write(path, document)
    return sum(1 for p in model["parameters"] if p["id"].startswith("FLUX_"))


def in_rhs_events(model, events, declared, tier, q, subjects):
    """Simulate a case's data with the declared seed."""
    import neural_prediction_evidence as prediction

    t_index = list(declared["tiers"]).index(tier)
    prediction.simulate_into(model, prediction.ode_design(subjects, prediction.ODE_DOSES), events,
                             2030 + t_index * 10 + q * 100 + subjects)


STEPPER_PAIRS = (("network_forward", "forward_jet_rodas4_jet"), ("network_forward", "closure"),
                 ("network_forward", "forward_jet"), ("forward_jet_rodas4_jet", "closure"),
                 ("forward_jet", "closure"), ("forward_jet_rodas4_jet", "forward_jet"))


def stepper_gaps(gradients):
    """Every pair of realizations at one case, compared as H1 compares them: `gradients` maps an
    arm to its gradient; the rows carry the stepper each arm's higher-order pass ran on (`bdf`, the
    policy's default there, chooses its steps on the whole augmented system, which differs between
    realizations; `rodas4_jet` on the primal state alone)."""
    stepper = {"network_forward": "rodas4_jet", "forward_jet_rodas4_jet": "rodas4_jet",
               "forward_jet": "bdf", "closure": "bdf"}
    return [{"arm": a, "against": b, "steppers": f"{stepper[a]} / {stepper[b]}",
             "worst": worst(gradients[a], gradients[b])}
            for a, b in STEPPER_PAIRS if a in gradients and b in gradients]


def in_rhs(args):
    """The in-RHS study (`predeclared_in_rhs.json`); `--preview` shrinks it into `target/`."""
    declared = json.loads((STUDY / "predeclared_in_rhs.json").read_text())
    budget = dict(declared["gradient_budget"])
    subjects_list = declared["subjects"]
    if args.preview:
        budget["repeats"] = 1
        subjects_list = [16]
    stamp = provenance(ROOT)
    checkpoint = Checkpoint({k: stamp.get(k) for k in ("head", "working_tree_dirty")},
                            "neural_fit_scaling_in_rhs" + ("_preview" if args.preview else ""))
    cases, fits = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tier, spec in declared["tiers"].items():
            if args.only and tier != args.only:
                continue
            for q in declared["q"]:
                model = tmp / f"{tier}_q{q}.model.json"
                weights = in_rhs_model(model, spec["hidden"], q, declared)
                if weights != spec["weights"]:
                    sys.exit(f"{tier} built {weights} weights, not the declared {spec['weights']}")
                for subjects in subjects_list:
                    events = tmp / f"{tier}_q{q}_n{subjects}.events.json"
                    in_rhs_events(model, events, declared, tier, q, subjects)
                    arms = []
                    for label, arm_spec in declared["gradient_arms"].items():
                        if tier not in arm_spec["tiers"]:
                            continue
                        allowed = arm_spec["subjects"]
                        if isinstance(allowed, dict):
                            allowed = allowed[tier]
                        if not args.preview and subjects not in allowed:
                            continue
                        arm = label.removesuffix("_rodas4_jet")
                        extra = (("--higher-order", arm_spec["higher_order"])
                                 if "higher_order" in arm_spec else ())
                        result = checkpoint.get(
                            f"{tier} q{q} n{subjects} {label}",
                            lambda: gradient_arm(model, events, arm, budget, budget["threads"],
                                                 label, extra))
                        print(tier, q, subjects, label, result["status"],
                              result.get("median_seconds"), flush=True)
                        arms.append(result)
                    cases.append({"tier": tier, "weights": spec["weights"], "q": q,
                                  "subjects": subjects, "arms": arms})
                if q == 2 and tier in declared["fits"]["max_iterations"] and not args.preview:
                    events = tmp / f"{tier}_q2_n50.events.json"
                    prior = tmp / f"{tier}.prior.json"
                    weight_prior(model, prior, declared["fits"]["weight_prior_sd"], "FLUX_")
                    iterations = declared["fits"]["max_iterations"][tier]
                    entry = {"tier": tier, "weights": spec["weights"], "max_iterations": iterations,
                             "network_forward": checkpoint.get(
                                 f"{tier} fit network_forward",
                                 lambda: fit(model, events, [], declared["fits"]["timeout_seconds"],
                                             prior, declared["fits"]["memory_budget_bytes"],
                                             iterations))}
                    print(tier, "fit", json.dumps(entry), flush=True)
                    fits.append(entry)
    if args.only:
        print(json.dumps({"cases": cases, "fits": fits}, indent=1)[:4000])
        return
    by = lambda case, arm: next((a for a in case["arms"] if a["arm"] == arm), None)  # noqa: E731
    h1 = []
    for case in cases:
        nf = by(case, "network_forward")
        if not nf or nf["status"] != "ok":
            continue
        for against, limit in (("forward_jet_rodas4_jet", 1e-9), ("closure", 1e-6)):
            other = by(case, against)
            if other and other["status"] == "ok":
                h1.append({"case": f"{case['tier']} q{case['q']} n{case['subjects']}",
                           "against": against, "worst": worst(nf["gradient"], other["gradient"]),
                           "limit": limit})
    h2 = []
    for case in cases:
        if case["tier"] != "i265":
            continue
        nf, fj = by(case, "network_forward"), by(case, "forward_jet")
        entry = {"case": f"q{case['q']} n{case['subjects']}", "forward_jet": fj["status"]}
        if fj["status"] == "ok" and nf["status"] == "ok":
            entry["time_ratio"] = nf["median_seconds"] / fj["median_seconds"]
            entry["rss_ratio"] = nf["peak_rss_bytes"] / fj["peak_rss_bytes"]
            entry["passed"] = entry["time_ratio"] <= 0.25 and entry["rss_ratio"] <= 0.1
        else:
            entry["passed"] = nf["status"] == "ok" and fj["status"] in ("timeout",
                                                                        "memory_budget")
        h2.append(entry)
    h3 = []
    for q in declared["q"]:
        for subjects in subjects_list:
            points = [(c["weights"], by(c, "network_forward")["median_seconds"]) for c in cases
                      if c["q"] == q and c["subjects"] == subjects and c["tier"] != "i33"
                      and by(c, "network_forward")["status"] == "ok"]
            value = slope(points) if len(points) == 3 else None
            h3.append({"case": f"q{q} n{subjects}", "slope": value,
                       "passed": value is not None and value <= 1.3})
    h4 = []
    for entry in fits:
        nf = entry["network_forward"]
        if entry["tier"] == "i33":
            ok = nf["status"] == "ok" and nf["stop"] in ("converged", "noise_floor", "no_step")
        else:
            ok = nf["status"] == "ok" and nf["iterations"] >= entry["max_iterations"]
        h4.append({"tier": entry["tier"], "passed": ok})
    gates = {
        "H1_agreement": {"rows": h1, "passed": bool(h1) and all(r["worst"] <= r["limit"]
                                                               for r in h1)},
        "H2_cost_at_265": {"rows": h2, "passed": bool(h2) and all(r["passed"] for r in h2)},
        "H3_scaling": {"rows": h3, "passed": all(r["passed"] for r in h3)},
        "H4_fits": {"rows": h4, "passed": bool(h4) and all(r["passed"] for r in h4)},
    }
    failures = sum(1 for c in cases for a in c["arms"] if a["status"] != "ok") + \
        sum(1 for f in fits if f["network_forward"]["status"] != "ok")
    failed_subjects = sum(a.get("failed_subjects", 0) for c in cases for a in c["arms"])
    gaps = [dict(row, case=f"{c['tier']} q{c['q']} n{c['subjects']}") for c in cases
            for row in stepper_gaps({a["arm"]: a["gradient"] for a in c["arms"]
                                     if a["status"] == "ok"})]
    for case in cases:
        for arm in case["arms"]:
            arm.pop("parameters", None)
            if "gradient" in arm:
                arm["gradient_norm"] = math.sqrt(sum(v * v for v in arm.pop("gradient")))
    report = {"schema": "mantra.neural-fit-scaling-in-rhs-report/v1", "provenance": stamp,
              "preview": args.preview, "predeclared": declared, "cases": cases, "fits": fits,
              "gates": gates, "stepper_gaps": gaps, "failed_arms_and_fits": failures,
              "failed_subjects": failed_subjects}
    out = (ROOT / "target/neural_fit_scaling_in_rhs_preview.json" if args.preview
           else STUDY / "reports/neural_fit_scaling_in_rhs.json")
    write(out, report)
    print(out, json.dumps({k: v["passed"] for k, v in gates.items()}))


def in_rhs_stepper_gaps():
    """`predeclared_in_rhs_rerun.json`'s stepper gaps: the declared run's i33 gradients, from that
    run's own checkpoint, compared pairwise into `reports/neural_fit_scaling_in_rhs_stepper_gaps.json`."""
    run = json.loads((STUDY / "reports/neural_fit_scaling_in_rhs.json").read_text())
    saved = json.loads((ROOT / "target/neural_fit_scaling_in_rhs.checkpoint.json").read_text())
    if (saved["stamp"]["head"] != run["provenance"]["head"]
            or saved["stamp"]["working_tree_dirty"] or run["provenance"]["working_tree_dirty"]):
        sys.exit("the checkpoint is not the declared run's: its stamp is " + json.dumps(saved["stamp"]))
    rows = []
    for case in run["cases"]:
        key = f"{case['tier']} q{case['q']} n{case['subjects']}"
        gradients = {}
        for arm in case["arms"]:
            if arm["status"] != "ok":
                continue
            gradient = saved["done"][f"{key} {arm['arm']}"]["gradient"]
            # The checkpoint's gradient is the one the report summarized.
            if math.sqrt(sum(v * v for v in gradient)) != arm["gradient_norm"]:
                sys.exit(f"{key} {arm['arm']}: the checkpoint's gradient is not the report's")
            gradients[arm["arm"]] = gradient
        rows += [dict(row, case=key) for row in stepper_gaps(gradients)]
    write(STUDY / "reports/neural_fit_scaling_in_rhs_stepper_gaps.json",
          {"schema": "mantra.neural-fit-scaling-in-rhs-stepper-gaps/v1",
           "provenance": provenance(ROOT), "run_provenance": run["provenance"], "rows": rows})
    print(json.dumps(rows, indent=1))


def in_rhs_rerun():
    """`predeclared_in_rhs_rerun.json`: the arms the declared run's per-process budget stopped,
    under a budget per evaluation, into `reports/neural_fit_scaling_in_rhs_rerun.json`."""
    declared = json.loads((STUDY / "predeclared_in_rhs.json").read_text())
    rerun = json.loads((STUDY / "predeclared_in_rhs_rerun.json").read_text())
    run = json.loads((STUDY / "reports/neural_fit_scaling_in_rhs.json").read_text())
    budget = dict(rerun["budget"])
    budget["timeout_seconds"] = budget["seconds_per_evaluation"] * (1 + budget["repeats"])
    stamp = provenance(ROOT)
    checkpoint = Checkpoint({k: stamp.get(k) for k in ("head", "working_tree_dirty")},
                            "neural_fit_scaling_in_rhs_rerun")
    case_of = lambda e: next(c for c in run["cases"]  # noqa: E731
                             if (c["tier"], c["q"], c["subjects"]) ==
                             (e["tier"], e["q"], e["subjects"]))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for entry in [rerun["identity_check"], *rerun["arms"]]:
            tier, q, subjects = entry["tier"], entry["q"], entry["subjects"]
            model = tmp / f"{tier}_q{q}.model.json"
            in_rhs_model(model, declared["tiers"][tier]["hidden"], q, declared)
            events = tmp / f"{tier}_q{q}_n{subjects}.events.json"
            in_rhs_events(model, events, declared, tier, q, subjects)
            result = checkpoint.get(
                f"{tier} q{q} n{subjects} {entry['arm']}",
                lambda: gradient_arm(model, events, entry["arm"], budget, budget["threads"]))
            print(tier, q, subjects, entry["arm"], result["status"], result.get("median_seconds"),
                  flush=True)
            result = {k: v for k, v in result.items() if k != "parameters"}
            if "gradient" in result:
                result["gradient_norm"] = math.sqrt(sum(v * v for v in result.pop("gradient")))
            results.append(dict(result, tier=tier, q=q, subjects=subjects))
    check, arms = results[0], results[1:]
    recorded = next(a for a in case_of(rerun["identity_check"])["arms"]
                    if a["arm"] == rerun["identity_check"]["arm"])
    identity = {"recorded_gradient_norm": recorded["gradient_norm"],
                "rerun_gradient_norm": check.get("gradient_norm"),
                "passed": check.get("gradient_norm") == recorded["gradient_norm"]}
    nf = lambda c: next(a for a in c["arms"] if a["arm"] == "network_forward")  # noqa: E731
    points = []
    for c in run["cases"]:
        if c["q"] == 2 and c["subjects"] == 200 and c["tier"] in ("i67", "i265"):
            if nf(c)["status"] == "ok":
                points.append((c["weights"], nf(c)["median_seconds"]))
    late = next(a for a in arms if (a["tier"], a["arm"]) == ("i981", "network_forward"))
    if late["status"] == "ok":
        points.append((declared["tiers"]["i981"]["weights"], late["median_seconds"]))
    value = slope(points) if len(points) == 3 and identity["passed"] else None
    h3 = {"case": "q2 n200", "slope": value, "passed": value is not None and value <= 1.3,
          "declared_verdict": run["gates"]["H3_scaling"]["passed"]}
    ratios = []
    for a in arms:
        if a["arm"] != "forward_jet":
            continue
        mine = nf(case_of(a))
        row = {"case": f"{a['tier']} q{a['q']} n{a['subjects']}", "forward_jet": a["status"]}
        if a["status"] == "ok" and mine["status"] == "ok":
            row["time_ratio"] = mine["median_seconds"] / a["median_seconds"]
            row["rss_ratio"] = mine["peak_rss_bytes"] / a["peak_rss_bytes"]
        ratios.append(row)
    report = {"schema": "mantra.neural-fit-scaling-in-rhs-rerun-report/v1", "provenance": stamp,
              "run_provenance": run["provenance"], "declared": rerun, "identity_check": identity,
              "arms": arms, "H3_with_rerun": h3, "forward_jet_i67": ratios}
    write(STUDY / "reports/neural_fit_scaling_in_rhs_rerun.json", report)
    print(json.dumps({"identity": identity, "H3_with_rerun": h3, "forward_jet_i67": ratios}))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run one tier (a quick look; the report is not written)")
    parser.add_argument("--in-rhs", action="store_true",
                        help="run predeclared_in_rhs.json (networks inside the right-hand side)")
    parser.add_argument("--preview", action="store_true",
                        help="with --in-rhs: 16 subjects, one repeat, no fits, into target/")
    parser.add_argument("--in-rhs-rerun", action="store_true",
                        help="run predeclared_in_rhs_rerun.json's arms after the in-RHS study")
    parser.add_argument("--in-rhs-stepper-gaps", action="store_true",
                        help="compare the in-RHS run's i33 gradients pairwise from its checkpoint")
    args = parser.parse_args()
    if args.in_rhs_stepper_gaps:
        in_rhs_stepper_gaps()
        return
    if args.in_rhs_rerun:
        in_rhs_rerun()
        return
    if args.in_rhs:
        in_rhs(args)
        return
    if args.preview:
        sys.exit("--preview is defined for --in-rhs only")
    declared = json.loads((STUDY / "predeclared.json").read_text())
    tiers = declared["tiers"]
    budget = declared["gradient_budget"]
    cases, fits = [], []
    stamp = provenance(ROOT)
    checkpoint = Checkpoint({k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for t_index, (tier, spec) in enumerate(tiers.items()):
            if args.only and tier != args.only:
                continue
            for q in declared["q"]:
                model = tmp / f"{tier}_q{q}.model.json"
                build_model(model, spec["hidden"], q, declared)
                for subjects in declared["subjects"]:
                    events = tmp / f"{tier}_q{q}_n{subjects}.events.json"
                    simulate(model, events, subjects, 1030 + t_index * 10 + q * 100 + subjects)
                    arms = []
                    for arm, arm_tiers in declared["gradient_arms"].items():
                        if tier not in arm_tiers:
                            continue
                        threads = (budget["threads_forward_jet_t1024"]
                                   if arm == "forward_jet" and tier == "t1024" else budget["threads"])
                        result = checkpoint.get(
                            f"{tier} q{q} n{subjects} {arm}",
                            lambda: gradient_arm(model, events, arm, budget, threads))
                        print(tier, q, subjects, arm, result["status"],
                              result.get("median_seconds"), flush=True)
                        arms.append(result)
                    cases.append({"tier": tier, "weights": spec["weights"], "q": q,
                                  "subjects": subjects, "arms": arms})
                if q == 3 and tier in ("t32", "t64", "t256"):
                    events = tmp / f"{tier}_q3_n50.events.json"
                    timeout = declared["fits"]["timeout_seconds"]
                    prior = tmp / f"{tier}.prior.json"
                    weight_prior(model, prior, declared["fits"]["weight_prior_sd"])
                    memory = declared["fits"]["memory_budget_bytes"]
                    entry = {"tier": tier, "weights": spec["weights"],
                             "network_reverse": checkpoint.get(
                                 f"{tier} fit network_reverse",
                                 lambda: fit(model, events, [], timeout, prior, memory))}
                    if tier != "t256":
                        entry["full_closure"] = checkpoint.get(
                            f"{tier} fit full_closure",
                            lambda: fit(model, events, [
                                "--laplace-gradient-backend", "full-implicit-closure"],
                                timeout, prior, memory))
                    print(tier, "fits", json.dumps(entry), flush=True)
                    fits.append(entry)
    if args.only:
        print(json.dumps({"cases": cases, "fits": fits}, indent=1)[:4000])
        return
    by = lambda case, arm: next((a for a in case["arms"] if a["arm"] == arm), None)  # noqa: E731
    g1 = []
    for case in cases:
        nr, fj, cl = by(case, "network_reverse"), by(case, "forward_jet"), by(case, "closure")
        if nr and nr["status"] == "ok":
            if fj and fj["status"] == "ok":
                g1.append({"case": f"{case['tier']} q{case['q']} n{case['subjects']}",
                           "against": "forward_jet", "worst": worst(nr["gradient"], fj["gradient"]),
                           "limit": 1e-9})
            if cl and cl["status"] == "ok":
                g1.append({"case": f"{case['tier']} q{case['q']} n{case['subjects']}",
                           "against": "closure", "worst": worst(nr["gradient"], cl["gradient"]),
                           "limit": 1e-8})
    g2 = []
    for case in cases:
        if case["tier"] != "t256":
            continue
        nr, fj = by(case, "network_reverse"), by(case, "forward_jet")
        entry = {"case": f"q{case['q']} n{case['subjects']}", "forward_jet": fj["status"]}
        if fj["status"] == "ok" and nr["status"] == "ok":
            entry["time_ratio"] = nr["median_seconds"] / fj["median_seconds"]
            entry["rss_ratio"] = nr["peak_rss_bytes"] / fj["peak_rss_bytes"]
            entry["passed"] = entry["time_ratio"] <= 0.25 and entry["rss_ratio"] <= 0.1
        else:
            entry["passed"] = nr["status"] == "ok" and fj["status"] in ("timeout",
                                                                        "memory_budget")
        g2.append(entry)
    g3 = []
    for q in declared["q"]:
        for subjects in declared["subjects"]:
            points = [(c["weights"], by(c, "network_reverse")["median_seconds"]) for c in cases
                      if c["q"] == q and c["subjects"] == subjects and c["tier"] != "t32"
                      and by(c, "network_reverse")["status"] == "ok"]
            value = slope(points) if len(points) == 3 else None
            g3.append({"case": f"q{q} n{subjects}", "slope": value,
                       "passed": value is not None and value <= 1.3})
    g4 = []
    for entry in fits:
        nr = entry["network_reverse"]
        if "full_closure" in entry:
            cl = entry["full_closure"]
            ok = (nr["status"] == "ok" and cl["status"] == "ok"
                  and nr["converged"] == cl["converged"]
                  and abs(nr["objective"] - cl["objective"]) <= 1e-6 * abs(cl["objective"]))
        else:
            ok = nr["status"] == "ok"
        g4.append({"tier": entry["tier"], "passed": ok})
    failures = sum(1 for c in cases for a in c["arms"] if a["status"] != "ok") + \
        sum(1 for f in fits for k in ("network_reverse", "full_closure")
            if k in f and f[k]["status"] != "ok")
    failed_subjects = sum(a.get("failed_subjects", 0) for c in cases for a in c["arms"])
    gates = {
        "G1_agreement": {"rows": g1, "passed": all(r["worst"] <= r["limit"] for r in g1)},
        "G2_cost_at_256": {"rows": g2, "passed": all(r["passed"] for r in g2)},
        "G3_scaling": {"rows": g3, "passed": all(r["passed"] for r in g3)},
        "G4_fits": {"rows": g4, "passed": all(r["passed"] for r in g4)},
    }
    for case in cases:
        for arm in case["arms"]:
            arm.pop("parameters", None)
            if "gradient" in arm:
                arm["gradient_norm"] = math.sqrt(sum(v * v for v in arm.pop("gradient")))
    report = {"schema": "mantra.neural-fit-scaling-report/v1", "provenance": stamp,
              "predeclared": declared, "cases": cases, "fits": fits, "gates": gates,
              "failed_arms_and_fits": failures, "failed_subjects": failed_subjects}
    write(STUDY / "reports/neural_fit_scaling.json", report)
    print(json.dumps({k: v["passed"] for k, v in gates.items()}))


if __name__ == "__main__":
    main()
