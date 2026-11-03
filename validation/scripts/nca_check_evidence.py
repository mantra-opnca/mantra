"""NCA predictive check evidence (issue #87, validation/nca_check/README.md).

A two-dose population (IV bolus, IV infusion and extravascular groups; actual times jittered from
nominal ones; troughs and late samples below the limit; one missing and one excluded record) is
simulated once from `fixtures/one_compartment_multi_route.model.json` as the observed data, then
200 times as the check's replicates. `mantra nca-check` runs three declared recipes on it (first
dose on actual time, each dose on nominal time with linear trapezoids and substituted limits, the
last dose in a declared window) and a misspecified control (clearance 1.6 times the truth's), each
from MANTRA's sampled reducers. An independent NumPy oracle forms every profile, below-limit
treatment, metric, statistic, interval and percentile from the event document and the simulation
report alone, and every number of each summary is compared with it. Requests the check must refuse
are run and their messages kept. The figures are drawn with `mantra plot nca-check`.

    python3 validation/scripts/nca_check_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

MODEL = "fixtures/one_compartment_multi_route.model.json"
SUBJECTS = 36
LLOQ = 0.1
REPLICATES = 200
SEED = 87
OBSERVED_SEED = 3087
DOSE_TIMES = [0.0, 24.0]
SAMPLES = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0]
TOLERANCE = 1e-9
MANTRA_METRICS = ["cmax", "tmax", "cmin", "tmin", "clast", "tlast", "auclast"]


def run(binary, *args, check=True):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if check and completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


# --- The population -------------------------------------------------------------------------


GROUPS = [
    {"name": "IV bolus", "administration": "iv", "amount": 100.0},
    {"name": "IV infusion (1 h)", "administration": "iv", "amount": 100.0, "duration": 1.0},
    {"name": "extravascular", "administration": "extravascular", "amount": 200.0},
]


def jitter(i, k):
    return 0.02 * (((i * 7 + k * 3) % 5) - 2)


def events(values, nominal=True):
    """The event document: per subject two doses with eight samples after each, a trough at the
    second dose (before it) and a last sample 24 h after it. `values(subject, row)` gives each
    sample's value, `None` for below the limit; one record is missing and one excluded."""
    records = []
    row = 0
    for i in range(SUBJECTS):
        subject = f"s{i + 1:02d}"
        group = GROUPS[i % 3]
        k = 0

        def sample(t_nominal, t_actual, order=None):
            nonlocal row, k
            record = {"subject": subject, "time": t_actual, "order": order, "source_row": row}
            if nominal:
                record["nominal_time"] = t_nominal
            if subject == "s05" and t_nominal == 4.0:
                record["kind"] = "missing_observation"
            elif subject == "s07" and t_nominal == 30.0:
                record.update({"kind": "excluded_observation", "value": 1.0,
                               "reason": "sample handling deviation"})
            else:
                v = values(subject, row)
                if v is None:
                    record.update({"kind": "censored_observation", "lloq": LLOQ})
                else:
                    record.update({"kind": "observation", "value": v})
            records.append(record)
            row += 1
            k += 1

        for d, dose_time in enumerate(DOSE_TIMES):
            if d > 0:
                # The trough, taken before the dose at the same time.
                sample(dose_time, dose_time, order=0)
            dose = {"subject": subject, "time": dose_time, "order": 1 if d > 0 else 0, "source_row": row,
                    "kind": "dose", "administration": group["administration"], "amount": group["amount"]}
            if "duration" in group:
                dose["duration"] = group["duration"]
            if nominal:
                dose["nominal_time"] = dose_time
            records.append(dose)
            row += 1
            for t in SAMPLES:
                sample(dose_time + t, round(dose_time + t + jitter(i, k), 6))
        sample(48.0, round(48.0 + jitter(i, k), 6))
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }


def population(binary, layer, scratch):
    design = scratch / "design.events.json"
    write_json(design, events(lambda s, r: 1.0))
    once = scratch / "truth_once.json"
    run(binary, "simulate", MODEL, str(design), "--replicates", "1", "--seed", str(OBSERVED_SEED),
        "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}

    def observed(subject, row):
        v = drawn[(subject, row)]
        return None if v < LLOQ else float(f"{v:.6g}")

    path = layer / "fixtures" / "observed.events.json"
    write_json(path, events(observed))
    return path


def misspecified_model(layer):
    model = json.loads(Path(MODEL).read_text())
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == "CL":
            p["value"] = p["value"] * 1.6
    model["scientific_model"]["id"] = model["scientific_model"]["id"] + "_cl_misspecified"
    path = layer / "fixtures" / "misspecified.model.json"
    write_json(path, model)
    return path


# --- The requests ---------------------------------------------------------------------------


def request(**overrides):
    base = {
        "schema_version": "mantra.nca-check-request/v1alpha1",
        "time": "actual",
        "profiles": {"doses": "first", "end": {"kind": "next_dose"}},
        "metrics": [{"metric": m, "provider": "mantra"} for m in MANTRA_METRICS],
        "integration": "linear_up_log_down",
        "blq": {"predose": "zero", "postdose": "exclude", "terminal": "exclude"},
        "simulated_lloq": LLOQ,
        "iv_bolus_c0": "none",
        "statistics": [{"kind": "quantile", "probability": 0.05}, {"kind": "quantile", "probability": 0.5},
                       {"kind": "quantile", "probability": 0.95}, {"kind": "mean"}, {"kind": "geometric_mean"}],
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_profiles": 5,
        "design_assumptions": "two doses 24 h apart as recorded; samples at the recorded times; no dropout",
        "failure_policy": "keep_in_denominator",
    }
    base.update(overrides)
    return base


CHECKS = [
    ("first_dose", "First dose, actual time, linear-up/log-down; below-limit values excluded after the dose",
     request()),
    ("each_dose_nominal",
     "Each dose, nominal time, linear trapezoid; trough zero, a below-limit value inside the profile at half "
     "the limit, a trailing one zero",
     request(time="nominal", profiles={"doses": "each", "end": {"kind": "next_dose"}},
             integration="linear_trapezoid",
             blq={"predose": "zero", "postdose": "half_lloq", "terminal": "zero"})),
    ("last_dose_window",
     "Last dose, a declared 12 h window, linear-up/log-down; below-limit values at the limit over the square "
     "root of two",
     request(profiles={"doses": "last", "end": {"kind": "duration", "length": 12.0}},
             blq={"predose": "lloq_over_sqrt2", "postdose": "lloq_over_sqrt2", "terminal": "exclude"})),
]


# --- The oracle -----------------------------------------------------------------------------


def q7(values, p):
    return float(np.quantile(np.asarray(values, dtype=float), p, method="linear"))


def oracle_profiles(doc, req):
    """Profiles keyed by id: (route, [(key, time, value)], missing, excluded)."""
    by_subject = {}
    for r in doc["records"]:
        by_subject.setdefault(r["subject"], []).append(r)
    out = {}
    for subject, records in by_subject.items():
        doses = []
        for r in records:
            if r["kind"] != "dose":
                continue
            if doses and doses[-1]["time"] == r["time"]:
                raise AssertionError("one dose per time in this design")
            doses.append(r)
        chosen = {"first": [0], "last": [len(doses) - 1], "each": list(range(len(doses)))}[req["profiles"]["doses"]]
        for k in chosen:
            dose = doses[k]
            nxt = doses[k + 1]["time"] if k + 1 < len(doses) else math.inf
            end = req["profiles"]["end"]
            if end["kind"] == "next_dose":
                lo, hi, inclusive = dose["time"], nxt, False
            elif end["kind"] == "last_record":
                lo, hi, inclusive = dose["time"], math.inf, False
            else:
                stop = dose["time"] + end["length"]
                lo, hi, inclusive = (dose["time"], nxt, False) if nxt <= stop else (dose["time"], stop, True)
            values, missing, excluded = [], 0, 0
            for r in records:
                t = r["time"]
                if not (t >= lo and (t < hi or (inclusive and t == hi))):
                    continue
                if r["kind"] == "missing_observation":
                    missing += 1
                    continue
                if r["kind"] == "excluded_observation":
                    excluded += 1
                    continue
                if r["kind"] == "observation":
                    v = ("value", r["value"])
                elif r["kind"] == "censored_observation":
                    v = ("below", r.get("lloq"))
                else:
                    continue
                time = t - dose["time"] if req["time"] == "actual" else r["nominal_time"] - dose["nominal_time"]
                values.append(((subject, r["source_row"]), time, v))
            if values:
                route = ("iv_bolus" if dose["administration"] == "iv" and "duration" not in dose and "rate" not in dose
                         else "iv_infusion" if dose["administration"] == "iv" else "extravascular")
                out[f"{subject}#{k + 1}"] = {"route": route, "records": values, "missing": missing,
                                             "excluded": excluded}
    return out


def treat(values, rule):
    """(samples or reason, counts) by opnca's positions: predose at or before the dose, terminal
    with no quantifiable value later, postdose otherwise."""
    values = sorted(values, key=lambda v: v[0])
    counts = {"predose": 0, "postdose": 0, "terminal": 0, "substituted": 0, "excluded": 0}
    times = [v[0] for v in values]
    if len(set(times)) != len(times):
        return "duplicate_times", counts
    samples = []
    for i, (t, (kind, x)) in enumerate(values):
        if kind == "value":
            samples.append((t, x))
            continue
        later = any(k == "value" for _, (k, _) in values[i + 1:])
        position = "predose" if t <= 0 else ("postdose" if later else "terminal")
        counts[position] += 1
        treatment = rule[position]
        if treatment == "exclude":
            counts["excluded"] += 1
            continue
        if treatment == "zero":
            y = 0.0
        else:
            if x is None:
                return "below_limit_without_limit", counts
            y = x / 2 if treatment == "half_lloq" else x / math.sqrt(2)
        counts["substituted"] += 1
        samples.append((t, y))
    return samples, counts


def area(samples, rule):
    total = 0.0
    for (t1, y1), (t2, y2) in zip(samples, samples[1:]):
        dt = t2 - t1
        if rule == "linear_up_log_down" and y1 > y2 and y2 > 0:
            total += (y1 - y2) * dt / math.log(y1 / y2)
        else:
            total += 0.5 * (y1 + y2) * dt
    return total


def metric(name, samples, route, rule):
    """(value or None, reason or 'ok', flags)."""
    if isinstance(samples, str):
        return None, samples, []
    if len(samples) < 2:
        return None, "empty_window", []
    if name in ("cmax", "tmax", "cmin", "tmin"):
        ys = [y for _, y in samples]
        target = max(ys) if name in ("cmax", "tmax") else min(ys)
        first = next(t for t, y in samples if y == target)
        return (target if name[0] == "c" else first), "ok", []
    positive = [(t, y) for t, y in samples if y > 0]
    if not positive:
        return None, "no_positive_sample", []
    tlast, clast = positive[-1]
    if name == "clast":
        return clast, "ok", []
    if name == "tlast":
        return tlast, "ok", []
    to_last = [s for s in samples if s[0] <= tlast]
    flags = ["leading_area_missing"] if route == "iv_bolus" and samples[0][0] > 0 else []
    if len(to_last) == 1:
        return None, "one_sample_to_tlast", flags
    return area(to_last, rule), "ok", flags


def statistic(values, stat, minimum):
    if len(values) < minimum:
        return None
    if stat["kind"] == "quantile":
        return q7(values, stat["probability"])
    if stat["kind"] == "mean":
        return fold(values) / len(values)
    if any(v <= 0 for v in values):
        return None
    return math.exp(fold(math.log(v) for v in values) / len(values))


def fold(values):
    """A left-to-right sum, as MANTRA forms a mean (Python's `sum` compensates since 3.12, and a
    percentile counts exact ties, so the last bit matters)."""
    total = 0.0
    for v in values:
        total += v
    return total


def percentile(observed, values):
    if not values:
        return None
    below = sum(v < observed for v in values)
    ties = sum(v == observed for v in values)
    return (below + 0.5 * ties) / len(values)


def oracle(doc, simulation, req):
    profiles = oracle_profiles(doc, req)
    replicates = simulation["provenance"]["replicates"]
    sim = {}
    for r in simulation["records"]:
        if r.get("grid"):
            continue
        sim[(r["subject"], r["source_row"], r["replicate"])] = r
    lloq = req.get("simulated_lloq")
    observed_samples, simulated_samples = {}, {}
    for pid, p in profiles.items():
        observed_samples[pid] = treat([(t, v) for _, t, v in p["records"]], req["blq"])
        for rep in range(replicates):
            values, absent = [], False
            for key, t, v in p["records"]:
                own = v[1] if v[0] == "below" else None
                s = sim.get((key[0], key[1], rep))
                if s is None or s.get("simulated_observation") is None and s["record_state"] != "censored":
                    absent = True
                    break
                if s["record_state"] == "censored":
                    values.append((t, ("below", own if own is not None else lloq)))
                elif lloq is not None and s["simulated_observation"] < lloq:
                    values.append((t, ("below", lloq)))
                else:
                    values.append((t, ("value", s["simulated_observation"])))
            simulated_samples[(pid, rep)] = ("simulation_absent", None) if absent else treat(values, req["blq"])
    out = {"profiles": {pid: {"blq": observed_samples[pid][1], "missing": p["missing"], "excluded": p["excluded"],
                              "route": p["route"], "records": len(p["records"])}
                        for pid, p in profiles.items()},
           "metrics": {}}
    for m in req["metrics"]:
        name = m["metric"]
        obs = {pid: metric(name, observed_samples[pid][0], profiles[pid]["route"], req["integration"])
               for pid in profiles}
        reps = [{pid: metric(name, simulated_samples[(pid, rep)][0], profiles[pid]["route"], req["integration"])
                 for pid in profiles} for rep in range(replicates)]
        obs_values = [v[0] for v in obs.values() if v[0] is not None]
        not_est = {}
        for v in obs.values():
            if v[0] is None:
                not_est[v[1]] = not_est.get(v[1], 0) + 1
        sim_not_est = {}
        for rep in reps:
            for v in rep.values():
                if v[0] is None:
                    sim_not_est[v[1]] = sim_not_est.get(v[1], 0) + 1
        counts = [sum(v[0] is not None for v in rep.values()) for rep in reps]
        stats = []
        for s in req["statistics"]:
            time_geo = s["kind"] == "geometric_mean" and name in ("tmax", "tmin", "tlast")
            o = None if time_geo else statistic(obs_values, s, req["minimum_profiles"])
            rv = [None if time_geo else statistic([v[0] for v in rep.values() if v[0] is not None], s,
                                                   req["minimum_profiles"]) for rep in reps]
            defined = [v for v in rv if v is not None]
            lo = (1 - req["interval"]) / 2
            stats.append({
                "observed": o,
                "replicate_values": rv,
                "median": q7(defined, 0.5) if defined else None,
                "lower": q7(defined, lo) if defined else None,
                "upper": q7(defined, 1 - lo) if defined else None,
                "observed_percentile": percentile(o, defined) if o is not None and defined else None,
            })
        per_profile = {}
        for pid in profiles:
            values = [rep[pid][0] for rep in reps if rep[pid][0] is not None]
            lo = (1 - req["interval"]) / 2
            per_profile[pid] = {
                "observed": obs[pid],
                "defined": len(values),
                "median": q7(values, 0.5) if values else None,
                "lower": q7(values, lo) if values else None,
                "upper": q7(values, 1 - lo) if values else None,
                "percentile": percentile(obs[pid][0], values) if obs[pid][0] is not None and values else None,
            }
        out["metrics"][name] = {"estimable": len(obs_values), "not_estimable": not_est,
                                "simulated_not_estimable": sim_not_est, "range": [min(counts), max(counts)],
                                "statistics": stats, "profiles": per_profile}
    return out


# --- Comparison -----------------------------------------------------------------------------


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def compare(summary, expected):
    compared, mismatches = 0, []

    def check(what, a, b):
        nonlocal compared
        compared += 1
        same = a == b if isinstance(a, (str, list, dict)) or isinstance(b, (str, list, dict)) else close(a, b)
        if not same:
            mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")

    ids = {p["id"] for p in summary["profiles"]}
    check("profiles", sorted(ids), sorted(expected["profiles"]))
    for p in summary["profiles"]:
        e = expected["profiles"].get(p["id"])
        if e is None:
            continue
        check(f"{p['id']} below-limit counts", p["blq"], e["blq"])
        check(f"{p['id']} missing", p["missing"], e["missing"])
        check(f"{p['id']} excluded", p["excluded"], e["excluded"])
        check(f"{p['id']} route", p["route"]["kind"], e["route"])
        check(f"{p['id']} records", p["records"], e["records"])
    for m in summary["metrics"]:
        e = expected["metrics"][m["metric"]]
        name = m["metric"]
        check(f"{name} estimable", m["observed_estimable"], e["estimable"])
        check(f"{name} not estimable", m["observed_not_estimable"], e["not_estimable"])
        check(f"{name} simulated not estimable", m["simulated_not_estimable"], e["simulated_not_estimable"])
        check(f"{name} estimable range", m["simulated_estimable_range"], e["range"])
        for i, (o, s) in enumerate(zip(m["observed"], m["simulated"])):
            es = e["statistics"][i]
            check(f"{name} statistic {i} observed", o.get("value"), es["observed"])
            for r, (a, b) in enumerate(zip(s["replicate_values"], es["replicate_values"])):
                check(f"{name} statistic {i} replicate {r}", a, b)
            for field in ("median", "lower", "upper", "observed_percentile"):
                check(f"{name} statistic {i} {field}", s.get(field), es[field])
        for p in m["profiles"]:
            ep = e["profiles"][p["profile"]]
            check(f"{name} {p['profile']} observed", p["observed"].get("value"), ep["observed"][0])
            check(f"{name} {p['profile']} status", p["observed"]["status"], ep["observed"][1])
            check(f"{name} {p['profile']} flags", p["observed"].get("flags", []), ep["observed"][2])
            check(f"{name} {p['profile']} defined", p["defined_replicates"], ep["defined"])
            for field in ("median", "lower", "upper", "percentile"):
                check(f"{name} {p['profile']} {field}", p.get(field), ep[field])
    return compared, mismatches


def calibration(summary):
    """Per metric: the observed median's place among the replicates', and the profiles outside
    their own interval."""
    rows = []
    lo = (1 - summary["request"]["interval"]) / 2
    median_index = next(i for i, s in enumerate(summary["request"]["statistics"])
                        if s["kind"] == "quantile" and s["probability"] == 0.5)
    for m in summary["metrics"]:
        pcts = [p["percentile"] for p in m["profiles"] if p.get("percentile") is not None]
        rows.append({
            "metric": m["metric"],
            "observed_median": m["observed"][median_index].get("value"),
            "simulated_median_interval": [m["simulated"][median_index].get("lower"),
                                          m["simulated"][median_index].get("upper")],
            "observed_median_percentile": m["simulated"][median_index].get("observed_percentile"),
            "profiles": len(pcts),
            "outside_interval": sum(p < lo or p > 1 - lo for p in pcts),
        })
    return rows


# --- Main -----------------------------------------------------------------------------------


def nca_check(binary, model, events_path, simulation, req, requests, name):
    req_path = requests / f"{name}.json"
    write_json(req_path, req)
    out = requests.parent.parent / "reports" / "summaries" / f"{name}.json"
    run(binary, "nca-check", str(model), str(events_path), "--simulation", str(simulation),
        "--request", str(req_path), "--output", str(out))
    return json.loads(out.read_text())


def figures(binary, summary_path, layer, name):
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    made = []
    for view in ("statistics", "percentiles"):
        spec = summary_path.parent / f"{name}_{view}.figure.json"
        run(binary, "plot", "nca-check", str(summary_path), "--view", view, "--output", str(spec))
        png = assets / f"{name}_{view}.png"
        run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(png),
            "--width", "1000", "--height", "820")
        spec.unlink()
        made.append(png.relative_to(layer).as_posix())
    return made


def refusals(binary, layer, observed_path, simulation, misspecified, scratch):
    cases = []

    def refused(name, args, phrase, env=None):
        completed = subprocess.run([binary, *args], capture_output=True, text=True, env=env)
        message = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else ""
        cases.append({"case": name, "refused": completed.returncode != 0, "message": message,
                      "expected_phrase": phrase, "phrase_found": phrase in message})

    def with_request(name, req):
        path = scratch / f"refusal_{name}.json"
        write_json(path, req)
        return str(path)

    base = ["nca-check", MODEL, str(observed_path), "--simulation", str(simulation), "--request"]
    refused("a terminal metric from MANTRA",
            base + [with_request("terminal", request(metrics=[{"metric": "lambda_z", "provider": "mantra"}]))],
            "MANTRA's sampled reducers do not compute lambda_z")
    env = {k: v for k, v in os.environ.items() if k != "MANTRA_OPNCA"}
    env["PATH"] = "/usr/bin:/bin"
    refused("opnca named with no binary",
            base + [with_request("opnca", request(metrics=[{"metric": "cmax", "provider": "opnca"}]))],
            "no opnca binary was found", env=env)
    no_nominal = scratch / "no_nominal.events.json"
    write_json(no_nominal, events(lambda s, r: 1.0, nominal=False))
    refused("nominal time without nominal times",
            ["nca-check", MODEL, str(no_nominal), "--simulation", str(simulation), "--request",
             with_request("nominal", request(time="nominal"))],
            "has no nominal_time")
    refused("a simulation of another model",
            ["nca-check", str(misspecified), str(observed_path), "--simulation", str(simulation), "--request",
             with_request("other_model", request())],
            "not the checked model")
    refused("no design assumptions",
            base + [with_request("assumptions", request(design_assumptions=" "))],
            "design_assumptions")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "nca_check"
    binary = args.binary
    os.chdir(root)
    summaries = layer / "reports" / "summaries"
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        observed_path = population(binary, layer, scratch)
        misspecified = misspecified_model(layer)
        sim = scratch / "simulation.json"
        run(binary, "simulate", MODEL, str(observed_path), "--replicates", str(REPLICATES), "--seed", str(SEED),
            "--output", str(sim))
        control_sim = scratch / "control_simulation.json"
        run(binary, "simulate", str(misspecified), str(observed_path), "--replicates", str(REPLICATES),
            "--seed", str(SEED), "--output", str(control_sim))
        doc = json.loads(observed_path.read_text())
        simulation = json.loads(sim.read_text())
        control_simulation = json.loads(control_sim.read_text())
        checks = []
        for name, description, req in CHECKS + [("control_misspecified",
                                                  "The first-dose recipe on a model whose clearance is 1.6 times "
                                                  "the truth's", request())]:
            control = name.startswith("control")
            summary = nca_check(binary, misspecified if control else MODEL, observed_path,
                                control_sim if control else sim, req, layer / "fixtures" / "requests", name)
            expected = oracle(doc, control_simulation if control else simulation, req)
            compared, mismatches = compare(summary, expected)
            path = summaries / f"{name}.json"
            checks.append({
                "name": name,
                "description": description,
                "control": control,
                "profiles": len(summary["profiles"]),
                "blq": {k: sum(p["blq"][k] for p in summary["profiles"])
                        for k in ("predose", "postdose", "terminal", "substituted", "excluded")},
                "missing": sum(p["missing"] for p in summary["profiles"]),
                "excluded": sum(p["excluded"] for p in summary["profiles"]),
                "not_estimable": {m["metric"]: m["observed_not_estimable"] for m in summary["metrics"]
                                  if m["observed_not_estimable"]},
                "leading_area_missing": sum("leading_area_missing" in p["observed"].get("flags", [])
                                            for m in summary["metrics"] if m["metric"] == "auclast"
                                            for p in m["profiles"]),
                "compared": compared,
                "mismatches": mismatches[:20],
                "mismatch_count": len(mismatches),
                "calibration": calibration(summary),
                "figures": figures(binary, path, layer, name) if name in ("first_dose", "control_misspecified") else [],
            })
        refusal_cases = refusals(binary, layer, observed_path, sim, misspecified, scratch)
    observations = [r for r in doc["records"] if r["kind"] in ("observation", "censored_observation")]
    report = {
        "schema_version": "mantra.validation.nca-check/v1",
        "population": {
            "subjects": SUBJECTS,
            "groups": [g["name"] for g in GROUPS],
            "doses": len(DOSE_TIMES),
            "samples": len(observations),
            "below_limit": sum(r["kind"] == "censored_observation" for r in observations),
            "lloq": LLOQ,
            "model": MODEL,
        },
        "simulation": {"replicates": REPLICATES, "seed": SEED, "failures": len(simulation.get("failures", []))},
        "tolerance": TOLERANCE,
        "checks": checks,
        "refusals": refusal_cases,
    }
    evidence_provenance.stamp(report, root)
    write_json(layer / "reports" / "nca_check.json", report)
    failures = [f"{c['name']}: {c['mismatch_count']} disagreements, first {c['mismatches'][:3]}"
                for c in checks if c["mismatch_count"]]
    failures += [f"refusal `{r['case']}`: {'not refused' if not r['refused'] else r['message']}"
                 for r in refusal_cases if not (r["refused"] and r["phrase_found"])]
    control = next(c for c in checks if c["control"])
    auc = next(r for r in control["calibration"] if r["metric"] == "auclast")
    if not (auc["observed_median_percentile"] is not None and auc["observed_median_percentile"] >= 0.95):
        failures.append(f"the misspecified control's observed AUClast median sits at the "
                        f"{auc['observed_median_percentile']} percentile, not beyond the 95th")
    truth = next(c for c in checks if c["name"] == "first_dose")
    auc = next(r for r in truth["calibration"] if r["metric"] == "auclast")
    if not (0.05 < auc["observed_median_percentile"] < 0.95):
        failures.append(f"the true model's observed AUClast median sits at the {auc['observed_median_percentile']} "
                        "percentile, outside its 90% interval")
    print(f"NCA check evidence: {sum(c['compared'] for c in checks):,} values against the oracle, "
          f"{sum(c['mismatch_count'] for c in checks)} disagreements; {len(refusal_cases)} refusals")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
