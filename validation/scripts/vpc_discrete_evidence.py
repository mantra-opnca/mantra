"""Categorical and Kaplan-Meier VPC evidence (issue #87, validation/vpc/README.md).

Two designs, each simulated once from its model as the observed data and 200 times as the
check's replicates:

- counts: a Poisson endpoint on a one-compartment oral model (45 subjects, 25, 50 or 100 mg, seven
  samples), checked as the proportion of records with 0, 1, 2, 3 and 4 or more counts per sample
  time, and per dose group on declared edges;
- event times: a proportional-hazards Weibull endpoint (60 subjects, 1 or 2 mg IV, one event time
  each, followed for 8 h and right-censored there), checked as Kaplan-Meier curves read every
  half hour, overall and per dose group.

Each runs against its true model and a misspecified control (counts: twice the truth's
volume; event times: Weibull shape 1 instead of 1.6). An independent pure-Python oracle forms
every proportion, curve, interval and denominator from the event documents and simulation reports
alone, and every value of each summary is compared with it within a relative `1e-12`. Requests the
check must refuse are run and their messages kept. The figures are drawn with `mantra plot vpc`.

    python3 validation/scripts/vpc_discrete_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

COUNT_MODEL = "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
EVENT_MODEL = "validation/tte/fixtures/weibull_ph_right_censored.model.json"
REPLICATES = 200
SEED = 87
TOLERANCE = 1e-12
COUNT_TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
COUNT_DOSES = [25.0, 50.0, 100.0]
COUNT_SUBJECTS = 45
EVENT_SUBJECTS = 60
FOLLOW_UP = 8.0
GRID = [0.5 * i for i in range(17)]


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def covariate_block(name, levels):
    return [{"id": name, "value": {"type": "categorical", "levels": levels},
             "missingness": {"policy": "forbidden"}}]


# --- Designs --------------------------------------------------------------------------------


def count_events(values):
    records, row = [], 0
    for i in range(COUNT_SUBJECTS):
        s = f"c{i + 1:02d}"
        dose = COUNT_DOSES[i % 3]
        records.append({"subject": s, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": dose})
        row += 1
        records.append({"subject": s, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                        "covariate": "DOSEGRP", "value": f"{int(dose)} mg"})
        row += 1
        for t in COUNT_TIMES:
            records.append({"subject": s, "time": t, "order": None, "source_row": row, "kind": "observation",
                            "value": values(s, row)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "1"},
            "covariates": covariate_block("DOSEGRP", [f"{int(d)} mg" for d in COUNT_DOSES]),
            "records": records}


def event_events(values):
    records, row = [], 0
    for i in range(EVENT_SUBJECTS):
        s = f"e{i + 1:02d}"
        dose = 1.0 if i % 2 == 0 else 2.0
        records.append({"subject": s, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": dose})
        row += 1
        records.append({"subject": s, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                        "covariate": "DOSEGRP", "value": f"{int(dose)} mg"})
        row += 1
        t = values(s, row)
        if t is None:
            records.append({"subject": s, "time": 0.0, "order": 1, "source_row": row,
                            "kind": "censored_observation", "direction": "right", "uloq": FOLLOW_UP})
        else:
            records.append({"subject": s, "time": 0.0, "order": 1, "source_row": row, "kind": "observation",
                            "value": t})
        row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": covariate_block("DOSEGRP", ["1 mg", "2 mg"]),
            "records": records}


def observed(binary, model, design_fn, seed, path, scratch, transform):
    design = scratch / f"{path.stem}.design.json"
    write_json(design, design_fn(lambda s, r: 1.0))
    once = scratch / f"{path.stem}.once.json"
    run(binary, "simulate", model, str(design), "--replicates", "1", "--seed", str(seed), "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}
    write_json(path, design_fn(lambda s, r: transform(drawn[(s, r)])))
    return path


def control_model(path, source, parameter, factor):
    model = json.loads(Path(source).read_text())
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == parameter:
            p["value"] = p["value"] * factor
    model["scientific_model"]["id"] += f"_{parameter.lower()}_misspecified"
    write_json(path, model)
    return path


# --- Requests -------------------------------------------------------------------------------


def categorical_request(**overrides):
    base = {"schema_version": "mantra.categorical-vpc-request/v1alpha1", "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 20}, "categories": {"kind": "counts", "maximum": 4},
            "quantile_type": "type7", "interval": 0.9, "minimum_records": 5,
            "design_assumptions": "doses and sampling as recorded; no dropout", "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


def survival_request(**overrides):
    base = {"schema_version": "mantra.survival-vpc-request/v1alpha1", "times": GRID,
            "administrative_censoring": FOLLOW_UP, "quantile_type": "type7", "interval": 0.9,
            "design_assumptions": "every subject followed for 8 h; no other dropout",
            "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


# --- The oracle -----------------------------------------------------------------------------


def q7(values, p):
    """Hyndman-Fan type 7, written out."""
    v = sorted(values)
    if not v:
        return None
    h = (len(v) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def strata_of(doc, stratify):
    out = {}
    for r in doc["records"]:
        if r["kind"] == "covariate_value" and stratify and r["covariate"] == stratify["covariate"]:
            out[r["subject"]] = f"{stratify['covariate']} = {r['value']}"
    return out


def simulated_map(sim):
    out = {}
    for r in sim["records"]:
        out[(r["subject"], r["source_row"], r["replicate"])] = r
    return out


def category(req, v):
    c = req["categories"]
    if c["kind"] == "counts":
        assert v >= 0 and v == int(v)
        return min(int(v), c["maximum"])
    return c["levels"].index(v)


def oracle_categorical(doc, sim, req):
    reps = sim["provenance"]["replicates"]
    s_map = simulated_map(sim)
    strata = strata_of(doc, req.get("stratify"))
    k = (req["categories"]["maximum"] + 1) if req["categories"]["kind"] == "counts" else len(req["categories"]["levels"])
    recs = [r for r in doc["records"] if r["kind"] == "observation"]
    groups = {}
    for r in recs:
        groups.setdefault(strata.get(r["subject"], "all"), []).append(r)
    out = {}
    lo_p = (1 - req["interval"]) / 2
    for name, rs in groups.items():
        b = req["binning"]
        if b["kind"] == "distinct_x":
            xs = sorted({r["time"] for r in rs})
            bins = [[r for r in rs if r["time"] == x] for x in xs]
            bounds = [(x, x) for x in xs]
        else:
            e = b["edges"]
            bins, bounds = [], []
            for i in range(len(e) - 1):
                last = i == len(e) - 2
                bins.append([r for r in rs if e[i] <= r["time"] < e[i + 1] or (last and r["time"] == e[i + 1])])
                bounds.append((e[i], e[i + 1]))
        rows = []
        for members, (lo, hi) in zip(bins, bounds):
            n = len(members)
            counts = [0] * k
            for r in members:
                counts[category(req, r["value"])] += 1
            per = [[] for _ in range(k)]
            absent = 0
            for rep in range(reps):
                c = [0] * k
                present = 0
                for r in members:
                    s = s_map.get((r["subject"], r["source_row"], rep))
                    if s is None or s["simulated_observation"] is None or s["record_state"] != "observed":
                        absent += 1
                        continue
                    c[category(req, s["simulated_observation"])] += 1
                    present += 1
                if present >= req["minimum_records"]:
                    for j in range(k):
                        per[j].append(c[j] / present)
            rows.append({
                "lower": lo, "upper": hi, "x": q7([r["time"] for r in members], 0.5), "records": n,
                "observed_counts": counts, "absent": absent,
                "proportions": [{
                    "observed": counts[j] / n if n >= req["minimum_records"] else None,
                    "median": q7(per[j], 0.5), "lower": q7(per[j], lo_p), "upper": q7(per[j], 1 - lo_p),
                    "defined": len(per[j])} for j in range(k)],
            })
        out[name] = rows
    return out


def km(obs):
    """(steps [(t, at risk, events, S)], last) with events before censorings at one time."""
    obs = sorted(obs)
    steps, at_risk, s, i = [], len(obs), 1.0, 0
    while i < len(obs):
        t = obs[i][0]
        j = i
        d = 0
        while j < len(obs) and obs[j][0] == t:
            d += obs[j][1]
            j += 1
        if d:
            s *= 1 - d / at_risk
            steps.append((t, at_risk, d, s))
        at_risk -= j - i
        i = j
    return steps, (obs[-1][0] if obs else 0.0)


def km_at(steps, last, t):
    if t > last:
        return None
    s = 1.0
    for step in steps:
        if step[0] <= t:
            s = step[3]
    return s


def oracle_survival(doc, sim, req):
    reps = sim["provenance"]["replicates"]
    s_map = simulated_map(sim)
    strata = strata_of(doc, req.get("stratify"))
    c = req.get("administrative_censoring")

    def admin(t, e):
        return (c, 0) if c is not None and t > c else (t, e)

    groups = {}
    for r in doc["records"]:
        if r["kind"] == "observation":
            groups.setdefault(strata.get(r["subject"], "all"), []).append((r, admin(r["value"], 1)))
        elif r["kind"] == "censored_observation":
            groups.setdefault(strata.get(r["subject"], "all"), []).append((r, admin(r["uloq"], 0)))
    lo_p = (1 - req["interval"]) / 2
    out = {}
    for name, members in groups.items():
        obs = [o for _, o in members]
        steps, last = km(obs)
        per = [[] for _ in req["times"]]
        absent = 0
        for rep in range(reps):
            sims = []
            for r, _ in members:
                s = s_map.get((r["subject"], r["source_row"], rep))
                if s is None:
                    absent += 1
                    continue
                v = s["simulated_observation"]
                if s["record_state"] == "censored":
                    sims.append(admin(s["uloq"], 0))
                else:
                    sims.append(admin(v, 1))
            st, la = km(sims)
            for i, t in enumerate(req["times"]):
                v = km_at(st, la, t)
                if v is not None:
                    per[i].append(v)
        out[name] = {
            "subjects": len(obs), "events": sum(e for _, e in obs), "censored": sum(1 - e for _, e in obs),
            "steps": steps, "last": last, "absent": absent,
            "points": [{"observed": km_at(steps, last, t), "at_risk": sum(1 for o in obs if o[0] >= t),
                        "median": q7(per[i], 0.5), "lower": q7(per[i], lo_p), "upper": q7(per[i], 1 - lo_p),
                        "defined": len(per[i])} for i, t in enumerate(req["times"])],
        }
    return out


# --- Comparison -----------------------------------------------------------------------------


class Compare:
    def __init__(self):
        self.compared = 0
        self.mismatches = []

    def __call__(self, what, a, b):
        self.compared += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a is not None and b is not None:
            same = abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))
        else:
            same = a == b
        if not same:
            self.mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")


def compare_categorical(summary, expected):
    c = Compare()
    c("strata", sorted(s["name"] for s in summary["strata"]), sorted(expected))
    for s in summary["strata"]:
        e = expected[s["name"]]
        c(f"{s['name']} bins", len(s["bins"]), len(e))
        for i, (b, eb) in enumerate(zip(s["bins"], e)):
            where = f"{s['name']} bin {i}"
            for field, key in (("lower", "lower"), ("upper", "upper"), ("x", "x"), ("records", "records"),
                               ("observed_counts", "observed_counts"), ("simulated_absent", "absent")):
                c(f"{where} {field}", b[field], eb[key])
            for j, (p, ep) in enumerate(zip(b["proportions"], eb["proportions"])):
                for field in ("observed", "median", "lower", "upper"):
                    c(f"{where} category {j} {field}", p.get(field), ep[field])
                c(f"{where} category {j} defined", p["defined_replicates"], ep["defined"])
    return c


def compare_survival(summary, expected):
    c = Compare()
    c("strata", sorted(s["name"] for s in summary["strata"]), sorted(expected))
    for s in summary["strata"]:
        e = expected[s["name"]]
        for field in ("subjects", "events", "censored"):
            c(f"{s['name']} {field}", s[field], e[field])
        c(f"{s['name']} last", s["observed_last"], e["last"])
        c(f"{s['name']} absent", s["simulated_absent"], e["absent"])
        c(f"{s['name']} steps", len(s["observed_curve"]), len(e["steps"]))
        for i, (st, es) in enumerate(zip(s["observed_curve"], e["steps"])):
            for field, j in (("time", 0), ("at_risk", 1), ("events", 2), ("survival", 3)):
                c(f"{s['name']} step {i} {field}", st[field], es[j])
        for p, ep in zip(s["points"], e["points"]):
            where = f"{s['name']} t={p['time']}"
            for field in ("observed", "median", "lower", "upper"):
                c(f"{where} {field}", p.get(field), ep[field])
            c(f"{where} at risk", p["at_risk"], ep["at_risk"])
            c(f"{where} defined", p["defined_replicates"], ep["defined"])
    return c


def outside(summary, kind):
    """Observed values outside the simulated interval, and how many were compared."""
    out = total = 0
    for s in summary["strata"]:
        if kind == "categorical":
            for b in s["bins"]:
                for p in b["proportions"]:
                    if p.get("observed") is None or p.get("lower") is None:
                        continue
                    total += 1
                    out += not (p["lower"] <= p["observed"] <= p["upper"])
        else:
            for p in s["points"]:
                if p.get("observed") is None or p.get("lower") is None:
                    continue
                total += 1
                out += not (p["lower"] <= p["observed"] <= p["upper"])
    return out, total


# --- Main -----------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    os.chdir(args.root)
    root = Path(".")
    binary = args.binary
    layer = root / "validation" / "vpc"
    fixtures = layer / "fixtures"
    summaries = layer / "reports" / "summaries"
    checks, refusals = [], []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        counts_path = observed(binary, COUNT_MODEL, count_events, 4087, fixtures / "counts.events.json", scratch,
                               lambda v: v)
        events_path = observed(binary, EVENT_MODEL, event_events, 5087, fixtures / "event_times.events.json",
                               scratch, lambda v: None if v > FOLLOW_UP else float(f"{v:.6g}"))
        count_control = control_model(fixtures / "counts_misspecified.model.json", COUNT_MODEL, "V", 2.0)
        event_control = control_model(fixtures / "event_times_misspecified.model.json", EVENT_MODEL, "K", 1 / 1.6)
        sims = {}
        for name, model, events in (("counts", COUNT_MODEL, counts_path), ("counts_control", count_control, counts_path),
                                    ("events", EVENT_MODEL, events_path), ("events_control", event_control, events_path)):
            path = scratch / f"{name}.simulation.json"
            run(binary, "simulate", str(model), str(events), "--replicates", str(REPLICATES), "--seed", str(SEED),
                "--output", str(path))
            sims[name] = json.loads(path.read_text())
        plan = [
            ("categorical_counts", "categorical", COUNT_MODEL, counts_path, "counts", categorical_request(),
             "Counts per sample time: 0, 1, 2, 3, 4 or more"),
            ("categorical_counts_stratified", "categorical", COUNT_MODEL, counts_path, "counts",
             categorical_request(binning={"kind": "edges", "edges": [0, 1.5, 6, 24], "closed": "left"},
                                 categories={"kind": "counts", "maximum": 2},
                                 stratify={"covariate": "DOSEGRP"}),
             "Declared time edges per dose group: 0, 1, 2 or more"),
            ("categorical_counts_control", "categorical", count_control, counts_path, "counts_control",
             categorical_request(), "The first check on a model with twice the truth's volume"),
            ("survival", "survival", EVENT_MODEL, events_path, "events", survival_request(),
             "Kaplan-Meier, read every half hour to the 8 h follow-up"),
            ("survival_stratified", "survival", EVENT_MODEL, events_path, "events",
             survival_request(stratify={"covariate": "DOSEGRP"}), "The same per dose group"),
            ("survival_control", "survival", event_control, events_path, "events_control", survival_request(),
             "The first check on a Weibull shape of 1 (exponential) instead of 1.6"),
        ]
        for name, kind, model, events, sim_name, req, description in plan:
            req_path = fixtures / "requests" / f"{name}.json"
            write_json(req_path, req)
            sim_path = scratch / f"{sim_name}.simulation.json"
            out = summaries / f"{name}.json"
            run(binary, "vpc", str(model), str(events), "--simulation", str(sim_path), "--request", str(req_path),
                "--output", str(out))
            summary = json.loads(out.read_text())
            doc = json.loads(Path(events).read_text())
            if kind == "categorical":
                cmp = compare_categorical(summary, oracle_categorical(doc, sims[sim_name], req))
            else:
                cmp = compare_survival(summary, oracle_survival(doc, sims[sim_name], req))
            out_n, total = outside(summary, kind)
            spec = scratch / f"{name}.figure.json"
            run(binary, "plot", "vpc", str(out), "--output", str(spec))
            png = layer / "assets" / f"{name}.png"
            run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(png),
                "--width", "1000", "--height", "620")
            figure = png.relative_to(layer).as_posix()
            checks.append({
                "name": name, "kind": kind, "description": description,
                "control": name.endswith("control"),
                "strata": [s["name"] for s in summary["strata"]],
                "compared": cmp.compared, "mismatch_count": len(cmp.mismatches), "mismatches": cmp.mismatches[:20],
                "outside_interval": out_n, "statistics": total, "figure": figure,
            })

        def refused(case, args, phrase):
            completed = subprocess.run([binary, *args], capture_output=True, text=True)
            message = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else ""
            refusals.append({"case": case, "refused": completed.returncode != 0, "message": message,
                             "expected_phrase": phrase, "phrase_found": phrase in message})

        def request_file(name, req):
            path = scratch / f"refusal_{name}.json"
            write_json(path, req)
            return str(path)

        counts_sim = str(scratch / "counts.simulation.json")
        events_sim = str(scratch / "events.simulation.json")
        refused("a continuous VPC of a count endpoint",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 "validation/vpc/fixtures/requests/vpc.json"],
                "a categorical check, `mantra.categorical-vpc-request/v1alpha1`")
        refused("a categorical check of event times",
                ["vpc", EVENT_MODEL, str(events_path), "--simulation", events_sim, "--request",
                 request_file("categorical_tte", categorical_request())],
                "which is not discrete")
        refused("a Kaplan-Meier check of counts",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("survival_counts", survival_request())],
                "not one of the time-to-event families")
        refused("a level the request does not declare",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("levels", categorical_request(categories={"kind": "levels", "levels": [0, 1, 2]}))],
                "none of the declared levels")
        refused("a binless categorical check",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("binless", categorical_request(binning={"kind": "binless", "grid_points": 10, "method": {
                     "kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}}}))],
                "a categorical check is binned")
    count_doc = json.loads(counts_path.read_text())
    event_doc = json.loads(events_path.read_text())
    report = {
        "schema_version": "mantra.validation.vpc-discrete/v1",
        "counts": {"model": COUNT_MODEL, "subjects": COUNT_SUBJECTS,
                   "records": sum(r["kind"] == "observation" for r in count_doc["records"])},
        "events": {"model": EVENT_MODEL, "subjects": EVENT_SUBJECTS, "follow_up": FOLLOW_UP,
                   "censored": sum(r["kind"] == "censored_observation" for r in event_doc["records"])},
        "simulation": {"replicates": REPLICATES, "seed": SEED},
        "tolerance": TOLERANCE,
        "checks": checks,
        "refusals": refusals,
    }
    evidence_provenance.stamp(report, root)
    write_json(layer / "reports" / "discrete.json", report)
    failures = [f"{c['name']}: {c['mismatch_count']} disagreements, first {c['mismatches'][:3]}"
                for c in checks if c["mismatch_count"]]
    failures += [f"refusal `{r['case']}`: {r['message'] or 'not refused'}" for r in refusals
                 if not (r["refused"] and r["phrase_found"])]
    for c in checks:
        share = c["outside_interval"] / max(c["statistics"], 1)
        if c["control"] and share < 0.25:
            failures.append(f"{c['name']}: only {c['outside_interval']} of {c['statistics']} observed values "
                            "outside the interval under the misspecified model")
        if not c["control"] and share > 0.25:
            failures.append(f"{c['name']}: {c['outside_interval']} of {c['statistics']} observed values outside "
                            "the interval under the true model")
    print(f"discrete VPC evidence: {sum(c['compared'] for c in checks):,} values against the oracle, "
          f"{sum(c['mismatch_count'] for c in checks)} disagreements; {len(refusals)} refusals")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
