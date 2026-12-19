"""Composite item scores (issue #422, validation/composite_scores/README.md, docs/composite-scores.md).

Everything is run through the release binary on the item response example
`examples/models/irt-adas-cog-reduced` (four binary items, two ordered items, one latent
disability `D_i(t) = ETA_D0 + (SLOPE + ETA_S) t`) and is held to an oracle written here: each
item's law from the model's own parameters (binary `expit(A_j (D - B_j))`, ordered proportional
odds on `A_j D` with cut points `c1, c1 + d2, c1 + d2 + d3`), and a score's law by enumerating the
joint item outcomes, or by a convolution written here for the scale design. It checks:

- the expected total, the expected change from baseline and the exact probability of worsening
  by 3 points (`mantra metrics`, a composite target) against the oracle, and how far the plug-in
  readings `g(E[items])` and `1[E[change] >= 3]` are from them;
- a nonlinear score (a product node) by exact enumeration, and by the declared Monte Carlo
  estimate within four standard errors, named as such; refused by name past the budget with no
  estimator;
- `mantra score` on a 20-replicate simulation: every total from the drawn items and every expected
  total from the replicate's effects;
- adversarial records: missing, excluded and censored items (non-evaluable, counted, each state
  named), proration, a duplicate record and a value outside an item's categories (refused by
  name);
- bitwise invariance of the realised-score metrics and of the simulation and its scores at 1, 2
  and 8 threads;
- an affine score over 300 items, its law by convolution against the oracle's, and the same score
  made nonlinear, refused by name.

    python3 validation/scripts/composite_scores_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import copy
import hashlib
import itertools
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

EXAMPLE = "examples/models/irt-adas-cog-reduced"
BINARY_ITEMS = ["ORI", "NAM", "CMD", "PRX"]
ORDERED_ITEMS = ["LNG", "WFD"]
TIMES = [0.0, 1.0, 2.0, 3.0]
TOLERANCE = 1e-12
REPLICATES = 20
SEED = 422
SCALE_ITEMS = 300


def run(binary, *args, threads=None):
    argv = [binary, *args] + (["--threads", str(threads)] if threads else [])
    done = subprocess.run(argv, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {done.stderr.strip()}")
    return done


def refusal(binary, *args):
    done = subprocess.run([binary, *args], capture_output=True, text=True)
    return None if done.returncode == 0 else done.stderr.strip().splitlines()[-1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def result_digest(path):
    """The digest of a report with its run record's thread count left out: the one field that
    states how the run was executed rather than what it computed."""

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k != "threads"}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    text = json.dumps(strip(json.loads(Path(path).read_text())), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def expit(x):
    return 1.0 / (1.0 + math.exp(-x))


def close(a, b, tol=TOLERANCE):
    return abs(a - b) <= tol * max(1.0, abs(b))


# --- The oracle: item laws from the model's parameters, scores by enumeration ------------------


class Items:
    def __init__(self, model):
        self.theta = {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}

    def disability(self, eta, t):
        return eta[0] + (self.theta["SLOPE"] + eta[1]) * t

    def law(self, endpoint, eta, t):
        """[(category value, probability)] of an item at time t given the effects."""
        d = self.disability(eta, t)
        th = self.theta
        if endpoint in BINARY_ITEMS:
            p = expit(th[f"A_{endpoint}"] * (d - th[f"B_{endpoint}"]))
            return [(0.0, 1.0 - p), (1.0, p)]
        x = th[f"A_{endpoint}"] * d
        c1 = th[f"C1_{endpoint}"]
        cuts = [c1, c1 + th[f"D2_{endpoint}"], c1 + th[f"D2_{endpoint}"] + th[f"D3_{endpoint}"]]
        above = [1.0] + [expit(x - c) for c in cuts] + [0.0]
        return [(float(k + 1), above[k] - above[k + 1]) for k in range(4)]


def item_score(definition, item_id):
    item = next(i for i in definition["items"] if i["id"] == item_id)
    m = item["map"]
    if m["kind"] == "identity":
        return {v: v for v in m["values"]}
    if m["kind"] == "reverse":
        lo, hi = min(m["values"]), max(m["values"]),
        return {v: lo + hi - v for v in m["values"]}
    return {c["value"]: c["score"] for c in m["scores"]}


def evaluate(definition, scores):
    """The definition's output from each item's score, by its own DAG written out here."""
    values = dict(scores)
    nodes = {n["id"]: n["op"] for n in definition.get("nodes", [])}

    def value(ref):
        if ref in values:
            return values[ref]
        op = nodes[ref]
        if op["kind"] == "sum":
            v = op.get("offset", 0.0) + sum(t.get("weight", 1.0) * value(t["of"]) for t in op["terms"])
        elif op["kind"] == "product":
            v = math.prod(value(f) for f in op["factors"])
        elif op["kind"] == "constant":
            v = op["value"]
        else:
            c = op["condition"]
            x = value(c["of"])
            holds = {"greater_than_or_equal": x >= c["threshold"], "greater_than": x > c["threshold"],
                     "less_than": x < c["threshold"], "less_than_or_equal": x <= c["threshold"]}[c["comparison"]]
            v = value(op["then"] if holds else op["otherwise"])
        values[ref] = v
        return v

    return value(definition["output"])


def score_law(definition, items, eta, t):
    """{score: probability} by enumerating every joint outcome of the items."""
    laws = []
    for item in definition["items"]:
        scored = item_score(definition, item["id"])
        laws.append([(item["id"], scored[v], p) for v, p in items.law(item["endpoint"], eta, t)])
    out = {}
    for outcome in itertools.product(*laws):
        p = math.prod(o[2] for o in outcome)
        s = evaluate(definition, {o[0]: o[1] for o in outcome})
        out[s] = out.get(s, 0.0) + p
    return out


def mean(law):
    return sum(v * p for v, p in law.items())


def tail(law, threshold):
    return sum(p for v, p in law.items() if v >= threshold - 1e-9)


def change_tail(base, follow, threshold):
    return sum(pb * pf for b, pb in base.items() for f, pf in follow.items() if f - b >= threshold - 1e-9)


def metric_outputs(report):
    """metric id -> output of the first subject (every subject is the typical one)."""
    return {m["id"]: m for m in report["results"][0]["metrics"]}


def request(target, trajectory, metrics, series=None):
    out = {"schema_version": "mantra.derived-metric-request/v1alpha3", "target": target,
           "trajectory": trajectory, "metrics": metrics, "population": {"kind": "typical"}}
    if series:
        out["series"] = series
    return out


SAMPLED = {"kind": "sampled_prediction", "times": TIMES, "interpolation": "linear_trapezoid"}
CHANGE = [{"id": "change", "transform": {"kind": "absolute_change_from_reference",
                                         "reference": {"kind": "trajectory_value", "time": 0.0},
                                         "direction": "increase"}}]


def nonlinear(total):
    """The binary subscale times the total: not affine in the items, and its two factors share
    the binary items, so its expectation is not the product of theirs (two factors with no item in
    common are independent given the latent state, and theirs would be)."""
    out = copy.deepcopy(total)
    out["id"] = "INTERACTION"
    out["description"] = "The binary subscale times the total."
    out["nodes"] = [
        {"id": "binary", "op": {"kind": "sum", "terms": [{"of": i} for i in ["ori", "nam", "cmd", "prx"]]}},
        {"id": "total", "op": {"kind": "sum", "terms": [{"of": "binary"}, {"of": "lng"}, {"of": "wfd"}]}},
        {"id": "interaction", "op": {"kind": "product", "factors": ["binary", "total"]}},
    ]
    out["output"] = "interaction"
    out["support"] = {"kind": "lattice", "lower": 0, "upper": 40, "step": 1}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "composite_scores"
    fixtures = layer / "fixtures"
    binary = args.binary
    model_path, events_path = f"{EXAMPLE}/model.json", f"{EXAMPLE}/events.json"
    model = json.loads((root / model_path).read_text())
    events = json.loads((root / events_path).read_text())
    total = json.loads((root / EXAMPLE / "score-definition.json").read_text())
    items = Items(model)
    typical = [0.0, 0.0]
    report = {"schema": "mantra.validation/composite-scores/v1", "example": EXAMPLE, "tolerance": TOLERANCE}

    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)

        def metrics(name, req, threads=None):
            path = fixtures / f"{name}.derived-metric-request.json"
            write(path, req)
            out = scratch / f"{name}.json"
            run(binary, "metrics", model_path, events_path, str(path.relative_to(root)), "--output", str(out),
                threads=threads)
            return json.loads(out.read_text()), out

        # 1. The total: expected profile, expected change and the exact worsening probability.
        got, _ = metrics("total_profile", request(
            {"composite": total}, SAMPLED,
            [{"id": "expected", "kind": "series_values", "times": TIMES},
             {"id": "expected_change", "series": "change", "kind": "series_values", "times": TIMES},
             {"id": "worse_by_3", "kind": "probability_of_condition", "time": 3.0,
              "condition": {"series": "change", "comparison": "greater_than_or_equal", "threshold": 3.0}},
             {"id": "at_least_6", "kind": "probability_of_condition", "time": 3.0,
              "condition": {"comparison": "greater_than_or_equal", "threshold": 6.0}}], CHANGE))
        out = metric_outputs(got)
        laws = {t: score_law(total, items, typical, t) for t in TIMES}
        rows, mismatches = [], []
        for k, t in enumerate(TIMES):
            e = mean(laws[t])
            m = out["expected"]["output"]["points"][k]["value"]
            c = out["expected_change"]["output"]["points"][k]["value"]
            # The plug-in: the score of each item's expected score.
            plug = evaluate(total, {i["id"]: sum(item_score(total, i["id"])[v] * p
                                                 for v, p in items.law(i["endpoint"], typical, t))
                                    for i in total["items"]})
            rows.append({"time": t, "mantra": m, "oracle": e, "change": c, "oracle_change": e - mean(laws[0.0]),
                         "plug_in": plug})
            if not close(m, e) or not close(c, e - mean(laws[0.0])):
                mismatches.append(f"total at {t}: {m} / {e}, change {c}")
        worse = change_tail(laws[0.0], laws[3.0], 3.0)
        at_least = tail(laws[3.0], 6.0)
        for name, mine, theirs in (("worse_by_3", out["worse_by_3"]["value"], worse),
                                   ("at_least_6", out["at_least_6"]["value"], at_least)):
            if not close(mine, theirs):
                mismatches.append(f"{name}: {mine} / {theirs}")
        expected_change = rows[-1]["oracle_change"]
        change_law = {}
        for b, pb in laws[0.0].items():
            for f_, pf in laws[3.0].items():
                change_law[f_ - b] = change_law.get(f_ - b, 0.0) + pb * pf
        report["total"] = {
            "laws": {str(t): sorted([v, p] for v, p in laws[t].items()) for t in (0.0, 3.0)},
            "change_law": sorted([v, p] for v, p in change_law.items()),
            "rows": rows, "worse_by_3": out["worse_by_3"]["value"], "worse_by_3_oracle": worse,
            "worse_by_3_basis": out["worse_by_3"]["output"]["basis"],
            "plug_in_worse_by_3": 1.0 if expected_change >= 3.0 else 0.0,
            "at_least_6": out["at_least_6"]["value"], "at_least_6_oracle": at_least,
            "plug_in_at_least_6": 1.0 if rows[-1]["oracle"] >= 6.0 else 0.0,
            "mismatches": mismatches}

        # 2. A nonlinear score: exact enumeration, the declared Monte Carlo estimate, the refusal.
        inter = nonlinear(total)
        write(fixtures / "interaction.score-definition.json", inter)
        metrics_list = [{"id": "expected", "kind": "series_values", "times": TIMES},
                        {"id": "at_least_8", "kind": "probability_of_condition", "time": 3.0,
                         "condition": {"comparison": "greater_than_or_equal", "threshold": 8.0}}]
        got, _ = metrics("interaction_exact", request({"composite": inter}, SAMPLED, metrics_list))
        exact = metric_outputs(got)
        draws = 20000
        got_mc, _ = metrics("interaction_monte_carlo", request(
            {"composite": inter, "enumeration_limit": 10, "monte_carlo": {"draws": draws, "seed": SEED}},
            SAMPLED, metrics_list))
        mc = metric_outputs(got_mc)
        nl_rows, nl_mismatches = [], []
        for k, t in enumerate(TIMES):
            law = score_law(inter, items, typical, t)
            e = mean(law)
            sd = math.sqrt(sum((v - e) ** 2 * p for v, p in law.items()))
            plug = evaluate(inter, {i["id"]: sum(item_score(inter, i["id"])[v] * p
                                                 for v, p in items.law(i["endpoint"], typical, t))
                                    for i in inter["items"]})
            m = exact["expected"]["output"]["points"][k]["value"]
            est = mc["expected"]["output"]["points"][k]["value"]
            z = (est - e) / (sd / math.sqrt(draws))
            nl_rows.append({"time": t, "mantra": m, "oracle": e, "plug_in": plug, "monte_carlo": est,
                            "monte_carlo_se": sd / math.sqrt(draws), "z": z})
            if not close(m, e):
                nl_mismatches.append(f"interaction at {t}: {m} / {e}")
            if abs(z) > 4.0:
                nl_mismatches.append(f"interaction Monte Carlo at {t}: z = {z}")
        tail8 = tail(score_law(inter, items, typical, 3.0), 8.0)
        if not close(exact["at_least_8"]["value"], tail8):
            nl_mismatches.append(f"interaction tail: {exact['at_least_8']['value']} / {tail8}")
        reason = got_mc["results"][0]["metrics"][0].get("certificate", {}).get("termination_reason", "")
        refused_path = scratch / "interaction_refused.json"
        write(refused_path, request({"composite": inter, "enumeration_limit": 10}, SAMPLED, metrics_list))
        refused = refusal(binary, "metrics", model_path, events_path, str(refused_path))
        report["nonlinear"] = {"rows": nl_rows, "at_least_8": exact["at_least_8"]["value"], "at_least_8_oracle": tail8,
                               "monte_carlo_draws": draws, "monte_carlo_termination": reason,
                               "monte_carlo_basis": mc["at_least_8"]["output"]["basis"],
                               "refused_without_estimator": refused, "mismatches": nl_mismatches}

        # 3. A simulation scored: totals from the drawn items, expected totals from the effects.
        sims, scores = {}, {}
        for threads in (1, 2, 8):
            sim = scratch / f"simulation_{threads}.json"
            run(binary, "simulate", model_path, events_path, "--replicates", str(REPLICATES), "--seed", str(SEED),
                "--output", str(sim), threads=threads)
            out = scratch / f"scores_{threads}.json"
            run(binary, "score", model_path, events_path, "--definition", f"{EXAMPLE}/score-definition.json",
                "--simulation", str(sim), "--output", str(out))
            sims[threads], scores[threads] = sim, out
        small = scratch / "simulation_small.json"
        run(binary, "simulate", model_path, events_path, "--replicates", "2", "--seed", str(SEED), "--output", str(small))
        run(binary, "score", model_path, events_path, "--definition", f"{EXAMPLE}/score-definition.json",
            "--simulation", str(small), "--output", str(layer / "reports" / "score_simulation.json"))
        simulation = json.loads(sims[1].read_text())
        scored = json.loads(scores[1].read_text())
        records = {}
        for r in simulation["records"]:
            records.setdefault((r["replicate"], r["subject"], r["time"]), {})[r["endpoint"]] = r
        sim_mismatches, compared = [], 0
        for a in scored["assessments"]:
            rs = records[(a["replicate"], a["subject"], a["time"])]
            value = evaluate(total, {i["id"]: item_score(total, i["id"])[rs[i["endpoint"]]["simulated_observation"]]
                                     for i in total["items"]})
            eta = rs["ORI"]["eta"]
            expected = mean(score_law(total, items, eta, a["time"]))
            compared += 1
            if a["value"] != value or not close(a["expected"], expected):
                sim_mismatches.append(f"{a['replicate']}/{a['subject']}/{a['time']}: {a['value']} {a['expected']}"
                                      f" / {value} {expected}")
        report["simulation"] = {"replicates": REPLICATES, "seed": SEED, "assessments": compared,
                                "counts": scored["counts"], "mismatches": sim_mismatches[:20],
                                "mismatch_count": len(sim_mismatches)}

        # 4. Bitwise invariance at 1, 2 and 8 threads.
        observed_req = request({"composite": total},
                               {"kind": "observed_outcome", "times": TIMES, "interpolation": "linear_trapezoid",
                                "noise_draws": 50, "seed": SEED},
                               [{"id": "at_3", "kind": "value_at_time", "time": 3.0},
                                {"id": "worse_by_3", "kind": "condition_at_time", "time": 3.0,
                                 "condition": {"series": "change", "comparison": "greater_than_or_equal",
                                               "threshold": 3.0}}], CHANGE)
        digests = {}
        for threads in (1, 2, 8):
            _, path = metrics("total_observed", observed_req, threads=threads)
            digests[threads] = {
                "observed_outcome_metrics": result_digest(path),
                "simulation": result_digest(sims[threads]),
                "scores": result_digest(scores[threads]),
            }
        report["invariance"] = {"threads": [1, 2, 8], "digests": digests,
                                "identical": all(digests[t] == digests[1] for t in (2, 8))}

        # 5. Adversarial records.
        cases = []

        def edited(name, edit):
            doc = copy.deepcopy(events)
            edit(doc["records"])
            path = scratch / f"{name}.events.json"
            write(path, doc)
            return str(path)

        def row(records_, n):
            return next(r for r in records_ if r["source_row"] == n)

        def as_missing(rs):
            r = row(rs, 0)
            r.pop("value", None)
            r["kind"] = "missing_observation"

        def as_excluded(rs):
            r = row(rs, 1)
            r["kind"] = "excluded_observation"
            r["reason"] = "assessment out of window"

        def as_censored(rs):
            r = row(rs, 4)
            r.pop("value", None)
            r["kind"] = "censored_observation"
            r["direction"] = "right"
            r["uloq"] = 2.0

        def duplicated(rs):
            r = copy.deepcopy(row(rs, 2))
            r["source_row"] = 99999
            rs.append(r)

        def outside(rs):
            row(rs, 4)["value"] = 7.0

        def score_of(name, edit, definition=f"{EXAMPLE}/score-definition.json"):
            path = edited(name, edit)
            out = scratch / f"{name}.score.json"
            message = refusal(binary, "score", model_path, path, "--definition", definition, "--output", str(out))
            return message, (json.loads(out.read_text()) if message is None else None)

        for name, edit, state in (("missing", as_missing, "missing"), ("excluded", as_excluded, "excluded"),
                                  ("censored", as_censored, "censored")):
            message, got = score_of(name, edit)
            if name == "missing" and got is not None:
                # A full report, kept for the report schema's check (`mantra-cli`'s schema cases).
                write(layer / "reports" / "score_observed_missing.json", got)
            if got is None:
                cases.append({"case": name, "outcome": "refused", "message": message, "holds": False})
                continue
            bad = [a for a in got["assessments"] if a["status"] != "complete"]
            holds = (got["counts"]["non_evaluable"] == 1 and len(bad) == 1 and "value" not in bad[0]
                     and any(i.get("state") == state for i in bad[0]["items"]))
            cases.append({"case": name, "outcome": f"non_evaluable, item state {state}",
                          "counts": got["counts"], "holds": holds})
        totals = {}
        for r in events["records"]:
            if r["kind"] == "observation":
                totals.setdefault((r["subject"], r["time"]), {})[r["endpoint"]] = r
        top = max(totals.values(), key=lambda rs: evaluate(total, {
            i["id"]: item_score(total, i["id"])[rs[i["endpoint"]]["value"]] for i in total["items"]}))
        top_row = top["ORI"]["source_row"]

        def top_missing(rs):
            r = row(rs, top_row)
            r.pop("value", None)
            r["kind"] = "missing_observation"

        prorated = copy.deepcopy(total)
        prorated["incomplete"] = {"kind": "prorate", "minimum_answered": 5}
        prorated_path = scratch / "prorated.score-definition.json"
        write(prorated_path, prorated)
        message, got = score_of("prorated", top_missing, str(prorated_path))
        target = next(a for a in got["assessments"] if a["status"] == "prorated")
        answered = {i["item"]: i["value"] for i in target["items"] if "value" in i}
        partial = sum(item_score(total, i["id"])[answered[i["id"]]] for i in total["items"] if i["id"] in answered)
        holds = got["counts"]["prorated"] == 1 and close(target["value"], partial * 6.0 / 5.0)
        cases.append({"case": "prorated (minimum 5 answered)", "outcome": f"prorated, {target['value']:g}"
                      f" = {partial:g} x 6/5", "source_row": top_row, "counts": got["counts"], "holds": holds})
        for name, edit, phrase in (("duplicate", duplicated, "99999"), ("outside", outside, "7")):
            message, got = score_of(name, edit)
            cases.append({"case": {"duplicate": "a second record of an item at one time",
                                   "outside": "a value outside an item's categories"}[name],
                          "outcome": "refused", "message": message,
                          "holds": message is not None and phrase in message})
        report["adversarial"] = cases

        # 6. Scale: an affine score over 300 items, and the same made nonlinear.
        scale_model = copy.deepcopy(model)
        templates = {e["id"]: e for e in model["scientific_model"]["endpoints"]}
        order = BINARY_ITEMS + ORDERED_ITEMS
        endpoints, scale_items, kinds = [], [], []
        for k in range(SCALE_ITEMS):
            source = order[k % len(order)]
            e = copy.deepcopy(templates[source])
            e["id"] = f"I{k:03d}"
            if source in ORDERED_ITEMS:
                # Each endpoint owns its residual parameters: copies of the template's, same values.
                for name, value in e["likelihood"]["parameters"].items():
                    if "residual" in value:
                        own = f"{value['residual']['id']}_{e['id']}"
                        template = next(q for q in model["scientific_model"]["parameters"]
                                        if q["id"] == value["residual"]["id"])
                        scale_model["scientific_model"]["parameters"].append({**copy.deepcopy(template), "id": own})
                        value["residual"]["id"] = own
            endpoints.append(e)
            kinds.append(source)
            scale_items.append({"id": f"i{k:03d}", "endpoint": e["id"], "map": (
                {"kind": "identity", "values": [0, 1]} if source in BINARY_ITEMS else
                {"kind": "table", "scores": [{"value": v, "score": v - 1} for v in (1, 2, 3, 4)]})})
        scale_model["scientific_model"]["endpoints"] = endpoints
        scale_model["scientific_model"]["id"] = "irt-scale-300"
        upper = sum(1 if s in BINARY_ITEMS else 3 for s in kinds)
        scale_def = {"schema_version": "mantra.score-definition/v1alpha1", "id": "SCALE", "unit": "{points}",
                     "orientation": "higher_is_worse", "items": scale_items,
                     "nodes": [{"id": "total", "op": {"kind": "sum", "terms": [{"of": i["id"]} for i in scale_items]}}],
                     "output": "total", "support": {"kind": "lattice", "lower": 0, "upper": upper, "step": 1}}
        scale_model_path = scratch / "scale.model.json"
        write(scale_model_path, scale_model)
        scale_events = copy.deepcopy(events)
        scale_events["records"] = [r for r in events["records"] if r["subject"] == "s01" and r["kind"] != "observation"]
        n = 0
        for t in (0.0, 3.0):
            for k in range(SCALE_ITEMS):
                scale_events["records"].append({"subject": "s01", "time": t, "order": None, "source_row": n,
                                                "kind": "observation", "endpoint": f"I{k:03d}",
                                                "value": 0.0 if kinds[k] in BINARY_ITEMS else 1.0})
                n += 1
        scale_events_path = scratch / "scale.events.json"
        write(scale_events_path, scale_events)
        # The oracle's convolution of the 300 item laws at t = 3.
        law = {0.0: 1.0}
        for k in range(SCALE_ITEMS):
            item = [(v if kinds[k] in BINARY_ITEMS else v - 1.0, p) for v, p in items.law(kinds[k], typical, 3.0)]
            nxt = {}
            for s_, ps in law.items():
                for v, p in item:
                    nxt[s_ + v] = nxt.get(s_ + v, 0.0) + ps * p
            law = nxt
        threshold = round(mean(law))
        scale_req = request({"composite": scale_def},
                            {"kind": "sampled_prediction", "times": [0.0, 3.0], "interpolation": "linear_trapezoid"},
                            [{"id": "expected", "kind": "series_values", "times": [0.0, 3.0]},
                             {"id": "tail", "kind": "probability_of_condition", "time": 3.0,
                              "condition": {"comparison": "greater_than_or_equal", "threshold": float(threshold)}}])
        scale_req_path = scratch / "scale.request.json"
        write(scale_req_path, scale_req)
        out = scratch / "scale.json"
        start = time.perf_counter()
        run(binary, "metrics", str(scale_model_path), str(scale_events_path), str(scale_req_path), "--output", str(out),
            threads=1)
        seconds = time.perf_counter() - start
        got = metric_outputs(json.loads(out.read_text()))
        scale_mismatches = []
        if not close(got["expected"]["output"]["points"][1]["value"], mean(law), 1e-10):
            scale_mismatches.append(f"mean {got['expected']['output']['points'][1]['value']} / {mean(law)}")
        if not close(got["tail"]["value"], tail(law, threshold), 1e-10):
            scale_mismatches.append(f"tail {got['tail']['value']} / {tail(law, threshold)}")
        joint = 2 ** sum(s in BINARY_ITEMS for s in kinds) * 4 ** sum(s in ORDERED_ITEMS for s in kinds)
        made_nonlinear = copy.deepcopy(scale_def)
        made_nonlinear["nodes"].append({"id": "squared", "op": {"kind": "product", "factors": ["total", "total"]}})
        made_nonlinear["output"] = "squared"
        made_nonlinear["support"] = {"kind": "lattice", "lower": 0, "upper": upper * upper, "step": 1}
        nl_req = copy.deepcopy(scale_req)
        nl_req["target"] = {"composite": made_nonlinear}
        nl_path = scratch / "scale_nonlinear.request.json"
        write(nl_path, nl_req)
        nl_message = refusal(binary, "metrics", str(scale_model_path), str(scale_events_path), str(nl_path))
        report["scale"] = {"items": SCALE_ITEMS, "support_upper": upper, "joint_outcomes_log10": math.log10(joint),
                           "seconds": seconds, "mean": got["expected"]["output"]["points"][1]["value"],
                           "mean_oracle": mean(law), "tail_threshold": threshold, "tail": got["tail"]["value"],
                           "tail_oracle": tail(law, threshold), "nonlinear_refused": nl_message,
                           "mismatches": scale_mismatches}

    evidence_provenance.stamp(report, root)
    write(layer / "reports" / "composite_scores.json", report)
    # The README's claims.
    problems = []
    for part in ("total", "nonlinear", "scale"):
        problems += report[part]["mismatches"]
    if report["simulation"]["mismatch_count"]:
        problems.append(f"simulation: {report['simulation']['mismatches'][:5]}")
    if not report["invariance"]["identical"]:
        problems.append("a result moved with the thread count")
    problems += [f"{c['case']}: {c}" for c in report["adversarial"] if not c["holds"]]
    if not report["nonlinear"]["refused_without_estimator"] or "enumeration" not in report["nonlinear"][
            "refused_without_estimator"]:
        problems.append(f"nonlinear past the budget: {report['nonlinear']['refused_without_estimator']}")
    if "monte_carlo_score_law" not in report["nonlinear"]["monte_carlo_termination"]:
        problems.append(f"the Monte Carlo law is not named: {report['nonlinear']['monte_carlo_termination']}")
    refused = report["scale"]["nonlinear_refused"] or ""
    if "about 10^120.4 joint item outcomes" not in refused or str(2**64 - 1) in refused:
        problems.append(f"the nonlinear 300-item score is not refused with its order of magnitude: {refused}")
    if min(abs(r["plug_in"] - r["oracle"]) for r in report["nonlinear"]["rows"]) < 0.1:
        problems.append("the nonlinear score's plug-in no longer differs from its expectation")
    if report["total"]["plug_in_worse_by_3"] == 1.0 or report["total"]["worse_by_3"] < 0.3:
        problems.append("the README's plug-in contrast no longer holds")
    if problems:
        raise SystemExit("composite scores:\n" + "\n".join(problems))


if __name__ == "__main__":
    main()
