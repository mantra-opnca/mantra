"""Predictive checks of latent structure (issue #405, validation/vpc/README.md).

Two designs, each simulated 100 times at its package's own values:

- a two-state hidden-Markov FEV1 model (`examples/models/hmm-fev1`, 20 subjects, 30 weekly
  visits): its decoded states checked by state occupancy, against each replicate's records decoded
  the same way (`decoded_replicates`, smoothed and Viterbi) and against each replicate's drawn path
  (`drawn_paths`); and its records checked prediction-corrected by two declared chain references,
  `chain_marginal` and `hidden_state`;
- a two-class population mixture on an oral one-compartment model
  (`examples/models/population-mixture`): prediction-corrected by `mixture_class` and by
  `mixture_expected`;
- a chain of Poisson emissions (`validation/hidden_markov_likelihoods/fixtures/seizure_chain`, weekly
  seizure counts, a calm and a cluster state): checked by category, the proportion of each bin's
  records with 0, 1, ..., 9 and 10 or more seizures.

An independent oracle forms every statistic from the event documents, the simulation reports and
`mantra decode`'s report. The state probabilities are a forward-backward and a Viterbi recursion
written here, at the conditional mode and the structural prediction `mantra decode` reports; they
are first held to the decode's own (relative 1e-9), so the decoder is checked too. The chain
references are the prior path's recursion here on the typical prediction (`mantra simulate
--no-random-effects --no-residual-noise`), the mixture's the oral closed form at each class's
clearance. Every summary value is compared with the oracle's within a relative `1e-9`. Requests
the check must refuse are run and their messages kept. The figures are drawn with `mantra plot vpc`.

    python3 validation/scripts/vpc_latent_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import vpc_evidence as base  # noqa: E402

HMM = "examples/models/hmm-fev1"
SEIZURES = "validation/hidden_markov_likelihoods/fixtures/seizure_chain"
SEIZURE_EDGES = [0.5, 6.5, 12.5, 18.5, 26.5]
SEIZURE_MAXIMUM = 10
MIXTURE = "examples/models/population-mixture"
REPLICATES = 100
SEED = 405
TOLERANCE = 1e-9


def run(binary, *args):
    done = subprocess.run([binary, *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {done.stderr.strip()}")
    return done


def parameters(model):
    return {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}


def expit(x):
    return 1.0 / (1.0 + math.exp(-x))


def normal_density(y, mu, sigma):
    z = (y - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


# --- The chain, written here ------------------------------------------------------------------


def chain_of(theta, trt, eta_re):
    """Initial probabilities and the one-step transition matrix (rows from, columns to) in
    state order (remission, exacerbation)."""
    p_e = expit(theta["PI_E"])
    p_re = expit(theta["T_RE"] + eta_re - theta["SLP"] * trt)
    p_er = expit(theta["T_ER"])
    return [1.0 - p_e, p_e], [[1.0 - p_re, p_re], [p_er, 1.0 - p_er]]


def emissions(theta, prediction, y):
    return [normal_density(y, prediction, theta["SIGMA"]),
            normal_density(y, prediction + theta["SHIFT_E"], theta["SIGMA"])]


def forward_backward(theta, trt, eta_re, records):
    """Smoothed state probabilities of each record and the Viterbi path, from the records'
    observations and structural predictions."""
    initial, step = chain_of(theta, trt, eta_re)
    n = len(records)
    alpha = []
    for i, r in enumerate(records):
        prior = initial if i == 0 else [sum(alpha[-1][a] * step[a][b] for a in range(2)) for b in range(2)]
        e = emissions(theta, r["prediction"], r["observation"])
        joint = [prior[s] * e[s] for s in range(2)]
        total = sum(joint)
        alpha.append([j / total for j in joint])
    beta = [[1.0, 1.0] for _ in range(n)]
    for i in range(n - 2, -1, -1):
        e = emissions(theta, records[i + 1]["prediction"], records[i + 1]["observation"])
        raw = [sum(step[a][b] * e[b] * beta[i + 1][b] for b in range(2)) for a in range(2)]
        total = sum(raw)
        beta[i] = [x / total for x in raw]
    smoothed = []
    for i in range(n):
        joint = [alpha[i][s] * beta[i][s] for s in range(2)]
        total = sum(joint)
        smoothed.append([j / total for j in joint])
    # Viterbi in logs.
    delta = []
    back = []
    for i, r in enumerate(records):
        e = emissions(theta, r["prediction"], r["observation"])
        if i == 0:
            delta.append([math.log(initial[s]) + math.log(e[s]) for s in range(2)])
            back.append([0, 0])
            continue
        row, arg = [], []
        for b in range(2):
            scores = [delta[-1][a] + math.log(step[a][b]) for a in range(2)]
            best = 0 if scores[0] >= scores[1] else 1
            row.append(scores[best] + math.log(e[b]))
            arg.append(best)
        delta.append(row)
        back.append(arg)
    path = [0 if delta[-1][0] >= delta[-1][1] else 1]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    path.reverse()
    return smoothed, path


def prior_path(theta, trt, n):
    """The chain's state probabilities at each of `n` visits with no record read, every random
    effect at zero."""
    initial, step = chain_of(theta, trt, 0.0)
    out = [initial]
    for _ in range(n - 1):
        out.append([sum(out[-1][a] * step[a][b] for a in range(2)) for b in range(2)])
    return out


def decoded_visits(binary, model, events_path, theta, trt, mismatches, label):
    """Each subject's visits (time, occupancy vectors under smoothed and Viterbi), from the oracle's
    recursion at `mantra decode`'s mode, with the decode held to the recursion."""
    report = json.loads(run(binary, "decode", model, str(events_path)).stdout)
    endpoint = report["endpoints"][0]
    states = endpoint["states"]
    visits = {}
    for subject in endpoint["subjects"]:
        records = [r for r in subject["records"] if r["record_state"] == "observed"]
        if len(records) != len(subject["records"]):
            raise SystemExit(f"{label}: subject {subject['subject']} has a record not observed")
        smoothed, path = forward_backward(theta, trt[subject["subject"]], subject["eta"][1], records)
        for r, mine, state in zip(records, smoothed, path):
            for s in range(2):
                if not base.close(r["smoothed"][s], mine[s]):
                    mismatches.append(f"{label} {subject['subject']} row {r['source_row']}: smoothed "
                                      f"{r['smoothed'][s]} against {mine[s]}")
            if r["viterbi"] != states[state]:
                mismatches.append(f"{label} {subject['subject']} row {r['source_row']}: Viterbi "
                                  f"{r['viterbi']} against {states[state]}")
        visits[subject["subject"]] = [
            (r["time"], mine, [1.0 if s == state else 0.0 for s in range(2)])
            for r, mine, state in zip(records, smoothed, path)]
    return visits


def equal_count_edges(xs, k):
    sx = sorted(xs)
    edges = []
    for i in range(k + 1):
        e = base.q7(sx, i / k)
        if not edges or edges[-1] != e:
            edges.append(e)
    return edges


def bin_of(edges, x):
    if x < edges[0] or x > edges[-1]:
        return None
    if x == edges[-1]:
        return len(edges) - 2
    return max(i for i in range(len(edges) - 1) if edges[i] <= x)


def occupancy_oracle(req, observed, replicates):
    """Each bin's decoded share of each state and the replicates' interval, from visits as
    (time, occupancy) per subject; `replicates` is one such map per replicate."""
    rule = 0 if req["decoding"] == "smoothed" else 1
    xs = [t for vs in observed.values() for t, *_ in vs]
    edges = equal_count_edges(xs, req["binning"]["bins"])
    lo = (1 - req["interval"]) / 2
    bins = []
    for b in range(len(edges) - 1):
        members = [occ[rule] for vs in observed.values() for t, *occ in vs if bin_of(edges, t) == b]
        n = len(members)
        decoded = [sum(m[s] for m in members) / n for s in range(2)]
        per_state = [[], []]
        for rep in replicates:
            rm = [occ for vs in rep.values() for t, occ in vs if bin_of(edges, t) == b]
            if len(rm) < req["minimum_visits"]:
                continue
            for s in range(2):
                per_state[s].append(sum(m[s] for m in rm) / len(rm))
        shares = []
        for s in range(2):
            v = sorted(per_state[s])
            shares.append({"decoded": decoded[s] if n >= req["minimum_visits"] else None,
                           "median": base.q7(v, 0.5), "lower": base.q7(v, lo), "upper": base.q7(v, 1 - lo),
                           "defined": len(v)})
        bins.append({"lower": edges[b], "upper": edges[b + 1], "visits": n, "shares": shares})
    return bins


def compare_occupancy(summary, expected):
    compared, mismatches = 0, []
    bins = summary["strata"][0]["bins"]
    if len(bins) != len(expected):
        return 0, [f"{len(bins)} bins against {len(expected)}"]
    for b, o in zip(bins, expected):
        pairs = [("lower", b["lower"], o["lower"]), ("upper", b["upper"], o["upper"]),
                 ("visits", b["visits"], o["visits"])]
        for s, (mine, theirs) in enumerate(zip(b["shares"], o["shares"])):
            pairs += [(f"{mine['state']} decoded", mine.get("decoded"), theirs["decoded"]),
                      (f"{mine['state']} median", mine.get("median"), theirs["median"]),
                      (f"{mine['state']} lower", mine.get("lower"), theirs["lower"]),
                      (f"{mine['state']} upper", mine.get("upper"), theirs["upper"]),
                      (f"{mine['state']} defined", mine["defined_replicates"], theirs["defined"])]
        for what, mine, theirs in pairs:
            compared += 1
            if not base.close(mine, theirs):
                mismatches.append(f"[{b['lower']}, {b['upper']}] {what}: {mine} against {theirs}")
    return compared, mismatches


def category_of(value):
    k = int(round(value))
    return min(k, SEIZURE_MAXIMUM)


def seizure_oracle(req, doc, sim):
    """Each bin's observed proportion in each count category and the replicates' interval."""
    edges = req["binning"]["edges"]
    obs = [r for r in doc["records"] if r["kind"] == "observation"]

    def bin_index(t):
        if t < edges[0] or t > edges[-1]:
            return None
        if t == edges[-1]:
            return len(edges) - 2
        return max(i for i in range(len(edges) - 1) if edges[i] <= t)

    sims = {}
    for r in sim["records"]:
        sims.setdefault(r["replicate"], {})[(r["subject"], r["source_row"])] = r
    lo = (1 - req["interval"]) / 2
    k = SEIZURE_MAXIMUM + 1
    bins = []
    for b in range(len(edges) - 1):
        members = [r for r in obs if bin_index(r["time"]) == b]
        counts = [0] * k
        for r in members:
            counts[category_of(r["value"])] += 1
        per = [[] for _ in range(k)]
        for rep in sorted(sims):
            values = [sims[rep][(r["subject"], r["source_row"])]["simulated_observation"] for r in members]
            if len(values) < req["minimum_records"]:
                continue
            c = [0] * k
            for v in values:
                c[category_of(v)] += 1
            for j in range(k):
                per[j].append(c[j] / len(values))
        props = []
        for j in range(k):
            v = sorted(per[j])
            props.append({"observed": counts[j] / len(members), "median": base.q7(v, 0.5), "lower": base.q7(v, lo),
                          "upper": base.q7(v, 1 - lo), "defined": len(v)})
        bins.append({"records": len(members), "counts": counts, "proportions": props})
    return bins


def compare_categorical(summary, expected):
    compared, mismatches = 0, []
    bins = summary["strata"][0]["bins"]
    for b, o in zip(bins, expected):
        pairs = [("records", b["records"], o["records"])]
        pairs += [(f"count {j}", mine, theirs) for j, (mine, theirs) in enumerate(zip(b["observed_counts"], o["counts"]))]
        for p, q in zip(b["proportions"], o["proportions"]):
            pairs += [(f"{p['category']} observed", p.get("observed"), q["observed"]),
                      (f"{p['category']} median", p.get("median"), q["median"]),
                      (f"{p['category']} lower", p.get("lower"), q["lower"]),
                      (f"{p['category']} upper", p.get("upper"), q["upper"]),
                      (f"{p['category']} defined", p["defined_replicates"], q["defined"])]
        for what, mine, theirs in pairs:
            compared += 1
            if not base.close(mine, theirs):
                mismatches.append(f"[{b['lower']}, {b['upper']}] {what}: {mine} against {theirs}")
    if len(bins) != len(expected):
        mismatches.append(f"{len(bins)} bins against {len(expected)}")
    return compared, mismatches


SEIZURE_REQUEST = {
    "schema_version": "mantra.categorical-vpc-request/v1alpha1",
    "endpoint": "SEIZURES",
    "x": {"kind": "time"},
    "binning": {"kind": "edges", "edges": SEIZURE_EDGES, "closed": "left"},
    "categories": {"kind": "counts", "maximum": SEIZURE_MAXIMUM},
    "quantile_type": "type7",
    "interval": 0.9,
    "minimum_records": 5,
    "design_assumptions": "weekly counts as recorded; no dropout",
    "failure_policy": "keep_in_denominator",
}


def occupancy_request(comparison, decoding):
    return {
        "schema_version": "mantra.state-occupancy-vpc-request/v1alpha1",
        "comparison": comparison,
        "decoding": decoding,
        "x": {"kind": "time"},
        "binning": {"kind": "equal_count", "bins": 6},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_visits": 5,
        "design_assumptions": "weekly visits as recorded; no dropout",
        "failure_policy": "keep_in_denominator",
    }


OCCUPANCY_CHECKS = [
    ("occupancy_decoded_smoothed", "decoded_replicates", "smoothed"),
    ("occupancy_decoded_viterbi", "decoded_replicates", "viterbi"),
    ("occupancy_drawn_smoothed", "drawn_paths", "smoothed"),
]


def corrected_request(endpoint, reference, binning):
    req = base.request(binning=binning, correction={"kind": "prediction", "lower_bound": 0.0},
                       reference_prediction=reference)
    req["endpoint"] = endpoint
    req.pop("simulated_lloq")
    req["design_assumptions"] = "sampling as recorded; no dropout"
    return req


REFERENCE_CHECKS = [
    ("chain_marginal_pcvpc", "hmm", {"kind": "chain_marginal"}),
    ("hidden_state_pcvpc", "hmm", {"kind": "hidden_state", "state": "exacerbation"}),
    ("mixture_class_pcvpc", "mixture", {"kind": "mixture_class", "class": "EM"}),
    ("mixture_expected_pcvpc", "mixture", {"kind": "mixture_expected"}),
]

# Each refused request: what it asks, the design, the request, and the phrase the refusal names.
REFUSALS = [
    ("a corrected check of a hidden-Markov endpoint with no reference declared", "hmm",
     corrected_request("FEV1", None, {"kind": "distinct_x", "maximum": 40}),
     "declare `reference_prediction` `hidden_state`"),
    ("`hidden_state` on an endpoint with no chain", "mixture",
     corrected_request("DV", {"kind": "hidden_state", "state": "remission"}, {"kind": "distinct_x", "maximum": 40}),
     "reads a hidden-Markov chain, and endpoint `DV` has none"),
    ("a corrected check of the mixture with no reference declared", "mixture",
     corrected_request("DV", None, {"kind": "distinct_x", "maximum": 40}),
     "`mixture_class` (one class's typical prediction) or `mixture_expected`"),
    ("`all_effects_zero` on the mixture", "mixture",
     corrected_request("DV", {"kind": "all_effects_zero"}, {"kind": "distinct_x", "maximum": 40}),
     "declare `mixture_class` or `mixture_expected`"),
    ("a mixture class the model does not declare", "mixture",
     corrected_request("DV", {"kind": "mixture_class", "class": "UM"}, {"kind": "distinct_x", "maximum": 40}),
     "`UM` is not a class of the mixture (EM, PM)"),
    ("a state the chain does not declare", "hmm",
     corrected_request("FEV1", {"kind": "hidden_state", "state": "flare"}, {"kind": "distinct_x", "maximum": 40}),
     "`flare` is not a state of endpoint `FEV1`'s chain (remission, exacerbation)"),
    ("a binless state-occupancy check", "hmm",
     dict(occupancy_request("decoded_replicates", "smoothed"),
          binning={"kind": "binless", "grid_points": 49,
                   "method": {"kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}}}),
     "a state-occupancy check bins its visits"),
    ("a state-occupancy check of a model with no chain", "mixture",
     occupancy_request("drawn_paths", "smoothed"),
     "the model has no hidden-Markov chain"),
]

FIGURES = [
    ("occupancy_decoded", "occupancy_decoded_smoothed", []),
    ("occupancy_drawn", "occupancy_drawn_smoothed", []),
    ("chain_marginal_pcvpc", "chain_marginal_pcvpc", ["--points"]),
    ("mixture_expected_pcvpc", "mixture_expected_pcvpc", ["--points"]),
    ("seizure_chain_counts", "seizure_chain_counts", []),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "vpc"
    binary = args.binary
    hmm_model, hmm_events = f"{HMM}/model.json", f"{HMM}/events.json"
    mix_model, mix_events = f"{MIXTURE}/model.json", f"{MIXTURE}/events.json"
    hmm_theta = parameters(json.loads((root / hmm_model).read_text()))
    mix_theta = parameters(json.loads((root / mix_model).read_text()))
    hmm_doc = json.loads((root / hmm_events).read_text())
    mix_doc = json.loads((root / mix_events).read_text())
    trt = {r["subject"]: r["value"] for r in hmm_doc["records"]
           if r["kind"] == "covariate_value" and r["covariate"] == "TRT"}
    checks, decode_mismatches = [], []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        sims = {}
        for name, model, events, seed in (("hmm", hmm_model, hmm_events, SEED), ("mixture", mix_model, mix_events,
                                                                                   SEED + 1)):
            path = scratch / f"{name}_simulation.json"
            run(binary, "simulate", model, events, "--replicates", str(REPLICATES), "--seed", str(seed),
                "--output", str(path))
            sims[name] = (path, json.loads(path.read_text()))
        hmm_sim = sims["hmm"][1]
        # A chain of discrete emissions, checked by category (its records' predictive distribution
        # is a mixture over the chain's paths, drawn path first).
        seizure_sim = scratch / "seizure_simulation.json"
        run(binary, "simulate", f"{SEIZURES}.model.json", f"{SEIZURES}.events.json", "--replicates", str(REPLICATES),
            "--seed", str(SEED + 2), "--output", str(seizure_sim))
        request_path = layer / "fixtures" / "requests" / "seizure_chain_counts.json"
        base.write_json(request_path, SEIZURE_REQUEST)
        summary_path = layer / "reports" / "summaries" / "seizure_chain_counts.json"
        run(binary, "vpc", f"{SEIZURES}.model.json", f"{SEIZURES}.events.json", "--simulation", str(seizure_sim),
            "--request", str(request_path.relative_to(root)), "--output", str(summary_path))
        summary = json.loads(summary_path.read_text())
        seizure_doc = json.loads((root / f"{SEIZURES}.events.json").read_text())
        expected = seizure_oracle(SEIZURE_REQUEST, seizure_doc, json.loads(seizure_sim.read_text()))
        compared, mismatches = compare_categorical(summary, expected)
        bins = summary["strata"][0]["bins"]
        checks.append({"name": "seizure_chain_counts", "kind": "categorical", "design": "seizures",
                       "bins": len(bins), "records": sum(b["records"] for b in bins), "compared": compared,
                       "mismatches": mismatches, "tolerance": TOLERANCE,
                       "request_digest": summary["request_digest"]})
        # The decoded states of the data and of each replicate's records, the oracle's recursion at
        # each decode's mode.
        observed = decoded_visits(binary, hmm_model, root / hmm_events, hmm_theta, trt, decode_mismatches,
                                  "observed")
        by_replicate = {}
        for r in hmm_sim["records"]:
            by_replicate.setdefault(r["replicate"], {})[(r["subject"], r["source_row"])] = r
        decoded_replicates = []
        drawn = []
        states = ["remission", "exacerbation"]
        for k in range(REPLICATES):
            values = by_replicate[k]
            doc = json.loads(json.dumps(hmm_doc))
            for rec in doc["records"]:
                if rec["kind"] == "observation":
                    rec["value"] = values[(rec["subject"], rec["source_row"])]["simulated_observation"]
            path = scratch / f"replicate_{k}.events.json"
            base.write_json(path, doc)
            decoded_replicates.append(decoded_visits(binary, hmm_model, path, hmm_theta, trt, decode_mismatches,
                                                     f"replicate {k}"))
            path.unlink()
            paths = {}
            for (subject, _), rec in sorted(values.items(), key=lambda kv: (kv[0][0], kv[1]["time"])):
                one_hot = [1.0 if rec["hidden_state"] == s else 0.0 for s in states]
                paths.setdefault(subject, []).append((rec["time"], one_hot))
            drawn.append(paths)
        for name, comparison, decoding in OCCUPANCY_CHECKS:
            req = occupancy_request(comparison, decoding)
            request_path = layer / "fixtures" / "requests" / f"{name}.json"
            base.write_json(request_path, req)
            summary_path = layer / "reports" / "summaries" / f"{name}.json"
            run(binary, "vpc", hmm_model, hmm_events, "--simulation", str(sims["hmm"][0]), "--request",
                str(request_path.relative_to(root)), "--output", str(summary_path))
            summary = json.loads(summary_path.read_text())
            rule = 0 if decoding == "smoothed" else 1
            if comparison == "decoded_replicates":
                reps = [{s: [(t, occ[rule]) for t, *occ in vs] for s, vs in rep.items()} for rep in decoded_replicates]
            else:
                reps = drawn
            expected = occupancy_oracle(req, observed, reps)
            compared, mismatches = compare_occupancy(summary, expected)
            bins = summary["strata"][0]["bins"]
            checks.append({"name": name, "kind": "state occupancy", "design": "hmm", "comparison": comparison,
                           "decoding": decoding, "bins": len(bins), "records": sum(b["visits"] for b in bins),
                           "compared": compared, "mismatches": mismatches, "tolerance": TOLERANCE,
                           "request_digest": summary["request_digest"]})
        # The chain's typical prediction, every random effect at zero.
        typical_path = scratch / "hmm_typical.json"
        run(binary, "simulate", hmm_model, hmm_events, "--no-random-effects", "--no-residual-noise", "--seed", "1",
            "--output", str(typical_path))
        typical = {(r["subject"], r["source_row"]): r["prediction"]
                   for r in json.loads(typical_path.read_text())["records"]}
        prior = {}
        for subject in trt:
            rows = sorted((r for r in hmm_doc["records"] if r["subject"] == subject and r["kind"] == "observation"),
                          key=lambda r: r["time"])
            for r, p in zip(rows, prior_path(hmm_theta, trt[subject], len(rows))):
                prior[(subject, r["source_row"])] = p
        mix_doses = base.read_design(mix_doc)[0]

        def mixture_class(cl):
            return lambda r: base.pred_sum(mix_doses[r["subject"]], r["time"],
                                           (cl, mix_theta["V"], mix_theta["Ka"]))

        weights = json.loads((root / mix_model).read_text())["scientific_model"]["population_mixture"]["weights"][
            "initial"]
        references = {
            "chain_marginal_pcvpc": lambda r: typical[(r["subject"], r["source_row"])]
            + prior[(r["subject"], r["source_row"])][1] * hmm_theta["SHIFT_E"],
            "hidden_state_pcvpc": lambda r: typical[(r["subject"], r["source_row"])] + hmm_theta["SHIFT_E"],
            "mixture_class_pcvpc": mixture_class(mix_theta["CL_EM"]),
            "mixture_expected_pcvpc": lambda r: weights[0] * mixture_class(mix_theta["CL_EM"])(r)
            + weights[1] * mixture_class(mix_theta["CL_PM"])(r),
        }
        designs = {"hmm": (hmm_model, hmm_events, hmm_doc, "FEV1"), "mixture": (mix_model, mix_events, mix_doc, "DV")}
        for name, design, reference in REFERENCE_CHECKS:
            model, events, doc, endpoint = designs[design]
            req = corrected_request(endpoint, reference, {"kind": "distinct_x", "maximum": 40})
            request_path = layer / "fixtures" / "requests" / f"{name}.json"
            base.write_json(request_path, req)
            summary_path = layer / "reports" / "summaries" / f"{name}.json"
            run(binary, "vpc", model, events, "--simulation", str(sims[design][0]), "--request",
                str(request_path.relative_to(root)), "--output", str(summary_path))
            summary = json.loads(summary_path.read_text())
            expected = base.oracle(req, doc, None, sims[design][1], None, references[name])
            compared, mismatches, pooled_gap = base.compare(summary, expected)
            bins = [b for s in summary["strata"] for b in s["bins"]]
            checks.append({"name": name, "kind": "prediction-corrected", "design": design,
                           "reference": reference, "bins": len(bins), "records": sum(b["records"] for b in bins),
                           "compared": compared, "mismatches": mismatches, "tolerance": base.TOLERANCE,
                           "note": next(n for n in summary["notes"] if n.startswith("reference prediction")),
                           "request_digest": summary["request_digest"]})
        refusals = []
        for k, (what, design, req, phrase) in enumerate(REFUSALS):
            model, events, _, _ = designs[design]
            request_path = scratch / f"refusal_{k}.json"
            base.write_json(request_path, req)
            message = base.refusal_of(binary, ["vpc", model, events, "--simulation", str(sims[design][0]),
                                               "--request", str(request_path)])
            refusals.append({"request": what, "plan": design, "refused": message is not None,
                             "names": message is not None and phrase in message, "message": message})
        figures = []
        for name, source, flags in FIGURES:
            spec = layer / "figures" / f"{name}.json"
            run(binary, "plot", "vpc", str((layer / "reports" / "summaries" / f"{source}.json").relative_to(root)),
                *flags, "--output", str(spec))
            for fmt in ("svg", "png"):
                run(binary, "plot", "render", str(spec), "--format", fmt,
                    "--output", str(layer / "assets" / f"{name}.{fmt}"))
            figure = json.loads(spec.read_text())
            figures.append({"name": name, "source": source, "flags": flags, "title": figure["title"],
                            "layers": [layer_["name"] for layer_ in figure["layers"]]})
    report = {
        "schema": "mantra.validation/vpc-latent/v1",
        "designs": {"hmm": {"model": hmm_model, "events": hmm_events, "seed": SEED,
                            "subjects": len(trt), "failures": len(hmm_sim.get("failures", []))},
                    "mixture": {"model": mix_model, "events": mix_events, "seed": SEED + 1,
                                "failures": len(sims["mixture"][1].get("failures", []))},
                    "seizures": {"model": f"{SEIZURES}.model.json", "events": f"{SEIZURES}.events.json",
                                 "seed": SEED + 2, "subjects": len({r["subject"] for r in seizure_doc["records"]})}},
        "replicates": REPLICATES,
        "tolerance": TOLERANCE,
        "decoder": {"subjects_decoded": len(observed) * (1 + REPLICATES), "mismatches": decode_mismatches[:20],
                    "mismatch_count": len(decode_mismatches)},
        "checks": checks,
        "refusals": refusals,
        "figures": figures,
    }
    evidence_provenance.stamp(report, root)
    base.write_json(layer / "reports" / "latent.json", report)
    # The README's claims.
    if decode_mismatches:
        raise SystemExit(f"mantra decode and the oracle's recursion disagree: {decode_mismatches[:5]}")
    for c in checks:
        if c["mismatches"]:
            raise SystemExit(f"{c['name']}: the check and the oracle disagree: {c['mismatches'][:5]}")
        if c["compared"] < 50:
            raise SystemExit(f"{c['name']}: only {c['compared']} statistics compared")
    for r in refusals:
        if not r["names"]:
            raise SystemExit(f"{r['request']}: not refused by name: {r['message']}")
    for f in figures:
        if any("observed" in name for name in f["layers"]) and f["source"].startswith("occupancy"):
            raise SystemExit(f"{f['name']}: a decoded state is labelled observed")


if __name__ == "__main__":
    main()
