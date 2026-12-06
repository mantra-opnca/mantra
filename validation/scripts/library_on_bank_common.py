"""What the library-on-bank study's renderer and figures share (issue #377): the protocol, the
summaries of a report and the decision rule. Parses no arguments and writes nothing."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
LAYER = ROOT / "validation" / "library_on_bank"
PRIMARY = "one_se"


def load_protocol():
    protocol = json.loads((LAYER / "protocol.json").read_text())
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if protocol["status"] == "frozen" and protocol.get("frozen_digest") != digest:
        raise SystemExit("library_on_bank: protocol.json was edited after it was frozen; record "
                         "the change as an amendment and its new digest")
    return protocol, digest


def share(flags):
    flags = [f for f in flags if f is not None]
    return None if not flags else sum(bool(f) for f in flags) / len(flags)


def med(values):
    values = [v for v in values if v is not None]
    return None if not values else median(values)


def proposal_entry(row):
    """The refit of the bank's selection (proposal 0), where the refits ran."""
    return next((e for e in row.get("entries") or [] if e["name"] == "proposal_0"), None)


def cell_summary(cell):
    """One population cell: the bank arm beside the teacher route, every planned replicate in the
    denominators."""
    rows = cell["rows"]
    planned = cell["planned"]
    primary = [row.get("rules", {}).get(PRIMARY) for row in rows]
    done = [p for p in primary if p is not None]
    teachers = [row.get("teacher", {}) for row in rows]
    refits = [proposal_entry(row) for row in rows]
    paired = [(e, t) for e, t in zip(refits, teachers)
              if e is not None and e["held_out_score"] is not None
              and t.get("refit_held_out_score") is not None]
    versus = lambda key: med([e["held_out_score"] - t[key] for e, t in zip(refits, teachers)  # noqa: E731
                              if e is not None and e["held_out_score"] is not None
                              and t.get(key) is not None])
    seconds = lambda key: med([row["seconds"].get(key) for row in rows])  # noqa: E731
    teacher_seconds = med([sum(v for k, v in t["seconds"].items() if k != "total")
                           for t in teachers if t.get("seconds")])
    return {
        "planned": planned,
        "searched": len(done),
        "failed": [row["failure"] for row in rows if row["status"] != "completed"],
        "anchor_max": max((row["anchor"]["difference"] for row in rows
                           if row.get("anchor") and row["anchor"]["difference"] is not None),
                          default=None),
        "bank": {
            "nonconstant": sum(p["nonconstant"] for p in done),
            "class_support_recovered": share([p["class_support_recovered"] for p in done]),
            "error_vs_truth": med([p["error_vs_truth"] for p in done]),
            "bic_nonconstant": sum(row["rules"]["bic"]["nonconstant"] for row in rows
                                   if row.get("rules", {}).get("bic")),
            "bic_class_support_recovered": share([row["rules"]["bic"]["class_support_recovered"]
                                                  for row in rows if row.get("rules", {}).get("bic")]),
            "stability": med([p["selected_class_support_frequency"] for p in done]),
            "jaccard": med([p["class_support_jaccard_median"] for p in done]),
            "path_failures": sum(p["path_failures"] for p in done),
            "path_entries": sum(p["path_entries"] for p in done),
            "resamples_failed": sum(p["resamples_failed"] for p in done),
            "resamples_planned": sum(p["resamples_planned"] for p in done),
            "redrawn_replicates": sum(p["redraw_rounds"] > 0 for p in done),
            "redrawn_subjects": sum(len(p["redrawn_subjects"]) for p in done),
            "left_over_tails": sum(p["tails"] > 0 for p in done),
            "refit_converged": sum(e is not None and e["status"] == "converged" for e in refits),
            "refit_error_vs_truth": med([e["error_vs_truth"] for e in refits if e is not None]),
            "refit_error_met": sum(e is not None and e["error_vs_truth"] is not None
                                   and e["error_vs_truth"] <= 0.2 for e in refits),
            "held_out_vs_teacher_route": med([e["held_out_score"] - t["refit_held_out_score"]
                                              for e, t in paired]),
            "held_out_vs_true_form": versus("true_form_held_out_score"),
            "held_out_vs_best_conventional": versus("best_conventional_held_out_score"),
            "seconds": seconds("bank_arm"),
            "search_seconds": seconds(f"search_{PRIMARY}"),
        },
        "teacher": {
            "completed": sum(t.get("status") == "completed" for t in teachers),
            "nonconstant": sum(bool(t.get("nonconstant")) for t in teachers),
            "one_se_nonconstant": sum(bool(t.get("one_se_nonconstant")) for t in teachers),
            "class_support_recovered": share([t.get("class_support_recovered") for t in teachers]),
            "error_vs_truth": med([t.get("error_vs_truth") for t in teachers]),
            "refit_converged": sum(t.get("refit_status") == "converged" for t in teachers),
            "refit_error_vs_truth": med([t.get("refit_error_vs_truth") for t in teachers]),
            "seconds": teacher_seconds,
        },
    }


def stand_in_summary(report):
    """The bank as a stand-in for the teacher route's steps, over every searched replicate with a
    teacher route: how often each rule selects the teacher route's terms, how far the bank's fit
    of the selected support is from its exact refit (function error against the truth), and the
    seconds of each step."""
    rows = [row for cell in report["population"]["cells"].values() for row in cell["rows"]
            if row.get("rules", {}).get(PRIMARY) and row.get("teacher", {}).get("selected") is not None]
    same = lambda rule: sum(set(row["rules"][rule]["selected"]) == set(row["teacher"]["selected"])  # noqa: E731
                            for row in rows)
    gaps = sorted(abs(e["error_vs_truth"] - row["rules"][PRIMARY]["error_vs_truth"])
                  for row in rows for e in [proposal_entry(row)]
                  if e and e["error_vs_truth"] is not None
                  and row["rules"][PRIMARY]["error_vs_truth"] is not None)
    seconds = lambda key: med([row["seconds"].get(key) for row in rows])  # noqa: E731
    return {
        "replicates": len(rows), "same_one_se": same("one_se"), "same_bic": same("bic"),
        "refit_gaps": len(gaps), "refit_gap_median": med(gaps),
        "refit_gap_p90": gaps[int(0.9 * len(gaps))] if gaps else None,
        "refit_gap_max": gaps[-1] if gaps else None,
        "seconds": {k: seconds(k) for k in ("search_one_se", "search_bic", "refit")},
    }


def many_summary(many):
    """Per scenario and method: true and false positives over clearance's covariates, pooled over
    the replicates, a failed replicate selecting nothing."""
    out = {}
    for scenario in many["scenarios"]:
        rows = [r for r in many["rows"] if r["scenario"] == scenario]
        methods = {}

        def add(name, selected_of):
            tp = fp = positives = negatives = exact = 0
            for row in rows:
                truth = row.get("truth")
                if truth is None:
                    continue
                selected = set(selected_of(row) or [])
                true = {c for c, kind in truth.items() if kind != "zero"}
                tp += len(selected & true)
                fp += len(selected - true)
                positives += len(true)
                negatives += len(truth) - len(true)
                exact += selected == true
            methods[name] = {"tpr": tp / positives if positives else None,
                             "fpr": fp / negatives if negatives else None, "exact": exact}

        for rule in ("one_se", "bic"):
            add(f"bank_library_{rule}", lambda row, rule=rule: (row["rules"].get(rule) or {}).get("covariates"))
        for method in ("draw_lasso", "draw_stepwise", "exact_stepwise"):
            if any(method in row.get("recorded", {}) for row in rows):
                add(method, lambda row, method=method: row.get("recorded", {}).get(method, {}).get("covariates"))
        nonlinear = sum(len((row["rules"].get(PRIMARY) or {}).get("nonlinear_for_linear_truth", []))
                        for row in rows)
        chosen = sum(len((row["rules"].get(PRIMARY) or {}).get("covariates", [])) for row in rows)
        out[scenario] = {
            "planned": len(rows), "completed": sum(r["status"] == "completed" for r in rows),
            "failed": [r["failure"] for r in rows if r["status"] != "completed"],
            "methods": methods, "nonlinear_selected": nonlinear, "covariates_selected": chosen,
            "anchor_max": max((r["anchor"]["difference"] for r in rows if r.get("anchor")), default=None),
            "search_seconds": med([r["seconds"].get(f"search_{PRIMARY}") for r in rows]),
            "recorded_seconds": {m: med([r.get("recorded", {}).get(m, {}).get("seconds") for r in rows])
                                 for m in ("draw_lasso", "draw_stepwise", "exact_stepwise")},
        }
    return out


def gates(report, protocol):
    """The protocol's limits applied to a report: (name, value, limit, met) rows, pooled over the
    well-specified reused cells unless the name says otherwise."""
    limits = protocol["limits"]
    cells = {name: cell_summary(cell) for name, cell in report["population"]["cells"].items()}
    well = [name for name, cell in report["population"]["cells"].items()
            if cell["well_specified"] and cell["teacher_route"] == "recorded"]
    rows = [row for name in well for row in report["population"]["cells"][name]["rows"]]
    primary = [row.get("rules", {}).get(PRIMARY) for row in rows]
    teachers = [row.get("teacher", {}) for row in rows]
    refits = [proposal_entry(row) for row in rows]
    out = []

    def gate(name, value, limit, met, teacher=None):
        out.append({"gate": name, "value": value, "limit": limit, "teacher": teacher,
                    "met": None if value is None else bool(met)})

    anchors = [c["anchor_max"] for c in cells.values() if c["anchor_max"] is not None]
    worst = max(anchors, default=None)
    gate("regenerated populations are the recorded ones (largest null objective difference, nats)",
         worst, limits["anchor_nats_max"], worst is not None and worst <= limits["anchor_nats_max"])
    planned = sum(c["planned"] for c in cells.values())
    searched = sum(c["searched"] for c in cells.values())
    gate("searches completed (share of planned replicates, every cell)", searched / planned,
         limits["search_completed_fraction_min"],
         searched / planned >= limits["search_completed_fraction_min"])
    if "null" in cells:
        rate = cells["null"]["bank"]["nonconstant"] / cells["null"]["planned"]
        gate("null cell: nonconstant selections (share)", rate,
             limits["null_nonconstant_rate_max"], rate <= limits["null_nonconstant_rate_max"])
    bank = share([p["class_support_recovered"] if p else False for p in primary])
    teacher = share([bool(t.get("class_support_recovered")) for t in teachers])
    if bank is not None:
        floor = teacher - limits["class_support_margin"]
        gate("class support recovered (share), against the teacher route's less the margin",
             bank, floor, bank >= floor, teacher)
    errors = [e["error_vs_truth"] if e and e["error_vs_truth"] is not None else float("inf")
              for e in refits]
    if errors:
        met = sum(e <= limits["refit_error_vs_truth_max"] for e in errors) / len(errors)
        gate("function error against the truth after the exact refit within the limit (share)",
             met, limits["refit_error_met_fraction_min"],
             met >= limits["refit_error_met_fraction_min"],
             share([t.get("refit_error_vs_truth") is not None
                    and t["refit_error_vs_truth"] <= limits["refit_error_vs_truth_max"]
                    for t in teachers]))
        converged = sum(e is not None and e["status"] == "converged" for e in refits) / len(refits)
        gate("exact refits of the selection converged (share)", converged,
             limits["refit_converged_fraction_min"],
             converged >= limits["refit_converged_fraction_min"],
             share([t.get("refit_status") == "converged" for t in teachers]))
    for label, key in (("the teacher route's refit", "refit_held_out_score"),
                       ("the true form", "true_form_held_out_score"),
                       ("the best conventional form", "best_conventional_held_out_score")):
        gaps = [e["held_out_score"] - t[key] for e, t in zip(refits, teachers)
                if e and e["held_out_score"] is not None and t.get(key) is not None]
        gap = med(gaps)
        gate(f"held-out score less {label}'s (median, nats per subject)", gap,
             limits["held_out_margin_nats_per_subject"],
             gap is not None and gap <= limits["held_out_margin_nats_per_subject"])
    stability = med([p["selected_class_support_frequency"] for p in primary if p])
    gate("selected class support's frequency over resamples (median)", stability,
         limits["stability_median_min"],
         stability is not None and stability >= limits["stability_median_min"])
    if "strong_saturating" in cells:
        cell = cells["strong_saturating"]
        gate("strong saturating cell: searches completed (share)", cell["searched"] / cell["planned"],
             limits["strong_saturating_completed_fraction_min"],
             cell["searched"] / cell["planned"] >= limits["strong_saturating_completed_fraction_min"])
    return out, cells


def decide(gate_rows, protocol):
    """The protocol's decision from the gate rows."""
    by_name = {g["gate"]: g for g in gate_rows}
    failed = [g["gate"] for g in gate_rows if g["met"] is False]
    missing = [g["gate"] for g in gate_rows if g["met"] is None]
    no_go = [name for name in failed
             if any(name.startswith(prefix) for prefix in protocol["decision"]["no_go_gates"])]
    if no_go:
        return "no_go", no_go
    if failed or missing:
        return "research_only", failed + missing
    del by_name
    return "go", []
