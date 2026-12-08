"""What the pages, figures and checks of `validation/model_discrimination/` (issue #238) derive
from `reports/study[_smoke].json`: the accelerator comparison, the geometry audit's rank
correlations, the protocol's gates and its decision rule. Plain Python, no numpy."""
import math

EASY_SIZES = (24, 48)
DIAGNOSTICS = ("population_under_generator", "population_under_candidate", "typical_under_generator",
               "efficient_information", "cross_projection_gap", "cross_projection_standardized")
BASELINES = ("raw_prediction_distance", "condition_number_a", "condition_number_b",
             "log_determinant_a", "log_determinant_b", "subjects", "informative_records")


def cells_of(study, scenario=None):
    """`(design, cell)` of a summarized study report, optionally one scenario's."""
    for design in study.get("designs", []):
        for cell in design["cells"]:
            if scenario is None or cell["scenario"] == scenario:
                yield design, cell


def size_of(design):
    return int(design.split("_")[0][1:])


def correct_rate(cell):
    """The rate at which the generator is preferred (a candidate generator), else `None`."""
    side = {"a": "prefer_a", "b": "prefer_b"}.get(cell["generator"])
    return cell["rates"][side] if side else None


# ----------------------------------------------------------------------------------------------
# Accelerators


def accelerator_rows(report):
    """One row per (pair, design, scenario, point, method): the study's rate at the same
    threshold, the accelerator's, and its cost."""
    parts, rows = report["parts"], []
    replicates = report["settings"]["evaluation"]
    references = {
        "nested": {(d["design"], c["scenario"], c["point"]): (c["hypothesis"], c["iterations"], "prefer_b")
                   for d, c in cells_of(parts["nested"]["chi_square"]) if c.get("hypothesis")
                   and c["hypothesis"]["name"] == "power"},
        "error": {(d["design"], c["scenario"], c["point"]): (correct_rate(c), c["iterations"],
                                                             "prefer_" + c["generator"])
                  for d, c in cells_of(parts["error"]["vuong"]) if correct_rate(c)},
        "boundary": {(d["design"], c["scenario"], c["point"]): (c["hypothesis"], c["iterations"], "prefer_b")
                     for d, c in cells_of(parts["boundary"]["chi_square_2"]) if c.get("hypothesis")
                     and c["hypothesis"]["name"] == "power"},
    }
    for pair, reference in references.items():
        accelerators = parts["accelerators"][pair]
        mapped = accelerators["mapped"]
        parametric = accelerators["parametric"]
        for key, (rate, iterations, side) in reference.items():
            base = {"pair": pair, "design": key[0], "scenario": key[1], "point": key[2],
                    "study": rate["rate"], "study_lower": rate["lower"], "study_upper": rate["upper"],
                    "study_fits": 2 * replicates, "study_iterations": iterations}
            row = {**base, "method": "mapped", "fits": 2}
            if "refused" in mapped:
                row["not_assessed"] = mapped["refused"]
            else:
                cell = next((c for c in mapped["cells"]
                             if (c["design"], c["scenario"], c["point"]) == key), None)
                if cell is None or not cell.get("rates"):
                    row["not_assessed"] = (cell or {}).get("not_assessed") or "no cell"
                else:
                    row.update(value=cell["rates"][side]["rate"],
                               standard_error=cell["rates"][side].get("pool_standard_error"),
                               iterations=cell["large"]["iterations"])
            rows.append(row)
            for method, field, fits in (("estimated", "estimated", None), ("local", "local", 0)):
                row = {**base, "method": method, "fits": fits}
                if "refused" in parametric:
                    row["not_assessed"] = parametric["refused"]
                else:
                    cell = next((c for c in parametric["cells"]
                                 if (c["design"], c["scenario"], c["point"]) == key), None)
                    value = (cell or {}).get(field)
                    if value is None:
                        row["not_assessed"] = (cell or {}).get(f"{field}_not_assessed") or "no cell"
                    else:
                        row.update(value=value["power"], noncentrality=value["noncentrality"])
                        if method == "estimated":
                            row.update(fits=value["fits"], lower=value["lower"], upper=value["upper"],
                                       iterations=round(iterations * value["replicates"] / replicates))
                        else:
                            row["iterations"] = 0
                rows.append(row)
    for row in rows:
        if "value" in row:
            row["error"] = row["value"] - row["study"]
    return rows


def is_easy(row):
    return row["pair"] in ("nested", "error") and size_of(row["design"]) in EASY_SIZES


def accelerator_gates(report, protocol):
    """Per method: the easy cells it assessed, the share within the protocol's error, its fit
    saving, and whether it passes."""
    gate, rows, out = protocol["accelerators"]["gate"], accelerator_rows(report), {}
    for method in ("mapped", "estimated", "local"):
        easy = [r for r in rows if r["method"] == method and is_easy(r)]
        assessed = [r for r in easy if "value" in r]
        within = [r for r in assessed if abs(r["error"]) <= gate["max_abs_error"]]
        saving = min((r["study_fits"] / r["fits"] if r["fits"] else math.inf for r in assessed), default=None)
        share = len(within) / len(assessed) if assessed else None
        pairs = sorted({r["pair"] for r in assessed})
        out[method] = {
            "easy_cells": len(easy), "assessed": len(assessed), "within": len(within), "share": share,
            "max_abs_error": max((abs(r["error"]) for r in assessed), default=None),
            "min_fit_saving": saving, "pairs_assessed": pairs,
            "passes": bool(assessed) and share >= gate["min_share_of_easy_cells"]
            and saving >= gate["min_fit_saving"]}
    return out


# ----------------------------------------------------------------------------------------------
# Geometry


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return out


def spearman(x, y):
    """Spearman's rank correlation with average ranks for ties; `None` where one side is constant."""
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0.0 or syy == 0.0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def geometry_series(report):
    """Per audited series (`nested`, `error/under_a`, `error/under_b`): one row per design with
    the study's target rate and every diagnostic and baseline the reports give."""
    part, out = report["parts"]["geometry"], {}
    for pair, scenarios in (("nested", ["effect"]), ("error", ["under_a", "under_b"])):
        block = part[pair]
        if "refused" in block["study"] or "refused" in block["geometry"]:
            continue
        mapped = {} if "refused" in block["mapped"] else {
            (c["design"], c["scenario"]): c for c in block["mapped"]["cells"]}
        for scenario in scenarios:
            rows = []
            for design, cell in cells_of(block["study"], scenario):
                target = cell["hypothesis"] if cell.get("hypothesis") else correct_rate(cell)
                shape = next(c for c in block["geometry"]["cells"]
                             if c["design"] == design["design"] and c["scenario"] == scenario)
                separation = shape["separations"][0] if shape["separations"] else {}
                information = {i["candidate"]: i for i in shape["information"]}
                row = {"design": design["design"], "target": target["rate"],
                       "target_lower": target["lower"], "target_upper": target["upper"],
                       "subjects": shape["subjects"], "informative_records": shape["informative_records"]}
                for key in ("population_under_generator", "population_under_candidate",
                            "typical_under_generator", "raw_prediction_distance"):
                    row[key] = separation.get(key)
                direction = shape.get("tested_direction") or {}
                row["efficient_information"] = direction.get("efficient_information")
                row["angle_degrees"] = direction.get("angle_degrees")
                for side in ("a", "b"):
                    row[f"condition_number_{side}"] = information[side].get("condition_number")
                    row[f"log_determinant_{side}"] = information[side].get("log_determinant")
                large = (mapped.get((design["design"], scenario)) or {}).get("large")
                if large:
                    # The expected gap in favour of the generator over the design's subjects,
                    # and that gap in units of its own standard deviation.
                    sign = -1.0 if cell["generator"] == "a" else 1.0
                    n = shape["subjects"]
                    row["cross_projection_gap"] = sign * n * large["mean_difference"]
                    row["cross_projection_standardized"] = (
                        sign * math.sqrt(n) * large["mean_difference"] / large["sd_difference"]
                        if large["sd_difference"] > 0.0 else None)
                rows.append(row)
            out[pair if pair == "nested" else f"{pair}/{scenario}"] = rows
    return out


def geometry_correlations(report):
    """Per series, Spearman's correlation of each diagnostic and baseline with the target: signed
    for a diagnostic (larger should mean more power), absolute for a baseline (which has no
    declared direction)."""
    out = {}
    for name, rows in geometry_series(report).items():
        target = [row["target"] for row in rows]
        series = {"designs": len(rows), "diagnostics": {}, "baselines": {}, "missing": {}}
        for group, keys, sign in (("diagnostics", DIAGNOSTICS, False), ("baselines", BASELINES, True)):
            for key in keys:
                values = [row.get(key) for row in rows]
                missing = sum(value is None for value in values)
                if missing:
                    # A quantity one design does not have ranks no set of designs.
                    series[group][key] = None
                    if missing < len(values):
                        series["missing"][key] = missing
                    continue
                rho = spearman(values, target)
                series[group][key] = abs(rho) if (sign and rho is not None) else rho
        out[name] = series
    return out


def geometry_gates(report, protocol):
    """Per diagnostic: its smallest correlation over the series (both pairs), its largest margin
    over the best baseline of a series, and whether it meets the protocol's gate."""
    gate, correlations = protocol["geometry"]["gate"], geometry_correlations(report)
    best_baseline = {name: max((v for v in series["baselines"].values() if v is not None), default=None)
                     for name, series in correlations.items()}
    out = {}
    for key in DIAGNOSTICS:
        values = {name: series["diagnostics"].get(key) for name, series in correlations.items()}
        complete = bool(values) and all(v is not None for v in values.values()) \
            and {"nested"} <= set(values) and any(n.startswith("error") for n in values)
        margins = {name: values[name] - best_baseline[name] for name in values
                   if values[name] is not None and best_baseline[name] is not None}
        minimum = min((v for v in values.values() if v is not None), default=None)
        margin = max(margins.values(), default=None)
        out[key] = {"correlations": values, "covers_both_pairs": complete, "minimum": minimum,
                    "best_margin": margin,
                    "passes": complete and minimum >= gate["min_spearman"]
                    and margin is not None and margin >= gate["min_margin_over_best_baseline"]}
    return {"best_baseline": best_baseline, "diagnostics": out}


# ----------------------------------------------------------------------------------------------
# Reference checks and the decision


def binomial_region(n, p, level=0.95):
    """The central region of a Binomial(n, p) count: the smallest and largest counts whose tails
    each stay within `(1 - level) / 2`."""
    pmf = [math.comb(n, k) * p ** k * (1.0 - p) ** (n - k) for k in range(n + 1)]
    tail, low, total = 0.5 * (1.0 - level), 0, 0.0
    while total + pmf[low] <= tail:
        total += pmf[low]
        low += 1
    high, total = n, 0.0
    while total + pmf[high] <= tail:
        total += pmf[high]
        high -= 1
    return low, high


def reference_checks(report):
    parts = report["parts"]
    simple, closed = parts["simple"]["study"], parts["simple"]["closed_form"]
    rates = {c["scenario"]: c["hypothesis"] for _, c in cells_of(simple)}
    inside = lambda rate, value: rate["lower"] <= value <= rate["upper"]  # noqa: E731
    levels = []
    for design, cell in cells_of(parts["nested"]["empirical"], "null"):
        rate = cell["hypothesis"]
        low, high = binomial_region(rate["of"], 0.05)
        levels.append({"design": design["design"], "count": rate["count"], "of": rate["of"],
                       "region": [low, high], "inside": low <= rate["count"] <= high})
    return {
        "simple_level_and_power": {
            "level": rates["under_a"], "power": rates["under_b"], "closed_form": closed,
            "passes": inside(rates["under_a"], closed["level"]) and inside(rates["under_b"], closed["power"])},
        "nested_empirical_level": {"designs": levels, "passes": all(row["inside"] for row in levels)},
        "invariance": {**parts["invariance"], "passes": parts["invariance"]["identical"]},
    }


def decide(report, protocol):
    checks = reference_checks(report)
    accelerators = accelerator_gates(report, protocol)
    geometry = geometry_gates(report, protocol)
    passed = [name for name, gate in accelerators.items() if gate["passes"]]
    surrogate = [name for name, gate in geometry["diagnostics"].items() if gate["passes"]]
    if not all(check["passes"] for check in checks.values()):
        outcome = "d"
    elif not passed:
        outcome = "a"
    elif surrogate:
        outcome = "c"
    else:
        outcome = "b"
    return {"outcome": outcome, "text": protocol["decision_rule"][outcome],
            "accelerators_passed": passed, "geometry_passed": surrogate}
