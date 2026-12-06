"""Issue #213 (`validation/frem_geometry/`): what the study's scripts share.

The truth, the cells and every threshold are read from `protocol.json`, never restated here. This
module simulates a cell's replicate with numpy (closed-form one-compartment oral PK; nothing of the
engine generates data), states the estimands at the truth, and holds the small linear algebra the
analysis repeats: a covariance from an information matrix with no ridge, a delta-method standard
error from a gradient, an interval's coverage.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

EFFECTS = ["ETA_CL", "ETA_V"]
COVARIATES = ["WT", "AGE"]
SUBSETS = {"WT": [0], "AGE": [1], "WT+AGE": [0, 1]}
INCREMENTS = {"AGE|WT": ([0], [0, 1]), "WT|AGE": ([1], [0, 1])}
REFERENCE = {"WT": 70.0, "AGE": 40.0}
Z95 = 1.959963984540054


def load_protocol(directory):
    return json.loads((Path(directory) / "protocol.json").read_text())


def protocol_digest(protocol):
    """The digest a frozen protocol carries: of everything but the digest itself."""
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def require_frozen(protocol):
    if protocol.get("status") != "frozen":
        raise SystemExit("the held-out phase runs only under a frozen protocol (protocol.json: status)")
    if protocol.get("frozen_digest") != protocol_digest(protocol):
        raise SystemExit("protocol.json was edited after it was frozen: its digest is not its own; "
                         "a change is an amendment with a new digest, never an edit")


def joint_covariance(protocol, correlation):
    truth = protocol["truth"]
    sd = np.array(truth["sd"])
    omega = np.array(truth["correlations"][correlation]) * np.outer(sd, sd)
    np.linalg.cholesky(omega)
    return omega


def conditioning(omega, subset, q=2):
    """`(B_S, V_S)` of the first `q` coordinates given the covariates `subset`."""
    rows = list(range(q))
    columns = [q + k for k in subset]
    if not columns:
        return np.zeros((q, 0)), omega[np.ix_(rows, rows)].copy()
    cross = omega[np.ix_(rows, columns)]
    b = cross @ np.linalg.inv(omega[np.ix_(columns, columns)])
    return b, omega[np.ix_(rows, rows)] - b @ cross.T


def association(omega, subset, q=2):
    """`A(S)` in nats."""
    rows = list(range(q))
    _, v = conditioning(omega, subset, q)
    return 0.5 * (np.linalg.slogdet(omega[np.ix_(rows, rows)])[1] - np.linalg.slogdet(v)[1])


def estimands(omega):
    """Every reported quantity at a joint covariance, by name."""
    out = {}
    for name, subset in SUBSETS.items():
        b, v = conditioning(omega, subset)
        out[f"A[{name}]"] = association(omega, subset)
        for r, effect in enumerate(EFFECTS):
            out[f"V[{effect}|{name}]"] = v[r, r]
            out[f"R2[{effect}|{name}]"] = 1.0 - v[r, r] / omega[r, r]
            for k, covariate in enumerate(subset):
                out[f"B[{effect},{COVARIATES[covariate]}|{name}]"] = b[r, k]
    for name, (given, both) in INCREMENTS.items():
        out[f"A[{name}]"] = association(omega, both) - association(omega, given)
    return out


def mask(protocol, kind, subjects):
    """The fixed, parameter-independent covariate-observation mask of a cell: by subject index."""
    observed = np.ones((subjects, 2), dtype=bool)
    rule = protocol["masks"][kind]
    for column, covariate in enumerate(COVARIATES):
        spec = rule.get(covariate)
        if spec:
            index = np.arange(subjects) % spec["period"]
            observed[:, column] = ~np.isin(index, spec["missing_residues"])
    return observed


def concentration(dose, cl, v, ka, time):
    k = cl / v
    return dose / v * ka / (ka - k) * (np.exp(-k * time) - np.exp(-ka * time))


def simulate(protocol, cell_name, split, replicate, subjects=None):
    """One replicate of a cell: the event document, the oracle's own record of it, and what the
    simulation alone knows (each subject's effects and covariate coordinates)."""
    cell = protocol["cells"][cell_name]
    truth = protocol["truth"]
    n = subjects or protocol["subjects"]
    seed = [protocol["seeds"][split], list(protocol["cells"]).index(cell_name), replicate]
    rng = np.random.default_rng(seed)
    omega = joint_covariance(protocol, cell["correlation"])
    mu = np.array(truth["covariate_means"])
    draws = rng.multivariate_normal(np.r_[np.zeros(2), mu], omega, n)
    eta, z = draws[:, :2], draws[:, 2:]
    weight = REFERENCE["WT"] * np.exp(z[:, 0])
    age = REFERENCE["AGE"] + z[:, 1]
    observed = mask(protocol, cell["mask"], n)
    times = protocol["designs"][cell["design"]]
    sigma = cell["sigma_prop"]
    dose, ka = truth["dose"], truth["absorption_rate"]
    records, oracle_subjects, row = [], [], 0
    for i in range(n):
        sid = f"s{i + 1:03d}"
        recorded = []
        for column, (name, value) in enumerate((("WT", weight[i]), ("AGE", age[i]))):
            record = {"subject": sid, "time": 0.0, "order": None, "source_row": row,
                      "kind": "covariate_value", "covariate": name}
            if observed[i, column]:
                # The value as recorded is the datum: both the engine and the oracle read this.
                record["value"] = round(float(value), 6)
                recorded.append(record["value"])
            else:
                record["missing"] = "not_recorded"
                recorded.append(None)
            records.append(record)
            row += 1
        records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": dose})
        row += 1
        cl = truth["CL"] * np.exp(eta[i, 0])
        v = truth["V"] * np.exp(eta[i, 1])
        values = []
        for t in times:
            mean = concentration(dose, cl, v, ka, t)
            value = float(mean * (1.0 + sigma * rng.normal()))
            values.append(value)
            records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": value})
            row += 1
        oracle_subjects.append({
            "id": sid, "times": list(times), "concentrations": values,
            # ln |dz/dc| of the recorded values: -ln(weight) for the log transform, 0 for age.
            "log_jacobian": 0.0 if recorded[0] is None else float(-np.log(recorded[0])),
            "z": [None if recorded[0] is None else float(np.log(recorded[0] / REFERENCE["WT"])),
                  None if recorded[1] is None else float(recorded[1] - REFERENCE["AGE"])]})
    missingness = {"policy": "explicit_states", "states": ["not_recorded"]}
    events = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.5}, "missingness": missingness},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a"}, "missingness": missingness},
        ],
        "records": records,
    }
    oracle = {"dose": dose, "absorption_rate": ka, "subjects": oracle_subjects}
    return events, oracle, {"eta": eta, "z": z, "observed": observed}


def covariance_of(information):
    """The inverse of an information matrix with no ridge, or `None` where it has no Cholesky
    factor: a matrix that is not positive definite gives no interval, and the replicate keeps its
    place in the denominator without one."""
    matrix = np.asarray(information, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
    return np.linalg.inv(matrix)


def delta_se(gradient, covariance):
    gradient = np.asarray(gradient, dtype=float)
    return float(np.sqrt(max(gradient @ covariance @ gradient, 0.0)))


def interval(estimate, se, scale="identity"):
    """A 95% interval on the identity scale, or on the log scale for a positive quantity."""
    if se is None or not np.isfinite(se):
        return None
    if scale == "log":
        if estimate <= 0.0:
            return None
        half = Z95 * se / estimate
        return estimate * np.exp(-half), estimate * np.exp(half)
    return estimate - Z95 * se, estimate + Z95 * se


def wilson(successes, total):
    """Wilson's 95% score interval for a proportion."""
    if total == 0:
        return None
    p = successes / total
    denominator = 1.0 + Z95 ** 2 / total
    centre = (p + Z95 ** 2 / (2 * total)) / denominator
    half = Z95 * np.sqrt(p * (1 - p) / total + Z95 ** 2 / (4 * total ** 2)) / denominator
    return [float(centre - half), float(centre + half)]


def write_json(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


PRIMARY_ASSOCIATION = ["A[WT]", "A[AGE]", "A[WT+AGE]", "A[AGE|WT]", "A[WT|AGE]"]
PRIMARY_CONDITIONAL = ["B[ETA_CL,WT|WT+AGE]", "B[ETA_CL,AGE|WT+AGE]", "B[ETA_V,WT|WT+AGE]",
                       "B[ETA_V,AGE|WT+AGE]", "V[ETA_CL|WT+AGE]", "V[ETA_V|WT+AGE]"]


def decide(protocol, report):
    """The two decisions the frozen rule gives on a study report, each with the gates it read.

    `association_section`: whether the association summaries earn a section of `frem report`:
    they agree with the oracle (G1), the same model in other coordinates gives the same values
    (G2) and their intervals cover (G3).
    `information_metric`: whether a FREM fit needs an observed-data information beyond its Laplace
    Hessian. Every gate is a statement about the non-stress cells; a stress cell is reported and
    never gated.
    """
    thresholds = protocol["thresholds"]
    low, high = thresholds["coverage_band"]
    cells = {name: cell for name, cell in report["cells"].items() if not cell["stress"]}
    scale = thresholds["association_interval_scale"]

    def coverage(cell, name, source, interval_scale):
        return cell["estimands"][name]["coverage"][f"{source}/{interval_scale}"]["coverage_of_planned"]

    def worst(values):
        values = [v for v in values if v is not None]
        return max(values) if values else None

    gates = {}
    agreement = worst(cell["association_against_oracle"]["max"] for cell in cells.values()
                      if cell["association_against_oracle"])
    gates["G1_oracle"] = {
        "largest_difference": agreement, "limit": thresholds["oracle_agreement"],
        "passed": agreement is not None and agreement <= thresholds["oracle_agreement"]}
    # A same-model variant is read where both of its fits converged: two fits that stopped short
    # are two other estimates, which the page reports and no invariance is asked of.
    same, skipped = [], 0
    for entry in report["invariance"]:
        if entry["status"] != "ok":
            continue
        for variant in entry["variants"]:
            if variant["kind"] != "same model":
                continue
            if variant["status"] == "ok" and not (entry["base"]["converged"] and variant["converged"]):
                skipped += 1
            else:
                same.append(variant)
    moved = worst(v.get("largest_association_change") for v in same if v["status"] == "ok")
    gates["G2_invariance"] = {
        "variants": len(same), "failed": sum(v["status"] != "ok" for v in same),
        "not_read_unconverged": skipped,
        "largest_change_nats": moved, "limit": thresholds["invariance_nats"],
        "passed": bool(same) and all(v["status"] == "ok" for v in same)
        and moved is not None and moved <= thresholds["invariance_nats"]}
    misses = [{"cell": name, "estimand": estimand, "coverage": coverage(cell, estimand, "laplace", scale)}
              for name, cell in cells.items() for estimand in PRIMARY_ASSOCIATION
              if not low <= coverage(cell, estimand, "laplace", scale) <= high]
    gates["G3_calibration"] = {"scale": scale, "band": [low, high], "misses": misses, "passed": not misses}
    association = "go" if all(g["passed"] for g in gates.values()) else "no_go"

    ratio_low, ratio_high = thresholds["standard_error_ratio_band"]
    needs = []
    for name, cell in cells.items():
        for estimand in PRIMARY_ASSOCIATION + PRIMARY_CONDITIONAL + ["log_CL", "log_V", "log_SIGMA_PROP"]:
            ratio = cell["standard_error_ratio_laplace_over_exact"].get(estimand)
            if ratio and not ratio_low <= ratio["median"] <= ratio_high:
                needs.append({"cell": name, "estimand": estimand, "median_ratio": ratio["median"]})
        for estimand in PRIMARY_ASSOCIATION + PRIMARY_CONDITIONAL:
            interval_scale = scale if estimand.startswith("A[") else "identity"
            laplace = coverage(cell, estimand, "laplace", interval_scale)
            exact = coverage(cell, estimand, "exact", interval_scale)
            if not low <= laplace <= high and low <= exact <= high:
                needs.append({"cell": name, "estimand": estimand, "laplace_coverage": laplace,
                              "exact_coverage": exact})
    setting = protocol["louis"]["interval_setting"]
    louis = [{"cell": name, **cell["louis"][setting]} for name, cell in cells.items()
             if setting in cell.get("louis", {})]
    shares = [entry["entries_within_the_t_interval"] / entry["entries"] for entry in louis if entry["entries"]]
    feasible = (bool(louis) and all(entry["ok"] == entry["requested"] for entry in louis)
                and min(shares, default=0.0) >= thresholds["louis_share_within_t"])
    information_gates = {
        "I1_need": {"band": [ratio_low, ratio_high], "findings": needs, "passed": bool(needs)},
        "I2_feasible": {"setting": setting, "smallest_share_within_t": min(shares, default=None),
                        "limit": thresholds["louis_share_within_t"], "passed": feasible}}
    information = ("go" if needs and feasible else "needed_not_feasible" if needs else "not_needed")
    # Reported beside the gates and never one of them: the fitted association against the gain
    # realized on fresh subjects, which is in-sample optimism and not a property of the summary.
    optimism = []
    for name, cell in cells.items():
        entry = cell["log_score_gain"].get("WT+AGE")
        if entry:
            optimism.append({"cell": name, "relative_optimism": entry["median_optimism"] / entry["truth"]})
    return {"association_section": {"decision": association, "gates": gates,
                                    "reported": {"relative_optimism": optimism}},
            "information_metric": {"decision": information, "gates": information_gates}}
