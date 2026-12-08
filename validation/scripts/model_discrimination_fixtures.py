#!/usr/bin/env python3
"""Writes the fixtures of the model-discrimination study (issue #238) under
`validation/model_discrimination/fixtures/`: the model pairs, the design templates and the requests
of the committed smoke runs. Deterministic: no random number is drawn (a template's observation
values are placeholders a study's simulation replaces)."""

import copy
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "model_discrimination" / "fixtures"

REQUEST = "mantra.model-discrimination-request/v1alpha1"


def write(name, value):
    path = OUT / name
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


def parameter(id_, value, unit, domain="positive", role="structural"):
    return {"id": id_, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def fixed(id_):
    return {"op": "fixed", "id": id_}


def lognormal(parameter_id, effect_id):
    return {"op": "multiply", "args": [fixed(parameter_id), {"op": "exp", "arg": {"op": "random_effect", "id": effect_id}}]}


def package(model, capabilities):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": capabilities,
        "extensions": {},
    }


def weight_power(expression, coefficient):
    """`expression * (WT / 70)^coefficient`, the coefficient on the log scale."""
    return {
        "op": "multiply",
        "args": [
            expression,
            {"op": "exp", "arg": {"op": "multiply", "args": [
                fixed(coefficient),
                {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                      "denominator": {"op": "constant", "value": 70.0}}},
            ]}},
        ],
    }


ERRORS = {
    "proportional": ([("SIGMA_PROP", 0.15, "1")], {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
    "additive": ([("SIGMA_ADD", 0.25, "mg/L")], {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
    "combined": ([("SIGMA_ADD", 0.15, "mg/L"), ("SIGMA_PROP", 0.1, "1")],
                 {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}),
}


def one_compartment(id_, covariate_power=False, weight_on=None, error="proportional", site=False,
                    volume_effect=True):
    """One-compartment IV bolus with log-normal clearance (and volume, unless `volume_effect` is
    off). `weight_on` (`"CL"` or `"V"`; `covariate_power` is `"CL"`) multiplies that parameter by
    `(WT / 70)^BETA`, zero in the package, so the model is the one without it at `BETA = 0`.
    `error` names the residual model; `site` adds a site-level effect on clearance."""
    if covariate_power:
        weight_on = "CL"
    residual, likelihood = ERRORS[error]
    parameters = [parameter("CL", 3.0, "L/h"), parameter("V", 25.0, "L")]
    clearance, volume = lognormal("CL", "ETA_CL"), fixed("V")
    effects, covariance = ["ETA_CL"], [[0.09]]
    if volume_effect:
        volume = lognormal("V", "ETA_V")
        effects, covariance = ["ETA_CL", "ETA_V"], [[0.09, 0.0], [0.0, 0.04]]
    if site:
        clearance = {"op": "multiply", "args": [clearance, {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE"}}]}
    if weight_on == "CL":
        parameters.append(parameter("BETA_WT", 0.0, "1", domain="real"))
        clearance = weight_power(clearance, "BETA_WT")
    elif weight_on == "V":
        parameters.append(parameter("BETA_V", 0.0, "1", domain="real"))
        volume = weight_power(volume, "BETA_V")
    parameters += [parameter(id_r, value, unit, role="residual") for id_r, value, unit in residual]
    blocks = [{"id": "IIV", "effects": effects, "covariance": covariance}]
    if site:
        blocks.append({"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
                       "level": {"group": {"covariate": "SITE"}}})
    model = {
        "id": id_,
        "parameters": parameters,
        "random_effects": blocks,
        "individual_parameters": [
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": volume},
        ],
        "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                        "clearance": "CL_i", "volume": "V_i"}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                       "likelihood": likelihood}],
    }
    return package(model, ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"])


def rate(id_, parameter_id, effect=None):
    expression = lognormal(parameter_id, effect) if effect else fixed(parameter_id)
    return {"id": id_, "unit": {"symbol": "1/h"}, "expression": expression}


def parent_metabolite(id_, peripheral, liver):
    """A parent and its metabolite, both observed as amounts with additive error. `peripheral`
    gives the parent a tissue compartment; `liver` forms the metabolite through a delay
    compartment instead of directly. The generator has both, candidate A the first only and
    candidate B the second only: each is wrong for one endpoint."""
    parameters = [parameter("K_EL", 0.12, "1/h"), parameter("K_MET", 0.10, "1/h"), parameter("K_M", 0.25, "1/h")]
    compartments = ["Parent", "Metabolite"]
    individual = [rate("k_el", "K_EL", "ETA_EL"), rate("k_met", "K_MET"), rate("k_m", "K_M")]
    transfers = []
    if peripheral:
        parameters += [parameter("K12", 0.6, "1/h"), parameter("K21", 0.3, "1/h")]
        compartments.insert(1, "Tissue")
        individual += [rate("k12", "K12"), rate("k21", "K21")]
        transfers += [{"from": "Parent", "to": "Tissue", "rate": "k12"}, {"from": "Tissue", "to": "Parent", "rate": "k21"}]
    if liver:
        parameters.append(parameter("K_FORM", 0.5, "1/h"))
        compartments.insert(-1, "Liver")
        individual.append(rate("k_form", "K_FORM"))
        transfers += [{"from": "Parent", "to": "Liver", "rate": "k_met"}, {"from": "Liver", "to": "Metabolite", "rate": "k_form"}]
    else:
        transfers.append({"from": "Parent", "to": "Metabolite", "rate": "k_met"})
    parameters += [parameter("SIGMA_PARENT", 2.0, "mg", role="residual"),
                   parameter("SIGMA_MET", 0.6, "mg", role="residual")]
    endpoint = lambda id_e, compartment, sigma: {  # noqa: E731
        "id": id_e, "component": "PK", "prediction": {"compartment": {"id": compartment}},
        "likelihood": {"kind": "additive_normal", "sigma_add": sigma}}
    model = {
        "id": id_,
        "parameters": parameters,
        "random_effects": [{"id": "IIV", "effects": ["ETA_EL"], "covariance": [[0.06]]}],
        "individual_parameters": individual,
        "components": [{"kind": "matrix_exponential", "id": "PK", "compartments": compartments,
                        "transfers": transfers,
                        "eliminations": [{"compartment": "Parent", "rate": "k_el"},
                                         {"compartment": "Metabolite", "rate": "k_m"}],
                        "dose_compartment": "Parent"}],
        "endpoints": [endpoint("PARENT", "Parent", "SIGMA_PARENT"), endpoint("METABOLITE", "Metabolite", "SIGMA_MET")],
    }
    return package(model, ["pk.matrix_exponential", "route.iv_bolus", "iiv.lognormal", "endpoint.multiple"])


# Body weights of the template's subjects: a fixed spread about 70 kg (no draw).
WEIGHTS = [48.0, 55.0, 61.0, 66.0, 70.0, 74.0, 79.0, 85.0, 93.0, 104.0, 58.0, 88.0]
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]


def template(weights=WEIGHTS, times=TIMES, dose=100.0):
    records, row = [], 0
    for index, weight in enumerate(weights):
        subject = f"s{index + 1:02d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": dose})
        row += 1
        records.append({"subject": subject, "time": 0.0, "source_row": row, "kind": "covariate_value",
                        "covariate": "WT", "value": weight})
        row += 1
        for time in times:
            records.append({"subject": subject, "time": time, "source_row": row, "kind": "observation", "value": 1.0})
            row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 30.0, "upper": 200.0},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    }


def two_endpoint_template(subjects=16, times=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0), dose=100.0):
    records, row = [], 0
    for index in range(subjects):
        subject = f"s{index + 1:02d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": dose})
        row += 1
        for time in times:
            for endpoint in ("PARENT", "METABOLITE"):
                records.append({"subject": subject, "time": time, "source_row": row, "endpoint": endpoint,
                                "kind": "observation", "value": 1.0})
                row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg"}, "records": records}


def site_template(sites=6, per_site=6):
    """`sites` sites of `per_site` subjects: the weights cycle so every site spans them."""
    document = template(weights=[WEIGHTS[(site * 5 + index) % len(WEIGHTS)]
                                 for site in range(sites) for index in range(per_site)])
    records, row = [], 0
    for record in document["records"]:
        if record["kind"] == "dose":
            site = (int(record["subject"][1:]) - 1) // per_site
            records.append({"subject": record["subject"], "time": 0.0, "source_row": row,
                            "kind": "covariate_value", "covariate": "SITE", "value": f"S{site}"})
            row += 1
        records.append({**record, "source_row": row})
        row += 1
    document["records"] = records
    document["covariates"].append({"id": "SITE", "value": {"type": "categorical", "levels": [f"S{s}" for s in range(sites)]},
                                   "missingness": {"policy": "forbidden"}})
    return document


def request(models, statistic, decision, scenarios, replicates, designs=None, gates=None):
    document = {"schema_version": REQUEST, "models": models, "statistic": statistic, "decision": decision,
                "scenarios": scenarios, "replicates": replicates, "seed": 238}
    if designs:
        document["designs"] = designs
    if gates:
        document["gates"] = gates
    return document


TWO_SIDED = lambda low, high: {  # noqa: E731
    "reject_a_above": {"provider": "fixed", "value": high}, "reject_b_below": {"provider": "fixed", "value": low}}
BOTH = [{"id": "under_a", "generator": {"kind": "a"}}, {"id": "under_b", "generator": {"kind": "b"}}]


def error_request(replicates, statistic=None, decision=None, designs=None):
    """Strictly non-nested: proportional (A) against additive (B) residual error, and a combined
    error neither candidate holds. The default procedure is Vuong's standardized difference
    against the normal's 2.5% points, with no pretest (the pair is distinguishable by
    construction)."""
    return request(
        {"a": {"label": "proportional error"}, "b": {"label": "additive error"}},
        statistic or {"kind": "log_score_difference", "standardized": True},
        decision or TWO_SIDED(-1.959963984540054, 1.959963984540054),
        BOTH + [{"id": "neither", "generator": {"kind": "external", "model": "error_combined.model.json"}}],
        replicates, designs)


def overlap_request(replicates, designs=None):
    """Overlapping: a weight effect on clearance (A) against one on volume (B), under a generator
    with neither, where the two models are the same law. The pretest's threshold is calibrated on
    that generator, so the procedure should return `indeterminate` there."""
    return request(
        {"a": {"label": "weight on clearance"}, "b": {"label": "weight on volume"}},
        {"kind": "log_score_difference", "standardized": True},
        {**TWO_SIDED(-1.959963984540054, 1.959963984540054),
         "distinguishable_above": {"provider": "empirical", "scenario": "same_law", "level": 0.05}},
        [{"id": "same_law", "generator": {"kind": "external", "model": "nested_restricted.model.json"}},
         {"id": "clearance", "generator": {"kind": "a"}, "truths": [{"id": "beta_0_75", "values": {"BETA_WT": 0.75}}]},
         {"id": "volume", "generator": {"kind": "b"}, "truths": [{"id": "beta_1", "values": {"BETA_V": 1.0}}]}],
        replicates, designs)


def endpoint_request(replicates, statistic=None, designs=None):
    """Two endpoints, a generator neither candidate holds: A is right for the parent, B for the
    metabolite. The decision is the sign of the statistic; the statistic is the joint log score
    or a declared weighting of the endpoints."""
    return request(
        {"a": {"label": "tissue distribution, direct metabolite"},
         "b": {"label": "no tissue, delayed metabolite"}},
        statistic or {"kind": "log_score_difference"},
        TWO_SIDED(0.0, 0.0),
        [{"id": "both_features", "generator": {"kind": "external", "model": "endpoint_truth.model.json"}}],
        replicates, designs)


def site_request(replicates):
    """The nested pair under a site-level effect: the independent unit is the site."""
    return request(
        {"a": {"label": "no weight effect, site effect"},
         "b": {"label": "weight effect, site effect", "fit": {"starts": [{"kind": "from_fit_of_other"}]}}},
        {"kind": "log_score_difference"},
        {"reject_a_above": {"provider": "empirical", "scenario": "null", "level": 0.05},
         "reject_b_below": {"provider": "never"}},
        [{"id": "null", "generator": {"kind": "a"}, "hypothesis": {"role": "null", "rejection": "prefer_b"}},
         {"id": "effect", "generator": {"kind": "b"}, "truths": [{"id": "beta_0_75", "values": {"BETA_WT": 0.75}}],
          "hypothesis": {"role": "alternative", "rejection": "prefer_b"}}],
        replicates)


def boundary_request(replicates, designs=None):
    """A variance on its boundary: A has no between-subject variability of volume, B estimates
    it. Under A the likelihood-ratio statistic is not chi-square with one degree of freedom."""
    return request(
        {"a": {"label": "no variability of volume"},
         "b": {"label": "variability of volume"}},
        {"kind": "likelihood_ratio", "restricted": "a"},
        {"reject_a_above": {"provider": "empirical", "scenario": "null", "level": 0.05},
         "reject_b_below": {"provider": "never"}},
        [{"id": "null", "generator": {"kind": "a"}, "hypothesis": {"role": "null", "rejection": "prefer_b"}},
         {"id": "variance", "generator": {"kind": "b"}, "hypothesis": {"role": "alternative", "rejection": "prefer_b"}}],
        replicates, designs)


def nested_request(replicates, designs, effects):
    """The nested pair: A restricted (no weight effect), B full. A is rejected above the empirical
    95% quantile of the likelihood-ratio statistic under A; B is never rejected, so a dataset that
    does not reject A is indeterminate (the test does not accept its null)."""
    return {
        "schema_version": REQUEST,
        "models": {
            "a": {"label": "no weight effect on clearance"},
            "b": {"label": "power weight effect on clearance",
                  "fit": {"starts": [{"kind": "from_fit_of_other"}]}},
        },
        "statistic": {"kind": "likelihood_ratio", "restricted": "a"},
        "decision": {
            "reject_a_above": {"provider": "empirical", "scenario": "null", "level": 0.05},
            "reject_b_below": {"provider": "never"},
        },
        "scenarios": [
            {"id": "null", "generator": {"kind": "a"}, "hypothesis": {"role": "null", "rejection": "prefer_b"}},
            {"id": "effect", "generator": {"kind": "b"},
             "truths": [{"id": f"beta_{str(effect).replace('.', '_')}", "values": {"BETA_WT": effect}} for effect in effects],
             "hypothesis": {"role": "alternative", "rejection": "prefer_b"}},
        ],
        "designs": [{"kind": "subjects", "id": f"n{n}", "subjects": n} for n in designs],
        "replicates": replicates,
        "seed": 238,
        "gates": {"type_one_error": {"nominal": 0.05}, "power": {"target": 0.8}},
    }


def linear_gaussian(id_, slope):
    """`y_ij = (THETA + eta_i) t_j + eps_ij`: a constant-rate `generic_ode`, linear in its one
    random effect with additive normal error, so the Laplace term is the exact marginal and the
    log-likelihood ratio of two slopes is Gaussian in closed form."""
    model = {
        "id": id_,
        "parameters": [
            parameter("THETA", slope, "mg/h", domain="real"),
            parameter("SIGMA_ADD", LINEAR["sigma"], "mg", role="residual"),
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[LINEAR["omega"] ** 2]]}],
        "individual_parameters": [
            {"id": "R_i", "unit": {"symbol": "mg/h"},
             "expression": {"op": "add", "args": [fixed("THETA"), {"op": "random_effect", "id": "ETA"}]}},
        ],
        "components": [{"kind": "generic_ode", "id": "LINE", "compartments": ["X"],
                        "derivatives": [{"op": "individual", "id": "R_i"}],
                        "dosing": {"mode": "direct", "dose_compartment": "X"}}],
        "endpoints": [{"id": "Y", "component": "LINE", "prediction": {"compartment": {"id": "X"}},
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
    }
    return package(model, ["pk.generic_ode", "route.iv_bolus"])


# The simple-versus-simple pair: two slopes, everything held.
LINEAR = {"slope_a": 1.0, "slope_b": 1.25, "omega": 0.3, "sigma": 0.5, "times": [1.0, 2.0, 3.0, 4.0],
          "subjects": 10, "level": 0.05}
LINEAR_HELD = {"schema_version": "mantra.held-parameter-request/v1alpha1",
               "held": [{"kind": "parameter", "id": "THETA"}, {"kind": "parameter", "id": "SIGMA_ADD"},
                        {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA"]}]}


def linear_template():
    records, row = [], 0
    for index in range(LINEAR["subjects"]):
        for time in LINEAR["times"]:
            records.append({"subject": f"s{index + 1:02d}", "time": time, "source_row": row,
                            "kind": "observation", "value": 1.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def neyman_pearson():
    """The log-likelihood ratio `T = l_B - l_A` of the two simple hypotheses: per subject
    `y ~ N(theta t, omega^2 t t' + sigma^2 I)`, so with `d^2 = (theta_B - theta_A)^2 t't /
    (sigma^2 + omega^2 t't)` (Sherman-Morrison), `T ~ N(-n d^2 / 2, n d^2)` under A and
    `N(+n d^2 / 2, n d^2)` under B. The most powerful level-alpha test of A rejects above
    `-n d^2 / 2 + z sqrt(n) d`."""
    from statistics import NormalDist
    tt = sum(t * t for t in LINEAR["times"])
    d2 = (LINEAR["slope_b"] - LINEAR["slope_a"]) ** 2 * tt / (LINEAR["sigma"] ** 2 + LINEAR["omega"] ** 2 * tt)
    n = LINEAR["subjects"]
    z = NormalDist().inv_cdf(1.0 - LINEAR["level"])
    threshold = -n * d2 / 2.0 + z * (n * d2) ** 0.5
    power = 1.0 - NormalDist().cdf((threshold - n * d2 / 2.0) / (n * d2) ** 0.5)
    return {"d2": d2, "threshold": threshold, "power": power}


def simple_request(replicates):
    fit = {"held": LINEAR_HELD}
    return {
        "schema_version": REQUEST,
        "models": {"a": {"label": f"slope {LINEAR['slope_a']}", "fit": fit},
                   "b": {"label": f"slope {LINEAR['slope_b']}", "fit": fit}},
        "statistic": {"kind": "log_score_difference"},
        "decision": {"reject_a_above": {"provider": "fixed", "value": neyman_pearson()["threshold"]},
                     "reject_b_below": {"provider": "never"}},
        "scenarios": [
            {"id": "under_a", "generator": {"kind": "a"}, "hypothesis": {"role": "null", "rejection": "prefer_b"}},
            {"id": "under_b", "generator": {"kind": "b"}, "hypothesis": {"role": "alternative", "rejection": "prefer_b"}},
        ],
        "replicates": replicates,
        "seed": 238,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write("nested_restricted.model.json", one_compartment("discrimination-nested-restricted"))
    write("nested_full.model.json", one_compartment("discrimination-nested-full", covariate_power=True))
    write("pk_weight.events.json", template())
    write("linear_a.model.json", linear_gaussian("discrimination-linear-a", LINEAR["slope_a"]))
    write("linear_b.model.json", linear_gaussian("discrimination-linear-b", LINEAR["slope_b"]))
    write("linear.events.json", linear_template())
    write("simple_smoke.request.json", simple_request({"evaluation": 400}))
    write("error_additive.model.json", one_compartment("discrimination-error-additive", error="additive"))
    write("error_combined.model.json", one_compartment("discrimination-error-combined", error="combined"))
    write("weight_volume.model.json", one_compartment("discrimination-weight-volume", weight_on="V"))
    write("boundary_restricted.model.json", one_compartment("discrimination-boundary-restricted", volume_effect=False))
    write("endpoint_truth.model.json", parent_metabolite("discrimination-endpoint-truth", True, True))
    write("endpoint_a.model.json", parent_metabolite("discrimination-endpoint-a", True, False))
    write("endpoint_b.model.json", parent_metabolite("discrimination-endpoint-b", False, True))
    write("endpoint.events.json", two_endpoint_template())
    write("site_restricted.model.json", one_compartment("discrimination-site-restricted", site=True))
    write("site_full.model.json", one_compartment("discrimination-site-full", site=True, weight_on="CL"))
    write("site.events.json", site_template())
    smoke = {"evaluation": 8}
    write("error_smoke.request.json", error_request(smoke))
    write("overlap_smoke.request.json", overlap_request({"calibration": 12, "evaluation": 8}))
    write("endpoint_smoke.request.json", endpoint_request(smoke))
    write("site_smoke.request.json", site_request({"calibration": 12, "evaluation": 8}))
    write("boundary_smoke.request.json", boundary_request({"calibration": 12, "evaluation": 8}))
    write("nested_smoke.request.json",
          nested_request({"calibration": 12, "evaluation": 8}, [12, 24], [0.75]))
    # The same pair at a supplied threshold with the accelerators' settings: what `mapped`,
    # `parametric` and `apply` run on without a study report (the R parity cases).
    accelerated = nested_request({"calibration": 12, "evaluation": 12}, [12, 24], [0.75])
    accelerated["decision"]["reject_a_above"] = {"provider": "fixed", "value": 3.841458820694124}
    accelerated["gates"] = {}
    accelerated["mapped"] = {"units": 96, "resamples": 200, "pools": 2}
    accelerated["parametric"] = {"replicates": 12, "bootstrap": 20}
    write("nested_accelerators_smoke.request.json", accelerated)


if __name__ == "__main__":
    main()
