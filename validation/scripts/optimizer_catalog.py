"""The population optimizer catalog, read from the built CLI (issue #231).

`mantra optimizers` prints what `mantra-fit` states once about every optimizer: its public name,
the other spellings it accepts, its family and status, a display name and its capabilities.
Validation scripts take their optimizer lists and legend labels from here instead of keeping
their own, and verifiers use `require_accounted_for` so that an optimizer missing from a report is
a failure unless the study excludes it by name with a reason.
"""

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def catalog():
    """The catalog as a list of dicts, in the order `mantra` lists the optimizers."""
    binary = REPOSITORY / "target/release/mantra"
    if os.name == "nt":
        binary = binary.with_suffix(".exe")
    if not binary.exists():
        raise SystemExit(f"{binary} is missing; build it with `cargo build --release -p mantra-cli`")
    result = subprocess.run([str(binary), "optimizers"], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"`mantra optimizers` failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def names():
    """Canonical optimizer names, catalog order."""
    return [spec["name"] for spec in catalog()]


def default_first(local_only=False):
    """Canonical names with the default optimizer first, the rest in catalog order.

    `local_only` leaves out the population searches (issue #306), which need a search request
    declared for the model they search and take no per-iteration step, the recovery stages
    (issues #305, #307), which optimize another objective, and the posterior samplers (issue #304),
    which need a population prior and return draws, NPAG (issue #304), a stage that estimates a
    discrete mixing distribution and refuses a Laplace fit by name (issue #434: the optimizer
    benchmark recorded it as a failed arm in every case),
    the penalized fit (issue #368), which needs declared coefficient groups,
    and the variational stage (issue #55), which optimizes a bound and returns a stage result.
    """
    specs = [s for s in catalog()
             if not (local_only and s["family"] in ("population-search", "first-order-trust-region",
                                                    "expectation-maximization", "evaluation",
                                                    "posterior-sampling", "nonparametric",
                                                    "penalized-proximal-newton",
                                                    "variational-inference"))]
    return [s["name"] for s in specs if s["status"] == "default"] + [s["name"] for s in specs if s["status"] != "default"]


def population_searches():
    """The population search optimizers (issue #306), catalog order."""
    return [spec["name"] for spec in catalog() if spec["family"] == "population-search"]


def search_exclusions(reason="a population search has no per-iteration step to compare; its cost per "
                      "candidate and per generation is recorded in validation/global_start"):
    """`require_accounted_for`'s exclusions for every population search, with one reason."""
    return {name: reason for name in population_searches()}


def first_order_optimizers():
    """The recovery stages that optimize another objective than the marginal integral: the
    FirstOrderGaussianContinuous step (issue #305), the IterativeTwoStageGaussian stage (issue
    #307), the SAEM reference stage and the importance-sampling evaluation (issue #54), catalog
    order."""
    return [spec["name"] for spec in catalog()
            if spec["family"] in ("first-order-trust-region", "expectation-maximization", "evaluation")]


def objective_exclusions(reason="a recovery stage of another objective (FirstOrderGaussianContinuous, "
                         "issue #305; IterativeTwoStageGaussian, issue #307) that returns a stage "
                         "result; its own costs are measured in validation/first_order_recovery"):
    """`require_accounted_for`'s exclusions for every optimizer of another objective."""
    return {name: reason for name in first_order_optimizers()}


def posterior_samplers():
    """The posterior samplers (issue #304), catalog order."""
    return [spec["name"] for spec in catalog() if spec["family"] == "posterior-sampling"]


def sampler_exclusions(reason="a posterior sampler (issue #304) returns draws of a declared posterior, "
                       "not an iterate; its cost per effective draw is measured in "
                       "validation/posterior_sampling"):
    """`require_accounted_for`'s exclusions for every posterior sampler, with one reason."""
    return {name: reason for name in posterior_samplers()}


def nonparametric_optimizers():
    """NPAG (issue #304), catalog order."""
    return [spec["name"] for spec in catalog() if spec["family"] == "nonparametric"]


def nonparametric_exclusions(reason="NPAG (issue #304) returns a support distribution of the random "
                             "effects, not an iterate; its costs are measured in validation/nonparametric"):
    """`require_accounted_for`'s exclusions for every nonparametric stage, with one reason."""
    return {name: reason for name in nonparametric_optimizers()}


def penalized_exclusions(reason="a penalized fit (issue #368) needs declared groups of real-domain "
                         "coefficients, which the benchmark models have none of; it is timed in "
                         "validation/covariates_bayesian"):
    """`require_accounted_for`'s exclusions for every penalized optimizer, with one reason."""
    return {spec["name"]: reason for spec in catalog() if spec["family"] == "penalized-proximal-newton"}


def variational_exclusions(reason="the variational stage (issue #55) optimizes GaussianVariationalBound, "
                           "a bound and never the marginal objective, and returns a stage result; "
                           "its costs are measured in validation/neural_inference"):
    """`require_accounted_for`'s exclusions for every variational optimizer, with one reason."""
    return {spec["name"]: reason for spec in catalog() if spec["family"] == "variational-inference"}


def experimental_exclusions(reason="an experimental optimizer (issue #418: `ess`; issue #55: `variational`) is opt-in research, "
                            "never a default; it is not benchmarked, and its own oracle and measurement "
                            "are validation/global_start, validation/neural_inference and the issue"):
    """`require_accounted_for`'s exclusions for every experimental optimizer, with one reason."""
    return {spec["name"]: reason for spec in catalog() if spec["status"] == "experimental"}


def display_names():
    return {spec["name"]: spec["display_name"] for spec in catalog()}


def require_accounted_for(reported, excluded=None, what="report"):
    """Fails unless every catalog optimizer is in `reported` or excluded with a reason.

    `reported` holds arm names; an arm may be an optimizer under a named policy
    (`rtr-matrix-free`, `rtr@adaptive+predictor`), which counts for its optimizer.
    """
    excluded = excluded or {}
    reported = set(reported)

    def covered(name):
        return any(arm == name or arm.startswith((name + "-", name + "@")) for arm in reported)

    missing = [name for name in names() if not covered(name) and not excluded.get(name, "").strip()]
    if missing:
        raise SystemExit(
            f"{what} neither covers nor explicitly excludes: {', '.join(missing)} "
            f"(covered arms: {', '.join(sorted(reported))})"
        )
