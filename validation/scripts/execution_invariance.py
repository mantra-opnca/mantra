#!/usr/bin/env python3
"""Issue #17: old-build-versus-new-build invariance of every execution path.

Restructuring how work is scheduled, stored and batched (one execution layer, a prepared population,
lane kernels) must not change a bit of any result in the strict mode. This is the gate that says so.
It is `consolidation_invariance.py` (issue #231) with a wider case list:

  * the `fit_characterization` example, unchanged: every optimizer, the occasion / group /
    group+occasion / group-chain fitters and their uncertainty reports, each at 1 and 4 threads;
  * every `./target/release/mantra ...` line of the `validation` recipe in the justfile, harvested
    rather than copied so the two cannot drift, with its output redirected to a scratch file and
    run on the ambient pool as the recipe runs it; and
  * `EXTRA`, the commands the `validation` recipe reaches only through examples: adaptive
    Gauss-Hermite, surface exploration, decisions, sampling design, derived metrics, declared
    outputs, identifiability, mixture classification, state decoding, captured subject failures,
    once per thread count (1 and 4) for the commands that take `--threads`.

Both builds run on this machine, so exact floats are comparable: a JSON number is printed as the
shortest text that reads back to the same double, so byte equality of a report is bit equality of
every number in it.

`--control` then shows that the gate can fail: it applies
`validation/execution/reassociation_control.patch` (the population objective summed over subjects in
reverse order, a pure reassociation) to the baseline worktree, rebuilds, and requires at least one
case to differ from the unpatched baseline. A gate that passed under that patch would be measuring
nothing.

Usage: execution_invariance.py ROOT BASELINE_REV [--expect PATTERN ...] [--filter SUBSTRING] [--control]
Writes ROOT/validation/execution/reports/invariance.json (hashes only, no floats).
"""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402

THREAD_COUNTS = (1, 4)
OUTPUT_FLAGS = ("--output", "--report-output", "--uncertainty-output", "--bundle")
CONTROL_PATCH = "validation/execution/reassociation_control.patch"

BASIC = "validation/basic/fixtures"
EXPLORE = "validation/explore/fixtures"
DECISION = "validation/decision/fixtures"
SAMPLING = "validation/design_sampling/fixtures"
METRICS = "validation/derived_metrics/fixtures"
TRACES = "validation/output_traces/fixtures"
ERRORS = "validation/error-handling/fixtures"
IDENT = "validation/identifiability_design/fixtures"
GEOMETRIC = "validation/geometric_uncertainty"
GATE_FIXTURES = "validation/execution/fixtures/"
NEURAL = ["fixtures/neural_hybrid_ode.model.json", "fixtures/neural_hybrid_ode.events.json"]
TURNOVER = [f"examples/models/indirect-response-type-1/{part}.json" for part in ("model", "events")]
# A closed form whose Q, V2, TM50 and HILL carry no random effect of their own, so that the EM stages'
# M-step moves them by the observation term's own derivatives.
MATURATION = [f"examples/models/allometry-maturation/{part}.json" for part in ("model", "events")]
# The explicit jet steppers at every order, which the adjoint's gradient and a device need.
TSIT45 = [part for order in ("value-only", "first-order", "second-order", "higher-order")
          for part in (f"--generic-ode-solver-{order}", "tsit45_jet")]
VARIATIONAL = ["--optimizer", "variational", "--population-objective", "gaussian-variational-bound",
               "--ode-gradient", "checkpointed_adjoint", "--no-uncertainty", "--output", "{out}"]


def adjoint_fit(optimizer):
    return ["fit", *NEURAL, *TSIT45, "--ode-gradient", "contracted_adjoint", "--optimizer", optimizer,
            "--max-iterations", "3", "--no-uncertainty", "--output", "{out}"]


def variational_fit(request):
    return ["fit", *NEURAL, *TSIT45, *VARIATIONAL,
            "--variational-request", f"{GATE_FIXTURES}{request}.variational-request.json"]


def search_fit(optimizer):
    return ["fit", *TURNOVER, *TSIT45, "--optimizer", optimizer,
            "--search-request", f"{GATE_FIXTURES}{optimizer}.global-search-request.json",
            "--max-iterations", "2", "--no-uncertainty", "--output", "{out}"]


def em_fit(optimizer, objective, *arguments):
    return ["fit", *MATURATION, "--optimizer", optimizer, "--population-objective", objective, *arguments,
            "--no-uncertainty", "--output", "{out}"]


SIMPLE = [f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json"]
ORAL = ["fixtures/one_compartment_oral.model.json", "fixtures/one_compartment_oral.events.json"]

# name -> arguments. `{out}` is replaced by a scratch path; a command that takes `--threads` and
# does not name it here is run once per entry of THREAD_COUNTS.
EXTRA = {
    "agq/fit-n3": ["fit", *SIMPLE, "--agq-nodes", "3", "--max-iterations", "6",
                   "--no-uncertainty", "--output", "{out}"],
    "agq/fit-n5-bfgs": ["fit", *SIMPLE, "--agq-nodes", "5", "--optimizer", "bfgs",
                        "--max-iterations", "6", "--no-uncertainty", "--output", "{out}"],
    "agq/laplace-adequacy": ["laplace-adequacy", *SIMPLE, "--agq-nodes", "5", "--output", "{out}"],
    "explore/slice": ["explore", f"{EXPLORE}/simple.model.json", f"{EXPLORE}/simple.events.json",
                      f"{EXPLORE}/cl_held.request.json", "--output", "{out}"],
    "explore/profile": ["explore", f"{EXPLORE}/simple.model.json", f"{EXPLORE}/simple.events.json",
                        f"{EXPLORE}/cl_profile.request.json", "--output", "{out}"],
    "explore/sobol": ["explore", f"{EXPLORE}/simple.model.json", f"{EXPLORE}/simple.events.json",
                      f"{EXPLORE}/sobol_held.request.json", "--output", "{out}"],
    "design/interval": ["design", f"{DECISION}/decision_oral.model.json",
                        f"{DECISION}/decision_oral.events.json",
                        f"{DECISION}/interval.decision-request.json", "--output", "{out}"],
    "design/band": ["design", f"{DECISION}/decision_oral.model.json",
                    f"{DECISION}/decision_oral.events.json",
                    f"{DECISION}/band_dp.decision-request.json", "--output", "{out}"],
    # The only decision strategy whose candidates run in parallel: a scrambled Sobol' scan.
    "design/sobol-scan": ["design", f"{DECISION}/decision_oral.model.json",
                          f"{DECISION}/decision_oral.events.json",
                          f"{GATE_FIXTURES}sobol_scan.decision-request.json",
                          "--output", "{out}"],
    # The iv_bolus request, not the oral one: the oral search takes about a minute per run.
    "design-sampling/iv-bolus": ["design-sampling", f"{SAMPLING}/iv_bolus.model.json",
                                 f"{SAMPLING}/iv_bolus.events.json",
                                 f"{SAMPLING}/iv_bolus.design-request.json", "--output", "{out}"],
    "metrics/oral-population": ["metrics", *ORAL,
                                f"{METRICS}/oral_population.derived-metric-request.json",
                                "--output", "{out}"],
    "outputs/oral-typical": ["outputs", *ORAL, f"{TRACES}/oral_typical.output-trace-request.json",
                             "--output", "{out}"],
    "identifiability/eta-zero": [
        "identifiability", f"{IDENT}/amount_one_compartment.model.json",
        f"{IDENT}/amount_one_compartment.events.json",
        "--request", f"{IDENT}/amount_one_compartment.eta_zero.request.json", "--output", "{out}"],
    "identifiability/ensemble": [
        "identifiability", f"{IDENT}/amount_one_compartment.model.json",
        f"{IDENT}/amount_one_compartment.events.json",
        "--request", f"{IDENT}/amount_one_compartment.ensemble.request.json", "--output", "{out}"],
    "classify/two-class": [
        "classify", "validation/population_mixture/fixtures/two_class_recovery.model.json",
        "fixtures/one_compartment_oral.events.json", "--output", "{out}"],
    "mixture/evaluate-two-class": [
        "evaluate-population", "validation/population_mixture/fixtures/two_class_recovery.model.json",
        "fixtures/one_compartment_oral.events.json", "--output", "{out}"],
    "decode/seizure-chain": [
        "decode", "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json",
        "--output", "{out}"],
    "sir/conventional": [
        "sir", f"{GEOMETRIC}/fixtures/positive_initial.model.json",
        f"{GEOMETRIC}/fixtures/population.events.json",
        "--fit-result", f"{GEOMETRIC}/reports/positive_fit.json",
        "--request", "validation/sir/fixtures/conventional.sir-request.json",
        "--output", "{out}", "--uncertainty-output", "{out:uncertainty}"],
    # Mode searches from the fitted modes, and a bank's points from the base modes and cold (#480).
    "sir/fitted-modes": [
        "sir", f"{GEOMETRIC}/fixtures/positive_initial.model.json",
        f"{GEOMETRIC}/fixtures/population.events.json",
        "--fit-result", f"{GEOMETRIC}/reports/positive_fit.json",
        "--request", "validation/sir/fixtures/conventional.sir-request.json",
        "--mode-search-start", "fitted-modes", "--output", "{out}"],
    "postre/surface-bank": [
        "postre", "bank", f"{GEOMETRIC}/fixtures/positive_initial.model.json",
        f"{GEOMETRIC}/fixtures/population.events.json",
        "--fit-result", f"{GEOMETRIC}/reports/positive_fit.json",
        "--request", f"{GATE_FIXTURES}surface-bank.postre-request.json", "--output", "{out}"],
    # Solves whose own derivatives a mode search reads, the adjoint's gradient and Hessian, and the
    # variational bound's gradient by the checkpointed adjoint, plain and with an encoder (#484).
    "ode/turnover-rtr": ["fit", *TURNOVER, *TSIT45, "--max-iterations", "3", "--no-uncertainty",
                         "--output", "{out}"],
    "adjoint/neural-lbfgs": adjoint_fit("lbfgs"),
    "adjoint/neural-rtr": adjoint_fit("rtr"),
    "variational/bound": variational_fit("bound"),
    "variational/encoder": variational_fit("encoder"),
    # The EM stages, whose one M-step reads a draw over the coordinates it moves (#480).
    "em/saem": em_fit("saem", "stochastic-approximation-em",
                      "--saem-request", f"{GATE_FIXTURES}closed-form.saem-request.json"),
    "em/importance-em": em_fit("importance-em", "importance-sampling-em", "--importance-em-request",
                               f"{GATE_FIXTURES}closed-form.importance-em-request.json",
                               "--max-iterations", "2"),
    "em/iterative-two-stage": em_fit("iterative-two-stage", "iterative-two-stage-gaussian",
                                     "--max-iterations", "2"),
    # The samplers' chains: three of Metropolis-within-Gibbs, every block of which moves, and the
    # Louis information's (#480).
    "sampler/metropolis-gibbs": [
        "fit", *SIMPLE, "--optimizer", "metropolis-gibbs",
        "--population-objective", "bayesian-joint-continuous",
        "--population-prior", "validation/posterior_predictive/fixtures/prior.json",
        "--sampling-request", f"{GATE_FIXTURES}simple.sampling-request.json",
        "--no-uncertainty", "--output", "{out}"],
    "sampler/louis": [
        "information", *MATURATION, "--kind", "complete_data_louis",
        "--louis-request", f"{GATE_FIXTURES}closed-form.louis-request.json", "--output", "{out}"],
    # Generations of the population searches (#485).
    "search/cma-es": search_fit("cma-es"),
    "search/gage": search_fit("gage"),
    "search/multistart": search_fit("multistart"),
    "search/cooperative-ess": search_fit("ess"),
    "failures/evaluate-mixed": [
        "evaluate-population", f"{ERRORS}/oral_lognormal.model.json",
        f"{ERRORS}/mixed_population.events.json", "--capture-failures", "--output", "{out}"],
    "failures/evaluate-all-adversarial": [
        "evaluate-population", f"{ERRORS}/oral_lognormal.model.json",
        f"{ERRORS}/all_adversarial_population.events.json", "--capture-failures",
        "--output", "{out}"],
    "failures/evaluate-uncaptured": [
        "evaluate-population", f"{ERRORS}/oral_lognormal.model.json",
        f"{ERRORS}/mixed_population.events.json", "--output", "{out}"],
    "failures/fit-mixed": [
        "fit", f"{ERRORS}/oral_1eta_lognormal.model.json", f"{ERRORS}/mixed_population.events.json",
        "--capture-failures", "--max-iterations", "6", "--no-uncertainty", "--output", "{out}"],
    # And on a population with nothing to capture.
    "failures/fit-joint-captured": [
        "fit", *SIMPLE, "--optimizer", "joint-simultaneous", "--capture-failures",
        "--max-iterations", "6", "--no-uncertainty", "--output", "{out}"],
}

# The cases that hold an error's text, not a result. A case that refuses and is not listed here
# fails the gate: it compared nothing it was written to compare.
REFUSALS = [
    # A failing subject without --capture-failures ends the run.
    "failures/*uncaptured",
    # An option the optimizer has no use for, and a plan with occasions given to an eta-only fitter.
    *(f"fixed-metric/{name}/*" for name in ("bfgs", "euclidean", "joint-simultaneous", "lbfgs")),
    "predictor/joint-simultaneous/*",
    "mixture/joint-simultaneous/fit-weights-predictor",
    "rejected-occasion/*",
]


def harvest(root):
    """Every `./target/release/mantra` line of the justfile's `validation-serial` recipe (the flat list
    `just validation` runs as a dependency graph, issue #174), as
    {name: arguments} with each output path replaced by a scratch placeholder."""
    lines = (root / "justfile").read_text().splitlines()
    start = lines.index("validation-serial:") + 1
    cases = {}
    for line in lines[start:]:
        if line and not line[0].isspace():
            break
        text = line.strip()
        if not text.startswith("./target/release/mantra "):
            continue
        arguments = shlex.split(text)[1:]
        stem, outputs = None, 0
        for index, argument in enumerate(arguments[:-1]):
            if argument in OUTPUT_FLAGS:
                path = Path(arguments[index + 1])
                # validation/<layer>/reports/<file>.json -> <layer>.<file>
                parts = [p for p in path.with_suffix("").parts if p not in ("validation", "reports")]
                stem = stem or ".".join(parts)
                arguments[index + 1] = "{out}" if outputs == 0 else f"{{out:{argument[2:]}}}"
                outputs += 1
        if stem is None:
            # No output file: the report is on stdout. Name the case after its last input.
            stem = ".".join(p for p in Path(arguments[-1]).with_suffix("").parts
                            if p not in ("validation", "fixtures", "reports"))
        name = f"recipe/{arguments[0]}/{stem}"
        suffix = 2
        while name in cases:
            name = f"recipe/{arguments[0]}/{stem}#{suffix}"
            suffix += 1
        cases[name] = arguments
    if len(cases) < 40:
        sys.exit(f"harvested only {len(cases)} CLI lines from the validation recipe; "
                 "the recipe's shape has changed and this parser needs to follow it")
    return cases


def cli_cases(root, mantra):
    """The harvested cases as the recipe writes them, and each extra case once per thread count
    where its command takes `--threads`.

    A harvested line runs on the ambient pool, as it does in `just validation`: that recipe is
    sized for every core, and its heaviest fits take many minutes each on one thread. The
    requested-thread-count path is covered by the extra cases and by the `fit_characterization`
    example, which runs every fit at 1 and 4 threads.

    Every command that takes `--joint-pass` and does not name one is run under `direct`: the
    command's default became `auto` at issue #476, which takes the factored pass, equal to
    rounding and not in bits, wherever it covers the plan. `direct` is the pass a build before that
    ran by default, so what the gate compares did not change.
    """
    help_texts = {}

    def supports(command, flag="--threads"):
        if command not in help_texts:
            help_texts[command] = subprocess.run([str(mantra), command, "--help"],
                                                 capture_output=True, text=True).stdout
        return bool(re.search(rf"^\s+{flag}\b", help_texts[command], re.M))

    cases = dict(harvest(root))
    for name, arguments in EXTRA.items():
        # The gate's own fixtures are read from the working tree by both builds, so a case can be
        # added against a baseline commit that predates its fixture.
        arguments = [str(root / a) if a.startswith(GATE_FIXTURES) else a for a in arguments]
        if "--threads" in arguments or not supports(arguments[0]):
            cases[name] = arguments
            continue
        for threads in THREAD_COUNTS:
            cases[f"{name}@t{threads}"] = [*arguments, "--threads", str(threads)]
    return {name: [*arguments, "--joint-pass", "direct"]
            if "--joint-pass" not in arguments and supports(arguments[0], "--joint-pass")
            else arguments
            for name, arguments in cases.items()}


def group_of(name):
    parts = name.split("/")
    if parts[0] == "recipe":
        return f"recipe/{parts[1]}"
    if parts[0] in ("cli", "uncertainty"):
        return "/".join(parts[:2])
    return parts[0]


# What two runs of one build legitimately disagree on. Each entry is a field that records when or
# how long, never a result. The documents are JSON text inside JSON strings, so a quote may arrive
# escaped.
VOLATILE = [
    (re.compile(rb'(\\?"[a-z_]*wall_seconds\\?": )[-+0-9.eE]+'), rb"\g<1>0"),
    (re.compile(rb'(\\?"bundle_id\\?": \\?")run-[0-9]+(-[0-9a-f]{4})?'), rb"\g<1>run-0"),
    (re.compile(rb'(\\?"created_at\\?": \\?")[-0-9T:Z]+'), rb"\g<1>0"),
]


# Declared wire changes: field renames and removals made on purpose after the baseline revision.
# Each is applied to the parsed outputs of both builds, so the comparison still demands that every
# value the two formats share is identical; only the declared difference is forgiven. An entry
# is dead weight once the gate's baseline is past the commit that made the change.
#
# The baseline is `BASELINE` below. It was 503bc80b until issues #275 and #277, by which time 168
# of 349 cases differed from it:
#   - 146 because of those two issues: CWRES without its ridge in every fit and diagnostics case
#     (a relative 1.3e-8 at most), the content hashes of the golden run bundle that follow from
#     it, and the smallest metric eigenvalue of the two curvature reports (last bits);
#   - 11 that changed after the gate last passed (at issue #271) and were never declared. The
#     commits in between are issue #273's, whose rounding floor for the conditional-mode search
#     changes where a fit stops: eight `mixture/*` fits, `recipe/fit/initial_state.
#     population_fit_no_reset`, and `recipe/fit/multi_endpoint.fit` with its uncertainty report
#     (two of these are also among the 146);
#   - the rest declared under issues #17, #270 and #271.
# A gate that expects half its cases to differ tests little, so the baseline moved to the commit
# that closed #275 and #277 (ea488bcd) and both lists below started empty.
#
# It moved again at issue #280, when 172 of the 349 cases differed from ea488bcd:
#   - 5 declared under issue #272 (the metric-block repair rule: `canonicalize/rbfgs`,
#     `generic-ode/fisher`, `generic-ode/rbfgs`, the multi-endpoint fit and its uncertainty);
#   - 167 because of issue #280: the single-level Laplace closure eliminates the random effects
#     in the basis where Omega is the identity, which moves the last digits of every gradient and
#     Hessian it returns and so of every fit, uncertainty report, geometry report and importance-
#     sampling run that reads them. The 177 that did not move are the commands that never reach
#     that closure: simulation, point evaluation, diagnostics, expected-information reports,
#     design, surface exploration, fits of zero iterations, the joint-simultaneous optimizer, and
#     the occasion and group fitters, whose closures are still in the eta basis.
#
# And again at the second stage of issue #280, when 274 of the 349 cases differed from ad40f772:
# every conditional-mode search and the Laplace value read at its mode run in the basis where the
# prior is the identity, which moves the last digits of every mode and so of every objective, fit
# and report computed at one, a fit of zero iterations included. The 75 that did not move never
# search for a mode, or stop before they would: simulation, data binding and inspection, the
# eta-zero information and identifiability reports, design, the derived outputs of a typical
# subject, the fits whose configuration is rejected, and those that fail in their first
# evaluation.
#
# And at issue #278's second stage, when 229 of the 349 cases differed from 3c961b0f:
#   - 25 declared at that issue's first stage (the relative pivot test, the damping margin in the
#     matrix's own unit, the warm-start reach);
#   - the rest because a covariance is carried by its factor: a chart move hands its factor to the
#     plan where the plan factored `L L^T` again, and the single-level Laplace closures take a
#     mode in the coordinates its search left it in and eliminate the random effects in the basis
#     that moves with Omega's chart. Against the commit between the two (025057f1) 177 cases
#     differ, all among the 229: the closures' part. The 120 that did not move neither move a
#     covariance on its chart nor run a Laplace closure: simulation, population evaluation,
#     diagnostics, inspection, design and decision, identifiability, and fits that fail or stop
#     before a step.
#
# And at issue #278's third stage, when 25 of the 349 cases differed from 7d026ae1, all of them by
# the fitters' rules being applied in chart units (the commit that changed only the engine's
# damping, the agreement ratio of a mode-search step and the design optimizer's ridge differs in
# none):
#   - the occasion fitter's eight fits and the two uncertainty reports made from one, whose
#     three-subject Omega block is rank-deficient to `3e-5`, so the ridge of its strict-lower
#     coordinates, now in their row effect's units, sets its smallest eigenvalues;
#   - nine fits of `Rbfgs`, `NaturalGradient` and `Fisher` on the stress cases (`canonicalize`,
#     the two-class mixture, the lumped-occasion model) and the `initial_state` no-reset control,
#     where an Omega far from unit scale or going singular meets the same ridge and the
#     uninformed-coordinate rule;
#   - six with the same fit and another report: a collapsed variance or scale is read from the
#     expected information (by the metric, or once at the fitted point where a fitter assembles
#     none), not from a threshold on its number.
# `validation/positive_definiteness/reports/stage3_account.json` has them case by case.
# Move it again, the same way, when declared differences have accumulated.
BASELINE = "9a46f19496667e13184b38d5ea9cb31b11908b12"


def migrate_wire(value):
    """No wire change is declared against the current baseline. A commit that renames or removes
    a field of a report adds the rule here, applied to both builds' parsed outputs."""
    if isinstance(value, list):
        return [migrate_wire(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: migrate_wire(item) for key, item in value.items()}


# Cases whose behaviour an issue changed on purpose since the baseline. pattern -> why. Passed to
# the gate as expected differences, so a case listed here that stops differing fails the gate too.
DECLARED_DIFFERENCES = {
    # Issue #278: the default Armijo sufficient-decrease constant of the line-search optimizers is
    # `1e-2`, where it was `1e-4`. A step is refused unless it delivers one percent of the decrease
    # its gradient predicts; at `1e-4` a natural-gradient step that multiplied a variance by
    # `e^44` passed and stranded the fit. Eight cases have a trial that falls between the two
    # constants and the other 341 are identical.
    #
    # From the `nonnegative`-Ka stress start BFGS and L-BFGS used to report convergence after four
    # iterations at an objective of 143.32, on a first step that barely moved it; they now keep
    # descending (10.21 and 2.46 after their six iterations).
    "canonicalize/bfgs":
        "issue #278: the long first step that ended this fit 'converged' at 143.32 after four "
        "iterations is refused; six iterations reach 10.21",
    "canonicalize/lbfgs":
        "issue #278: the long first step that ended this fit 'converged' at 143.32 after four "
        "iterations is refused; six iterations reach 2.46",
    # On the standard fixture L-BFGS and the Euclidean descent take a shorter step at a few
    # iterations. To convergence L-BFGS needs 29 iterations where it needed 33, at the same
    # objective, and the plateau stops of both land nearer the optimum (-32.955 for -32.304,
    # -32.264 for -30.793 against -32.984).
    **{
        pattern: "issue #278: a trial that delivered under one percent of its predicted decrease "
                 "is refused; same optimum, the plateau stops nearer it"
        for pattern in (
            "stopping/lbfgs/loose-gradient",
            "stopping/lbfgs/plateau",
            "stopping/lbfgs/to-convergence",
            "stopping/euclidean/loose-gradient",
            "stopping/euclidean/plateau",
            "stopping/euclidean/to-convergence",
        )
    },
    # Issue #282: the joint simultaneous step stops on, and records in its trace, the norm of its
    # merit's gradient over `(theta, w)`, `eta = B(c) w`, where it used the norm over
    # `(theta, eta)`. Against the commit before the change (fac55328) these fourteen cases differ
    # and the other 335 are identical; in each of the fourteen the only leaves that differ are
    # the trace's `gradient_norm` entries. Iteration counts, convergence flags, objectives and
    # estimates are the same to the bit: on these fixtures neither norm's test fires at a
    # different iteration.
    "*/joint-simultaneous*":
        "issue #282: the trace's gradient_norm is the norm over (theta, w); every other leaf is "
        "identical",
    # Issue #276: no evaluation reads a Laplace term from a shifted factor. A block whose
    # conditional Hessian has no Cholesky factor where its mode search ended fails by name, so a
    # trial that lands on one is refused (`candidate-evaluation-error`, the subject in
    # `rejection_detail`) where it used to return an objective read from a shifted matrix.
    # Against the commit before the change (c9e10c4d) eight cases differ and the other 341 are
    # identical. Six are the fits of the three-subject occasion fixture that are not cold-started, each
    # of which meets two or three such trials. Every one of those trials was rejected before as
    # well, on that objective's poor agreement with the model, so the six have the same model,
    # objective and objective at every iteration; only the refused trials' reason and detail
    # differ (`validation/laplace_curvature/reports/block_evaluations.json`). No group,
    # group-occasion, group-chain or period fit differs.
    **{
        pattern: "issue #276: this fit of the three-subject occasion fixture refuses by name the "
                 "trials that land on a block with no Laplace term; its estimates are identical"
        for pattern in (
            "occasion/inexact-inner",
            "occasion/warm-start",
            "occasion/warm-start-with-predictor",
            "stopping/occasion/loose-gradient",
            "stopping/occasion/plateau",
            "stopping/occasion/to-convergence",
        )
    },
    # The two uncertainty reports computed at one of those fits evaluate the objective at drawn
    # parameter vectors. A draw at which a subject has no Laplace term is a failed draw in the
    # report's denominator, where it was counted successful on a value read from a shifted
    # matrix: 6 of 16 failed for 1 (affine), 15 of 16 for 13 (connection-aware). Both were
    # unqualified before, for the audit's finding on the fit.
    "uncertainty/occasion/*":
        "issue #276: draws at which a subject has no Laplace term are failed draws, where they "
        "were counted successful on a shifted value; issue #283: the connection-aware report's "
        "one draw read where every subject's mode search stopped short names them and is "
        "counted in the dOFV summary",
}


def canonical_text(text):
    """A JSON document, or one per line, re-serialized after `migrate_wire`; other text as is.
    Parsing and printing a double is exact in both directions, so equality of the canonical texts
    is still bit equality of every number."""
    if not isinstance(text, str):
        return text
    try:
        return json.dumps(migrate_wire(json.loads(text)), sort_keys=True)
    except ValueError:
        pass
    lines = text.splitlines()
    try:
        return "\n".join(json.dumps(migrate_wire(json.loads(line)), sort_keys=True) for line in lines)
    except ValueError:
        return text


def canonical_case(data):
    try:
        document = json.loads(data)
    except ValueError:
        return data
    if not (isinstance(document, dict) and "returncode" in document and "stdout" in document):
        # A report written by the `fit_characterization` example.
        return json.dumps(migrate_wire(document), sort_keys=True).encode()
    for key in ("stdout", "output"):
        value = document.get(key)
        document[key] = ({name: canonical_text(text) for name, text in value.items()}
                         if isinstance(value, dict) else canonical_text(value))
    if "outputs" in document:
        document["outputs"] = {
            label: ({name: canonical_text(text) for name, text in value.items()}
                    if isinstance(value, dict) else canonical_text(value))
            for label, value in document["outputs"].items()}
    return json.dumps(document, sort_keys=True).encode()


def scrub(data):
    for pattern, replacement in VOLATILE:
        data = pattern.sub(replacement, data)
    return canonical_case(data)


def control(args, root, worktree, baseline_target, baseline, tmp, cases):
    """Rebuilds the baseline with the reassociation patch and counts the cases that notice."""
    declared = {"declared_differences": DECLARED_DIFFERENCES}
    if not args.control:
        # The control is a property of the gate, not of the commit under test: a routine run
        # keeps the last recorded one (with the baseline it was run against) instead of erasing it.
        previous = root / SUITE["report"]
        kept = json.loads(previous.read_text()).get("control") if previous.exists() else None
        return {**declared, "control": kept} if kept else declared
    patch = root / CONTROL_PATCH
    base.sh(["git", "apply", "--check", str(patch)], worktree)
    base.sh(["git", "apply", str(patch)], worktree)
    try:
        print("building the reassociation control ...", flush=True)
        binaries = base.build(worktree, baseline_target)
        print("running the reassociation control ...", flush=True)
        patched = base.run_tree(worktree, *binaries, tmp / "control", args.filter, cases, True, True)
    finally:
        base.sh(["git", "apply", "-R", str(patch)], worktree)
    patched = {name: scrub(data) for name, data in patched.items()}
    noticed = sorted(n for n in baseline if baseline.get(n) != patched.get(n))
    groups = {}
    for name in baseline:
        total, changed = groups.get(group_of(name), (0, 0))
        groups[group_of(name)] = (total + 1, changed + (name in noticed))
    print(f"control: {len(noticed)}/{len(baseline)} cases differ under a reversed subject fold")
    return {
        **declared,
        "passed": bool(noticed),
        "control": {
            "patch": CONTROL_PATCH,
            "baseline": base.sh(["git", "rev-parse", "HEAD"], worktree, capture=True),
            "cases": len(baseline),
            "differing": len(noticed),
            "by_group": {key: {"cases": total, "differing": changed}
                         for key, (total, changed) in sorted(groups.items())},
        },
    }


SUITE = {
    "issue": 17,
    "cli_cases": cli_cases,
    "with_example": True,
    "report": "validation/execution/reports/invariance.json",
    "readme": "validation/execution/README.md",
    "cache": "target/execution-baseline-cases",
    "diff": "target/execution-diff",
    "group_of": group_of,
    "normalize_outputs": True,
    "scrub": scrub,
    "refusals": REFUSALS,
    "arguments": {"--control": {"action": "store_true"}},
    "after": control,
}

def declared_flags(argv):
    """The declared differences hold against `BASELINE` alone: a later baseline already has them,
    so there they would be patterns that match nothing, and the gate would fail on its own list."""
    if len(argv) < 3:
        return []
    revision = base.sh(["git", "rev-parse", f"{argv[2]}^{{commit}}"], argv[1], capture=True)
    if revision != BASELINE:
        return []
    return [flag for pattern in DECLARED_DIFFERENCES for flag in ("--expect", pattern)]


if __name__ == "__main__":
    base.run(SUITE, sys.argv[1:] + declared_flags(sys.argv))
