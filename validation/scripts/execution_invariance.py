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
}


def harvest(root):
    """Every `./target/release/mantra` line of the justfile's `validation` recipe, as
    {name: arguments} with each output path replaced by a scratch placeholder."""
    lines = (root / "justfile").read_text().splitlines()
    start = lines.index("validation:") + 1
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
    """
    takes_threads = {}

    def supports(command):
        if command not in takes_threads:
            help_text = subprocess.run([str(mantra), command, "--help"], capture_output=True,
                                       text=True).stdout
            takes_threads[command] = bool(re.search(r"^\s+--threads\b", help_text, re.M))
        return takes_threads[command]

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
    return cases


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
    (re.compile(rb'(\\?"bundle_id\\?": \\?")run-[0-9]+'), rb"\g<1>run-0"),
    (re.compile(rb'(\\?"created_at\\?": \\?")[-0-9T:Z]+'), rb"\g<1>0"),
]


# Declared wire changes: field renames and removals made on purpose after the baseline revision.
# Each is applied to the parsed outputs of both builds, so the comparison still demands that every
# value the two formats share is identical; only the declared difference is forgiven. An entry
# is dead weight once the gate's baseline is past the commit that made the change.
EXECUTION = {"numerical_mode": "strict", "reduction": "ordered_left_fold"}


# What is declared to differ. First, what the wire changes leave different after `migrate_wire`:
# content hashes of documents whose bytes changed. Then, cases whose behaviour an issue changed
# on purpose. pattern -> why. Passed to the gate as expected differences, so a case listed here
# that stops differing fails the gate too.
DECLARED_DIFFERENCES = {
    "explore/*": "`lineage.runtime_policy_sha256` is the hash of the serialized runtime policy, "
                 "which no longer carries `deterministic`",
    "recipe/fit/run-bundle.golden_bundle": "the bundle manifest records the size and hash of the "
                                           "runtime policy and of the two reports that embed it",
    # Issue #270: a line-search fit whose derivatives fail at a point its search accepted keeps
    # the step and ends there. Both cases meet that failure (the Monte Carlo metric of a mixture
    # with fitted weights has no subject left to average).
    "mixture/fisher/fit-weights-predictor": "issue #270, a metric that cannot be computed at a "
                                            "point the line search accepted: the fit used to "
                                            "return that as its error and is now a fit that is "
                                            "not converged and says why",
    "mixture/rbfgs/fit-weights-predictor": "issue #270, the same failure: the fit already ended "
                                           "at the accepted point, and its report now carries "
                                           "the line that says why",
    # Issue #271: every fit audits its Laplace blocks at the point it reports. The checked-in
    # three-subject occasion fixture ends with `subject-2`'s conditional Hessian nearly singular
    # against its prior (smallest prior-whitened eigenvalue 0.0009 to 0.08 over these cases), so
    # its fits carry the finding, in the result and as a boundary diagnostic, and their
    # uncertainty reports are unqualified for it. No other fit case has a block under the default
    # threshold: `just consolidation-invariance a38277e3` (the commit before the audit) leaves
    # 245 of 255 cases byte-identical, these, the same fixture's CLI case and the four help
    # texts of the fit commands (cases this gate does not run) being the rest.
    "stopping/occasion/*": "issue #271, the fit names `subject-2` in its conditional-Hessian audit",
    "uncertainty/occasion/*": "issue #271, the report is unqualified for the fit's "
                              "conditional-Hessian finding",
}


def migrate_wire(value):
    """Issue #17, stage 1: `deterministic` (a flag nothing branched on) left `RuntimePolicy`; in
    report and simulation provenance it became `execution`, and the simulation `scheduler` label
    went with it."""
    if isinstance(value, list):
        return [migrate_wire(item) for item in value]
    if not isinstance(value, dict):
        return value
    # Issue #271: `mantra laplace-adequacy` gained a field per subject. Dropped from the new
    # build's report, so every number the two reports share must still be identical.
    if "smallest_prior_whitened_eigenvalue" in value and "predicted_log_marginal_gain" in value:
        value = {k: v for k, v in value.items() if k != "smallest_prior_whitened_eigenvalue"}
    if "deterministic" in value and "eta_tolerance" in value:
        value = {k: v for k, v in value.items() if k != "deterministic"}
    elif "deterministic" in value and ("rng_algorithm" in value or "engine" in value):
        value = {("execution" if k == "deterministic" else k): (EXECUTION if k == "deterministic" else v)
                 for k, v in value.items() if k != "scheduler"}
    return {key: migrate_wire(item) for key, item in value.items()}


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
    "arguments": {"--control": {"action": "store_true"}},
    "after": control,
}

if __name__ == "__main__":
    base.run(SUITE, sys.argv[1:] + [flag for pattern in DECLARED_DIFFERENCES
                                    for flag in ("--expect", pattern)])
