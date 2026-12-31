#!/usr/bin/env python3
"""The code-harmonization census of issue #339: who owns each cross-cutting contract, and where
the code re-expresses it.

    code_harmonization_census.py [ROOT]            write validation/code_harmonization/reports/inventory.json
    code_harmonization_census.py [ROOT] --check    fail on drift; writes nothing (run by `just check`)

The mechanical part is read from the source:

- the crate graph (`cargo metadata --no-deps`);
- every `match` over a catalog enum in production code (`crates/*/src`, test modules and
  `#[cfg(test)]` items left out), with each wildcard or catch-all arm flagged;
- the `matches!` predicates over the same enums (counted, not gated: a predicate names what it
  tests);
- string literals that are exactly an objective's name, outside the constant that owns it;
- schema identifiers (`"mantra.<name>/v..."`) held by more than one `const`;
- tests of a string against a naming convention (`log_`, `ETA_`, `omega_`, `_i`), which would read
  meaning from what something is called (issue #507);
- the crates neither CLAUDE.md's repo map nor its long form names;
- change fan-out per issue, from the commits that name it (`git log --grep`).

The hand-written part is `validation/code_harmonization/classification.json`: the contract
families and their owners, the finding register, the intentional-duplication register, the
artifact lineage table and the allowlists. An allowlist entry is keyed by an anchor
`<file>::<enclosing fn>::<enum>`, never by a line number, and carries its reason.

`--check` fails on a wildcard arm over a catalog enum that is neither an accessor (one variant
arm and a wildcard returning `None`) nor allowlisted, on an objective literal outside its owner,
on a schema identifier held twice, on a test against a naming convention that is not allowlisted, on a
validation script's optimizer list naming an optimizer the
catalog does not accept, on a workspace crate missing from the repo map, and on an
allowlist entry that no longer matches anything (so the list cannot rot). It reads only files, a
second or two. The inventory carries line numbers and git history, which move with every commit,
so writing it is an on-demand record (`just code-harmonization-census`), stamped with the revision
it was taken at, and `docs/code-harmonization-g3.md` renders from it.
"""

import argparse
import bisect
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

CLASSIFICATION = "validation/code_harmonization/classification.json"
INVENTORY = "validation/code_harmonization/reports/inventory.json"

# The enums a new member of which must reach every routing site (issue #339's routing matrix).
CATALOG_ENUMS = (
    "ApproximationKind",
    "MarginalApproximation",
    "PopulationObjective",
    "PopulationObjectiveChoice",
    "ObjectiveSupport",
    "GaussianLaw",
    "StagePayload",
    "StageKind",
    "AnyFitResult",
    "OptimizerKind",
    "LatentStructure",
    "PredictionRecordState",
    "InformationKind",
    "MetricOperator",
    "NumericalMode",
)

# Every declared objective's name. A literal equal to one of these belongs in the one `const`
# that owns it; every other site reads the constant.
OBJECTIVE_NAMES = (
    "LaplaceContinuous",
    "AdaptiveGaussHermiteContinuous",
    "LaplaceExpectedCurvatureContinuous",
    "FirstOrderGaussianContinuous",
    "FirstOrderConditionalGaussianContinuous",
    "PriorMomentGaussianContinuous",
    "IterativeTwoStageGaussian",
    "StochasticApproximationEm",
    "ImportanceSamplingContinuous",
    "ImportanceSamplingEm",
    "BayesianJointContinuous",
    "DiscreteMixingContinuous",
    "SegmentedIovMixtureLaplace",
    "SegmentedIovProfileMap",
    "FixedEffectsLikelihood",
    "DeterministicMechanisticLikelihood",
    "WeightedResidualCost",
)

SCHEMA_ID = re.compile(r"^mantra\.[a-z0-9-]+/v\d+[a-z0-9]*$")


# ---------------------------------------------------------------------------------------------
# Rust lexing: comments and literals masked out, offsets kept.


def mask(text):
    """`(code, literals)`: `text` with every comment and the body of every string or character
    literal replaced by spaces (newlines kept, so offsets and lines are unchanged), and the list of
    `(offset, value)` of the string literals."""
    out = list(text)
    literals = []
    i, n = 0, len(text)
    special = re.compile(r"//|/\*|b?r#*\"|b?\"|'")
    while True:
        m = special.search(text, i)
        if not m:
            break
        start = m.start()
        token = m.group()
        if token == "//":
            end = text.find("\n", start)
            end = n if end < 0 else end
            for k in range(start, end):
                out[k] = " "
            i = end
        elif token == "/*":
            depth, k = 1, start + 2
            while k < n and depth:
                if text.startswith("/*", k):
                    depth, k = depth + 1, k + 2
                elif text.startswith("*/", k):
                    depth, k = depth - 1, k + 2
                else:
                    k += 1
            for j in range(start, k):
                if out[j] != "\n":
                    out[j] = " "
            i = k
        elif token == "'":
            # A character literal, or a lifetime / label.
            c = re.compile(r"'(?:\\u\{[0-9a-fA-F]+\}|\\x[0-9a-fA-F]{2}|\\.|[^\\'\n])'").match(text, start)
            if c and not (start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_")):
                for j in range(start + 1, c.end() - 1):
                    out[j] = " "
                i = c.end()
            else:
                i = start + 1
        else:
            # A string: plain, byte, raw or raw byte. An identifier ending in `r`/`b` is not one.
            if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
                i = start + 1
                continue
            hashes = token.count("#")
            raw = "r" in token
            body = m.end()
            if raw:
                close = '"' + "#" * hashes
                end = text.find(close, body)
                end = n if end < 0 else end
                value = text[body:end]
                stop = end + len(close)
            else:
                k = body
                while k < n and text[k] != '"':
                    k += 2 if text[k] == "\\" else 1
                value = text[body:k]
                end, stop = k, k + 1
            literals.append((start, value))
            for j in range(body, end):
                if out[j] != "\n":
                    out[j] = " "
            i = stop
    return "".join(out), literals


def balanced(code, open_at):
    """The offset just past the brace/paren/bracket that closes the one at `open_at`."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    stack = [pairs[code[open_at]]]
    k = open_at + 1
    n = len(code)
    while k < n and stack:
        ch = code[k]
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")}]":
            if stack[-1] == ch:
                stack.pop()
        k += 1
    return k


def item_end(code, start):
    """The end of the item that starts at `start`: past its body `{...}`, or past its `;`."""
    depth = 0
    k = start
    n = len(code)
    while k < n:
        ch = code[k]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth == 0 and ch == "{":
            return balanced(code, k)
        elif depth == 0 and ch == ";":
            return k + 1
        k += 1
    return n


CFG_TEST = re.compile(r"#\[cfg\((?:test|all\(test[^\]]*\))\)\]")
MOD_DECL = re.compile(r"\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;")


def test_spans(code):
    """`(spans, test_modules)`: the offset ranges of `#[cfg(test)]` items, and the names of
    out-of-line modules declared under `#[cfg(test)]` (`mod tests;`)."""
    spans, modules = [], []
    for m in CFG_TEST.finditer(code):
        declared = MOD_DECL.match(code, m.end())
        if declared:
            modules.append(declared.group(1))
            spans.append((m.start(), declared.end()))
            continue
        spans.append((m.start(), item_end(code, m.end())))
    return spans, modules


class Source:
    """One production source file, lexed."""

    def __init__(self, root, path):
        self.path = path
        self.rel = path.relative_to(root).as_posix()
        self.crate = self.rel.split("/")[1]
        self.text = path.read_text()
        self.code, self.literals = mask(self.text)
        self.tests, self.test_modules = test_spans(self.code)
        self.newlines = [i for i, ch in enumerate(self.text) if ch == "\n"]
        self.functions = self._functions()
        self.impls = self._impls()

    def line(self, offset):
        return bisect.bisect_right(self.newlines, offset - 1) + 1

    def in_test(self, offset):
        return any(a <= offset < b for a, b in self.tests)

    def _functions(self):
        spans = []
        for m in re.finditer(r"\bfn\s+(\w+)", self.code):
            spans.append((m.start(), item_end(self.code, m.end()), m.group(1)))
        return spans

    def _impls(self):
        spans = []
        for m in re.finditer(r"\bimpl\b", self.code):
            k, depth = m.end(), 0
            while k < len(self.code):
                ch = self.code[k]
                if ch in "(<[":
                    depth += 1
                elif ch in ")>]":
                    depth -= 1
                elif ch in "{;" and depth <= 0:
                    break
                k += 1
            if k >= len(self.code) or self.code[k] != "{":
                continue
            header = self.code[m.end():k]
            header = re.sub(r"^\s*<[^{]*?>\s*", " ", header, count=1)
            header = header.split(" where ")[0]
            target = header.split(" for ", 1)[1] if " for " in header else header
            names = re.findall(r"[A-Za-z_]\w*", target.split("<")[0])
            if names:
                spans.append((k, balanced(self.code, k), names[-1]))
        return spans

    def enclosing_fn(self, offset):
        best = None
        for start, end, name in self.functions:
            if start <= offset < end and (best is None or start > best[0]):
                best = (start, name)
        return best[1] if best else "<item>"

    def self_type(self, offset):
        best = None
        for start, end, name in self.impls:
            if start <= offset < end and (best is None or start > best[0]):
                best = (start, name)
        return best[1] if best else None


def production_sources(root):
    files = sorted((root / "crates").glob("*/src/**/*.rs"))
    sources = [Source(root, path) for path in files]
    # A module declared under `#[cfg(test)]` is test code wherever its file lives.
    test_files = set()
    for source in sources:
        for module in source.test_modules:
            parent = source.path.parent
            if source.path.name not in ("lib.rs", "main.rs", "mod.rs"):
                parent = parent / source.path.stem
            test_files.add(parent / f"{module}.rs")
            test_files.add(parent / module / "mod.rs")
    sources = [s for s in sources if s.path not in test_files]
    # And so is everything under such a module's directory.
    test_dirs = {p.parent for p in test_files if p.name == "mod.rs"}
    return [s for s in sources if not any(d in s.path.parents for d in test_dirs)]


# ---------------------------------------------------------------------------------------------
# Matches over catalog enums.


def split_arms(code, start, end):
    """`[(pattern_start, pattern, body)]` for the arms of the match body `code[start:end]`."""
    arms = []
    k = start
    while k < end:
        while k < end and code[k] in " \t\r\n,":
            k += 1
        if k >= end:
            break
        # The pattern runs to the `=>` at depth zero.
        p, depth = k, 0
        while p < end:
            ch = code[p]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif depth == 0 and code.startswith("=>", p):
                break
            p += 1
        if p >= end:
            break
        pattern = code[k:p].strip()
        b = p + 2
        while b < end and code[b] in " \t\r\n":
            b += 1
        if b < end and code[b] == "{":
            stop = balanced(code, b)
            body = code[b:stop]
        else:
            stop, depth = b, 0
            while stop < end:
                ch = code[stop]
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif depth == 0 and ch == ",":
                    break
                stop += 1
            body = code[b:stop]
        arms.append((k, pattern, body.strip()))
        k = stop
    return arms


def top_level_guardless(pattern):
    depth = 0
    for i, ch in enumerate(pattern):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and pattern.startswith(" if ", i):
            return pattern[:i].strip()
    return pattern.strip()


def is_catch_all(pattern):
    head = top_level_guardless(pattern).lstrip("|").strip()
    if head == "_":
        return True
    head = re.sub(r"^(?:ref\s+)?(?:mut\s+)?", "", head)
    return bool(re.fullmatch(r"[a-z_][a-z0-9_]*", head)) and head not in ("true", "false")


def matches_in(source):
    """Every `match` over a catalog enum in `source`'s production code."""
    found = []
    code = source.code
    for m in re.finditer(r"\bmatch\b", code):
        if source.in_test(m.start()):
            continue
        # The body is the first `{` outside parentheses and brackets.
        k, depth = m.end(), 0
        while k < len(code):
            ch = code[k]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif depth == 0 and ch == "{":
                break
            elif depth == 0 and ch == ";":
                k = -1
                break
            k += 1
        if k < 0 or k >= len(code):
            continue
        body_end = balanced(code, k)
        arms = split_arms(code, k + 1, body_end - 1)
        self_type = source.self_type(m.start())
        enums = set()
        for _, pattern, _ in arms:
            for name in re.findall(r"\b(\w+)::[A-Z]\w*", pattern):
                if name == "Self" and self_type:
                    name = self_type
                if name in CATALOG_ENUMS:
                    enums.add(name)
        if not enums:
            continue
        catch_all = [(start, pattern, body) for start, pattern, body in arms if is_catch_all(pattern)]
        accessor = (
            len(arms) == 2
            and len(catch_all) == 1
            and catch_all[0][2] in ("None", "None,")
        )
        found.append({
            "file": source.rel,
            "crate": source.crate,
            "line": source.line(m.start()),
            "function": source.enclosing_fn(m.start()),
            "enums": sorted(enums),
            "arms": len(arms),
            "wildcard": bool(catch_all),
            "accessor": accessor,
        })
    return found


def predicates_in(source):
    """`matches!(…)` over a catalog enum, by enum."""
    counts = Counter()
    for m in re.finditer(r"\bmatches!\s*\(", source.code):
        if source.in_test(m.start()):
            continue
        inner = source.code[m.end():balanced(source.code, m.end() - 1)]
        self_type = source.self_type(m.start())
        for name in set(re.findall(r"\b(\w+)::[A-Z]\w*", inner)):
            if name == "Self" and self_type:
                name = self_type
            if name in CATALOG_ENUMS:
                counts[name] += 1
    return counts


def anchor(site, enum):
    return f"{site['file']}::{site['function']}::{enum}"


# ---------------------------------------------------------------------------------------------
# Literals and constants.

CONST_HEAD = re.compile(r"\b(?:pub(?:\([^)]*\))?\s+)?const\s+(\w+)\s*:\s*&(?:'static\s+)?str\s*=\s*$")


def owning_const(source, offset):
    """The name of the `const NAME: &str =` the literal at `offset` initializes, if any."""
    line_start = source.text.rfind("\n", 0, offset) + 1
    head = source.code[max(0, line_start - 200):offset]
    m = CONST_HEAD.search(head.replace("\n", " "))
    return m.group(1) if m else None


def in_attribute(source, offset):
    line_start = source.text.rfind("\n", 0, offset) + 1
    return source.code[line_start:offset].lstrip().startswith("#[")


# A string method that takes a string apart, and the prefixes and suffixes people put on the ids of
# parameters and effects (and MANTRA on its coordinate labels). An id is compared whole, or looked
# up; what it stands for is in the model.
NAME_TEST = re.compile(
    r"\.(?:starts_with|ends_with|strip_prefix|strip_suffix|trim_start_matches|trim_end_matches|split_once"
    r"|rsplit_once|split|find|contains|replace|replacen)\(\s*&?$"
)
NAME_CONVENTION = re.compile(
    r"^(?:(?:log|logit|eta|kappa|theta|omega|sigma|eps|tv|pop|mu|iiv|iov)[_\[].*|_(?:i|pop|iiv|iov))$", re.IGNORECASE
)


def name_tests(sources):
    """Every production test of a string against a naming convention."""
    return [
        {"file": source.rel, "line": source.line(offset), "function": source.enclosing_fn(offset), "value": value}
        for source in sources
        for offset, value in source.literals
        if NAME_CONVENTION.match(value)
        and not source.in_test(offset)
        and NAME_TEST.search(source.code[max(0, offset - 80):offset])
    ]


def literal_scan(sources):
    objective_literals, objective_consts = [], defaultdict(list)
    schema_consts = defaultdict(list)
    for source in sources:
        for offset, value in source.literals:
            if source.in_test(offset) or in_attribute(source, offset):
                continue
            const = owning_const(source, offset)
            if value in OBJECTIVE_NAMES:
                if const:
                    objective_consts[value].append(f"{source.rel}::{const}")
                else:
                    objective_literals.append({
                        "file": source.rel, "crate": source.crate, "line": source.line(offset),
                        "function": source.enclosing_fn(offset), "value": value,
                    })
            if SCHEMA_ID.match(value) and const:
                schema_consts[value].append(f"{source.rel}::{const}")
    return objective_literals, dict(objective_consts), dict(schema_consts)


# ---------------------------------------------------------------------------------------------
# Workspace facts.


def workspace(root):
    raw = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout
    packages = json.loads(raw)["packages"]
    names = {p["name"] for p in packages}
    graph = {}
    for p in sorted(packages, key=lambda p: p["name"]):
        graph[p["name"]] = sorted({
            d["name"] for d in p["dependencies"]
            if d["name"] in names and d.get("kind") in (None, "normal")
        })
    return graph


def repo_map_crates(root):
    """The crates CLAUDE.md's repo map names, and those its long form names: a crate may be
    indexed in `docs/agent-context/repo-map.md` alone, which CLAUDE.md says where it does so."""
    text = (root / "CLAUDE.md").read_text()
    section = text.split("## Repo map", 1)[1].split("```", 2)[1]
    long_form = (root / "docs/agent-context/repo-map.md").read_text().split("```", 2)[1]
    return set(re.findall(r"^  (mantra-[a-z-]+)\b", section + "\n" + long_form, re.M))


def fan_out(root, issues):
    rows = []
    for issue in issues:
        log = subprocess.run(
            ["git", "-C", str(root), "--no-optional-locks", "log", "--format=%H", "-E",
             f"--grep=#{issue}([^0-9]|$)"],
            capture_output=True, text=True,
        ).stdout.split()
        files = set()
        for commit in log:
            files |= set(subprocess.run(
                ["git", "-C", str(root), "--no-optional-locks", "show", "--name-only", "--format=", commit],
                capture_output=True, text=True,
            ).stdout.split())
        crates = sorted({f.split("/")[1] for f in files if f.startswith("crates/") and "/src/" in f})
        rows.append({
            "issue": issue,
            "commits": len(log),
            "src_files": len([f for f in files if re.match(r"crates/[^/]+/src/", f)]),
            "crates": crates,
            "other": sorted({f.split("/")[0] for f in files if not f.startswith("crates/")}),
        })
    return rows


def consumers(sources, types):
    """For each type name, the crates whose production code names it."""
    found = {}
    for name in types:
        pattern = re.compile(rf"\b{re.escape(name)}\b")
        found[name] = sorted({s.crate for s in sources if pattern.search(s.code)})
    return found


# ---------------------------------------------------------------------------------------------


OPTIMIZER_NAME = re.compile(r'^\s*name: "([a-z0-9-]+)",', re.M)
OPTIMIZER_ALIAS = re.compile(r'alias\("([a-z0-9_-]+)"\)')


def optimizer_spellings(root):
    """Every optimizer name and accepted alias the catalog declares (`mantra-fit`'s `catalog.rs`)."""
    text = (root / "crates/mantra-fit/src/catalog.rs").read_text(encoding="utf-8")
    names = set(OPTIMIZER_NAME.findall(text))
    return names, names | set(OPTIMIZER_ALIAS.findall(text))


def script_optimizer_lists(root):
    """Each validation script's literal optimizer list that names something the catalog does not
    accept: a list, tuple or set of strings of which at least two are catalog names (so it is an
    optimizer list), all distinct, and one is no name or alias (an arm label `optimizer@setting` read
    by the optimizer it names). A study names its optimizers from the catalog
    (`optimizer_catalog.py`) or keeps a list the catalog still accepts (issue #347)."""
    import ast

    names, spellings = optimizer_spellings(root)
    stale = []
    for path in sorted(root.glob("validation/**/*.py")):
        try:
            tree = ast.parse(path.read_bytes())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.List, ast.Tuple, ast.Set)) or len(node.elts) < 2:
                continue
            if not all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
                continue
            values = [e.value for e in node.elts]
            # A list of optimizers has distinct entries; a row of mixed fields repeats one.
            if len(set(values)) < len(values) or sum(v in names for v in values) < 2:
                continue
            # A study's arm label `optimizer@setting` is held to the optimizer it names.
            unknown = [v for v in values if v.split("@", 1)[0] not in spellings]
            if unknown:
                stale.append({"file": path.relative_to(root).as_posix(), "line": node.lineno, "unknown": unknown})
    return stale


def census(root, classification, with_git):
    sources = production_sources(root)
    sites = [site for source in sources for site in matches_in(source)]
    predicates = Counter()
    for source in sources:
        predicates.update(predicates_in(source))
    objective_literals, objective_consts, schema_consts = literal_scan(sources)
    graph = workspace(root)
    mapped = repo_map_crates(root)

    allow = classification["wildcard_allowlist"]
    routing = []
    for enum in CATALOG_ENUMS:
        over = [s for s in sites if enum in s["enums"]]
        routing.append({
            "enum": enum,
            "match_sites": len(over),
            "exhaustive": sum(1 for s in over if not s["wildcard"]),
            "accessors": sum(1 for s in over if s["wildcard"] and s["accessor"]),
            "allowlisted_wildcards": sum(1 for s in over if s["wildcard"] and not s["accessor"] and anchor(s, enum) in allow),
            "unlisted_wildcards": sum(1 for s in over if s["wildcard"] and not s["accessor"] and anchor(s, enum) not in allow),
            "predicates": predicates[enum],
            "crates": sorted({s["crate"] for s in over}),
        })
    families = classification["contract_families"]
    types = sorted({t for f in families for t in f.get("defining_types", [])})
    report = {
        "schema_version": "mantra.code-harmonization-inventory/v1alpha1",
        "issue": 339,
        "crate_graph": graph,
        "crates_missing_from_repo_map": sorted(set(graph) - mapped - set(classification["not_in_repo_map"])),
        "crates_unmapped_by_reason": sorted((set(graph) - mapped) & set(classification["not_in_repo_map"])),
        "source_files": len(sources),
        "source_lines": sum(s.text.count("\n") for s in sources),
        "routing": routing,
        "match_sites": sites,
        "objective_literals": objective_literals,
        "name_tests": name_tests(sources),
        "objective_constants": objective_consts,
        "schema_constants_held_twice": {k: v for k, v in schema_consts.items() if len(v) > 1},
        "schema_constants": len(schema_consts),
        "type_consumers": consumers(sources, types),
        "stale_script_optimizer_lists": script_optimizer_lists(root),
    }
    if with_git:
        report["fan_out"] = fan_out(root, classification["fan_out_issues"])
    return report


def _allowed(found, kind, counts, allow, describe):
    """Checks `counts` (anchor -> sites found) against an allowlist of `{anchor: {sites, reason}}`."""
    for key, sites in sorted(counts.items()):
        entry = allow.get(key)
        if entry is None:
            found.extend(describe(key))
        elif entry["sites"] != sites:
            found.append(
                f"{CLASSIFICATION}: {kind} allowlist entry `{key}` names {entry['sites']} site(s), "
                f"the code holds {sites}; update it or the code"
            )
    for key in sorted(set(allow) - set(counts)):
        found.append(f"{CLASSIFICATION}: {kind} allowlist entry `{key}` matches nothing; remove it")


def problems(report, classification):
    found = []
    wildcards, where = Counter(), defaultdict(list)
    for site in report["match_sites"]:
        if not site["wildcard"] or site["accessor"]:
            continue
        for enum in site["enums"]:
            key = anchor(site, enum)
            wildcards[key] += 1
            where[key].append(site)
    _allowed(found, "wildcard", wildcards, classification["wildcard_allowlist"], lambda key: [
        f"{s['file']}:{s['line']}: a wildcard arm over `{key.rsplit('::', 1)[1]}` in `{s['function']}`; "
        f"match every variant, or allowlist `{key}` with a reason in {CLASSIFICATION}"
        for s in where[key]
    ])
    literals, at = Counter(), defaultdict(list)
    for site in report["objective_literals"]:
        key = f"{site['file']}::{site['function']}::{site['value']}"
        literals[key] += 1
        at[key].append(site)
    _allowed(found, "objective literal", literals, classification["objective_literal_allowlist"], lambda key: [
        f"{s['file']}:{s['line']}: the literal \"{s['value']}\" in `{s['function']}`; "
        "read the constant that owns the name"
        for s in at[key]
    ])
    names, tested = Counter(), defaultdict(list)
    for site in report["name_tests"]:
        key = f"{site['file']}::{site['function']}::{site['value']}"
        names[key] += 1
        tested[key].append(site)
    _allowed(found, "name test", names, classification["name_test_allowlist"], lambda key: [
        f"{s['file']}:{s['line']}: `{s['function']}` tests a name for \"{s['value']}\"; what an id is called says "
        "nothing (AGENTS.md): read the model's declaration, or mantra-model's ChartCoordinate"
        for s in tested[key]
    ])
    for name, owners in report["objective_constants"].items():
        if len(owners) > 1:
            found.append(f"the objective name \"{name}\" is owned by {len(owners)} constants: {', '.join(owners)}")
    schema_allow = classification["schema_constant_allowlist"]
    for value, owners in report["schema_constants_held_twice"].items():
        if value not in schema_allow:
            found.append(f"the schema identifier \"{value}\" is held by {len(owners)} constants: {', '.join(owners)}")
    for value in sorted(set(schema_allow) - set(report["schema_constants_held_twice"])):
        found.append(f"{CLASSIFICATION}: schema constant allowlist entry `{value}` matches nothing; remove it")
    for stale in report.get("stale_script_optimizer_lists", []):
        found.append(
            f"{stale['file']}:{stale['line']}: an optimizer list names {', '.join(stale['unknown'])}, which the "
            "catalog does not accept; take the list from optimizer_catalog.py or fix the name"
        )
    for crate in report["crates_missing_from_repo_map"]:
        found.append(f"workspace crate `{crate}` is in neither CLAUDE.md's repo map nor docs/agent-context/repo-map.md")
    for crate in sorted(set(classification["not_in_repo_map"]) - set(report["crates_unmapped_by_reason"])):
        found.append(f"{CLASSIFICATION}: `not_in_repo_map` entry `{crate}` is in the map now; remove it")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    classification = json.loads((root / CLASSIFICATION).read_text())
    report = census(root, classification, with_git=not arguments.check)
    found = problems(report, classification)
    if arguments.check:
        if found:
            sys.exit("code harmonization census:\n  " + "\n  ".join(found))
        wildcards = sum(r["allowlisted_wildcards"] for r in report["routing"])
        print(
            f"code harmonization census: {sum(r['match_sites'] for r in report['routing'])} catalog matches, "
            f"{wildcards} allowlisted wildcards, {len(report['crate_graph'])} workspace crates mapped"
        )
        return
    report["problems"] = found
    evidence_provenance.stamp(report, root, scripts=True)
    out = root / INVENTORY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1, sort_keys=False) + "\n").encode())
    print(f"wrote {out.relative_to(root)}: {len(report['match_sites'])} catalog matches, {len(found)} problems")


if __name__ == "__main__":
    main()
