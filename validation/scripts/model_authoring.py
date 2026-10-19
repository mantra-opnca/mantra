#!/usr/bin/env python3
"""The `mantra model` command surface (issue #59): committed fixtures rebuilt from nothing.

Each fixture is rebuilt by `mantra model` commands alone, starting from `mantra model new` with no
template: one `add-parameter` per population parameter, `add-effect` and `set-covariance` per block,
`add-individual` with the expression written as text, `add-component` from the component's fields
(a `generic_ode` as `--state` and `--derivative STATE=TEXT`), `add-endpoint` per endpoint. The text
typed for every expression is what `mantra model show --format json` prints for the fixture, so the
transcript is also the printer's output read back. The claims, checked here and failing the run:
the rebuilt model compiles; its semantic hash is the committed fixture's; `show` of the rebuilt model
is `show` of the fixture byte for byte; and setting every individual parameter's expression to its
own printed text is refused as a no-op (the only way that holds is an exact re-parse). The report
names paths by a placeholder so two runs write the same bytes.

    model_authoring.py ROOT [--mantra PATH]

Needs the release binary (`cargo build --release -p mantra-cli`).
"""

import argparse
import json
import re
import pathlib
import shutil
import subprocess
import sys
import tempfile

SCHEMA = "mantra.model-authoring-report/v1alpha1"
REPORT = "validation/model_authoring/reports/model_authoring.json"
FIXTURES = [
    "fixtures/one_compartment_oral.model.json",
    "validation/basic/fixtures/simple_covariate.model.json",
    "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json",
]


class Failure(Exception):
    pass


class Study:
    def __init__(self, root, mantra, scratch):
        self.root = root
        self.mantra = mantra
        self.scratch = scratch
        self.fixtures = []
        self.current = None

    def run(self, *args, expect_failure=False, text=False):
        command = [str(self.mantra), *[str(a) for a in args]]
        done = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        shown = " ".join(self.quote(self.placeholder(str(a))) for a in args)
        if self.current is not None and not expect_failure:
            self.current["commands"].append(f"mantra {shown}")
        if expect_failure:
            if done.returncode == 0:
                raise Failure(f"`mantra {shown}` was expected to be refused and was not")
            return done.stderr.strip()
        if done.returncode != 0:
            raise Failure(f"`mantra {shown}` failed:\n{done.stderr}")
        out = done.stdout.strip()
        if text:
            return out
        return json.loads(out) if out.startswith(("{", "[")) else out

    @staticmethod
    def quote(text):
        if text == "" or any(c in text for c in " ()*^/+\"'[]{}"):
            return "'" + text.replace("'", "'\\''") + "'"
        return text

    def placeholder(self, text):
        return text.replace(str(self.scratch), "$SCRATCH").replace(str(self.root) + "/", "")

    def claim(self, text, holds, **evidence):
        self.current["claims"].append({"claim": text, "holds": bool(holds), "evidence": evidence})
        if not holds:
            raise Failure(f"{self.current['fixture']}: {text}: {json.dumps(evidence, default=str)}")

    # ---- the rebuild -------------------------------------------------------------------------
    def rebuild(self, fixture):
        self.current = {"fixture": fixture, "commands": [], "claims": []}
        self.fixtures.append(self.current)
        source = self.root / fixture
        package = json.loads(source.read_text())
        model = package["scientific_model"]
        shown = self.run("model", "show", source, "--format", "json")
        texts = shown["text"]
        target = self.scratch / (pathlib.Path(fixture).name.replace(".model.json", "") + ".rebuilt.model.json")
        if target.exists():
            target.unlink()
        self.run("model", "new", target, "--id", model["id"])
        for p in model["parameters"]:
            self.run("model", "add-parameter", target, p["id"], number(p["value"]), "--unit", p["unit"]["symbol"],
                     "--domain", domain_text(p["domain"]), "--role", p["role"])
        for block in model["random_effects"]:
            effects = block["effects"]
            cov = block["covariance"]
            for i, effect in enumerate(effects):
                self.run("model", "add-effect", target, effect, "--block", block["id"], "--variance", number(cov[i][i]))
            for i in range(len(effects)):
                for j in range(i):
                    if cov[i][j] != 0.0:
                        self.run("model", "set-covariance", target, effects[j], effects[i], number(cov[i][j]))
        # A covariate the fixture reads but never declares resolves bare in the fixture (an
        # expression of the model reads it); a model built from nothing has not read it yet, so
        # its first reading is written `covariate(WT)` — after that, bare `WT` resolves.
        first_reading = read_covariates(model) - declared_covariates(model)
        for index, individual in enumerate(model["individual_parameters"]):
            text = texts[f"/individual_parameters/{index}/expression"]
            typed = explicit_covariates(text, first_reading)
            self.run("model", "add-individual", target, individual["id"], "--unit", individual["unit"]["symbol"],
                     "--expression", typed)
            first_reading -= {name for name in first_reading if re.search(rf"\b{re.escape(name)}\b", text)}
        for component in model["components"]:
            args = ["model", "add-component", target, component["kind"], component["id"]]
            for key, value in component.items():
                if key in ("kind", "id", "compartments", "derivatives"):
                    continue
                args += ["--set", f"{key}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}"]
            for state in component.get("compartments", []):
                args += ["--state", state]
            for index, state in enumerate(component.get("compartments", [])):
                if "derivatives" in component:
                    args += ["--derivative", f"{state}={texts[f'/components/0/derivatives/{index}']}"]
            self.run(*args)
        for endpoint in model["endpoints"]:
            prediction = endpoint["prediction"]
            if isinstance(prediction, dict):
                (key, inner), = prediction.items()
                prediction = f"{key}={inner['id']}"
            likelihood = endpoint["likelihood"]
            args = ["model", "add-endpoint", target, endpoint["id"], "--component", endpoint["component"],
                    "--prediction", prediction, "--likelihood", likelihood["kind"]]
            for key, value in likelihood.items():
                if key != "kind":
                    args += ["--residual", f"{key}={value}"]
            if "unit" in endpoint:
                args += ["--unit", endpoint["unit"]["symbol"]]
            report = self.run(*args)
        check = self.run("model", "check", target)
        self.claim("the rebuilt model compiles", check["compiles"], compile_error=check.get("compile_error"))
        committed = self.run("inspect-model", source)["semantic_hash"]
        self.claim("its semantic hash is the committed fixture's", check["semantic_hash"] == committed,
                   rebuilt=check["semantic_hash"], committed=committed)
        self.claim("the last edit's report carries the same hash", report["semantic_hash"] == committed)
        rebuilt_text = self.run("model", "show", target, text=True)
        fixture_text = self.run("model", "show", source, text=True)
        self.claim("`show` of the rebuilt model is `show` of the fixture", rebuilt_text == fixture_text,
                   lines=len(fixture_text.splitlines()))
        noops = 0
        for index, individual in enumerate(model["individual_parameters"]):
            text = texts[f"/individual_parameters/{index}/expression"]
            message = self.run("model", "set-expression", target, individual["id"], "--expression", text,
                               expect_failure=True)
            if "change nothing" not in message:
                raise Failure(f"{individual['id']}: `{text}` did not re-parse to itself: {message}")
            noops += 1
        self.claim("every individual parameter's printed expression re-parses to exactly itself (a no-op edit)",
                   noops == len(model["individual_parameters"]), expressions=noops)
        self.current["show"] = rebuilt_text
        self.current["semantic_hash"] = committed
        self.current["commands_count"] = len(self.current["commands"])


def number(value):
    return json.dumps(value)


def read_covariates(model):
    out = set()

    def walk(value):
        if isinstance(value, dict):
            op = value.get("op")
            if op in ("covariate", "has_covariate_occurred", "categorical_covariate_equals"):
                out.add(value["id"])
            if op in ("categorical_select", "categorical_condition"):
                out.add(value["covariate"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(model)
    return out


def declared_covariates(model):
    out = {c["id"] for c in model.get("covariates", [])}
    for port in (model.get("interface") or {}).get("inputs", []):
        out.add(port["covariate"])
    for block in model["random_effects"]:
        group = (block.get("level") or {}).get("group") or {}
        if "covariate" in group:
            out.add(group["covariate"])
    return out


def explicit_covariates(text, names):
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(name)}\b(?!\()", f"covariate({name})", text)
    return text


def domain_text(domain):
    if isinstance(domain, str):
        return domain
    (kind, bounds), = domain.items()
    if kind == "bounded":
        return f"bounded:{number(bounds['lower'])},{number(bounds['upper'])}"
    if kind == "greater_than":
        return f"greater-than:{number(bounds['lower'])}"
    if kind == "less_than":
        return f"less-than:{number(bounds['upper'])}"
    raise Failure(f"unknown domain {domain}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default=None)
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    mantra = pathlib.Path(args.mantra) if args.mantra else root / "target" / "release" / "mantra"
    if not mantra.exists():
        print(f"model_authoring: no binary at {mantra}; run `cargo build --release -p mantra-cli`", file=sys.stderr)
        return 1
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mantra-model-authoring-"))
    try:
        study = Study(root, mantra, scratch)
        for fixture in FIXTURES:
            study.rebuild(fixture)
        report = {
            "schema_version": SCHEMA,
            "fixtures": study.fixtures,
            "claims_total": sum(len(f["claims"]) for f in study.fixtures),
            "claims_failed": sum(1 for f in study.fixtures for c in f["claims"] if not c["holds"]),
        }
        out = root / REPORT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
        print(f"model_authoring: {len(study.fixtures)} fixtures rebuilt, {report['claims_total']} claims hold")
        return 0
    except Failure as failure:
        print(f"model_authoring: {failure}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
