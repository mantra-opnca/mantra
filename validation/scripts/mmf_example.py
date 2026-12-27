#!/usr/bin/env python3
"""The Model Master File example (issue #328, `docs/mmf.md`): one synthetic population PK packet from
the declared request to the verified export. It runs every planned piece of evidence, assesses the
pinned criteria, builds the packet, and then tries what must not pass: a use outside the context, a
changed input under an unchanged claim, and a damaged packet.

    mmf_example.py ROOT [--binary PATH]     run it and write validation/mmf/{packet,reports,README.md}
    mmf_example.py ROOT --check             the page is what the report renders, and the committed
                                            packet is the one its manifest lists
    mmf_example.py ROOT --only oracle [--binary PATH]
                                            only the engine's comparison with the closed form

The commands run in a scratch directory that holds the fixtures, so the paths the runs record are
relative. The runs carry their own times and ids: another run gives another packet with the same
outcomes.
"""
import argparse
import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = "validation/mmf"
EXPECTED = {
    "closed-form": "met", "fit-converged": "met", "fit-modes": "met", "fit-curvature": "met",
    "clearance-precision": "met", "absorption-shrinkage": "not_met", "plausible-estimates": "met",
    "clearance-recovery": "met", "simulation-complete": "met", "vpc-coverage": "met",
    "clearance-sensitivity": "indeterminate", "external-prediction": "not_run", "literature-clearance": "indeterminate",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    data = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(data)
    return sha256(data)


class Runner:
    """Runs `mantra ...` in one directory, under that name whatever the binary's own path is."""

    def __init__(self, binary, folder):
        self.binary, self.folder = str(binary), folder

    def __call__(self, *args, expect=0):
        done = subprocess.run(["mantra", *args], executable=self.binary, cwd=self.folder, capture_output=True, text=True)
        if done.returncode != expect:
            raise SystemExit(f"mantra {' '.join(args)} exited {done.returncode}:\n{done.stderr[-2000:]}")
        return done

    def json(self, *args, expect=0):
        return json.loads(self(*args, expect=expect).stdout)


def oracle(mantra, folder):
    """The typical subject of the true model against the closed form, evaluated here."""
    model = json.loads((folder / "truth.model.json").read_text())
    value = {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}
    ke, ka = value["CL"] / value["V"], value["Ka"]
    out = folder / "oracle.json"
    mantra("simulate", "truth.model.json", "study.events.json", "--no-random-effects", "--no-residual-noise",
           "--seed", "1", "--replicates", "1", "--output", "oracle.json")
    records = [r for r in json.loads(out.read_text())["records"] if r["time"] > 0]
    records = [r for r in records if r["subject"] == records[0]["subject"]]
    out.unlink()
    worst = 0.0
    for record in records:
        t = record["time"]
        exact = 100.0 * ka / (value["V"] * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
        worst = max(worst, abs(record["prediction"] / exact - 1.0))
    return {"schema_version": "mantra.validation.mmf-closed-form/v1",
            "engine_version": mantra("--version").stdout.split()[1],
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "statement": "Predictions of the one-compartment oral model against its closed form, evaluated in Python.",
            "records": len(records), "max_relative_error": worst}


def make_evidence(mantra, folder):
    """The plan's commands, in the plan's order."""
    (folder / "runs").mkdir()
    write(folder / "runs/engine.json", oracle(mantra, folder))
    plan = json.loads((folder / "evidence-plan.json").read_text())
    for planned in plan["evidence"]:
        command = planned.get("command", "")
        if command.startswith("mantra "):
            mantra(*command.split()[1:])


def summary(assessed):
    result = assessed["result"]
    return {"counts": result["counts"], "outcomes": {c["criterion"]: c["outcome"] for c in result["criteria"]}}


def redate(folder, change, name):
    """The three documents with one change, each pinning the one before; the plan is version 2."""
    request, plan, assessment = (json.loads((folder / f"{n}.json").read_text())
                                 for n in ("request", "evidence-plan", "assessment"))
    superseded = sha256((folder / "evidence-plan.json").read_bytes())
    change(request, plan)
    target = {n: folder / f"{name}.{n}.json" for n in ("request", "plan", "assessment")}
    plan["request_sha256"] = write(target["request"], request)
    plan["version"] = 2
    plan["revision"] = {"supersedes_sha256": superseded, "reason": f"The example's change: {name}.",
                        "results_seen": {"kind": "seen", "statement": "Every result of version 1 had been read.",
                                         "evidence": [e["evidence"] for e in assessment["evidence"]]}}
    assessment["plan_sha256"] = write(target["plan"], plan)
    assessment["previous"] = {"path": "first.json", "sha256": sha256((folder / "first.json").read_bytes())}
    write(target["assessment"], assessment)
    return [target[n].name for n in ("request", "plan", "assessment")]


def changes(folder):
    """What a later assessment may differ in, one at a time."""
    events = json.loads((folder / "study.events.json").read_text())
    last = events["records"][-1]["subject"]
    events["records"] = [r for r in events["records"] if r["subject"] != last]
    cut = sha256((json.dumps(events, indent=2) + "\n").encode())
    truth = json.loads((folder / "request.json").read_text())["subject"]["models"][2]["semantic_hash"]

    def model(request, plan):
        request["subject"]["models"] = [m for m in request["subject"]["models"] if m["role"] != "simulation_truth"]
        request["subject"]["models"][0]["semantic_hash"] = truth

    def data(request, plan):
        request["subject"]["data"][0]["sha256"] = cut

    def objective(request, plan):
        request["subject"]["objective"] = "FirstOrderGaussianContinuous"

    def engine(request, plan):
        request["subject"]["engine_version"] = "0.2.0"

    def threshold(request, plan):
        rule = next(c for c in plan["criteria"] if c["id"] == "absorption-shrinkage")["rule"]
        rule["upper"] = 20.0

    def alias(request, plan):
        request["subject"]["models"][0]["id"] = "renamed"

    return [("another id for the same model", alias), ("criterion threshold", threshold), ("model revision", model),
            ("data cut", data), ("objective", objective), ("engine version", engine)]


def damage(packet, manifest):
    """Ways to damage a packet, each on a fresh copy; the last edits its checksum too."""
    estimates = "evidence/fit/estimates.json"
    report = "report/model-analysis-report.md"

    def one_byte(d):
        data = bytearray((d / estimates).read_bytes())
        data[len(data) // 2] ^= 1
        (d / estimates).write_bytes(bytes(data))

    def missing(d):
        (d / estimates).unlink()

    def extra(d):
        (d / "note.txt").write_bytes(b"extra\n")

    def relist(d, edit):
        listed = copy.deepcopy(manifest)
        edit(listed)
        write(d / "manifest.json", listed)

    def unsafe(d):
        relist(d, lambda m: m["files"][0].update(path="../request.json"))

    def value(d):
        text = (d / report).read_text()
        changed = text.replace("| absorption-shrinkage | model_estimation | not_met |",
                               "| absorption-shrinkage | model_estimation | met |").encode()
        assert changed != text.encode()
        (d / report).write_bytes(changed)
        relist(d, lambda m: next(f for f in m["files"] if f["path"] == report).update(
            sha256=sha256(changed), size_bytes=len(changed)))

    return [("one byte changed", one_byte), ("a file missing", missing), ("a file added", extra),
            ("an unsafe path in the manifest", unsafe),
            ("a report value and its checksum changed", value)]


def run(root, binary):
    layer = root / LAYER
    with tempfile.TemporaryDirectory(prefix="mantra-mmf-example-") as scratch:
        folder = Path(scratch)
        for path in (layer / "fixtures").iterdir():
            shutil.copy(path, folder / path.name)
        mantra = Runner(binary, folder)
        documents = ["request.json", "evidence-plan.json", "assessment.json"]
        planned = summary(mantra.json("mmf", "check", *documents[:2]))
        make_evidence(mantra, folder)
        mantra("mmf", "check", *documents, "--output", "first.json")
        assessed = json.loads((folder / "first.json").read_text())
        manifest = mantra.json("mmf", "build", *documents, "--output-dir", "packet")
        verified = mantra.json("mmf", "verify", "packet")

        # Two other disclosures of the same claims.
        assessment = json.loads((folder / "assessment.json").read_text())
        disclosures = []
        for name, withheld in [
                ("nothing withheld", []),
                ("the study's data withheld", [{"item": {"kind": "data", "id": "study"}, "reason": "Subject records."}])]:
            write(folder / "other.json", {**assessment, "withheld": withheld})
            shutil.rmtree(folder / "other", ignore_errors=True)
            other = mantra.json("mmf", "build", *documents[:2], "other.json", "--output-dir", "other")
            disclosures.append(disclosure(name, other, mantra.json("mmf", "verify", "other")))
        disclosures.insert(0, disclosure("the committed packet: the simulation withheld", manifest, verified))

        later = []
        for name, change in changes(folder):
            paths = redate(folder, change, name.replace(" ", "-"))
            result = mantra.json("mmf", "check", *paths)["result"]
            against = result["against_previous"]
            later.append({"change": name, "counts": result["counts"],
                          "unchanged": len(against["unchanged"]),
                          "invalidated": [{"criterion": c["criterion"], "changed": c["changed"]}
                                          for c in against["invalidated"]]})
        damaged = []
        for name, edit in damage(folder / "packet", manifest):
            copy_of = folder / "damaged"
            shutil.rmtree(copy_of, ignore_errors=True)
            shutil.copytree(folder / "packet", copy_of)
            edit(copy_of)
            report = mantra.json("mmf", "verify", "damaged", expect=1)
            damaged.append({"damage": name, "valid": report["valid"], "error": report["errors"][0]})
        shutil.rmtree(layer / "packet", ignore_errors=True)
        shutil.copytree(folder / "packet", layer / "packet")
    result = assessed["result"]
    report = {
        "schema_version": "mantra.validation.mmf-example/v1",
        "before_any_evidence": planned,
        "assessment": {"counts": result["counts"], "criteria": [
            {k: c.get(k) for k in ("criterion", "class", "outcome", "rule", "observed", "reason")}
            | {"findings": [f["code"] for f in c.get("findings", [])]} for c in result["criteria"]]},
        "estimates": {e["evidence"]: {p["parameter"]: p["value"] for p in e["estimates"]}
                      for e in result["ledger"] if e.get("estimates")},
        "applicability": [{"use": a["candidate_use"], "standing": a["standing"],
                           "outside": [d["dimension"] for d in a["dimensions"] if d["fit"] == "outside"]}
                          for a in result["applicability"]],
        "context_support": result["context_support"],
        "gaps": len(result["gaps"]),
        "disclosures": disclosures, "later_assessments": later, "damaged": damaged,
        "manifest_sha256": verified["manifest_sha256"],
        **evidence_provenance.provenance(root)}
    (layer / "reports").mkdir(exist_ok=True)
    write(layer / "reports/mmf_example.json", report)
    (layer / "README.md").write_bytes(render(report).encode())


def disclosure(name, manifest, verified):
    assert verified["valid"], verified["errors"]
    return {"packet": name, "disclosure": manifest["disclosure"], "claims_sha256": manifest["claims_sha256"],
            "files_included": sum(f["disposition"]["status"] == "included" for f in manifest["files"]),
            "files_withheld": verified["files_withheld"], "taken_as_recorded": verified["taken_as_recorded"],
            "not_reproducible": [n["item"] for n in manifest.get("not_reproducible", [])],
            "derived_from_withheld_data": len(manifest.get("derived_from_withheld_data", []))}


def cell(text):
    return str(text).replace("|", "\\|")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]) + "\n"


def shown(observed):
    if not observed:
        return "none"
    of = f" (over {observed['denominator']})" if observed.get("denominator") is not None else ""
    return f"{observed['value']:.4g}{' ' + observed['unit'] if observed.get('unit') else ''}{of}"


def tally(counts):
    return f"{counts['met']} / {counts['not_met']} / {counts['indeterminate']} / {counts['not_run']}"


def assert_prose(report):
    """What the page says in words."""
    outcomes = {c["criterion"]: c["outcome"] for c in report["assessment"]["criteria"]}
    assert outcomes == EXPECTED, outcomes
    before = report["before_any_evidence"]["counts"]
    assert before["not_run"] == before["criteria"] == len(EXPECTED)
    assert {a["use"]: a["standing"] for a in report["applicability"]} == {
        "adult-75-mg": "within_declared_context", "child-infusion": "unsupported_outside_context"}
    later = {c["change"]: c for c in report["later_assessments"]}
    assert not later["another id for the same model"]["invalidated"]
    assert [c["criterion"] for c in later["criterion threshold"]["invalidated"]] == ["absorption-shrinkage"]
    assert all(change["counts"]["met"] == 0 for change in later.values())
    assert later["criterion threshold"]["counts"]["not_met"] == 0
    for change in ("model revision", "data cut", "objective", "engine version"):
        assert later[change]["invalidated"], change
        named = {c["criterion"] for c in later[change]["invalidated"]}
        assert ("closed-form" in named) == (change == "engine version"), change
    assert all(not d["valid"] for d in report["damaged"])
    assert len({d["claims_sha256"] for d in report["disclosures"]}) == 1
    assert [d["disclosure"] for d in report["disclosures"]] == ["restricted"] * 3


def render(report):
    assert_prose(report)
    counts = report["assessment"]["counts"]
    criteria = report["assessment"]["criteria"]
    estimates = report["estimates"]
    names = list(estimates["fit"])
    text = f"""# A Model Master File packet, end to end

Issue #328, [`docs/mmf.md`](../../docs/mmf.md). A synthetic oral drug: 24 subjects drawn from a known
model, one 100 mg dose, seven samples. The [request](fixtures/request.json) states the question and the
context of use, the [plan](fixtures/evidence-plan.json) declares {counts['criteria']} criteria, and the
[assessment](fixtures/assessment.json) says where the evidence is. The holder and the reviewer are
fictional, and nothing here concerns a real drug or a submission.

- [Draft model analysis report](packet/report/model-analysis-report.md)
- [Orientation file](packet/report/orientation.md)
- [Manifest](packet/manifest.json), with the checksum and status of every file

```sh
just on-demand mmf-example            # make the evidence, the packet and this page again
mantra mmf verify {LAYER}/packet      # check the committed packet
```

## Outcomes

Before any evidence every criterion was `not_run`. With it: {counts['met']} met, {counts['not_met']} not met,
{counts['indeterminate']} indeterminate, {counts['not_run']} not run.

One clause of the plan was not declared before every result. `vpc-coverage` accepts
`undefined_check_cells` because a trial run of this example showed such cells; the plan is still
version 1 and does not record that. In real use it would be a second version of the plan, naming the
result that had been seen, and the criterion would carry `seen_before_revision`.

"""
    text += table(["Criterion", "Class", "Outcome", "Observed", "Findings"], [
        [c["criterion"], f"`{c['class']}`", f"`{c['outcome']}`", shown(c["observed"]),
         ", ".join(f"`{f}`" for f in c["findings"]) or "none"] for c in criteria])
    text += """
`absorption-shrinkage` has a limit chosen to fail. `clearance-sensitivity` is the inconclusive one: its
clearance is within the limits, but the fit stopped after two iterations, and the plan did not accept
that. No second study was supplied, and the published value is a citation with nothing behind it; neither
counts as met. The judgement of the estimates is a person's, and the packet says so.

## Estimates

"""
    text += table(["Run", *names], [[run, *(f"{values[n]:.4g}" if n in values else "" for n in names)]
                                    for run, values in estimates.items()])
    text += """
The data were drawn with CL 4, V 20, Ka 1.2, SIGMA_ADD 0.05 and SIGMA_PROP 0.1.

## Other uses

"""
    text += table(["Use", "Standing", "Outside the context in"], [
        [a["use"], f"`{a['standing']}`", ", ".join(a["outside"]) or "none"] for a in report["applicability"]])
    text += "\nThe declared context against the data:\n\n"
    text += table(["Dimension", "Support", "Detail"], [[d["dimension"], f"`{d['fit']}`", d["message"]]
                                                        for d in report["context_support"]])
    text += """
Every subject received 100 mg, so the declared dose range is wider than the data. The packet shows that as
a gap.

## What a later change does

Each row assesses the same evidence again under one change, against the first assessment. A changed
request or criterion needs a second version of the plan, which says that every result had been seen.

"""
    text += table(["Change", "Claims invalidated", "Claims unchanged", "Met / not met / indeterminate / not run"], [
        [c["change"], len(c["invalidated"]), c["unchanged"], tally(c["counts"])] for c in report["later_assessments"]])
    text += """
Another id for the same model invalidates nothing. The claim about the engine survives everything but
another engine version. No claim is met in any row: a criterion written after its result was seen carries
the finding `seen_before_revision`, and version 2 accepts it nowhere. So the looser limit does not turn the
failed criterion into a met one; it becomes indeterminate.

## What each packet holds

"""
    text += table(["Packet", "Disclosure", "Files included", "Files withheld", "Taken as recorded on verifying",
                   "Cannot be made again", "Included files computed from withheld data"], [
        [d["packet"], f"`{d['disclosure']}`", d["files_included"], d["files_withheld"],
         ", ".join(d["taken_as_recorded"]) or "nothing", ", ".join(d["not_reproducible"]) or "nothing",
         d["derived_from_withheld_data"]] for d in report["disclosures"]])
    text += """
All three carry the same claims. Even with nothing withheld the packet is restricted, because the
published value was never supplied.

## Damaged packets

"""
    text += table(["Damage", "Verifies", "First error"], [
        [d["damage"], "yes" if d["valid"] else "no", d["error"]] for d in report["damaged"]])
    return text


def check(root):
    layer = root / LAYER
    report = json.loads((layer / "reports/mmf_example.json").read_text())
    if (layer / "README.md").read_text() != render(report):
        sys.exit(f"{layer / 'README.md'} is not what its report renders")
    data = (layer / "packet/manifest.json").read_bytes()
    if sha256(data) != report["manifest_sha256"]:
        sys.exit("the committed packet is not the one the report is of")
    listed = {"manifest.json"}
    for file in json.loads(data)["files"]:
        path = layer / "packet" / file["path"]
        if file["disposition"]["status"] == "included":
            listed.add(file["path"])
            if sha256(path.read_bytes()) != file["sha256"]:
                sys.exit(f"{path} is not the file its manifest lists")
    found = {str(p.relative_to(layer / "packet")) for p in (layer / "packet").rglob("*") if p.is_file()}
    if found != listed:
        sys.exit(f"the packet's files differ from its manifest: {sorted(found ^ listed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--only", choices=["oracle"], help="print the engine's comparison with the closed form and stop")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    root = options.root.resolve()
    if options.check:
        check(root)
        return
    binary = (options.binary or root / "target/release/mantra").resolve()
    if options.only:
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            for name in ("truth.model.json", "study.events.json"):
                shutil.copy(root / LAYER / "fixtures" / name, folder / name)
            print(json.dumps(oracle(Runner(binary, folder), folder), indent=2))
        return
    run(root, binary)


if __name__ == "__main__":
    main()
