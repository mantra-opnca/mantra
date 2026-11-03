"""The NCA check's providers against each other and against PKNCA (issue #87,
validation/nca_check/README.md; on demand: needs opnca and R with PKNCA).

Eleven datasets on the study's design (the committed observed data and ten simulated ones) are each
checked by `mantra nca-check` with every exposure metric from both MANTRA and opnca and the
terminal metrics from opnca, under two integration rules. Every observed profile's values are then
compared: MANTRA against opnca, and both against PKNCA run in R on the same treated profiles (the
check's below-limit rule applied by the study's oracle, every remaining sample kept), with PKNCA's
options set to the request's terminal rule.

    python3 validation/scripts/nca_check_comparison.py [ROOT] [--binary PATH] [--opnca PATH]
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import nca_check_evidence as study  # noqa: E402

DATASETS = 10
SEED = 4087
TOLERANCE = 1e-9
EXPOSURE = ["cmax", "tmax", "clast", "tlast", "auclast"]
TERMINAL = ["lambda_z", "half_life", "aucinf_obs", "cl", "cl_f"]
PKNCA = {"cmax": "cmax", "tmax": "tmax", "clast": "clast.obs", "tlast": "tlast", "auclast": "auclast",
         "lambda_z": "lambda.z", "half_life": "half.life", "aucinf_obs": "aucinf.obs", "cl": "cl.obs",
         "cl_f": "cl.obs"}
# PKNCA gives no clearance from an interval that starts after the dose, and refuses an AUC that
# starts before the first sample: a first-dose profile here has its first sample after the dose.
NO_CLEARANCE = "first-dose clearances PKNCA does not give"
TERMINAL_RULE = {"minimum_points": 3, "adjusted_r2_tolerance": 1e-4, "exclude_tmax": True}

R_SCRIPT = r"""
suppressPackageStartupMessages(library(PKNCA))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
method <- args[3]
PKNCA.options(adj.r.squared.factor = 1e-4, min.hl.points = 3, allow.tmax.in.half.life = FALSE,
              conc.blq = "keep", conc.na = "drop", first.tmax = TRUE, auc.method = method)
conc <- PKNCAconc(d, conc ~ time | id)
doses <- unique(d[, c("id", "dose", "route", "duration")])
doses$time <- 0
dose <- PKNCAdose(doses, dose ~ time | id, route = "route", duration = "duration")
starts <- aggregate(time ~ id, data = d, FUN = min)
intervals <- data.frame(id = starts$id, start = starts$time, end = Inf, cmax = TRUE, tmax = TRUE,
                        clast.obs = TRUE, tlast = TRUE, auclast = TRUE, lambda.z = TRUE,
                        half.life = TRUE, aucinf.obs = TRUE, cl.obs = TRUE)
res <- suppressWarnings(pk.nca(PKNCAdata(conc, dose, intervals = intervals)))
out <- as.data.frame(res)
write.csv(out[, c("id", "start", "PPTESTCD", "PPORRES", "exclude")], args[2], row.names = FALSE)
cat(as.character(packageVersion("PKNCA")), "\n", file = paste0(args[2], ".version"))
"""


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"{binary} {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def request(integration):
    metrics = [{"metric": m, "provider": p} for m in EXPOSURE for p in ("mantra", "opnca")]
    metrics += [{"metric": m, "provider": "opnca"} for m in TERMINAL]
    return study.request(profiles={"doses": "each", "end": {"kind": "next_dose"}}, metrics=metrics,
                         integration=integration, terminal=TERMINAL_RULE)


def datasets(binary, observed_path, scratch):
    """The committed observed data, then `DATASETS` simulated ones on its design."""
    out = [("observed", observed_path)]
    sim = scratch / "datasets.json"
    run(binary, "simulate", study.MODEL, str(observed_path), "--replicates", str(DATASETS), "--seed", str(SEED),
        "--output", str(sim))
    drawn = {}
    for r in json.loads(sim.read_text())["records"]:
        drawn[(r["replicate"], r["subject"], r["source_row"])] = r.get("simulated_observation")
    for k in range(DATASETS):
        def value(subject, row, k=k):
            v = drawn.get((k, subject, row))
            return None if v is None or v < study.LLOQ else float(f"{v:.6g}")
        path = scratch / f"dataset_{k}.events.json"
        study.write_json(path, study.events(value))
        out.append((f"simulated {k + 1}", path))
    return out


def pknca(rscript, profiles, integration, scratch, tag):
    """PKNCA's values per profile id and metric."""
    rows = []
    for pid, (route, duration, dose, samples) in profiles.items():
        for t, c in samples:
            rows.append({"id": pid, "time": t, "conc": c, "dose": dose,
                         "route": "extravascular" if route == "extravascular" else "intravascular",
                         "duration": duration})
    data = scratch / f"pknca_{tag}.csv"
    with data.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "time", "conc", "dose", "route", "duration"])
        w.writeheader()
        w.writerows(rows)
    script = scratch / "pknca.R"
    script.write_bytes(R_SCRIPT.encode())
    out = scratch / f"pknca_{tag}.out.csv"
    method = "lin up/log down" if integration == "linear_up_log_down" else "linear"
    run(rscript, str(script), str(data), str(out), method)
    values = {}
    with out.open() as f:
        for r in csv.DictReader(f):
            v = None if r["PPORRES"] in ("", "NA") else float(r["PPORRES"])
            # PKNCA reads times from its interval's start, here the profile's first sample.
            if v is not None and r["PPTESTCD"] in ("tmax", "tlast"):
                v += float(r["start"])
            values[(r["id"], r["PPTESTCD"])] = (v, r["exclude"] or None)
    return values, Path(str(out) + ".version").read_text().strip()


def relative(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


class Pair:
    def __init__(self):
        self.compared = self.both_absent = 0
        self.one_absent = []
        self.explained = {}
        self.largest = 0.0
        self.beyond = []

    def add(self, where, a, b, a_status, b_status, explanation=None):
        if a is None and b is None:
            self.both_absent += 1
            return
        if a is None or b is None:
            if explanation:
                self.explained[explanation] = self.explained.get(explanation, 0) + 1
                return
            self.one_absent.append(f"{where}: {a!r} ({a_status}) against {b!r} ({b_status})")
            return
        self.compared += 1
        d = relative(a, b)
        self.largest = max(self.largest, d)
        if d > TOLERANCE:
            self.beyond.append(f"{where}: {a!r} against {b!r}")

    def record(self):
        return {"compared": self.compared, "both_absent": self.both_absent, "one_absent": len(self.one_absent),
                "explained": self.explained,
                "one_absent_examples": self.one_absent[:5], "largest_relative": self.largest,
                "beyond_tolerance": len(self.beyond), "beyond_examples": self.beyond[:5]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--opnca", default=os.environ.get("MANTRA_OPNCA") or shutil.which("opnca")
                        or str(Path.home() / "opnca/target/release/opnca"))
    args = parser.parse_args()
    root = Path(args.root)
    os.chdir(root)
    layer = Path("validation/nca_check")
    binary, opnca = args.binary, args.opnca
    rscript = shutil.which("Rscript")
    if not Path(opnca).is_file() or rscript is None:
        raise SystemExit("this comparison needs opnca (--opnca or MANTRA_OPNCA) and Rscript with PKNCA")
    observed_path = layer / "fixtures" / "observed.events.json"
    results = []
    versions = {}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        sets = datasets(binary, observed_path, scratch)
        check_sim = scratch / "check_simulation.json"
        run(binary, "simulate", study.MODEL, str(observed_path), "--replicates", "2", "--seed", "1",
            "--output", str(check_sim))
        for integration in ("linear_up_log_down", "linear_trapezoid"):
            req = request(integration)
            req_path = scratch / f"{integration}.request.json"
            study.write_json(req_path, req)
            pairs = {}
            profiles_total = 0
            for d, (name, path) in enumerate(sets):
                out = scratch / f"{integration}_{d}.summary.json"
                run(binary, "nca-check", study.MODEL, str(path), "--simulation", str(check_sim), "--request",
                    str(req_path), "--opnca", opnca, "--output", str(out))
                summary = json.loads(out.read_text())
                versions["opnca"] = next(p["version"] for p in summary["providers"] if p["provider"] == "opnca")
                doc = json.loads(Path(path).read_text())
                profs = study.oracle_profiles(doc, req)
                treated = {}
                for pid, p in profs.items():
                    samples, _ = study.treat([(t, v) for _, t, v in p["records"]], req["blq"])
                    if isinstance(samples, str):
                        continue
                    dose = next(r for r in doc["records"] if r["kind"] == "dose" and r["subject"] == pid.split("#")[0])
                    treated[pid] = (p["route"], dose.get("duration", 0.0), dose["amount"], samples)
                theirs, versions["PKNCA"] = pknca(rscript, treated, integration, scratch, f"{integration}_{d}")
                profiles_total += len(summary["profiles"])
                values = {}
                for m in summary["metrics"]:
                    for p in m["profiles"]:
                        values[(m["metric"], m["provider"], p["profile"])] = (p["observed"].get("value"),
                                                                              p["observed"]["status"])
                route = {p["id"]: p["route"]["kind"] for p in summary["profiles"]}
                for pid in route:
                    where = f"{name} {pid}"
                    for metric in EXPOSURE:
                        a, sa = values[(metric, "mantra", pid)]
                        b, sb = values[(metric, "opnca", pid)]
                        pairs.setdefault((metric, "MANTRA", "opnca"), Pair()).add(where, a, b, sa, sb)
                        c, sc = theirs.get((pid, PKNCA[metric]), (None, "absent"))
                        pairs.setdefault((metric, "MANTRA", "PKNCA"), Pair()).add(where, a, c, sa, sc)
                        pairs.setdefault((metric, "opnca", "PKNCA"), Pair()).add(where, b, c, sb, sc)
                    for metric in TERMINAL:
                        # CL is an IV profile's, CL/F an extravascular one's; PKNCA's cl.obs is either.
                        if (metric == "cl") != (route[pid] != "extravascular"):
                            continue
                        b, sb = values[(metric, "opnca", pid)]
                        c, sc = theirs.get((pid, PKNCA[metric]), (None, "absent"))
                        late = pid in treated and treated[pid][3][0][0] > 0
                        why = (NO_CLEARANCE if metric in ("cl", "cl_f") and c is None and b is not None and late
                               else None)
                        pairs.setdefault((metric, "opnca", "PKNCA"), Pair()).add(where, b, c, sb, sc, why)
            results.append({
                "integration": integration,
                "datasets": len(sets),
                "profiles": profiles_total,
                "pairs": [{"metric": k[0], "left": k[1], "right": k[2], **v.record()} for k, v in pairs.items()],
            })
    report = {
        "schema_version": "mantra.validation.nca-check-comparison/v1",
        "tolerance": TOLERANCE,
        "terminal_rule": TERMINAL_RULE,
        "versions": versions,
        "results": results,
    }
    evidence_provenance.stamp(report, Path("."))
    study.write_json(layer / "reports" / "comparison.json", report)
    beyond = sum(p["beyond_tolerance"] for r in results for p in r["pairs"])
    absent = sum(p["one_absent"] for r in results for p in r["pairs"])
    if beyond or absent:
        raise SystemExit(f"{beyond} values beyond {TOLERANCE} and {absent} on one side only, unexplained")
    print(f"NCA providers compared: {sum(p['compared'] for r in results for p in r['pairs']):,} values, "
          f"{beyond} beyond {TOLERANCE}, {absent} with a value on one side only")


if __name__ == "__main__":
    main()
