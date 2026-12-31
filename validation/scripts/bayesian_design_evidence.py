#!/usr/bin/env python3
"""Prior-aware Bayesian design and decisions (issue #383): the evidence index's runner.

    uv run python3 validation/scripts/bayesian_design_evidence.py . --mode smoke|full

Sections (`validation/bayesian_design/README.md`):

1. The independent Gaussian oracle (`bayesian_design_oracle.py`), both tiers.
2. The pediatric, rare-disease and external-to-target matrices (`bayesian_design_matrices.py`):
   every cell in the full tier at 1000 replicates, a subset at 6 in the smoke tier.
3. Design ranking against prior strength: Ds for the target at every base pediatric design under
   weak and strong priors, and the pairs whose order changes.
4. Fixed-design posterior studies on chosen cells, each by `nuts` and by `metropolis-gibbs` on the
   same replicates, beside the local Gaussian's decision (full tier; 100 replicates).
5. Reproducibility: cells with failing replicates and a sampled cell under each sampler at 1, 2
   and 8 threads, their reports equal bit for bit once timings are taken out.

The nonlinear reference against Stan is `bayesian_design_stan.py`, on demand.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bayesian_design_matrices as mx  # noqa: E402
import bayesian_design_oracle as oracle  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--only", nargs="*", help="sections to run (oracle, matrices, ranking, sampled, invariance)")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/bayesian_design"
REP, WORK = DIR / "reports", ROOT / "target/bayesian_design" / MODE
for d in (REP, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = 6 if SMOKE else 1000
SAMPLED_REPLICATES = 4 if SMOKE else 100
SEED = 383
SECTIONS = set(args.only or ["oracle", "matrices", "ranking", "sampled", "invariance"])
SMOKE_CELLS = {"ped_rich_12_broad_age0.2", "ped_sparse_12_narrow_age0", "ped_weight_deviation_+0.15",
               "rare_n12_balanced_beta0.405", "sub_deviation_low_d0.336", "sub_no_deviation_high_d0.336"}
QUALIFICATION = {"maximum_r_hat": 1.01, "minimum_ess_per_chain": 100.0, "maximum_divergences": 0}
SAMPLING = {"chains": 4, "warmup": 500, "draws": 500, "seed": 383, "qualification": QUALIFICATION}
# Metropolis-within-Gibbs mixes more slowly per transition: the same qualification rule over twenty
# times the transitions. On the pediatric cells' correlated coefficients even that does not qualify
# (about 40000 per chain would), and the study's denominators say so.
MG_DRAWS = 10000
SAMPLING_METROPOLIS_GIBBS = {"chains": 4, "warmup": MG_DRAWS, "draws": MG_DRAWS, "seed": 383,
                             "qualification": QUALIFICATION}
SAMPLERS = {"nuts": SAMPLING, "metropolis-gibbs": SAMPLING_METROPOLIS_GIBBS}
SAMPLED_CELLS = ["rare_n12_balanced_beta0", "rare_n12_balanced_beta0.405", "ped_rich_12_broad_age0",
                 "ped_rich_12_broad_age0.2"]


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1, allow_nan=False) + "\n").encode())


def all_cells():
    return mx.pediatric_cells() + mx.rare_disease_cells() + mx.subpopulation_cells()


def section_matrices(cells):
    chosen = [c for c in cells if not SMOKE or c["id"] in SMOKE_CELLS]
    missing = SMOKE_CELLS - {c["id"] for c in cells}
    if missing:
        raise SystemExit(f"smoke cells not in the plan: {sorted(missing)}")
    records = []
    for k, cell in enumerate(chosen):
        started = time.perf_counter()
        record, _ = mx.run_cell(MANTRA, WORK, cell, REPLICATES, SEED)
        print(f"[{k + 1}/{len(chosen)}] {cell['id']}: {time.perf_counter() - started:.1f} s", flush=True)
        records.append(record)
    return {"replicates": REPLICATES, "plan": mx.PLAN, "cells": records}


def section_ranking(cells):
    """Ds for the age effect at the base pediatric designs, under weak and strong priors."""
    base = [c for c in cells if c["id"].startswith("ped_") and c["why"].startswith("base") and c["id"].endswith("age0")]
    # The constructed pair: the same rich schedule and 12 subjects on a growth curve and decorrelated.
    for support in ("growth_curve", "decorrelated"):
        c = json.loads(json.dumps(base[0]))
        subjects, events = mx.pediatric_template(support, mx.SAMPLES["rich"])
        c["events"], c["id"] = events, f"ped_rich_12_{support}_age0"
        c["groups"] = [(sid, 2, mx.SAMPLES["rich"]) for sid, _, _ in subjects]
        base.append(c)
    out = {}
    strengths = {"vague": (5.0, 10.0, 3.0), "weak": (0.5, 1.0, 0.3), "strong": (0.05, 0.1, 0.03)}
    for strength, (nuisance_sd, target_sd, exponent_sd) in strengths.items():
        values = {}
        for cell in base:
            c = json.loads(json.dumps(cell))
            factors = mx.clv(sd=nuisance_sd) + mx.nuisance_variances() + [
                mx.scalar("AGE_CL", 0.0, target_sd), mx.scalar("EXP_CL", 0.75, exponent_sd)]
            req = mx.request(c["model"], c["groups"], mx.prior(factors), c["truth"], None, 1, SEED)
            req.pop("simulation_estimation")
            req["parameters"] = {"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "AGE_CL"}]}}
            paths = {k: WORK / f"ranking_{strength}_{c['id']}.{k}.json" for k in ("model", "events", "request")}
            mx.write(paths["model"], c["model"])
            mx.write(paths["events"], c["events"])
            mx.write(paths["request"], req)
            import subprocess
            r = subprocess.run([str(MANTRA), "design-sampling", str(paths["model"]), str(paths["events"]),
                                str(paths["request"])], capture_output=True, text=True, check=True)
            rep = json.loads(r.stdout)
            design = c["id"].removeprefix("ped_").removesuffix("_age0")
            values[design] = {"with_prior": rep["baseline"]["value"],
                              "data_only": rep["analysis_prior"]["designs"][0]["criterion_data_only"]}
        out[strength] = values
    designs = sorted(out["weak"])
    # The data alone is the limit of a vanishing prior: its column is the data-only criterion.
    columns = {"data_only": {d: out["weak"][d]["data_only"] for d in designs}}
    columns.update({s: {d: out[s][d]["with_prior"] for d in designs} for s in strengths})
    flips = []
    for (s1, c1), (s2, c2) in itertools.combinations(columns.items(), 2):
        for a, b in itertools.combinations(designs, 2):
            if None in (c1[a], c1[b], c2[a], c2[b]):
                continue
            first, second = c1[a] - c1[b], c2[a] - c2[b]
            if first * second < 0:
                flips.append({"designs": [a, b], "between": [s1, s2], "differences": [first, second]})
    rank = {s: sorted((d for d in designs if c[d] is not None), key=lambda d: -c[d]) for s, c in columns.items()}
    return {"criterion": "Ds for AGE_CL (every other coordinate a nuisance)",
            "strengths": {s: dict(zip(("nuisance_sd", "target_sd", "exponent_sd"), v)) for s, v in strengths.items()},
            "values": out, "columns": columns, "ranking": rank, "order_changes": flips}


def section_sampled(cells):
    by_id = {c["id"]: c for c in cells}
    chosen = SAMPLED_CELLS[:1] if SMOKE else SAMPLED_CELLS
    records = []
    for cid in chosen:
        cell = by_id[cid]
        local, _ = mx.run_cell(MANTRA, WORK, cell, SAMPLED_REPLICATES, SEED)
        by_sampler = {}
        for sampler, rules in SAMPLERS.items():
            sampled_cell = dict(cell, id=f"{cid}_{sampler}")
            sampled, _ = mx.run_cell(MANTRA, WORK, sampled_cell, SAMPLED_REPLICATES, SEED, sampling=(sampler, rules))
            print(f"sampled {cid} by {sampler}: {sampled.get('wall_seconds', 0):.1f} s", flush=True)
            by_sampler[sampler] = sampled
        records.append({"cell": cid, "local": local, "sampled": by_sampler})
    return {"replicates": SAMPLED_REPLICATES, "sampling": SAMPLERS, "cells": records}


def section_invariance(cells):
    by_id = {c["id"]: c for c in cells}
    runs = []
    # The last run caps every fit at three iterations: replicates that stop short, and decisions with
    # no posterior, must be the same failures at every thread count.
    for cid, sampling, iterations in (("ped_variance_boundary_age0.2", None, 200), ("rare_n6_imbalanced_beta0", None, 200),
                                      ("rare_n12_balanced_beta0.405", ("nuts", SAMPLING), 200),
                                      ("rare_n12_balanced_beta0.405",
                                       ("metropolis-gibbs", SAMPLING_METROPOLIS_GIBBS), 200),
                                      ("ped_rich_12_broad_age0.2", None, 3)):
        replicates = 3 if sampling else (8 if SMOKE else 24)
        digests = {}
        failures = None
        for threads in (1, 2, 8):
            tag = f"_{sampling[0]}" if sampling else ""
            record, _ = mx.run_cell(MANTRA, WORK, dict(by_id[cid], id=f"{cid}{tag}_i{iterations}_t{threads}"), replicates,
                                    SEED, threads=threads, sampling=sampling, max_iterations=iterations)
            if "error" in record:
                raise SystemExit(f"{cid} at {threads} threads: {record['error']}")
            digests[threads] = record["report_digest"]
            d = record["denominators"]
            failures = d["requested"] - d["converged"]
        runs.append({"cell": cid, "sampler": sampling[0] if sampling else None, "max_iterations": iterations,
                     "replicates": replicates,
                     "digests": digests, "no_posterior": (record.get("decision") or {}).get("counts", {}).get("no_posterior"),
                     "failed_replicates": failures, "equal": len(set(digests.values())) == 1})
    return {"runs": runs}


def main():
    path = evidence_tier.report_path(REP, "bayesian_design", MODE)
    report = json.loads(path.read_text()) if path.exists() and args.only else {}
    report["mode"] = MODE
    cells = all_cells()
    report["cells_planned"] = {f: sum(1 for c in cells if c["fixture"] == f) for f in mx.PLAN}
    if "oracle" in SECTIONS:
        report["oracle"] = oracle.run(MANTRA, WORK / "oracle")
        failed = [c for c in report["oracle"]["checks"] if not c["passed"]]
        print(f"oracle: {len(report['oracle']['checks']) - len(failed)} of {len(report['oracle']['checks'])} pass")
    if "ranking" in SECTIONS:
        report["ranking"] = section_ranking(cells)
    if "matrices" in SECTIONS:
        report["matrices"] = section_matrices(cells)
    if "sampled" in SECTIONS:
        report["sampled"] = section_sampled(cells)
    if "invariance" in SECTIONS:
        report["invariance"] = section_invariance(cells)
    write(path, evidence_provenance.stamp(report, ROOT))
    print("wrote", path)


if __name__ == "__main__":
    main()
