"""Assert what `validation/bayesian_design/README.md` states (issue #383).

    python3 validation/scripts/verify_bayesian_design.py [ROOT] [--mode smoke|full]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402

FAILURES = []


def claim(ok, text):
    if not ok:
        FAILURES.append(text)


def verify_oracle(o):
    for c in o["checks"]:
        claim(c["passed"], f"oracle: {c['check']}")
    ds = o["cases"]["ds"]
    values = [ds["data_only"], ds["weak"]["criterion"], ds["moderate"]["criterion"], ds["strong"]["criterion"]]
    claim(values == sorted(values) and len(set(values)) == 4, "a stronger prior raises Ds, the data alone lowest")
    for k in ("weak", "moderate", "strong"):
        claim(abs(ds[k]["criterion"] - ds[k]["wrong_order"]) > 1e-3, f"the wrong Schur order differs ({k})")
    fit = o["cases"]["map_fit"]
    claim(fit["contrast_sd"] > fit["contrast_sd_given_variances"],
          "holding the variances at their estimates gives the smaller contrast SD")


def verify_ranking(r):
    c = r["columns"]
    a, b = "rich_12_decorrelated", "rich_12_growth_curve"
    claim(c["data_only"][a] > c["data_only"][b] and c["vague"][a] > c["vague"][b],
          "with no prior or a vague one the decorrelated design ranks first of the pair")
    claim(c["weak"][b] > c["weak"][a] and c["strong"][b] > c["strong"][a],
          "under a weak or strong exponent prior the growth curve ranks first of the pair")


def verify_decision(record, where):
    d = record.get("decision")
    if not d:
        return
    n = d["counts"]
    claim(n["act"] + n["no_act"] + n["unresolved"] + n["no_posterior"] == n["requested"],
          f"{where}: every replicate is in the decision's denominator")
    claim(n["condition_true"] + n["condition_false"] == n["requested"], f"{where}: every replicate has a truth")
    names = {x["name"] for x in d["rates"]}
    claim(("power" in names) == (n["condition_true"] > 0), f"{where}: power is reported where the condition holds")
    claim(("false_action_rate" in names) == (n["condition_false"] > 0),
          f"{where}: the false action rate is reported where it does not")
    for x in d["rates"]:
        claim(x["interval"]["method"] == "clopper_pearson" and x["interval"]["level"] == 0.95,
              f"{where}: rates carry 95% Clopper-Pearson intervals")


def verify_matrices(m, mode):
    cells = m["cells"]
    for rec in cells:
        claim("error" not in rec, f"{rec['id']} ran: {rec.get('error', '')[:200]}")
        if "error" in rec:
            continue
        claim(rec["denominators"]["requested"] == m["replicates"], f"{rec['id']}: every replicate is requested")
        verify_decision(rec, rec["id"])
        if rec["fixture"] == "pediatric":
            claim(rec["strata"][0]["stratum"] == "target_age0.1_wt4",
                  f"{rec['id']}: the first stratum is the youngest and lightest")
        if rec["fixture"] == "rare_disease":
            claim(rec["strata"][0]["stratum"] == "noncarrier", f"{rec['id']}: the first stratum is the non-carriers")
        deviation = rec["id"].startswith("sub_deviation")
        if deviation:
            claim(any({s["first"], s["second"]} == {"CL", "SHIFT"} for s in rec["prior_split"]),
                  f"{rec['id']}: prior_split reports CL and SHIFT")
    if mode == "full":
        claim(len(cells) == sum(m.get("planned", {}).values()) if m.get("planned") else True, "every planned cell ran")


def verify_sampled(s):
    for c in s["cells"]:
        local = c["local"]
        claim(local["decision"]["approximation"].startswith("local Gaussian"), f"{c['cell']}: the local reading is named")
        verify_decision(local, f"{c['cell']} (local)")
        claim(set(c["sampled"]) == {"nuts", "metropolis-gibbs"}, f"{c['cell']}: sampled by both samplers")
        for sampler, sampled in c["sampled"].items():
            where = f"{c['cell']} ({sampler})"
            claim(sampled["decision"]["approximation"].startswith(f"BayesianJointContinuous draws by {sampler},"),
                  f"{where}: the sampled reading names its sampler")
            verify_decision(sampled, where)
            ps = sampled["posterior_study"]
            claim(ps["sampler"] == sampler, f"{where}: the ledger names its sampler")
            claim(ps["qualified"] + ps["not_qualified"] + ps["failed"] == ps["requested"] == s["replicates"],
                  f"{where}: the ledger counts every replicate")
            claim(sampled["decision"]["counts"]["no_posterior"] >= ps["not_qualified"] + ps["failed"],
                  f"{where}: an unqualified sample is never scored")


def verify_sampler_contrast(s):
    """The README: on the pediatric cells a coordinate-wise random walk does not qualify at its length."""
    for c in s["cells"]:
        if c["cell"].startswith("ped_"):
            ps = c["sampled"]["metropolis-gibbs"]["posterior_study"]
            claim(ps["qualified"] < ps["requested"],
                  f"{c['cell']}: metropolis-gibbs does not qualify on every pediatric replicate")


def verify_invariance(inv):
    for r in inv["runs"]:
        claim(r["equal"] and len(set(r["digests"].values())) == 1,
              f"{r['cell']} ({r.get('sampler')}): equal at 1, 2 and 8 threads")
    claim({r.get("sampler") for r in inv["runs"]} >= {"nuts", "metropolis-gibbs"},
          "a sampled cell is repeated under each sampler")
    capped = [r for r in inv["runs"] if r["max_iterations"] == 3]
    claim(len(capped) == 1, "one run caps its fits at three iterations")
    for r in capped:
        claim(r["failed_replicates"] == r["replicates"] and r["no_posterior"] == r["replicates"],
              "the capped run's replicates all stop short and have no posterior")


def verify_stan(path):
    if not path.exists():
        return
    s = json.loads(path.read_text())
    for gate in s["gates"]:
        claim(gate["passed"], f"MANTRA {gate['sampler']} against Stan: {gate['scenario']} {gate['contrast']} "
                              f"{gate['statistic']} z = {gate['z']:.2f}")
    minimal = s["scenarios"]["minimal"]["local_gaussian"]
    claim(minimal.get("outcome") != "positive_definite" and max(minimal["sd_ratio"][k] for k in ("CL", "V")) < 0.1,
          "the minimal scenario's local metric is not positive definite and its SD is a small fraction of Stan's")
    claim({gate["sampler"] for gate in s["gates"]} == {"nuts", "metropolis-gibbs"},
          "both MANTRA samplers are held to Stan")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "bayesian_design"
    r = json.loads(evidence_tier.report_path(layer / "reports", "bayesian_design", args.mode).read_text())
    verify_oracle(r["oracle"])
    verify_ranking(r["ranking"])
    verify_matrices(r["matrices"], args.mode)
    verify_sampled(r["sampled"])
    verify_invariance(r["invariance"])
    if args.mode == "full":
        verify_sampler_contrast(r["sampled"])
        verify_stan(layer / "reports" / "nonlinear_reference.json")
    if FAILURES:
        print("\n".join(f"FAIL {f}" for f in FAILURES))
        raise SystemExit(f"bayesian_design: {len(FAILURES)} claim(s) do not hold")
    print(f"bayesian_design ({args.mode}): every claim holds")


if __name__ == "__main__":
    main()
