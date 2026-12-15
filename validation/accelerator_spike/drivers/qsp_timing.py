"""Times the Fujita benchmark's solves through `mantra qsp` (sizing for issue #88; no evidence).

    python qsp_timing.py ROOT WORKDIR
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
work = Path(sys.argv[2]).resolve()
work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / "validation" / "scripts"))
import qsp_fujita as q  # noqa: E402

sources = q.fetch(work)
nominal, residuals, sds, rows = q.inputs(work, root / q.PACKAGE)
out = {"files": sources, "experiments": len({r["experiment"] for r in rows}), "records": len(rows),
       "parameters": len(nominal), "search_policy": q.SEARCH}


def best(times):
    return min(times)


out["simulate_seconds_1_thread"] = best([
    q.mantra(root, ["qsp", "simulate", "nominal.model.json", "protocol.json", "--threads", "1", *q.SEARCH,
                    "--output", "t.json"], work) for _ in range(3)])
for threads in (1, 6, 20):
    row = {}
    for iterations in (0, 10, 40):
        result, seconds = q.fit(root, work, "nominal.model.json", f"time_{iterations}",
                                q.request(residuals, max_iterations=iterations,
                                          predicted_decrease_tolerance=q.PREDICTED_DECREASE,
                                          trust_region_step=q.conventional(nominal)), q.SEARCH, threads=threads)
        row[str(iterations)] = {"seconds": seconds, "iterations_run": len(result.get("wrc", {}).get("iterations", []))}
    done = row["40"]["iterations_run"] - row["10"]["iterations_run"]
    row["seconds_per_iteration"] = (row["40"]["seconds"] - row["10"]["seconds"]) / done if done else None
    out[f"fit_{threads}_threads"] = row
print(json.dumps(out, indent=1))
