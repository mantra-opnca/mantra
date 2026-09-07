#!/usr/bin/env python3
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
path = root / "validation" / "profiling" / "reports" / "higher_order_dual_scaling.json"
report = json.loads(path.read_text())

expected_dimensions = [5, 10, 13, 20, 32, 56]
rows = report["measured"]
assert [row["dimension"] for row in rows] == expected_dimensions
for row in rows:
    n = row["dimension"]
    expected = 1 + n + n * n + math.comb(n + 2, 3) + math.comb(n + 3, 4)
    assert row["packed_entries"] == expected
    assert row["owned_multiply_allocations"] == 0
    assert row["owned_multiply_allocated_bytes"] == 0
    assert row["owned_composite_allocations"] == 0
    assert row["owned_composite_allocated_bytes"] == 0
    assert row["borrowed_multiply_allocations"] > 0
assert rows[-1]["storage_reduction_ratio"] > 20.0

projected = {row["dimension"]: row for row in report["projected"]}
assert report["reference_single_dual_budget_bytes"] == 256 * 1024 * 1024
assert "not a MANTRA limit" in report["budget_interpretation"]
assert not projected[128]["exceeds_256_mib_reference_single_dual_budget"]
assert projected[192]["exceeds_256_mib_reference_single_dual_budget"]
print("HigherOrderDual scaling verification passed")
