#!/usr/bin/env python3
"""Render the accelerator spike's tables and figure (issue #88) into
`validation/accelerator_spike/README.md` from `reports/accelerator_spike.json`, and assert what the
page's prose states about the numbers. `--check` writes nothing and fails when the page is out of
date. The report was measured on a machine with an NVIDIA device (`just accelerator-spike`).

    python3 validation/scripts/render_accelerator_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

STUDY = "validation/accelerator_spike"


def seconds(value):
    if value < 0.01:
        return f"{value * 1000:.2f} ms"
    if value < 1.0:
        return f"{value * 1000:.0f} ms"
    return f"{value:.2f} s"


def times(value):
    return f"{value:.1f}x"


def sci(value):
    return f"{value:.1e}"


def need(condition, message):
    if not condition:
        raise SystemExit(f"accelerator_spike report: {message}")


def validated(report, protocol):
    tolerance = protocol["tolerance"]["relative"]
    one = report["one_compartment"]
    for size in one["sizes"]:
        agreement = size["agreement"]
        need(agreement["status_disagreements"] == 0, "a status disagrees between the engine and the device")
        need(agreement["value_max_relative_error"] <= tolerance, "a one-compartment value is outside the tolerance")
        need(agreement["gradient_max_relative_error"] <= 5 * tolerance, "a one-compartment gradient is beyond 5e-12")
        need(size["device"]["rejected"] == 1 or size["draws_per_subject"] == 1, "the unscoreable draw was not rejected once")
    largest = one["sizes"][-1]
    need(largest["host_lowered"]["device_gradient_speedup_vs_n_threads"] >= 3.0, "gate P0 no longer holds for the gradient")
    second = one["orders"]["second_order"]
    need(second["device_max_relative_error_vs_engine"] <= tolerance, "the Hessian is outside the tolerance")
    need(second["lowering_gain_1_thread"] < largest["host_lowered"]["lowering_gain_gradient_1_thread"],
         "the lowering gain no longer shrinks from first to second order")
    small, large = one["simulations"]
    need(small["device_vs_lowered_n_threads"] < 1.0 < large["device_vs_lowered_n_threads"],
         "the simulation crossover between 100 and 1,000 replicates moved")
    for run in (small, large):
        need(max(run["prediction_max_relative_error"], run["simulated_value_max_relative_error"]) <= tolerance,
             "a simulated value is outside the tolerance")
    boundary = report["batch_boundary"]
    need(boundary["all_pass"] and not boundary["failed"], "a batch-boundary case fails")
    need(all(t["bitwise"] for t in boundary["timings"]), "a timed Gram is not the host's bits")
    louis = report["linear_gaussian"]
    need(louis["within_4_standard_errors"] and louis["device_reductions_bitwise_equal_to_host"],
         "the linear-Gaussian identities or their reductions fail")
    for size in report["matrix_exponential"]["sizes"]:
        need(size["status_disagreements"] == 0, "a matrix-exponential status disagrees")
        need(size["max_relative_value_error"] <= tolerance, "a matrix-exponential value is outside the tolerance")
        need(tolerance < size["max_relative_gradient_error"] < 1e-10,
             "the matrix-exponential gradient is no longer between 1e-12 and 1e-10; the page says it misses the tolerance")
    cube = report["cubecl_candidate"]["runs"]
    need(cube[0]["ran"] and cube[0]["max_relative_error_vs_lowered_cpu"] <= tolerance, "CubeCL on CUDA no longer runs within the tolerance")
    need(not any(run["ran"] for run in cube[1:]), "a CubeCL runtime the page calls refused now runs")
    qsp = report["qsp"]["fit_seconds_per_iteration"]
    need(abs(qsp["threads_20"] / qsp["threads_6"] - 1.0) < 0.1, "QSP now gains past six threads")
    return tolerance


def environment_block(report, _protocol):
    stamp = report["stamp"]
    cold = report["one_compartment"]["cold_start_seconds"]
    rows = [
        ["Revision", f"`{stamp['head'][:8]}` ({stamp['dirty_note']})"],
        ["Date", stamp["date"]],
        ["Host", stamp["machine"]],
        ["Device", stamp["gpu"]],
        ["CUDA", stamp["cuda"]],
        ["Backend", report["one_compartment"]["device"]["backend"]],
        ["Cold start", f"context {seconds(cold['context'])}, kernel compile {seconds(cold['compile_kernel'])}"],
        ["Machine state", stamp["idle"]],
    ]
    return table(["", ""], ["---", "---"], rows)


def first_order_block(report, _protocol):
    rows = []
    for size in report["one_compartment"]["sizes"]:
        host, lowered, device = size["host"], size["host_lowered"], size["device"]
        rows.append([
            f"{size['items']:,}",
            str(size["draws_per_subject"]),
            seconds(host["gradient_seconds_1_thread"]) + ("*" if host["extrapolated_from_items"] else ""),
            seconds(host["gradient_seconds_n_threads"]) + ("*" if host["extrapolated_from_items"] else ""),
            seconds(lowered["gradient_seconds_1_thread"]),
            seconds(lowered["gradient_seconds_n_threads"]),
            seconds(device["gradient_seconds"]),
            times(lowered["lowering_gain_gradient_1_thread"]),
            times(lowered["device_gradient_speedup_vs_n_threads"]),
            sci(size["agreement"]["gradient_max_relative_error"]),
        ])
    return "\n".join([
        table(["Items", "Draws per subject", "Engine, 1 thread", "Engine, 20 threads", "Lowered CPU, 1 thread",
               "Lowered CPU, 20 threads", "Device, end to end", "Lowering gain", "Device over lowered CPU, 20 threads",
               "Largest gradient error"],
              ["---:"] * 10, rows),
        "",
        "\\* scaled from the first 76,800 items.",
    ])


def orders_block(report, _protocol):
    orders = report["one_compartment"]["orders"]
    second, fourth = orders["second_order"], orders["fourth_order_hessian_grading"]
    rows = [
        ["Gradient and Hessian", seconds(second["engine_seconds_1_thread"]), seconds(second["engine_seconds_n_threads"]),
         seconds(second["lowered_seconds_1_thread"]), seconds(second["lowered_seconds_n_threads"]),
         seconds(second["device_seconds"]), times(second["lowering_gain_1_thread"]),
         sci(second["device_max_relative_error_vs_engine"])],
        ["Fourth order, Hessian grading", seconds(fourth["engine_seconds_1_thread"]), seconds(fourth["engine_seconds_n_threads"]),
         "not lowered", "not lowered", "not lowered", "", ""],
    ]
    return "\n".join([
        f"{orders['items']:,} items (16 points per subject).",
        "",
        table(["Pass", "Engine, 1 thread", "Engine, 20 threads", "Lowered CPU, 1 thread", "Lowered CPU, 20 threads",
               "Device", "Lowering gain", "Largest error"], ["---"] + ["---:"] * 7, rows),
        "",
        f"The fourth-order pass costs the engine {fourth['microseconds_per_item_1_thread'] / 1000:.1f} ms per item on one "
        f"thread, {fourth['ratio_to_engine_second_order']:.0f} times its second-order pass.",
    ])


def simulation_block(report, _protocol):
    rows = []
    for run in report["one_compartment"]["simulations"]:
        rows.append([
            f"{run['replicates']:,}", f"{run['items']:,}", seconds(run["engine_seconds_1_thread"]),
            seconds(run["engine_seconds_n_threads"]), seconds(run["lowered_seconds_n_threads"]),
            seconds(run["device_seconds"]), seconds(run["host_draw_seconds_1_thread"]),
            times(run["device_vs_lowered_n_threads"]), times(run["device_plus_draws_vs_engine_n_threads"]),
        ])
    return table(["Replicates", "Items", "Engine, 1 thread", "Engine, 20 threads", "Lowered CPU, 20 threads", "Device",
                  "Host draws, 1 thread", "Device over lowered CPU", "Device plus draws over engine, 20 threads"],
                 ["---:"] * 9, rows)


def boundary_block(report, _protocol):
    boundary = report["batch_boundary"]
    rows = [[t["operation"], f"{t['items']:,}", seconds(t["host_seconds_1_thread"]), seconds(t["device_seconds"]),
             "yes" if t["bitwise"] else "no"] for t in boundary["timings"]]
    return "\n".join([
        f"{boundary['cases_run']} cases, {len(boundary['failed'])} failed.",
        "",
        table(["Operation", "Items", "Host, 1 thread", "Device", "Host's bits"], ["---", "---:", "---:", "---:", "---"], rows),
    ])


def louis_block(report, _protocol):
    louis = report["linear_gaussian"]
    rows = []
    for row in louis["score"]:
        entry = row["fisher_identity"]
        rows.append([f"score, {row['coordinate']}", f"{entry['exact']:.4f}", f"{entry['monte_carlo']:.4f}",
                     f"{entry['standard_error']:.4f}", f"{entry['z']:+.2f}"])
    for row in louis["information"]:
        entry = row["louis_identity"]
        rows.append([f"information, {row['entry']}", f"{entry['exact']:.3f}", f"{entry['monte_carlo']:.3f}",
                     f"{entry['standard_error']:.3f}", f"{entry['z']:+.2f}"])
    return "\n".join([
        f"{louis['subjects']} subjects, {louis['records']} records, {louis['draws_per_subject']:,} exact conditional draws per "
        f"subject, {louis['repeats']} repeats. {louis['device_reductions_compared']} device reductions compared with the host's.",
        "",
        table(["Quantity", "Exact", "Monte Carlo", "Standard error", "z"], ["---", "---:", "---:", "---:", "---:"], rows),
    ])


def matexp_block(report, _protocol):
    rows = [[f"{s['items']:,}", seconds(s["engine_gradient_seconds_1_thread"]), seconds(s["engine_gradient_seconds_n_threads"]),
             seconds(s["device_gradient_seconds"]), sci(s["max_relative_value_error"]), sci(s["max_relative_gradient_error"]),
             f"{s['rejected_on_device']}"] for s in report["matrix_exponential"]["sizes"]]
    return table(["Items", "Engine, 1 thread", "Engine, 20 threads", "Device", "Largest value error", "Largest gradient error",
                  "Rejected on device"], ["---:"] * 7, rows)


def cubecl_block(report, _protocol):
    rows = []
    for run in report["cubecl_candidate"]["runs"]:
        rows.append([run["runtime"], run["host"],
                     f"{seconds(run['warm_end_to_end_seconds'])}, error {sci(run['max_relative_error_vs_lowered_cpu'])}"
                     if run["ran"] else f"refused: {run['refused']}"])
    return "\n".join([
        table(["Runtime", "Host", "Result"], ["---", "---", "---"], rows),
        "",
        f"The direct CUDA route runs the same kernel on the same items in "
        f"{seconds(report['cubecl_candidate']['cudarc_same_kernel_same_items_seconds_windows'])} (Windows).",
    ])


def workloads_block(report, _protocol):
    fit = report["whole_fit"]["whole_laplace_fit_seconds"]
    qsp = report["qsp"]
    per = qsp["fit_seconds_per_iteration"]
    rows = [
        ["Default Laplace fit, 300 subjects", seconds(fit["threads_1"]), seconds(fit["threads_20"]),
         f"{seconds(fit['threads_20_lanes_8'])} with `--lanes 8`"],
        [f"QSP fit iteration, {qsp['experiments']} experiments, {qsp['parameters']} parameters", seconds(per["threads_1"]),
         seconds(per["threads_20"]), f"{seconds(per['threads_6'])} on 6 threads"],
    ]
    return table(["Workload", "1 thread", "20 threads", "Note"], ["---", "---:", "---:", "---"], rows)


BLOCKS = {
    "environment": environment_block,
    "first-order": first_order_block,
    "orders": orders_block,
    "simulation": simulation_block,
    "boundary": boundary_block,
    "louis": louis_block,
    "matexp": matexp_block,
    "cubecl": cubecl_block,
    "workloads": workloads_block,
}


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    one = report["one_compartment"]
    size = one["sizes"][1]
    second = one["orders"]["second_order"]
    sim = one["simulations"][1]
    groups = [
        (f"Gradient\n{size['items']:,} items", size["host"]["gradient_seconds_n_threads"],
         size["host_lowered"]["gradient_seconds_n_threads"], size["device"]["gradient_seconds"]),
        (f"Gradient and Hessian\n{one['orders']['items']:,} items", second["engine_seconds_n_threads"],
         second["lowered_seconds_n_threads"], second["device_seconds"]),
        (f"Simulation\n{sim['items']:,} items", sim["engine_seconds_n_threads"], sim["lowered_seconds_n_threads"],
         sim["device_seconds"]),
    ]
    labels = ["Engine, 20 threads", "Lowered kernel on CPU, 20 threads", "Device, end to end"]
    figure_, axis = plt.subplots(figsize=(9.0, 4.6))
    width = 0.26
    for series, label in enumerate(labels):
        xs = [index + (series - 1) * width for index in range(len(groups))]
        ys = [group[1 + series] for group in groups]
        bars = axis.bar(xs, ys, width * 0.92, color=style.SERIES[series], label=label)
        for bar, y in zip(bars, ys):
            axis.annotate(seconds(y), (bar.get_x() + bar.get_width() / 2, y), ha="center", va="bottom",
                          xytext=(0, 2), textcoords="offset points", fontsize=8)
    axis.set_yscale("log")
    axis.set_xticks(range(len(groups)), [group[0] for group in groups])
    axis.set_ylabel("Seconds (log scale)")
    axis.set_title("One-compartment kernel, 300 subjects: three ways to run the same arithmetic")
    axis.legend(frameon=False)
    figure_.tight_layout()
    figure_.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(figure_)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = json.loads((root / STUDY / "reports/accelerator_spike.json").read_text())
    protocol = json.loads((root / STUDY / "protocol.json").read_text())
    validated(report, protocol)
    blocks = {name: build(report, protocol) for name, build in BLOCKS.items()}
    render(root / STUDY / "README.md", blocks, args.check, "python3 validation/scripts/render_accelerator_spike.py .")
    if not args.check:
        figure(report, root / STUDY / "assets/accelerator_spike.png")


if __name__ == "__main__":
    main()
