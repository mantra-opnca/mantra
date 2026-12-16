# Accelerator spike: a portable kernel on a device (issue #88, Phase 1)

A research spike, tier X. It asks whether the workloads of issue #88 are worth a device back end,
and what such a back end must look like to keep the execution contract
(`docs/execution-contract.md`). It is **not** part of the workspace: the crate has its own
`[workspace]`, so no device dependency reaches `just check`, `mantra-api`, the CLI or the R
package. Nothing under `crates/` changed.

Nothing here is G1, G2 or G3 evidence, and no production path dispatches to a device.

## What was built

- `src/kernel.cu`, `src/lowered.rs`: one hand-lowered kernel for `one_compartment_linear` with
  first-order absorption, log-normal individual parameters and a combined normal error. One
  monomorphic loop over flat columns, no allocation, fixed derivative width. It is written twice,
  in CUDA C++ and in Rust, so the gain from lowering and the gain from the device can be told
  apart. Operations: value, first-order gradient, gradient and Hessian, simulation.
- `src/backend.rs`, `src/ops.cu`: `mantra_exec::backend::BatchBackend` on the device for the three
  operations the boundary carries today, reduced as the fixed pairwise tree.
- `src/louis.rs`: a linear-Gaussian fixture whose marginal law is closed form.
- `src/matexp.rs`, `src/matexp.cu`: `fixtures/two_compartment_matrix_exponential` on the device.
- `cubecl_candidate/`: the value kernel in CubeCL, the second back end candidate.

The oracle is `mantra-engine` (`observation_nll_at_eta`, `observation_nll_joint_gradient`,
`observation_nll_joint_gradient_hessian`, `simulate_subject`). The spike shares no kernel and no
reduction with it. Draws are generated on the host from `KeyedRng`; the device never draws.

The hand-written kernels show what generated code would compute and how fast. They do not
demonstrate a generator; that is issue #425.

## Environment

<!-- environment:start -->
|  |  |
|---|---|
| Revision | `6862c97c` (the checkout was clean at this head; the spike's own sources were untracked files beside it when it ran) |
| Date | 2026-12-15 |
| Host | Windows 11 desktop, 20 logical CPUs, older than the development machine |
| Device | NVIDIA GeForce RTX 4070 SUPER, 12 GiB, driver 617.42 |
| CUDA | toolkit 11.7 (NVRTC); WSL2 Ubuntu with CUDA 12.9 for the CubeCL run |
| Backend | cudarc 0.19.10, NVRTC, fmad=false |
| Cold start | context 116 ms, kernel compile 1.64 s |
| Machine state | one_compartment, matrix_exponential: no compiler running; whole_fit, qsp, batch_boundary timings: a compiler process was running |
<!-- environment:end -->

The host CPU is older than the development machine, so every ratio of device to CPU here
overstates what a faster CPU would show. The tolerance and gates are in `protocol.json`, which
was written after the runs and says so.

## Result in one figure

![Engine, lowered CPU kernel and device on three operations](assets/accelerator_spike.png)

Lowering the kernel is worth more than the device at first order. The device adds a further
factor on top of the lowered kernel once a batch is large enough.

## First-order gradient per (subject, draw)

300 subjects, 56,401 records (`validation/large_scale/fixtures/sparse_multidose_study`). An item
is one subject at one latent vector; eight gradient coordinates.

<!-- first-order:start -->
| Items | Draws per subject | Engine, 1 thread | Engine, 20 threads | Lowered CPU, 1 thread | Lowered CPU, 20 threads | Device, end to end | Lowering gain | Device over lowered CPU, 20 threads | Largest gradient error |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,800 | 16 | 358 ms | 41 ms | 37 ms | 3.12 ms | 1.14 ms | 9.7x | 2.7x | 6.3e-13 |
| 76,800 | 256 | 5.65 s | 562 ms | 593 ms | 46 ms | 12 ms | 9.5x | 3.8x | 1.2e-12 |
| 1,228,800 | 4096 | 88.78 s* | 9.14 s* | 9.47 s | 736 ms | 172 ms | 9.4x | 4.3x | 1.2e-12 |

\* scaled from the first 76,800 items.
<!-- first-order:end -->

One draw per size is set where the engine cannot score it. Both sides reject it, it stays in the
count, and no status disagrees. Values agree within the tolerance; the largest per-item gradient
error is just above it. The engine's 8-lane pass over the points of a subject does not change its
time at these sizes.

## Higher derivative orders

<!-- orders:start -->
4,800 items (16 points per subject).

| Pass | Engine, 1 thread | Engine, 20 threads | Lowered CPU, 1 thread | Lowered CPU, 20 threads | Device | Lowering gain | Largest error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient and Hessian | 446 ms | 53 ms | 173 ms | 16 ms | 7.28 ms | 2.6x | 1.0e-14 |
| Fourth order, Hessian grading | 17.66 s | 1.49 s | not lowered | not lowered | not lowered |  |  |

The fourth-order pass costs the engine 3.7 ms per item on one thread, 40 times its second-order pass.
<!-- orders:end -->

The lowering gain shrinks as the order rises: higher-order work is arithmetic, not overhead. The
fourth-order pass is where a default Laplace fit spends its time
(`validation/execution/README.md`, section 3), and it is not lowered here. Whether a device helps
a default fit is open.

## Simulation per (replicate, subject)

<!-- simulation:start -->
| Replicates | Items | Engine, 1 thread | Engine, 20 threads | Lowered CPU, 20 threads | Device | Host draws, 1 thread | Device over lowered CPU | Device plus draws over engine, 20 threads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 30,000 | 818 ms | 63 ms | 11 ms | 23 ms | 29 ms | 0.5x | 1.2x |
| 1,000 | 300,000 | 7.28 s | 646 ms | 107 ms | 40 ms | 272 ms | 2.7x | 2.1x |
<!-- simulation:end -->

At 100 replicates the batch is too small and the lowered CPU kernel wins. At 1,000 the device
wins, and generating the residual draws on one host thread then costs more than the model.

## The batch boundary on the device

Column sums and Gram matrices are the host's `PairwiseTree` bit for bit, over accepted items only,
with rejected items counted. Importance weights are within the tolerance (the device's `exp` is
not the host's). A left fold and `f32` are refused by name, or run on the host with the reason
when the caller declares `Fallback::Host`.

<!-- boundary:start -->
90 cases, 0 failed.

| Operation | Items | Host, 1 thread | Device | Host's bits |
|---|---:|---:|---:|---|
| weighted_gram width 8 | 10,000 | 0.86 ms | 0.45 ms | yes |
| weighted_gram width 8 | 1,000,000 | 88 ms | 20 ms | yes |
<!-- boundary:end -->

## Exact identities: the linear-Gaussian fixture

`y_ij = mu + eta_i + eps_ij`. The device computes each draw's complete-data score and information
and reduces them through the boundary; the exact values come from the closed-form marginal law by
central differences, which shares nothing with the device.

<!-- louis:start -->
200 subjects, 994 records, 4,096 exact conditional draws per subject, 12 repeats. 360 device reductions compared with the host's.

| Quantity | Exact | Monte Carlo | Standard error | z |
|---|---:|---:|---:|---:|
| score, mu | 2.3665 | 2.2961 | 0.2076 | -0.34 |
| score, omega | 8.9605 | 8.9192 | 0.1001 | -0.41 |
| score, sigma | 56.1844 | 56.3133 | 0.2068 | +0.62 |
| information, mu,mu | 575.113 | 576.674 | 1.779 | +0.88 |
| information, mu,omega | 11.560 | 11.935 | 0.441 | +0.85 |
| information, mu,sigma | -5.508 | -4.173 | 1.805 | +0.74 |
| information, omega,omega | 871.137 | 870.868 | 0.568 | -0.47 |
| information, omega,sigma | 220.683 | 220.436 | 0.415 | -0.60 |
| information, sigma,sigma | 10499.156 | 10499.794 | 2.538 | +0.25 |
<!-- louis:end -->

## A matrix-exponential component

Two compartments, an IV bolus, one random effect; items are draws of it. The device uses a Padé
[6/6] approximant with its own scaling rule and a closed-form 2x2 solve.

<!-- matexp:start -->
| Items | Engine, 1 thread | Engine, 20 threads | Device | Largest value error | Largest gradient error | Rejected on device |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 696 ms | 90 ms | 1.06 ms | 5.4e-13 | 9.1e-12 | 1 |
| 262,144 | 50.82 s | 5.57 s | 23 ms | 5.4e-13 | 1.4e-11 | 1 |
<!-- matexp:end -->

The gradient **misses the 1e-12 tolerance**. Which side is less accurate was not determined; the
two scale the matrix differently before the approximant. No lowered CPU kernel was written for
this family, so the ratio to the engine mixes the lowering gain with the device gain.

## Second back end: CubeCL 0.11.4

<!-- cubecl:start -->
| Runtime | Host | Result |
|---|---|---|
| cuda | WSL2 Ubuntu, CUDA 12.9 | 6.72 ms, error 1.4e-13 |
| cuda | Windows MSVC | refused: not attempted with the llvm-sys pin; the unpinned build fails in pliron-llvm |
| wgpu dx12 | Windows | refused: Using `f64` values requires the `naga::valid::Capabilities::FLOAT64` flag |
| wgpu vulkan (WGSL and SPIR-V compilers) | Windows, over SSH | refused: process exits with access violation 0xC0000005 before any output |

The direct CUDA route runs the same kernel on the same items in 3.37 ms (Windows).
<!-- cubecl:end -->

- Its CUDA runtime builds only with `llvm-sys` pinned to `231.0.0`
  (`cargo update -p llvm-sys --precise 231.0.0`), on Windows and Linux alike.
- It compiles with fast math on and passes no option to turn FMA contraction off.
- Its portable runtime has no `f64` on DirectX 12 and crashed on Vulkan on this machine.

A back end that cannot promise the contraction setting cannot be held to bits, only to a
tolerance. The direct CUDA route (cudarc with NVRTC, `fmad=false`) is the one to carry forward.

## Workloads outside the kernel

<!-- workloads:start -->
| Workload | 1 thread | 20 threads | Note |
|---|---:|---:|---|
| Default Laplace fit, 300 subjects | 33.04 s | 4.63 s | 3.64 s with `--lanes 8` |
| QSP fit iteration, 6 experiments, 19 parameters | 1.04 s | 250 ms | 248 ms on 6 threads |
<!-- workloads:end -->

A QSP fit has six experiments, so it does not gain past six threads, and its batch is far too
small for a device. Its lever is the cost of one solve on the CPU.

## Conclusions

1. **Latent-draw methods and replicate simulation are worth a device back end**, and are the
   cheapest to lower: values, first-order gradients and simulation of the closed-form kernels.
2. **Lowering alone is a CPU gain** of six to ten times per thread at first order, and less than
   three at second order.
3. **A default Laplace fit is unresolved**: its time is in a fourth-order pass that is not lowered.
4. **QSP at this size is not a device workload.**
5. **The boundary's contract holds on a device**: bitwise tree reductions, one status per item,
   named refusals, declared fallback.
6. **No larger machine was rented.** These sizes were answered on one consumer device.

Follow-up: issue #425 (plan-to-kernel code generation, tier X). The device and generator crates
are optional and must stay out of the R package.

## Reproducing

Needs an NVIDIA device, the CUDA toolkit and its NVRTC library on the loader's path.

```sh
just accelerator-spike                       # the one-compartment timings, to stdout
cd validation/accelerator_spike
cargo run --release --features first_order_node_lanes -- ../.. --contract   # the batch boundary
cargo run --release --features first_order_node_lanes -- ../.. --louis      # the linear-Gaussian fixture
cargo run --release --features first_order_node_lanes -- ../.. --matexp     # the matrix-exponential fixture
cargo run --release --features first_order_node_lanes -- ../.. --dump cubecl_candidate/dump
python3 ../scripts/render_accelerator_spike.py ../..                         # tables and figure from the report
```

`reports/accelerator_spike.json` was assembled by hand from those outputs and the two drivers in
`drivers/` on the machine above; the recipe does not rewrite it.
