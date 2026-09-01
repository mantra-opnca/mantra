# Analytical fixtures

- One-compartment IV bolus predictions are compared with `Dose/V * exp(-CL/V*t)`.
- First-order oral predictions are compared with the Bateman function, including the
  `Ka ≈ CL/V` limit.
- Infusion fixtures land exactly at start/stop boundaries.
- Exact forward sensitivities are checked against closed-form IV-bolus and infusion
  derivatives in both compiled fixed-log and eta coordinate orders.
- The first-order oral `Ka = CL/V` limit checks coordinate-correct derivatives, not only the
  limiting prediction value; a stable analytic `phi` expansion avoids cancellation near the
  equal-rate boundary.
- The compiled expression graph differentiates every supported arithmetic operation and follows
  semantic parameter/random-effect order without assuming `CL`, `V`, `Ka`, or lognormal IIV.
- Production and reference functions live in separate crates.
