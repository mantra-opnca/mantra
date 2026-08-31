# Analytical fixtures

- One-compartment IV bolus predictions are compared with `Dose/V * exp(-CL/V*t)`.
- First-order oral predictions are compared with the Bateman function, including the
  `Ka ≈ CL/V` limit.
- Infusion fixtures land exactly at start/stop boundaries.
- Production and reference functions live in separate crates.

