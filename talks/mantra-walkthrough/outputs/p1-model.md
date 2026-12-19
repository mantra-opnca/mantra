```text
model oral-1cmt (mantra.model-package/v1alpha5)
parameters (5)
  CL          4.2   L/h   positive     structural
  V           19.0  L     positive     structural
  Ka          1.1   1/h   positive     structural
  SIGMA_ADD   0.04  mg/L  nonnegative  residual
  SIGMA_PROP  0.05  1     nonnegative  residual
random effects (1 blocks)
  IIV (subject): ETA_CL ETA_V ETA_KA
    covariance:
      0.05  0.0   0.0
      0.0   0.05  0.0
      0.0   0.0   0.05
individual parameters (3)
  CL_i = CL * exp(ETA_CL)  [L/h]
  V_i = V * exp(ETA_V)  [L]
  Ka_i = Ka * exp(ETA_KA)  [1/h]
components (1)
  PK: one_compartment_linear
    absorption_rate = Ka_i
    administration = extravascular_first_order
    clearance = CL_i
    volume = V_i
endpoints (1)
  DV: PK central_concentration — combined_normal(sigma_add = SIGMA_ADD, sigma_prop = SIGMA_PROP)
```
