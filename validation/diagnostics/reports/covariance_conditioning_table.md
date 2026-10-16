| case | subjects | observed records | CWRES reported | NPDE reported | max CWRES change vs. unit scale | max NPDE change vs. unit scale | max Mahalanobis difference vs. oracle | max CWRES error of the old 1e-12 ridge (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 observations per subject, as committed (mg, mg/L) | 48 | 576 | 576 | 576 | n/a | n/a | 7.2e-12 | 7.4e-10 |
| the same data, ng and ng/L scale (x 1e-9) | 48 | 576 | 576 | 576 | 2.7e-14 | 0.0e0 | 7.1e-12 | 3.5e0 |
| the same data, x 1e6 | 48 | 576 | 576 | 576 | 2.1e-14 | 0.0e0 | 7.0e-12 | 4.6e-14 |
| residual error collapsed (V of rank 2 in 12) | 48 | 576 | 0 | 0 | n/a | n/a | oracle refuses V too | n/a |
| 12 NPDE replicates for 12 observations | 48 | 576 | 576 | 0 | 0.0e0 | n/a | n/a | n/a |
