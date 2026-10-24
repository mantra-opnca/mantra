# FREM against Pharmpy's FREM post-processing (issue #212)

On demand (`just frem-pharmpy`, `validation/scripts/frem_pharmpy_evidence.py`, stamped with the
revision it ran at). One complete-data population of 200 subjects is simulated with numpy, with
weight and age on the identity scale (Pharmpy's convention for a continuous FREM covariate). It is
constructed and fitted with MANTRA (`frem construct`, `fit`), drawn from 500 times
(`uncertainty --draws 500`) and reported (`frem report --uncertainty`).

MANTRA's fitted joint block and the same draws then go to Pharmpy's
`calculate_results_from_samples` with `rescale=False`. Its FREM model is built from a control
stream whose last IIV block is the joint one, with PsN's `FREMTYPE` covariate statements.

Nothing NONMEM runs, so no objective is compared. Pharmpy is the comparator for the conditioning
algebra and the reporting conventions, not for the estimation. Its covariate effects take the data
mean as the reference and are means over the draws of `exp(B (p - mean))`, so they are set beside
the same draw mean computed here and beside the value at the estimate (the difference is the
draws' Jensen gap).

<!-- pharmpy:start -->
Revision `01ba1c810b96`. pharmpy-core 2.2.0, 200 subjects, 500 draws, fit converged: True.

Coefficients (`each`: the covariate alone; `all`: mutually adjusted) and unexplained variability (SD):

| quantity | MANTRA | Pharmpy | difference |
|---|---:|---:|---:|
| coefficient each CL~WT | 0.0136952 | 0.0136952 | 0 |
| coefficient each CL~AGE | -0.0114213 | -0.0114213 | 0 |
| coefficient each V~WT | 0.00970669 | 0.00970669 | 0 |
| coefficient each V~AGE | 0.00109166 | 0.00109166 | -2.2e-19 |
| coefficient all CL~WT | 0.0168372 | 0.0168372 | 0 |
| coefficient all CL~AGE | -0.0170379 | -0.0170379 | 3.5e-18 |
| coefficient all V~WT | 0.0101284 | 0.0101284 | 1.7e-18 |
| coefficient all V~AGE | -0.00228702 | -0.00228702 | 0 |
| unexplained sd CL given none | 0.297129 | 0.297129 | 0 |
| unexplained sd CL given WT | 0.23896 | 0.23896 | 0 |
| unexplained sd CL given AGE | 0.276217 | 0.276217 | 0 |
| unexplained sd CL given all | 0.179057 | 0.179057 | 2.8e-17 |
| unexplained sd V given none | 0.251718 | 0.251718 | 0 |
| unexplained sd V given WT | 0.218395 | 0.218395 | 0 |
| unexplained sd V given AGE | 0.2515 | 0.2515 | 0 |
| unexplained sd V given all | 0.21736 | 0.21736 | 0 |

Covariate effects (ratio to the data mean's parameter):

| parameter ratio at | Pharmpy draw mean | same draws, formula | at the estimate |
|---|---:|---:|---:|
| CL at WT 5th (55.01) | 0.761909 | 0.761909 | 0.760193 |
| CL at WT 95th (96.81) | 1.34549 | 1.34549 | 1.3477 |
| CL at AGE 5th (27.81) | 1.17186 | 1.17186 | 1.17489 |
| CL at AGE 95th (59.3) | 0.823556 | 0.823556 | 0.819935 |
| V at WT 5th (55.01) | 0.824436 | 0.824436 | 0.823386 |
| V at WT 95th (96.81) | 1.23473 | 1.23473 | 1.23553 |
| V at AGE 5th (27.81) | 0.985412 | 0.985412 | 0.984713 |
| V at AGE 95th (59.3) | 1.01946 | 1.01946 | 1.01916 |
<!-- pharmpy:end -->
