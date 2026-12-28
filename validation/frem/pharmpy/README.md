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
Revision `6ee3a1efc25a`. pharmpy-core 2.4.0, 200 subjects, 500 draws, fit converged: True.

Coefficients (`each`: the covariate alone; `all`: mutually adjusted) and unexplained variability (SD):

| quantity | MANTRA | Pharmpy | difference |
|---|---:|---:|---:|
| coefficient each CL~WT | 0.014346 | 0.014346 | -1.7e-18 |
| coefficient each CL~AGE | -0.00874965 | -0.00874965 | 0 |
| coefficient each V~WT | 0.00918127 | 0.00918127 | -1.7e-18 |
| coefficient each V~AGE | -0.00269949 | -0.00269949 | -4.3e-19 |
| coefficient all CL~WT | 0.0170057 | 0.0170057 | -3.5e-18 |
| coefficient all CL~AGE | -0.0144223 | -0.0144223 | -1.7e-18 |
| coefficient all V~WT | 0.0103135 | 0.0103135 | -1.7e-18 |
| coefficient all V~AGE | -0.00613983 | -0.00613983 | -8.7e-19 |
| unexplained sd CL given none | 0.304695 | 0.304695 | 0 |
| unexplained sd CL given WT | 0.242118 | 0.242118 | 0 |
| unexplained sd CL given AGE | 0.29292 | 0.29292 | 0 |
| unexplained sd CL given all | 0.201688 | 0.201688 | 2.8e-17 |
| unexplained sd V given none | 0.243901 | 0.243901 | 0 |
| unexplained sd V given WT | 0.213242 | 0.213242 | 0 |
| unexplained sd V given AGE | 0.242524 | 0.242524 | 0 |
| unexplained sd V given all | 0.205476 | 0.205476 | 2.8e-17 |

Covariate effects (ratio to the data mean's parameter):

| parameter ratio at | Pharmpy draw mean | same draws, formula | at the estimate |
|---|---:|---:|---:|
| CL at WT 5th (55.01) | 0.752105 | 0.752105 | 0.750354 |
| CL at WT 95th (96.81) | 1.36462 | 1.36462 | 1.36695 |
| CL at AGE 5th (27.81) | 1.12868 | 1.12868 | 1.13142 |
| CL at AGE 95th (59.3) | 0.862613 | 0.862613 | 0.858912 |
| V at WT 5th (55.01) | 0.833211 | 0.833211 | 0.832093 |
| V at WT 95th (96.81) | 1.22055 | 1.22055 | 1.22146 |
| V at AGE 5th (27.81) | 1.0393 | 1.0393 | 1.03883 |
| V at AGE 95th (59.3) | 0.954719 | 0.954719 | 0.954161 |
<!-- pharmpy:end -->
