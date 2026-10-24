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
<!-- pharmpy:end -->
