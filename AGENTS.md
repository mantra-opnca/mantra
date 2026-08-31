# MANTRA scientific constraints

- Never call a quantity simply "the FIM" when its expectation, chart, random-effect
  treatment, or approximation is not declared.
- Missing, censored, excluded, dose, and observed records are distinct states.
- Ambiguous simultaneous events are errors; no source record is silently dropped.
- The production and reference paths may share types, but not scientific algorithms.
- Model, data binding, analysis request, and runtime policy remain separate artifacts.
- Lossy model translation is rejected unless a caller explicitly opts in.
- Estimator failures and failed simulation replicates remain in denominators and reports.
- Do not claim NONMEM/FOCEI compatibility; the initial objective is `LaplaceContinuous`.

