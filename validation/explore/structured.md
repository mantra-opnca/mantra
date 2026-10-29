# Surface exploration on an occasion-level model (issue #65)

`mantra explore` evaluates a model with an occasion/period, group or group+occasion level through that structure's own
Laplace objective (`OccasionMetricField`, `GroupMetricField`, ...), not the subject-level evaluator. Data: 40 subjects x 3 occasions, generated here with numpy from an independent IV-bolus closed form (CL = 5.6, V = 44.0, omega_V^2 = 0.03, pi_CL = 0.035, sigma = 0.25); the model declares CL = 4.3, so the minimum is away from the anchor. Regenerate with `python3 validation/scripts/explore_structured.py .` (release binary).

![held slice and profile](assets/structured_profile.png)

| route | CL at minimum | objective at minimum |
|---|---|---|
| held slice (grid) | 5.521 | 61.552 |
| profile (grid) | 5.521 | 59.294 |
| `mantra fit` (occasion fitter) | 5.541 | 59.280 |
| generating value | 5.600 | |

95% Wilks set from the profile (1 df, threshold 1.921): 7 of 81 grid points; interpolated crossings give CL in [5.317, 5.770] (generating 5.6).

| check | result |
|---|---|
| held slice minimum within 12% of generating CL | pass |
| profile never above held slice (1e-6) | pass |
| profile gains over held slice somewhere (> 1 nat) | pass |
| profile minimum within 12% of generating CL | pass |
| 95% Wilks set (interpolated crossings) brackets the generating CL | pass |
| fitted CL within 5% of the profile minimum | pass |
| no failed points | pass |

Limits. The chart gradient (`gradient_activity`) and the observed-Hessian metric exist only for the subject-level structure, so a structured plan rejects them by name; the spectral functionals use the structure's expected block product. A multi-tier group chain combined with an occasion block is an explicit error. The objective is one fixed dataset's Laplace objective: a recovery location, not a coverage study.
