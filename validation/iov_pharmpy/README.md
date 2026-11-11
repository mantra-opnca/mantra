# Bidirectional Translation Between PharmPy IOV and MANTRA Occasion-Level Random Effects (Issue #172)

This study documents the mathematical correspondence, model/data boundary contract, translation
certificate classifications, and cross-runtime numerical verification for bidirectional translation
between PharmPy's inter-occasion variability (`model.random_variables.iov` and `Piecewise`
selector statements) and MANTRA's `RandomEffectLevel::Occasion(OccasionRule)` blocks in
`mantra.model-package/v1alpha5`.

- **Adapter implementation:** [`adapters/pharmpy/src/mantra_pharmpy/iov.py`](../../adapters/pharmpy/src/mantra_pharmpy/iov.py), [`to_pharmpy.py`](../../adapters/pharmpy/src/mantra_pharmpy/to_pharmpy.py), [`from_pharmpy.py`](../../adapters/pharmpy/src/mantra_pharmpy/from_pharmpy.py), [`fingerprint.py`](../../adapters/pharmpy/src/mantra_pharmpy/fingerprint.py)
- **Verification script:** [`validation/scripts/verify_iov_pharmpy_commutability.py`](../scripts/verify_iov_pharmpy_commutability.py)
- **Machine-readable report:** [`validation/iov_pharmpy/iov_pharmpy_commutability_report.json`](iov_pharmpy_commutability_report.json)

---

## 1. RQ1 — Semantic Correspondence and Unvisited-Category Invariance

### 1.1 Structural Mapping

In PharmPy (`pharmpy.modeling.add_iov`), inter-occasion variability over an occasion column
$\text{OCC}$ with $K \ge 2$ declared categories $(c_1, \dots, c_K)$ is represented by:

1. **$K$ occasion slices in `model.random_variables.iov`:** For each independent IOV subgroup $g$
   of arity $r_g$ ($\sum_g r_g = r$), $K$ distributions
   $\boldsymbol{\eta}_{\text{IOV}, g, 1}, \dots, \boldsymbol{\eta}_{\text{IOV}, g, K} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, \Pi_g)$
   with `level='iov'` sharing the **exact same** symbolic variance/covariance parameter names across
   all $k \in \{1, \dots, K\}$ (the `SAME` constraint).
2. **`Piecewise` selector assignments in `statements.before_odes`:** For each occasion-level coordinate
   $j \in \{1, \dots, r\}$,
   $$\text{IOV}_j = \begin{cases} \eta_{\text{IOV}, j, 1} & \text{if } \text{OCC} = c_1, \\ \vdots & \\ \eta_{\text{IOV}, j, K} & \text{if } \text{OCC} = c_K, \end{cases}$$
   folded into individual-parameter expressions (either through `ETAI_j = ETA_j + IOV_j` or direct
   occurrence of `IOV_j`).

In MANTRA (`mantra.model-package/v1alpha5`), this corresponds to a single occasion-level
`RandomEffectBlock`:
- `effects`: $[\kappa_1, \dots, \kappa_r]$ with $r \times r$ covariance matrix $\Pi$ (or Cholesky
  factor `covariance_cholesky`).
- When PharmPy declares multiple disjoint IOV distribution subgroups (`distribution="disjoint"`,
  `"explicit"`, or `"same-as-iiv"` on a block-diagonal subject block), `from_pharmpy` merges them
  into the single occasion-level block (`structure` is subject-level only in `mantra-model`, issue
  #34) with `0.0` at cross-group entries and emits companion `mantra.held-parameter-request/v1alpha1`
  `covariance_cell` holds (`issue #325`) fixing those cross-group covariances at zero.
- `level`:
  ```json
  {
    "occasion": {
      "trigger": { "kind": "series_change", "series": "<occ_col_lower>" },
      "sharing": {
        "mode": "pooled_by_key",
        "key": { "source": "series_value", "series": "<occ_col_lower>" }
      },
      "before_first_boundary": "reject"
    }
  }
  ```

### 1.2 Proof of Exact `LaplaceContinuous` Invariance for Unvisited Categories

PharmPy declares $K$ random-variable slices globally across the dataset's category list
$(c_1, \dots, c_K)$, whereas MANTRA's `build_subject_schedule` instantiates $K_i \le K$ occasion
groups for subject $i$ corresponding only to the categories actually visited by subject $i$.

For any category $c_k$ not visited by subject $i$:
1. No observation or state transition of subject $i$ depends on $\boldsymbol{\kappa}_{i, k}$, so the
   conditional log-likelihood derivatives with respect to $\boldsymbol{\kappa}_{i, k}$ vanish
   identically.
2. In the exact Gaussian prior marginalization,
   $$\int_{\mathbb{R}^r} (2\pi)^{-r/2} |\Pi|^{-1/2} \exp\!\left(-\tfrac{1}{2} \boldsymbol{\kappa}_{i,k}^\top \Pi^{-1} \boldsymbol{\kappa}_{i,k}\right) \mathrm{d}\boldsymbol{\kappa}_{i,k} = 1.$$
3. In the whitened `LaplaceContinuous` objective (`issue #280`, where $\boldsymbol{\kappa}_{i,k} = L_\Pi \mathbf{w}_{i,k}$),
   the conditional mode is $\hat{\mathbf{w}}_{i,k} = \mathbf{0}$ (prior NLL contribution
   $\tfrac{1}{2}\|\hat{\mathbf{w}}_{i,k}\|^2 = 0$), and the whitened conditional Hessian block on
   the unvisited slice is $\mathbf{I}_r$ ($\tfrac{1}{2}\ln\det \mathbf{I}_r = 0$), with zero
   derivatives with respect to $(\boldsymbol{\theta}, \Omega, \Pi)$.

Hence the $K$-slice PharmPy formulation and MANTRA's $K_i$-active-group formulation have **identical**
`LaplaceContinuous` objective values, gradients, and conditional modes. In
[`iov_pharmpy_commutability_report.json`](iov_pharmpy_commutability_report.json) (`subject-3` visits
only period `"1"`):
- `LaplaceContinuous` objective with 3 declared levels `["1", "2", "3"]`: `6.735411537417083`
- `LaplaceContinuous` objective with 5 declared levels `["1", "2", "3", "4", "5"]`: `6.735411537417083`
- Absolute objective difference: `0.0`
- Max per-subject conditional mode and Laplace NLL difference: `0.0`

### 1.3 `pharmpy.modeling.add_iov` and `remove_iov` Verification

| `pm.add_iov` mode | Reconstructed IOV effects | Companion `held_parameter_request` `covariance_cell` holds | `LaplaceContinuous` objective (`mantra evaluate-population`) |
| --- | --- | --- | ---: |
| `disjoint` (`ETA_CL`, `ETA_V`) | `["KAPPA_CL", "KAPPA_V"]` | `[["KAPPA_CL", "KAPPA_V"]]` | `5.405204646771626` |
| `joint` (`ETA_CL`, `ETA_V`) | `["KAPPA_CL", "KAPPA_V"]` | `null` | `5.395083252955840` |
| `explicit` (`[["ETA_CL", "ETA_V"], ["ETA_KA"]]`) | `["KAPPA_CL", "KAPPA_V", "KAPPA_KA"]` | `[["KAPPA_CL", "KAPPA_KA"], ["KAPPA_V", "KAPPA_KA"]]` | `5.212832311892200` |
| `same-as-iiv` | `["KAPPA_CL", "KAPPA_V", "KAPPA_KA"]` | `null` | `5.212832311892200` |

Applying `pm.remove_iov` strips the zeroed `Piecewise((0, Eq(OCC, c_k)), ...)` helper statements and
restores the exact canonical SHA-256 hash of the original IIV-only MANTRA model package.

---

## 2. RQ2 — Model/Data Boundary and `occasion_binding` Certificate Contract

Per `AGENTS.md`, `ScientificModel` remains completely free of dataset-bound category lists. Both
`from_pharmpy` and `to_pharmpy` emit a machine-readable `occasion_binding` section in the
translation certificate containing the ready-to-use `mantra.data-binding/v1alpha2` `series_columns`
entry and `mantra.events/v1alpha5` `series` declaration:

```json
{
  "column": "PERIOD",
  "series_id": "period",
  "categories": ["1", "2", "3"],
  "rule": {
    "trigger": { "kind": "series_change", "series": "period" },
    "sharing": {
      "mode": "pooled_by_key",
      "key": { "source": "series_value", "series": "period" }
    },
    "before_first_boundary": "reject"
  },
  "data_binding_series_column": {
    "column": "PERIOD",
    "declaration": {
      "id": "period",
      "value": { "type": "categorical", "levels": ["1", "2", "3"] },
      "missingness": { "policy": "forbidden" }
    }
  },
  "events_series_declaration": {
    "id": "period",
    "value": { "type": "categorical", "levels": ["1", "2", "3"] },
    "missingness": { "policy": "forbidden" }
  }
}
```

---

## 3. RQ3 & RQ4 — Reverse Translation (`to_pharmpy`), Lossy Opt-In, and Certificate Classes

| Direction & Construct | Condition | Certificate Class | Behavior |
| --- | --- | --- | --- |
| `from_pharmpy`: `random_variables.iov` + `Piecewise` | $K \ge 2$ slices with `SAME` covariance across slices | `exact` (`equivalent_rewrite` when merging disjoint groups into `covariance_cell` holds) | Reconstructs `RandomEffectLevel::Occasion(OccasionRule)` (`series_change`, `pooled_by_key`, `before_first_boundary: "reject"`) + `occasion_binding` |
| `from_pharmpy`: `random_variables.iov` | Non-`SAME` variances across slices, $K < 2$, or mismatched `Piecewise` selectors | `unsupported` | Refused with `ValueError` |
| `to_pharmpy`: `series_change` + `pooled_by_key` (`before_first_boundary: "reject"`) | Category levels supplied via `events`, `data_binding`, `occasion_levels`, or `extensions` | `exact` | Emits $K$ `level='iov'` slices + `Piecewise` selector statements + `occasion_binding` |
| `to_pharmpy`: `series_change` + `independent` (`before_first_boundary: "reject"`) | Paired with `events` where no subject revisits an earlier series value | `equivalent_rewrite` | Verified non-revisiting on `events`; exported as value-keyed PharmPy IOV |
| `to_pharmpy`: non-column occasion rules (`dose`, `every_nth`, `administration_change`, `tag_change`, `series_occurrence`, `before_first_boundary != "reject"`, `missing_value == "as_level"`, or revisited `independent` series) | Default (`allow_lossy_iov=False`) | `unsupported` | Refused with `ValueError` |
| `to_pharmpy`: non-column occasion rules or revisited `independent` series | Caller opts in (`allow_lossy_iov=True` / `--allow-lossy-iov`) with `events` | `lossy` (`lossy_approved: true`) | Resolves each subject's `SubjectOccasionSchedule`, synthesizes `OCC = 1..K_max` and `lowered_events` in `occasion_binding.synthesized_occ` |
| `to_pharmpy`: `Period`-level or `Group`-level blocks (issue #81) | Always | `unsupported` | Refused with `ValueError` |

### 3.1 Lossy Synthesized-`OCC` Lowering Invariance (`allow_lossy_iov=True`)

When the caller explicitly opts in with `allow_lossy_iov=True` and supplies `events`, the adapter
resolves each subject's occasion schedule and lowers the event stream to synthesized ordinal
categories `OCC = "1", ..., str(K_max)`. Evaluating the original model on the original events versus
the round-tripped lowered model on `synthesized_occ.lowered_events` in `mantra evaluate-population`
produces bitwise-identical `LaplaceContinuous` objectives and conditional modes:

| Original `OccasionRule` Variant | Default Refused (`allow_lossy_iov=False`) | $K_{\max}$ | Subject Group Counts `(s1, s2, s3)` | Original `LaplaceContinuous` Objective | Lowered `LaplaceContinuous` Objective | Objective Abs Diff | Max Mode & NLL Abs Diff |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `dose_tag_change_pooled` (`formulation`) | Yes | 2 | `(2, 2, 1)` | `6.839072421274663` | `6.839072421274663` | `0.0` | `0.0` |
| `every_dose_independent` | Yes | 3 | `(3, 3, 2)` | `6.735411537417083` | `6.735411537417083` | `0.0` | `0.0` |
| `every_2nd_dose_join_first` | Yes | 2 | `(2, 2, 1)` | `6.516451821230848` | `6.516451821230848` | `0.0` | `0.0` |
| `series_occurrence_independent` | Yes | 3 | `(3, 3, 2)` | `6.735411537417083` | `6.735411537417083` | `0.0` | `0.0` |
| `series_change` + `independent` on revisited series (`1 -> 2 -> 1`) | Yes | 3 | `(3, 3, 1)` | `6.735411537417083` | `6.735411537417083` | `0.0` | `0.0` |

---

## 4. RQ5 — Multi-Dose / Multi-Occasion Cross-Runtime Prediction Equivalence

Across 3 dosing occasions ($t \in \{0, 168, 336\}\,\text{h}$, $100\,\text{mg}$ extravascular bolus)
and 8 observation times ($t \in \{1, 6, 168, 169, 174, 336, 337, 342\}\,\text{h}$) with distinct
occasion effects $(\kappa_{\text{CL},1}, \kappa_{\text{CL},2}, \kappa_{\text{CL},3}) = (0.20, -0.25, 0.10)$
and subject random effects $(\eta_{\text{CL}}, \eta_V, \eta_{K_a}) = (0.15, -0.10, 0.05)$:

- **Population predictions ($\boldsymbol{\eta} = \mathbf{0}, \boldsymbol{\kappa} = \mathbf{0}$):**
  `max_abs_diff = 5.55e-15` (`passed = true`)
- **Individual multi-occasion predictions:**
  `max_abs_diff = 7.55e-15` (`passed = true`, SHA-256 fingerprint
  `a21f6fb13bf0f1a0ea21778caca0e4a3bcd5dee5dd6e4b8c5dcc6f932f90f3e3`)

---

## 5. Reproduction

```bash
uv run --project adapters/pharmpy python validation/scripts/verify_iov_pharmpy_commutability.py
just check-pharmpy
```
