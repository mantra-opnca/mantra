# MANTRA-PharmPy Commutability Evidence & Adapter Specification

## 1. Overview and Scope

This document provides the specification and verification evidence for the **MANTRA-PharmPy bidirectional model-object adapter** (`mantra-pharmpy` v0.3.0, Issue #7), satisfying **G0 Commutability Exit Criterion #6** ([AGENTS.md](../../AGENTS.md)).

The adapter replaces previous prototype semantic envelopes with true bidirectional translation between MANTRA's scientific model specifications and executable `pharmpy.model.Model` Abstract Syntax Trees (ASTs).

### G0 Scientific Scope Coverage

The adapter covers the full G0 scientific model catalog:
1. **Analytical PK Library:**
   - 1-, 2-, 3-, and 4-compartment mammillary linear PK models (`one_compartment_linear`, `mammillary_linear` with central and 1–3 peripheral compartments).
   - Administration routes: extravascular first-order absorption, IV bolus and IV infusion. A route set, an absorption submodel and a depot release are refused by name (the adapter's `docs/support-matrix.md`).
   - Nonstandard and nonlinear elimination: Michaelis-Menten elimination (`one_compartment_michaelis_menten`) and zero-order elimination (`one_compartment_zero_order_elimination`).
2. **Generic ODE Systems:**
   - Arbitrary ODE components (`generic_ode` with mass-action flows and coupled nonlinear differential equations) mapped to PharmPy's compartmental systems and ODE equations.
3. **Residual Error Registry:**
   - Additive normal, proportional normal, combined additive/proportional normal, and lognormal observation likelihood models.
4. **IIV Covariance Structures:**
   - Diagonal and dense inter-individual variability ($\Omega$) covariance matrices mapped losslessly to PharmPy's `JointNormalDistribution`.

---

## 2. Architecture and Transient Schema Decoupling

The adapter is engineered to decouple internal model semantics from external JSON serialization formats:

```
                          ┌────────────────────────┐
                          │  Wire Schema (JSON)    │
                          │  (v1alpha5)            │
                          └───────────┬────────────┘
                                      │ load_mantra_ir()
                                      ▼
                          ┌────────────────────────┐
                          │     MantraModelIR      │
                          │  Intermediate Domain   │
                          └─────┬────────────▲─────┘
             to_pharmpy()       │            │  from_pharmpy()
                                ▼            │
                          ┌────────────────────────┐
                          │   pharmpy.model.Model  │
                          │   (Parameters, RVs,    │
                          │    Statements, ODEs)   │
                          └────────────────────────┘
```

1. **Intermediate Domain (`MantraModelIR`):** Dataclasses representing parameters, random-effect blocks, individual parameter expressions, dynamical components, endpoints, and likelihoods.
2. **AST Translation (`to_pharmpy`):**
   - Normalizes input packages into `MantraModelIR`.
   - Constructs `pharmpy.model.Parameters` with initials, bounds, fix flags, and units.
   - Builds `pharmpy.model.RandomVariables` using `JointNormalDistribution` for $\eta$ blocks and `NormalDistribution` for residual $\varepsilon$ variables.
   - Compiles individual parameter expressions and builds `CompartmentalSystem` or ODE equations.
   - Generates translation certificates (`exact`, `equivalent_rewrite`, `unsupported`) and fine-grained source maps.
3. **AST Reconstruction (`from_pharmpy`):**
   - Inspects statements, compartmental flows, parameters, and random distributions from a `pharmpy.model.Model`.
   - Reconstructs `MantraModelIR` and serializes to the requested target schema.
   - Preserves exact model lineage and capability requirements.

---

## 3. Capability Matrix

| Model Construct | Translation Class | MANTRA Representation | PharmPy Representation |
| :--- | :--- | :--- | :--- |
| **1-Compartment Linear PK** | `exact` | `component.one_compartment_linear` | `CompartmentalSystem` (CENTRAL, DEPOT) |
| **2-Compartment Mammillary** | `exact` | `component.mammillary_linear` | `CompartmentalSystem` (CENTRAL, PERIPHERAL1) |
| **3-Compartment Mammillary** | `exact` | `component.mammillary_linear` | `CompartmentalSystem` (CENTRAL, PERIPHERAL1, PERIPHERAL2) |
| **4-Compartment Mammillary** | `exact` | `component.mammillary_linear` | `CompartmentalSystem` (CENTRAL, PERIPHERAL1, PERIPHERAL2, PERIPHERAL3) |
| **Michaelis-Menten Elimination** | `exact` | `component.one_compartment_michaelis_menten` or `generic_ode` | `CompartmentalSystem` with nonlinear flow or ODE equation |
| **Zero-Order Elimination** | `exact` | `component.one_compartment_zero_order_elimination` | `CompartmentalSystem` with zero-order clearance flow |
| **Generic ODE Systems** | `exact` | `component.generic_ode` | `CompartmentalSystem` with compiled ODE equations |
| **Dense $\Omega$ Covariance** | `exact` | `random_effects[].covariance` | `JointNormalDistribution` with covariance matrix |
| **Occasion-Level $\Pi$ IOV ([issue #172](../iov_pharmpy/README.md))** | `exact` / `equivalent_rewrite` / opt-in `lossy` | `RandomEffectLevel::Occasion(OccasionRule)` + `occasion_binding` | `random_variables.iov` ($K$ `SAME` slices) + `Piecewise((eta_k, Eq(OCC, c_k)))` |
| **Additive Normal Error** | `exact` | `likelihood.additive_normal` | `Y = IPRED + EPS_ADD * SIGMA_ADD` |
| **Proportional Normal Error**| `exact` | `likelihood.proportional_normal` | `Y = IPRED + EPS_PROP * IPRED * SIGMA_PROP` |
| **Combined Normal Error** | `exact` | `likelihood.combined_normal` | `Y = IPRED + EPS_ADD * SIGMA_ADD + EPS_PROP * IPRED * SIGMA_PROP` |
| **Lognormal Error** | `exact` | `likelihood.lognormal` | `Y = IPRED * exp(EPS_LN * SIGMA_LN)` |

---

## 4. Verification Evidence & Cross-Runtime Benchmarks

Commutability is verified across the complete set of checked-in G0 model fixtures via `validation/scripts/verify_pharmpy_commutability.py`.

### 4.1. Exact Fixed-Point Semantic Hash Preservation

For each fixture, the model undergoes round-trip translation:
$$\text{MANTRA JSON} \xrightarrow{\text{to\_pharmpy}} \text{PharmPy Model AST} \xrightarrow{\text{from\_pharmpy}} \text{MANTRA JSON}$$
The canonical RFC 8785 SHA-256 semantic hash of the original scientific model is compared against the reconstructed model:

<!-- fixed-points:start -->
| Fixture Package | Original SHA-256 | Reconstructed SHA-256 | Fixed Point Verified? |
|:---|:---|:---|:---:|
| `one_compartment_oral.model.json` | `0b1283cddfbd40ca...` | `0b1283cddfbd40ca...` | **Identical (True)** |
| `mammillary_two_compartment.model.json` | `bf5d6a185a9dcf55...` | `bf5d6a185a9dcf55...` | **Identical (True)** |
| `mammillary_three_compartment.model.json` | `a91dd651a87d355c...` | `a91dd651a87d355c...` | **Identical (True)** |
| `mammillary_four_compartment_extravascular.model.json` | `bf4f54ee55f7eb8a...` | `bf4f54ee55f7eb8a...` | **Identical (True)** |
| `two_compartment_iv_bolus.model.json` | `c6a5b1d58d71c9e3...` | `c6a5b1d58d71c9e3...` | **Identical (True)** |
| `one_compartment_iv_bolus_michaelis_menten.model.json` | `8aef5daab1dbaee8...` | `8aef5daab1dbaee8...` | **Identical (True)** |
<!-- fixed-points:end -->

### 4.2. Cross-Runtime Prediction Equivalence

Predictions generated by MANTRA's compiled execution engine (`mantra-cli simulate`) are benchmarked against predictions evaluated on the constructed PharmPy `Model` AST (closed-form or numerical integration of its ODE system). The three single-dose $t = 0$ comparison fixtures cover the analytical one-compartment oral model (`one_compartment_oral.model.json`) and both `generic_ode` packages: the two-compartment one is affine in its state, so MANTRA executes it on the matrix-exponential backend, and the Michaelis-Menten one, being nonlinear, on the diffsol integrator, whose own tolerance bounds that agreement:

<!-- prediction-equivalence:start -->
1. **`one_compartment_oral.model.json`:**
   - **Max absolute difference:** $8.88 \times 10^{-16}$.
   - **Max relative difference:** $4.16 \times 10^{-16}$ (within the script's tolerance of $10^{-5}$ absolute and relative).
2. **`two_compartment_iv_bolus.model.json`:**
   - **Max absolute difference:** $4.26 \times 10^{-14}$.
   - **Max relative difference:** $1.91 \times 10^{-15}$ (within the script's tolerance of $10^{-5}$ absolute and relative).
3. **`one_compartment_iv_bolus_michaelis_menten.model.json`:**
   - **Max absolute difference:** $4.43 \times 10^{-6}$.
   - **Max relative difference:** $1.35 \times 10^{-7}$ (within the script's tolerance of $10^{-5}$ absolute and relative).

No prediction comparison is recorded for 3 fixtures (`mammillary_two_compartment.model.json`, `mammillary_three_compartment.model.json`, `mammillary_four_compartment_extravascular.model.json`): the script compares only fixtures whose events file has every bolus or extravascular dose at $t = 0$.
<!-- prediction-equivalence:end -->

### 4.3. Standardized Prediction Fingerprints

To ensure deterministic cross-runtime reproducibility across platforms, standardized SHA-256 prediction fingerprints are published for reference at evaluation times $t = [0.5, 1.0, 2.0, 4.0, 8.0]$ under dose $100.0$:

<!-- fingerprints:start -->
- `one_compartment_oral`: `39270cdc59654362329d81236eb4c05d6f66377a9f73b198d8463de4dba7e7b9`
- `mammillary_two_compartment`: `da105fc3808af199725ff584aa47085beb0d0a1c2e87232b96ba5ae9b123161c`
- `mammillary_three_compartment`: `de9243392a313f9da7710a93b1d9787babaebbd077af0efdaae1bdd32c3eb6ae`
- `mammillary_four_compartment_extravascular`: `9cbf01a0b26f4e3820b2186f16523891b30ac50f36d0c87b113e47712d538770`
- `two_compartment_iv_bolus`: `edfe8c7f82135cbbe3a7824a8c1dab3d5133fe907b27c50a99ce6226ac28af97`
- `one_compartment_iv_bolus_michaelis_menten`: `cb3c1f28c1f08af156286faec781c4484ecd1e5d8a73f18a6c5ac53e005d6397`
<!-- fingerprints:end -->

### 4.4. Numerical ODE Evaluation Architecture

For models with $> 2$ compartments or nonlinear equations, attempting purely symbolic ODE solution with arbitrary parameters (via SymPy's `sympy.dsolve`) induces combinatorial explosion in the characteristic polynomial root expressions. The adapter resolves this by binding the model's numerical parameters into the ODE statements and integrating numerically via `scipy.integrate.solve_ivp` (Radau / RK45). The accuracy this reaches is the integrator's, tabulated in 4.2; execution time and memory are not measured here.

## History

- 2026-09-05 (29fb693d): the first run compared the one-compartment oral fixture at $8.88 \times 10^{-16}$ absolute, the two-compartment IV bolus at $1.74 \times 10^{-7}$ and the Michaelis-Menten one at $2.58 \times 10^{-8}$; superseded by the tables above (the oral comparison is no longer recorded, the two-compartment one moved to the matrix-exponential backend, and the Michaelis-Menten one has agreed at about $4 \times 10^{-6}$ since e085d913); see git history at 29fb693d.
- 2026-09-14 (846e4b03): the source hashes of the three mammillary fixtures changed with the issue #101 grammar change (the old values began `9f562d22`, `6c9e14f6` and `1bdc228c`), and those of the two `generic_ode` fixtures changed in the regeneration of 2026-09-27 (8b1c5b56; the old values began `e4c0d917` and `09ab6db9`); each source hash still equals its reconstruction.
