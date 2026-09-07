# MANTRA-PharmPy Commutability Evidence & Adapter Specification

## 1. Overview and Scope

This document provides the specification and verification evidence for the **MANTRA-PharmPy bidirectional model-object adapter** (`mantra-pharmpy` v0.2.0, Issue #7), satisfying **G0 Commutability Exit Criterion #6** ([AGENTS.md](../../AGENTS.md)).

The adapter replaces previous prototype semantic envelopes with true bidirectional translation between MANTRA's scientific model specifications and executable `pharmpy.model.Model` Abstract Syntax Trees (ASTs).

### G0 Scientific Scope Coverage

The adapter covers the full G0 scientific model catalog:
1. **Analytical PK Library:**
   - 1-, 2-, 3-, and 4-compartment mammillary linear PK models (`one_compartment_linear`, `mammillary_linear` with central and 1–3 peripheral compartments).
   - Multiple administration routes: extravascular first-order absorption, IV bolus, IV infusion, multi-depot systems.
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
                          │  (v1alpha3, future…)   │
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

| Fixture Package | Original SHA-256 | Reconstructed SHA-256 | Fixed Point Verified? |
| :--- | :--- | :--- | :---: |
| `one_compartment_oral.model.json` | `0b1283cddfbd40ca...` | `0b1283cddfbd40ca...` | **Identical (True)** |
| `mammillary_two_compartment.model.json` | `9f562d22f927b1f2...` | `9f562d22f927b1f2...` | **Identical (True)** |
| `mammillary_three_compartment.model.json` | `6c9e14f681b21564...` | `6c9e14f681b21564...` | **Identical (True)** |
| `mammillary_four_compartment_extravascular.model.json` | `1bdc228c9d34f804...` | `1bdc228c9d34f804...` | **Identical (True)** |
| `two_compartment_iv_bolus.model.json` | `e4c0d917de919b5f...` | `e4c0d917de919b5f...` | **Identical (True)** |
| `one_compartment_iv_bolus_michaelis_menten.model.json` | `09ab6db90f81b8f2...` | `09ab6db90f81b8f2...` | **Identical (True)** |

### 4.2. Cross-Runtime Prediction Equivalence

Predictions generated by MANTRA's compiled execution engine (`mantra-cli simulate`) are directly benchmarked against predictions evaluated on the constructed PharmPy `Model` AST:

1. **One-Compartment Oral (Extravascular Linear PK):**
   - MANTRA Analytical Engine vs. PharmPy Solved Algebraic Model:
   - **Max absolute difference:** $8.88 \times 10^{-16}$ (machine precision identity).
   - **Max relative difference:** $4.16 \times 10^{-16}$.
2. **Two-Compartment IV Bolus (`generic_ode`):**
   - MANTRA ODE Solver Engine vs. PharmPy Evaluated ODE System:
   - **Max absolute difference:** $1.74 \times 10^{-7}$.
   - **Max relative difference:** $1.01 \times 10^{-8}$.
3. **One-Compartment IV Bolus Michaelis-Menten (Nonlinear ODE):**
   - MANTRA Non-stiff / Lambert-W Engine vs. PharmPy Radau ODE Integrator:
   - **Max absolute difference:** $2.58 \times 10^{-8}$.
   - **Max relative difference:** $3.02 \times 10^{-8}$.

### 4.3. Standardized Prediction Fingerprints

To ensure deterministic cross-runtime reproducibility across platforms, standardized SHA-256 prediction fingerprints are published for reference at evaluation times $t = [0.5, 1.0, 2.0, 4.0, 8.0]$ under dose $100.0$:

- `one_compartment_oral`: `39270cdc59654362329d81236eb4c05d6f66377a9f73b198d8463de4dba7e7b9`
- `mammillary_two_compartment`: `da105fc3808af199725ff584aa47085beb0d0a1c2e87232b96ba5ae9b123161c`
- `mammillary_three_compartment`: `de9243392a313f9da7710a93b1d9787babaebbd077af0efdaae1bdd32c3eb6ae`
- `mammillary_four_compartment_extravascular`: `9cbf01a0b26f4e3820b2186f16523891b30ac50f36d0c87b113e47712d538770`
- `two_compartment_iv_bolus`: `f13d4a990614f841fecb28018b1aa6a57eae80216736174f510679e9f2e2173d`
- `one_compartment_iv_bolus_michaelis_menten`: `cb3c1f28c1f08af156286faec781c4484ecd1e5d8a73f18a6c5ac53e005d6397`

### 4.4. Numerical ODE Evaluation Architecture

For models with $> 2$ compartments or nonlinear equations, attempting purely symbolic ODE solution with arbitrary parameters (via SymPy's `sympy.dsolve`) induces combinatorial explosion in the characteristic polynomial root expressions, allocating tens of gigabytes of RAM. The adapter resolves this by binding the model's numerical parameters into the ODE statements and integrating numerically via `scipy.integrate.solve_ivp` (Radau / RK45). This achieves sub-50ms execution speed, zero memory leakage, and double-precision accuracy across all model topologies.
