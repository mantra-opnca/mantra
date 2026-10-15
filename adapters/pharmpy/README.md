# MANTRA PharmPy Model-Object Adapter (`mantra-pharmpy`)

`mantra-pharmpy` provides a bidirectional model-object adapter between MANTRA's scientific model specifications (`mantra.model-package/*`) and [PharmPy](https://pharmpy.github.io/)'s executable `pharmpy.model.Model` Abstract Syntax Tree (AST).

This adapter fulfills **G0 Commutability Exit Criterion #6** ([AGENTS.md](../../AGENTS.md), Issue #7), replacing placeholder semantic envelopes with honest, certified model-object translation, exact fixed-point round-tripping, and machine-precision cross-runtime prediction equivalence.

---

## Capabilities and Scope

The adapter supports the complete **G0 scientific model catalog**:

1. **Analytical PK Library:**
   - Mammillary linear PK models of any compartment count (`one_compartment_linear`, `mammillary_linear` with a central and any number of peripheral compartments; past three peripherals MANTRA executes them on the matrix-exponential backend it infers at compile time, issue #92).
   - Multiple administration routes: extravascular first-order absorption, IV bolus, IV infusion, and multi-depot absorption.
   - Nonstandard and nonlinear elimination: Michaelis-Menten elimination (`one_compartment_michaelis_menten`) and zero-order elimination (`one_compartment_zero_order_elimination`).
2. **Generic ODE Systems:**
   - Arbitrary ODE components (`generic_ode`) with mass-action flows or coupled differential equations mapped directly to PharmPy `CompartmentalSystem` / ODE statements. The declared `dosing: {mode: direct, dose_compartment}` receives the bolus dose in the exported system, so anything that integrates the exported system (including the cross-runtime fingerprint) doses the same compartment MANTRA does. `dosing.mode = transit` (and a missing `dosing`) has no `CompartmentalSystem` equivalent and is rejected with an `unsupported` certificate entry.
3. **Residual Error Models:**
   - Additive normal, proportional normal, combined additive/proportional normal, and lognormal observation likelihood models.
   - **Several endpoints on one component (issue #46).** Each endpoint becomes its own dependent variable (`Y`, `Y_2`, ...) with its own prediction (`IPRED`, `IPRED_2`, ...), epsilons and DVID; the datainfo gains a `DVID` column and the certificate carries one `endpoint.<id>.residual.<kind>` entry per endpoint. The single-endpoint export is unchanged. On import, a model with several dependent variables is **never** read as a single endpoint: the MANTRA metadata supplies the endpoint ids and prediction kinds and is verified against the PharmPy statements (one endpoint per DVID, and each `Y_k` must reference exactly its own endpoint's residual parameters), so a model without metadata, or with metadata that disagrees with its statements, is rejected with an `unsupported` certificate entry. `evaluate_pharmpy_predictions(model, ..., dvid=k)` returns the k-th endpoint's prediction; PharmPy's own evaluators read only the first dependent variable, so a multi-DV model is integrated numerically.
4. **IIV Covariance Structures:**
   - Diagonal and dense inter-individual variability ($\Omega$) covariance matrices mapped losslessly to PharmPy's `JointNormalDistribution`.
   - Inter-occasion variability is **not translated** (issue #52): PharmPy models with IOV random variables and MANTRA occasion-level random-effect blocks are both rejected with an `unsupported` certificate entry, never read as IIV. Translation research is tracked in #172.

---

## Architecture

The adapter is designed with an intermediate domain layer that decouples model semantics from transient JSON wire schemas:

```
                          ┌────────────────────────┐
                          │   MANTRA Wire JSON     │
                          │ (v1alpha4, future...)  │
                          └───────────┬────────────┘
                                      │ load_mantra_ir()
                                      ▼
                          ┌────────────────────────┐
                          │     MantraModelIR      │
                          │ (Intermediate Domain)  │
                          └─────┬────────────▲─────┘
             to_pharmpy()       │            │  from_pharmpy()
                                ▼            │
                          ┌────────────────────────┐
                          │  pharmpy.model.Model   │
                          │   (Parameters, RVs,    │
                          │    Statements, ODEs)   │
                          └────────────────────────┘
```

- **`ir.py` (`MantraModelIR`):** Dataclass representations of Parameters, RandomEffects, IndividualParameters, Components, Endpoints, and Likelihoods. Decoupled from any single schema version.
- **`expr.py`:** Lossless bidirectional translation between MANTRA's JSON expression AST and SymPy expressions.
- **`to_pharmpy.py` (`to_pharmpy`):** Translates `MantraModelIR` into real `pharmpy.model.Model` instances. Produces structured translation certificates (`exact`, `equivalent_rewrite`, `unsupported`) and component source maps.
- **`from_pharmpy.py` (`from_pharmpy`):** Reconstructs `MantraModelIR` from a `pharmpy.model.Model` AST, preserving units, capability requirements, and exact semantic hashes.
- **`fingerprint.py`:** Cross-runtime prediction evaluation and SHA-256 fingerprint generation. For ODE models, evaluates predictions numerically via `scipy.integrate.solve_ivp` (Radau / RK45) after substituting model parameters, avoiding combinatorial memory explosions from symbolic matrix solvers.
- **`adapter.py`:** High-level package export/import functions producing atomic commutability envelopes.
- **`cli.py`:** Command-line interface for model export, import, and cross-runtime fingerprint generation.

---

## Command-Line Usage

The adapter exposes a dedicated CLI via `mantra-pharmpy`:

```bash
# Export a MANTRA JSON model to a PharmPy model file or directory
uv run --project adapters/pharmpy mantra-pharmpy export-model model.json -o model.mod

# Import a PharmPy model file into a MANTRA JSON model package
uv run --project adapters/pharmpy mantra-pharmpy import-model model.mod -o model.json

# Export a self-contained commutability envelope with real model object evidence
uv run --project adapters/pharmpy mantra-pharmpy export-envelope model.json -o envelope.json

# Extract and validate MANTRA package from an envelope
uv run --project adapters/pharmpy mantra-pharmpy import-envelope envelope.json -o model.json

# Generate a cross-runtime deterministic SHA-256 prediction fingerprint
uv run --project adapters/pharmpy mantra-pharmpy fingerprint model.json --dose 100.0 --times 0.5,1.0,2.0,4.0,8.0
```

---

## Verification & Testing

Run the test suite:
```bash
just adapter-check
# or: uv run --project adapters/pharmpy pytest -v
```

Run the full cross-runtime commutability verification suite across all checked-in G0 fixtures:
```bash
just adapter-commutability
# or: uv run --project adapters/pharmpy python validation/scripts/verify_pharmpy_commutability.py
```

Commutability reports and benchmarks are published in [`validation/commutability/`](../../validation/commutability/).
