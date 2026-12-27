# Portable Result Artifacts & Atomic Run Bundle Validation

Validation evidence for MANTRA's atomic run bundles, provenance manifests (`mantra.run-bundle/v1alpha1`), and cryptographic artifact verification (Roadmap G0 exit criterion 5 and Issue #6).

## Scientific Invariants & Principles

1. **Self-Contained Portability:**
   - As required by section 12.3 of the MANTRA scientific specification and G0 exit criterion 5, a completed execution must produce an atomic, schema-validated run bundle containing the model, dataset, runtime policy, fit configuration, parameter estimates, individual predictions, subject statuses, diagnostics, and execution environment.
   - Independent researchers can reconstruct, verify, and inspect the run without access to the originating machine, transient logs, or proprietary database infrastructure.

2. **Cryptographic Provenance and Integrity:**
   - The bundle root contains a canonical `manifest.json` adhering to the Draft 2020-12 schema [`schemas/run-bundle-manifest.schema.json`](../../schemas/run-bundle-manifest.schema.json) (`mantra.run-bundle/v1alpha1`).
   - Every file within the bundle is tracked with its relative path, exact byte length, and SHA-256 cryptographic digest.
   - The model package is cross-checked against both its file digest and its RFC 8785 canonical scientific hash (`semantic_hash`).
   - The event dataset is cross-checked against its file digest, record count, and unique subject count.
   - Any modification (even a single byte), missing file, or untracked rogue file causes `mantra verify-bundle` to immediately reject the bundle with an explicit diagnostic report.

3. **Atomic Staging & Commit Guarantee:**
   - Bundle writes occur in an isolated staging directory (`<target>.staging.<pid>.<nanos>`) adjacent to the target destination.
   - All files and the manifest are synchronized to physical disk (`fsync`) within the staging directory.
   - Only after all artifacts are verified and written is the staging directory transferred to the target path via an atomic filesystem rename (`std::fs::rename`).
   - If an error, interruption, or crash occurs at any point prior to final commit, the staging directory is automatically cleaned up and removed. The destination path is never left in a partial, inconsistent, or corrupted state.

4. **Interrupted-Write Tests:**
   - Unit tests (`mantra-interop::bundle::tests::interrupted_write_cleans_up_staging_and_leaves_no_target_dir`) simulate write failures midway through bundle creation, proving that no corrupted bundle is created and all staging directories are reclaimed.

---

## Directory Layout & File Roles

The canonical run bundle structure produced by `mantra fit ... --bundle <DIR>`:

```text
<bundle_dir>/
├── manifest.json            # Root provenance manifest with cryptographic SHA-256 inventory
├── model/
│   └── package.json         # Executable model package (mantra.model-package/v1alpha5)
├── events.json              # Canonical event dataset (mantra.events/v1alpha5)
├── runtime-policy.json      # Complete runtime policy (threads, failure capture)
├── configuration.json       # Optimizer configuration (tolerances, step sizes, iterations)
├── estimates.json           # Population parameter estimates, uncertainties, and convergence
├── subject-results.json     # Per-subject conditional modes, objective values, and evaluations
└── diagnostics.json         # Empirical Bayes estimates, shrinkage, CWRES, and NPDE (if computed)
```

Several further artifacts are **conditional**: written only when the corresponding CLI flag or run
condition applies, and tracked in `manifest.json` exactly like every always-present artifact above
(same SHA-256/byte-length verification, no special-casing). `held-request.json` (manifest artifact
name `held-request`, kind `held_parameter_request`) is written only when `mantra fit` was given
`--held-request`; `uncertainty-request.json`/`parameter-uncertainty.json` only when uncertainty was
requested (absent under `--no-uncertainty`); `failures.json` only when a subject-level failure was
captured. Absence of a conditional artifact is not itself a verification failure.

---

## Golden Run Bundle Evidence

A reference golden run bundle is preserved under [`golden_bundle/`](golden_bundle/):

<!-- golden-bundle:start -->
| File Path | Artifact Kind | Content Description |
|---|---|---|
| [`golden_bundle/manifest.json`](golden_bundle/manifest.json) | `mantra.run-bundle/v1alpha1` | Root manifest documenting bundle ID, timestamp, toolchain, environment, and SHA-256 inventory. |
| [`golden_bundle/model/package.json`](golden_bundle/model/package.json) | `model_package` | `simple-population-initial` model package (`mantra.model-package/v1alpha5`). |
| [`golden_bundle/events.json`](golden_bundle/events.json) | `canonical_events` | 72 records across 8 subjects (`mantra.events/v1alpha5`). |
| [`golden_bundle/runtime-policy.json`](golden_bundle/runtime-policy.json) | `runtime_policy` | Default execution policy (`laplace_gradient_backend: auto`, `generic_ode_solver` with `second_order: auto` and tolerances rtol 1e-08, atol 1e-10). |
| [`golden_bundle/configuration.json`](golden_bundle/configuration.json) | `fit_configuration` | FitConfig parameters (30 iterations, gradient tolerance 1e-05, ridge 1e-06). |
| [`golden_bundle/estimates.json`](golden_bundle/estimates.json) | `fit_estimates` | Parameter estimates from the `riemannian_trust_region_product_manifold` optimizer (Riemannian trust-region (Steihaug-Toint tCG) on product manifold with Fisher information metric and exact implicit-function-theorem Hessian); converged in 7 iterations. |
| [`golden_bundle/subject-results.json`](golden_bundle/subject-results.json) | `population_evaluation` | Per-subject evaluations and individual prediction contributions. |
| [`golden_bundle/diagnostics.json`](golden_bundle/diagnostics.json) | `population_diagnostics` | EBEs, eta shrinkage, epsilon shrinkage, and residual diagnostic records. |
| [`golden_bundle/uncertainty-request.json`](golden_bundle/uncertainty-request.json) | `parameter_uncertainty_request` | The declared uncertainty request the fit ran under (provider `geometry`, metric operator `full_observed_laplace_hessian`). |
| [`golden_bundle/parameter-uncertainty.json`](golden_bundle/parameter-uncertainty.json) | `parameter_uncertainty_report` | Parameter uncertainty report for that request. |
<!-- golden-bundle:end -->

`golden_bundle_c/` (issue #290) is the same data fitted from the truth values of
`simple_truth.model.json` (`--max-iterations 30`): a second converged attempt on the same data cut
under a different model revision, which reaches the same optimum (every estimate within `1e-7`
relative of `golden_bundle/`'s), so the committed project store's comparison has two commensurate
candidates beside the five-iteration one and the exploration.

`golden_bundle_b/` (issue #290) is the same fit stopped at five iterations (`--max-iterations 5`): a
second real attempt on the same data cut that did not converge, whose uncertainty report is
therefore not qualified, and whose bundle id differs. The committed project store
(`validation/project/fixtures/store`) ingests it beside the golden bundle as the candidate of its
comparison fixture; it is produced and verified by the same two lines of `just validation`.

`golden_bundle/` is an unheld run with uncertainty requested, so it carries the two uncertainty artifacts but none of the other conditional ones. For a
worked example of the `held-request.json` artifact — its manifest entry, its agreement with
`estimates.json`'s own `held` field, `mantra verify-bundle` passing, and reproducing the held fit
from the bundle's own copy — see `validation/parameter_holding/README.md`'s "Run bundle artifacts"
section.

### Drift guard

`verify-bundle` only checks a bundle against its own manifest, so it cannot notice that the committed
bundle has fallen behind the runtime policy (issue #267). The `mantra-cli` test
`committed_golden_bundle_matches_a_fresh_fit_under_the_current_policy` refits with the golden
bundle's own command and compares: `runtime-policy.json`, `configuration.json`,
`uncertainty-request.json`, the model and the events must match exactly; `estimates.json` and
`parameter-uncertainty.json` must match in shape and to a relative tolerance of 1e-6; the manifest must
match except for `bundle_id`, `created_at`, `environment` and the hashes of the tolerance-compared
files. When it fails, regenerate the bundle with the golden-bundle `mantra fit` step of `just validation`
(the justfile lines that write `--bundle validation/run-bundle/golden_bundle`) and commit the result.

---

## Verification Commands

To verify the integrity of the golden run bundle:

```sh
cargo run -p mantra-cli -- verify-bundle validation/run-bundle/golden_bundle
```

Expected output:

<!-- verify-output:start -->
```json
{
  "valid": true,
  "bundle_id": "run-20261227035321-986c",
  "verified_files": 9,
  "errors": []
}
```
<!-- verify-output:end -->

