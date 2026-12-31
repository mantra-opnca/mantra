# Changelog

The release workflow publishes the section of the released version as the release notes.

## [0.1.0]

First public release, for evaluation. MANTRA is still under development.

- The `mantra` command: simulation, likelihood evaluation, information and identifiability
  analysis, fitting and plots from one portable model package (`mantra.model-package/v1alpha5`).
- Population objectives are named and declared; `LaplaceContinuous` is the default.
- `mantra update-check` asks whether a newer release is published, only when it is run.
- Executables for Linux, macOS and Windows on x86-64 and arm64, with `SHA256SUMS` and a signed
  manifest. They are not signed by Apple or Microsoft.
- The terminal workspace `mantra-ui` for the same platforms. Rename it to `mantra-ui` and put it
  beside `mantra` for `mantra ui` to find it.
