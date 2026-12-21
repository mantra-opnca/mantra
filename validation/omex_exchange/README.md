# OMEX exchange (issue #329, slice 3)

`mantra exchange omex-export` (`docs/exchange.md`, crate `mantra-exchange`) writes a QSP
protocol's simulations as a COMBINE archive: the model as SBML Level 3 Version 2, a SED-ML Level 1
Version 5 document of the tasks SED-ML can state, MANTRA's model and protocol, and
`mantra/provenance.json` (the digests, the solver stated with its KiSAO term, each report's rows,
and every experiment not written with its reason). `crates/mantra-exchange/tests/omex_export.rs`
holds the archive's members and digests, the tasks, the KiSAO terms and the refusals on every
commit. A reader that opens the file is not evidence that it means the same simulation; this
layer holds that check.

`just on-demand omex-exchange` (`validation/scripts/omex_exchange.py`, class `record`) exports
each case and simulates it with MANTRA (`mantra qsp simulate`), both under the same declared
solver tolerances. An independent reader, `reader.py`, reads the archive in its own virtual
environment (`requirements.txt`: libcombine, libsedml, libsbml and libroadrunner, pinned) and
shares no code with MANTRA: libcombine finds the master file, libsedml reads the SED-ML, libsbml
applies each model change to the SBML as its XPath target states, and roadrunner solves each
task (a time course by CVODE in its BDF mode at the tolerances the archive states, a steady state
by its steady-state solver with conserved-moiety analysis on). Stated before the run: every
archive opens with its SED-ML as master and no libsedml error, the reader refuses nothing, and
every declared output time and every state of a steady state agrees with MANTRA's own value
(its prediction, or its equilibrium certificate's root) within a relative deviation of 1e-6,
floored at 1e-12 absolute.

The cases: the ligand-receptor example (`examples/models/qsp-ligand-receptor-signal`), whose
dosed re-challenge is not written; the binding fixture (`fixtures/reactions/binding.model.json`),
one experiment from its declared state and one at a Newton equilibrium; and Fujita_SciSignal2010
imported through PEtab (converted from the collection's v1 files by `petab_test_suite.py`, fetched
at `qsp_fujita.py`'s pinned digests, none committed).

In development, tellurium 2.2.13.1's own SED-ML runner gave the ligand example's low- and
high-ligand experiments the same trajectories: it sets a changed parameter on the loaded model
rather than on the document, so an initial assignment that reads the parameter keeps its first
value. SED-ML's change acts on the document, which is what `reader.py` does; tellurium is not
used.

What the run is not: a check of every SED-ML reader, of repeated tasks (none is written), or of a
fit's estimates (`--fit` writes them as the package's values and is checked by the tests).

## Result

<!-- generated:omex-exchange:begin -->
Recorded at `de174fbf9b`, MANTRA's solves under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-14`; the reader on libroadrunner 2.12.0, libsedml 2.0.34, libsbml 5.22.0 and libcombine 0.2.20.

| case | experiment | task | grid steps | largest relative deviation | within 1e-6 |
|---|---|---|---:|---:|---|
| ligand-receptor example | low | time course | 191 | 1.7e-09 | yes |
| ligand-receptor example | high | time course | 191 | 1.6e-09 | yes |
| ligand-receptor example | high_inhibited | time course | 191 | 1.5e-09 | yes |
| ligand-receptor example | mid | time course | 191 | 1.6e-09 | yes |
| binding fixture | approach | time course | 47 | 1.3e-09 | yes |
| binding fixture | settled | steady state (newton) |  | 3.4e-16 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_00_1 | time course | 60 | 8.5e-09 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_00_3 | time course | 60 | 7.9e-09 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_01_0 | time course | 60 | 6.4e-09 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_03_0 | time course | 60 | 1.1e-08 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_10_0 | time course | 60 | 1.6e-08 | yes |
| Fujita_SciSignal2010 through PEtab | condition_step_30_0 | time course | 60 | 2.2e-08 | yes |

Every archive opened with the SED-ML as its master file; libsedml logged no error, and the reader refused nothing.
 241 values were compared.

Not written, each named in the archive's provenance:

| case | experiment | reason |
|---|---|---|
| ligand-receptor example | rechallenge | a dose at 24: SED-ML Level 1 Version 5 states no dose, and a state change needs a repeated task this export does not write, so the experiment is not written |
| binding fixture | settled | its time course from the equilibrium is not written: chaining a steady state into a time course needs a repeated task this export does not write |
<!-- generated:omex-exchange:end -->
