//! Model exchange (issue #329, slice 3): reading the SBML Level 3 Core subset (and Level 2
//! Version 4 by declared version) into a `mantra.model-package/v1alpha5` package with a translation
//! certificate, and writing a package's `generic_ode` component back as SBML Level 3 Version 2
//! Core (`docs/exchange.md`). Every construct read is mapped exactly or by a named
//! equivalent rewrite; a construct the subset does not hold is refused by name, and anything lost
//! (annotations, units UCUM cannot express) is a lossy entry the caller must accept. A PEtab v2
//! problem is read into a QSP calibration's inputs (`petab.rs`), and a QSP protocol's simulations
//! are written as a COMBINE archive with SED-ML Level 1 Version 5 (`omex.rs`).

pub mod mathml;
pub mod omex;
pub mod petab;
pub mod petab_math;
pub mod sbml;
mod sbml_events;
pub mod sbml_export;

pub use omex::{export_omex, OmexExport, OmexExportRequest, OmexProvenance};
pub use petab::{import_petab, PetabImport, PetabImportRequest};
pub use sbml::{import_sbml, SbmlImport, SbmlImportRequest};
pub use sbml_export::{export_sbml, SbmlExport, SbmlExportRequest};
