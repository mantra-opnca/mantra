//! Model exchange (issue #329, slice 3): reading the SBML Level 3 Core subset (and Level 2
//! Version 4 by declared version) into a `mantra.model-package/v1alpha5` package with a translation
//! certificate, and writing a package's `generic_ode` component back as SBML Level 3 Version 2
//! Core (`docs/exchange.md`). Every construct read is mapped exactly or by a named
//! equivalent rewrite; a construct the subset does not hold is refused by name, and anything lost
//! (annotations, units UCUM cannot express) is a lossy entry the caller must accept.

pub mod mathml;
pub mod sbml;
pub mod sbml_export;

pub use sbml::{import_sbml, SbmlImport, SbmlImportRequest};
pub use sbml_export::{export_sbml, SbmlExport, SbmlExportRequest};
