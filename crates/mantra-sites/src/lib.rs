//! Running a job at another site through the job manager it already has (issue #189, Stage 4;
//! `docs/remote-execution.md`).
//!
//! An execution profile (`mantra.execution-profile/v1alpha1`) says how to reach a site (a
//! transport: commands run here, or through an argument vector such as `ssh` that runs one shell
//! command there), where jobs are staged, which `mantra` runs them and how the site's manager
//! is driven (command templates and a status table, or no manager at all), with optional Lua
//! hooks for what a template cannot say, or the whole profile written in Lua (`lua_profile`),
//! which may also give each job its queue, resources and script lines. Nothing scientific is here: a remote job is the job
//! contract's directory, staged at the site and run there by `mantra supervise-job`, and every
//! record the supervisor writes is mirrored back. No secret is ever a field of a profile;
//! authentication is the transport's own.
//!
//! This crate is reached from the CLI only, never from a numerical crate (a test holds it).

pub mod hooks;
pub mod lifecycle;
pub mod lua_profile;
pub mod profile;
pub mod template;
pub mod transport;

pub use hooks::{HookError, Hooks, JobFacts, HOOKS_API_VERSION, LUA_PROFILE_API_VERSION};
pub use lifecycle::{
    cancel, check, reconcile, retrieve, submit, sync, Check, CheckOutcome, Retrieved, SiteCheck,
    SyncReport, SITE_CHECK_SCHEMA,
};
pub use profile::{
    BatchManager, ExecutionProfile, HooksRef, Manager, ResubmitPolicy, SiteSetup, Transport,
    EXECUTION_PROFILE_SCHEMA,
};
pub use transport::{Site, SiteError};

/// The adapter's name and version, recorded on every remote job.
pub fn adapter() -> String {
    format!("mantra-sites/{}", env!("CARGO_PKG_VERSION"))
}
