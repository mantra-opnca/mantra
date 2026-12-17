//! A thread that serves the process, outside every run (issue #425).
//!
//! Work a run does is scheduled by this crate's regions and axes and carries their task context,
//! so a recording counts it. Some work belongs to no run: compiling a program in the background,
//! which a run uses only where it gives the run's own bits and never waits for. [`spawn_service`]
//! starts the one thread such a service runs on, named, with no task context: no recording counts
//! its work and no result may read anything it computes except through a value that holds the
//! same bits as the work it stands in for. Nothing a run's result depends on runs here.

/// Starts the service thread `name` running `body`, which ends with the process or when `body`
/// returns. A service is started once per process by its owner, never once per run.
pub fn spawn_service(name: &str, body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(body)
        .unwrap_or_else(|error| panic!("the service thread {name} starts: {error}"));
}
