//! Where job directories live.

use std::path::{Path, PathBuf};

/// Which rule chose the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobsRootSource {
    /// `--jobs-root`.
    Explicit,
    /// `MANTRA_JOBS_ROOT`.
    Environment,
    /// `<project>/jobs`.
    Project,
    /// The user's state directory.
    UserState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedJobsRoot {
    pub path: PathBuf,
    pub source: JobsRootSource,
}

/// `--jobs-root` > `MANTRA_JOBS_ROOT` > `<project>/jobs` > the user's state directory
/// (`$XDG_STATE_HOME/mantra/jobs`, else `~/.local/state/mantra/jobs`; on macOS
/// `~/Library/Application Support/mantra/jobs`; on Windows `%LOCALAPPDATA%\mantra\jobs`). `env`
/// is looked up by name so a test can supply its own environment.
pub fn jobs_root(
    explicit: Option<&Path>,
    project: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
) -> ResolvedJobsRoot {
    if let Some(path) = explicit {
        return ResolvedJobsRoot {
            path: path.to_path_buf(),
            source: JobsRootSource::Explicit,
        };
    }
    if let Some(path) = env("MANTRA_JOBS_ROOT").filter(|p| !p.is_empty()) {
        return ResolvedJobsRoot {
            path: PathBuf::from(path),
            source: JobsRootSource::Environment,
        };
    }
    if let Some(project) = project {
        return ResolvedJobsRoot {
            path: project.join("jobs"),
            source: JobsRootSource::Project,
        };
    }
    ResolvedJobsRoot {
        path: user_state_dir(env, std::env::consts::OS)
            .join("mantra")
            .join("jobs"),
        source: JobsRootSource::UserState,
    }
}

fn user_state_dir(env: &dyn Fn(&str) -> Option<String>, os: &str) -> PathBuf {
    let var = |name: &str| env(name).filter(|p| !p.is_empty());
    if let Some(xdg) = var("XDG_STATE_HOME") {
        return PathBuf::from(xdg);
    }
    if os == "windows" {
        // Windows has no HOME: the per-user, per-machine application data directory.
        if let Some(local) = var("LOCALAPPDATA") {
            return PathBuf::from(local);
        }
        let profile = var("USERPROFILE").unwrap_or_else(|| ".".to_string());
        return PathBuf::from(profile).join("AppData").join("Local");
    }
    let home = var("HOME").unwrap_or_else(|| ".".to_string());
    if os == "macos" {
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
    } else {
        PathBuf::from(home).join(".local").join("state")
    }
}

/// The process environment, for callers outside tests.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_root_is_chosen_in_the_declared_order() {
        let env = |name: &str| match name {
            "MANTRA_JOBS_ROOT" => Some("/env/jobs".to_string()),
            "HOME" => Some("/home/u".to_string()),
            _ => None,
        };
        let explicit = jobs_root(Some(Path::new("/x")), Some(Path::new("/p")), &env);
        assert_eq!(explicit.source, JobsRootSource::Explicit);
        let from_env = jobs_root(None, Some(Path::new("/p")), &env);
        assert_eq!(from_env.path, PathBuf::from("/env/jobs"));
        let quiet = |name: &str| (name == "HOME").then(|| "/home/u".to_string());
        let project = jobs_root(None, Some(Path::new("/p")), &quiet);
        assert_eq!(project.path, PathBuf::from("/p/jobs"));
        let user = jobs_root(None, None, &quiet);
        assert_eq!(user.source, JobsRootSource::UserState);
        assert!(user.path.ends_with("mantra/jobs"));
        let xdg = |name: &str| match name {
            "XDG_STATE_HOME" => Some("/xdg".to_string()),
            _ => None,
        };
        assert_eq!(
            jobs_root(None, None, &xdg).path,
            PathBuf::from("/xdg/mantra/jobs")
        );
    }

    #[test]
    fn the_user_state_directory_follows_the_platform() {
        let env = |name: &str| match name {
            "HOME" => Some("/home/u".to_string()),
            "LOCALAPPDATA" => Some("C:/Users/u/AppData/Local".to_string()),
            "USERPROFILE" => Some("C:/Users/u".to_string()),
            _ => None,
        };
        assert_eq!(
            user_state_dir(&env, "linux"),
            PathBuf::from("/home/u/.local/state")
        );
        assert_eq!(
            user_state_dir(&env, "macos"),
            PathBuf::from("/home/u/Library/Application Support")
        );
        assert_eq!(
            user_state_dir(&env, "windows"),
            PathBuf::from("C:/Users/u/AppData/Local")
        );
        let profile_only = |name: &str| (name == "USERPROFILE").then(|| "C:/Users/u".to_string());
        assert_eq!(
            user_state_dir(&profile_only, "windows"),
            PathBuf::from("C:/Users/u").join("AppData").join("Local")
        );
    }
}
