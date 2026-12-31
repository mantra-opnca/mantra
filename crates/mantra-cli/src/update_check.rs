//! `mantra update-check` (issue #513): whether a newer MANTRA release is published.
//!
//! Only this command asks. No other command reaches the network or prints a notice, so no
//! machine-readable output changes. An answer that cannot be had (offline, a timeout, a rate
//! limit, no release, no `curl`) is a result like any other: it says why, and the exit status
//! is 0.
//!
//! The request is one `curl` of the public GitHub releases API, with no token and nothing about
//! the person or their work. `curl` ships with macOS, Windows 10 and later and nearly every
//! Linux, and keeps a TLS stack out of the binary and the R package.

use serde::Serialize;
use std::process::Command;

pub const UPDATE_CHECK_SCHEMA: &str = "mantra.update-check/v1alpha1";
/// Another address to ask, for tests and mirrors.
pub const UPDATE_URL_VARIABLE: &str = "MANTRA_UPDATE_URL";
const LATEST_RELEASE: &str = "https://api.github.com/repos/mantra-opnca/mantra/releases/latest";
const RELEASES_PAGE: &str = "https://github.com/mantra-opnca/mantra/releases";
const MAX_SECONDS: &str = "5";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateStatus {
    /// A release newer than this build is published.
    Newer,
    /// The newest published release is not newer than this build.
    Current,
    /// The newest release could not be read.
    Unavailable,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheck {
    pub schema_version: &'static str,
    pub status: UpdateStatus,
    pub installed: String,
    pub latest: Option<String>,
    pub release_url: String,
    /// Why the status is `unavailable`.
    pub detail: Option<String>,
}

/// A version as `MAJOR.MINOR.PATCH` with an optional pre-release, which sorts before the
/// release of the same number.
fn version_key(text: &str) -> Option<([u64; 3], bool, String)> {
    let text = text.strip_prefix('v').unwrap_or(text);
    let text = text.split('+').next()?;
    let (numbers, pre) = match text.split_once('-') {
        Some((numbers, pre)) => (numbers, Some(pre)),
        None => (text, None),
    };
    let mut parts = numbers.split('.');
    let mut key = [0; 3];
    for slot in &mut key {
        *slot = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then(|| {
        (
            key,
            pre.is_none(),
            pre.map(str::to_string).unwrap_or_default(),
        )
    })
}

fn fetch(url: &str) -> Result<String, String> {
    let output = Command::new("curl")
        // `--disable` must come first: the person's curlrc adds nothing to the request.
        .args([
            "--disable",
            "--silent",
            "--show-error",
            "--fail",
            "--location",
        ])
        .args(["--connect-timeout", "3", "--max-time", MAX_SECONDS])
        .args(["--header", "Accept: application/vnd.github+json"])
        .args(["--user-agent", "mantra-update-check"])
        .arg(url)
        .output()
        .map_err(|error| format!("`curl` could not be run: {error}"))?;
    if output.status.success() {
        return String::from_utf8(output.stdout)
            .map_err(|_| "the release service's answer is not UTF-8".to_string());
    }
    let message = String::from_utf8_lossy(&output.stderr);
    Err(match message.trim() {
        "" => format!("`curl` ended with {}", output.status),
        message => message.to_string(),
    })
}

/// The newest release's version and page, from the releases API's answer.
fn read_release(body: &str) -> Result<(String, String), String> {
    let release: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| "the release service's answer is not JSON".to_string())?;
    let tag = release["tag_name"]
        .as_str()
        .ok_or("the release service's answer names no release")?;
    let page = release["html_url"].as_str().unwrap_or(RELEASES_PAGE);
    Ok((tag.to_string(), page.to_string()))
}

/// Compares `installed` with the answer of the releases API.
fn compare(installed: &str, answer: Result<String, String>) -> UpdateCheck {
    let mut check = UpdateCheck {
        schema_version: UPDATE_CHECK_SCHEMA,
        status: UpdateStatus::Unavailable,
        installed: installed.to_string(),
        latest: None,
        release_url: RELEASES_PAGE.to_string(),
        detail: None,
    };
    let release = answer.and_then(|body| read_release(&body));
    let (tag, page) = match release {
        Ok(release) => release,
        Err(detail) => {
            check.detail = Some(detail);
            return check;
        }
    };
    check.latest = Some(tag.strip_prefix('v').unwrap_or(&tag).to_string());
    check.release_url = page;
    match (version_key(installed), version_key(&tag)) {
        (Some(here), Some(there)) => {
            check.status = if there > here {
                UpdateStatus::Newer
            } else {
                UpdateStatus::Current
            };
        }
        _ => check.detail = Some(format!("`{tag}` is not a version MANTRA can compare")),
    }
    check
}

/// Asks for the newest release once.
pub fn update_check() -> UpdateCheck {
    let url = std::env::var(UPDATE_URL_VARIABLE)
        .ok()
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| LATEST_RELEASE.to_string());
    compare(env!("CARGO_PKG_VERSION"), fetch(&url))
}

pub fn render_text(check: &UpdateCheck) -> String {
    let installed = &check.installed;
    match (check.status, &check.latest) {
        (UpdateStatus::Newer, Some(latest)) => format!(
            "mantra {latest} is available; this is {installed}\n{}",
            check.release_url
        ),
        (UpdateStatus::Current, Some(latest)) => {
            format!("mantra {installed} is current; the newest release is {latest}")
        }
        _ => format!(
            "no answer about newer releases; this is {installed}\n{}\n{}",
            check.detail.as_deref().unwrap_or("no reason was given"),
            check.release_url
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(tag: &str) -> Result<String, String> {
        Ok(format!(
            r#"{{"tag_name":"{tag}","html_url":"https://example.invalid/{tag}"}}"#
        ))
    }

    #[test]
    fn a_later_release_is_newer_and_an_earlier_or_equal_one_is_not() {
        let newer = compare("0.1.0", release("v0.2.0"));
        assert_eq!(newer.status, UpdateStatus::Newer);
        assert_eq!(newer.latest.as_deref(), Some("0.2.0"));
        assert_eq!(newer.release_url, "https://example.invalid/v0.2.0");
        // Numbers, not text: 0.10.0 is after 0.9.0.
        assert_eq!(
            compare("0.9.0", release("v0.10.0")).status,
            UpdateStatus::Newer
        );
        for tag in ["v0.1.0", "0.0.9", "v0.1.0-rc.1"] {
            assert_eq!(
                compare("0.1.0", release(tag)).status,
                UpdateStatus::Current,
                "{tag}"
            );
        }
        // A pre-release build is older than its own release.
        assert_eq!(
            compare("0.1.0-rc.1", release("v0.1.0")).status,
            UpdateStatus::Newer
        );
    }

    #[test]
    fn what_cannot_be_read_is_unavailable_with_its_reason() {
        for answer in [
            Err("curl: (22) The requested URL returned error: 403".to_string()),
            Ok("<html>".to_string()),
            Ok(r#"{"message":"Not Found"}"#.to_string()),
            release("nightly"),
        ] {
            let check = compare("0.1.0", answer);
            assert_eq!(check.status, UpdateStatus::Unavailable);
            assert!(check.detail.is_some());
            assert!(render_text(&check).contains("this is 0.1.0"));
        }
    }

    #[test]
    fn a_file_answers_for_the_service_and_a_missing_one_is_unavailable() {
        let path = std::env::temp_dir().join(format!("mantra-update-{}.json", std::process::id()));
        std::fs::write(&path, release("v99.0.0").unwrap()).unwrap();
        let url = format!("file://{}", path.display().to_string().replace('\\', "/"));
        if cfg!(unix) {
            assert_eq!(compare("0.1.0", fetch(&url)).status, UpdateStatus::Newer);
        }
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            compare("0.1.0", fetch(&url)).status,
            UpdateStatus::Unavailable
        );
    }

    /// A service that accepts and never answers is left after `MAX_SECONDS`.
    #[test]
    fn a_service_that_never_answers_times_out() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let started = std::time::Instant::now();
        let check = compare("0.1.0", fetch(&url));
        assert_eq!(check.status, UpdateStatus::Unavailable);
        assert!(started.elapsed() < std::time::Duration::from_secs(9));
    }
}
