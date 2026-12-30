//! Reaching a site: one shell command at a time, with its standard input, a time limit, and the
//! transport's own failures told apart from the command's.

use crate::hooks::Hooks;
use crate::profile::{ExecutionProfile, Transport};
use crate::template::quote;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Why something at a site did not happen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SiteError {
    /// The profile or its hooks cannot be used.
    Profile(String),
    /// The site did not answer: no route, a refused or dropped connection, a time limit.
    Unreachable(String),
    /// The site refused the credentials (an expired key or ticket, a lost agent).
    Authentication(String),
    /// The command ran at the site and failed.
    Command { code: i32, stderr: String },
    /// A copy arrived short or different from what was sent.
    Transfer(String),
    /// A hook failed or answered what its API does not allow.
    Hook(String),
    /// The site cannot do what was asked (an operation the profile does not declare).
    Unsupported(String),
}

impl std::fmt::Display for SiteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Profile(why) => write!(f, "the execution profile: {why}"),
            Self::Unreachable(why) => write!(f, "the site was not reached: {why}"),
            Self::Authentication(why) => write!(
                f,
                "the site refused the credentials: {why} (authentication is the transport's own: renew the key, ticket or agent and try again)"
            ),
            Self::Command { code, stderr } => {
                write!(f, "the command failed at the site (exit {code}): {stderr}")
            }
            Self::Transfer(why) => write!(f, "a copy to or from the site failed: {why}"),
            Self::Hook(why) => write!(f, "a hook: {why}"),
            Self::Unsupported(why) => write!(f, "the site does not support it: {why}"),
        }
    }
}

impl std::error::Error for SiteError {}

/// What a command at the site printed.
#[derive(Debug, Clone)]
pub struct Output {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

impl Output {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }
}

/// A profile ready to use: its bytes' digest, its hooks loaded.
pub struct Site {
    pub profile: ExecutionProfile,
    pub profile_path: PathBuf,
    pub profile_sha256: String,
    pub hooks: Option<Hooks>,
    pub hooks_sha256: Option<String>,
    /// The profile is a Lua file: what it resolved to is recorded with each job.
    pub written_in_lua: bool,
}

const AUTHENTICATION: [&str; 6] = [
    "permission denied",
    "authentication failed",
    "host key verification failed",
    "too many authentication failures",
    "no supported authentication methods",
    "kerberos",
];

impl Site {
    /// Reads and checks a profile and its hooks: a JSON profile, or one written in Lua where the
    /// file's name ends in `.lua`.
    pub fn load(path: &Path) -> Result<Self, SiteError> {
        let bytes = std::fs::read(path)
            .map_err(|e| SiteError::Profile(format!("read {}: {e}", path.display())))?;
        let profile_path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        if path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("lua"))
        {
            let digest = mantra_interop::bundle::compute_sha256(&bytes);
            let source = String::from_utf8(bytes)
                .map_err(|_| SiteError::Profile(format!("{} is not UTF-8", path.display())))?;
            let file = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (profile, hooks) =
                crate::lua_profile::load(&source, &file, &digest).map_err(SiteError::Profile)?;
            return Ok(Self {
                hooks_sha256: profile.hooks.as_ref().map(|_| digest.clone()),
                profile_sha256: digest,
                profile_path,
                profile,
                hooks: Some(hooks),
                written_in_lua: true,
            });
        }
        let profile: ExecutionProfile = serde_json::from_slice(&bytes)
            .map_err(|e| SiteError::Profile(format!("{}: {e}", path.display())))?;
        profile.validate().map_err(SiteError::Profile)?;
        let (hooks, hooks_sha256) = match &profile.hooks {
            Some(reference) => {
                let file = path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(&reference.lua);
                let source = std::fs::read(&file)
                    .map_err(|e| SiteError::Profile(format!("read {}: {e}", file.display())))?;
                let digest = mantra_interop::bundle::compute_sha256(&source);
                if digest != reference.sha256 {
                    return Err(SiteError::Profile(format!(
                        "hooks {} are not the bytes the profile names (sha256 {digest}, the profile says {})",
                        file.display(),
                        reference.sha256
                    )));
                }
                let text = String::from_utf8(source)
                    .map_err(|_| SiteError::Profile(format!("{} is not UTF-8", file.display())))?;
                (
                    Some(Hooks::load(&text).map_err(|e| SiteError::Profile(e.to_string()))?),
                    Some(digest),
                )
            }
            None => (None, None),
        };
        Ok(Self {
            profile_sha256: mantra_interop::bundle::compute_sha256(&bytes),
            profile_path,
            profile,
            hooks,
            hooks_sha256,
            written_in_lua: false,
        })
    }

    fn command(&self, script: &str) -> Command {
        match &self.profile.transport {
            Transport::Local => {
                let mut command = Command::new("sh");
                command.arg("-c").arg(script);
                command
            }
            Transport::Command { argv, .. } => {
                let mut command = Command::new(&argv[0]);
                command.args(&argv[1..]).arg(script);
                command
            }
        }
    }

    /// Runs `script` at the site. A transport failure is `Unreachable` or `Authentication`; the
    /// command's own exit status is in the output.
    pub fn run(&self, script: &str, stdin: Option<&[u8]>) -> Result<Output, SiteError> {
        let limit = Duration::from_secs(self.profile.site.timeout_seconds);
        // The streams go through files, not pipes: no thread pumps them, so the transport
        // starts none outside the execution layer.
        let files = Exchange::new().map_err(|e| SiteError::Unreachable(e.to_string()))?;
        let input = match stdin {
            Some(bytes) => {
                std::fs::write(&files.input, bytes)
                    .map_err(|e| SiteError::Transfer(format!("stage the input: {e}")))?;
                Stdio::from(
                    std::fs::File::open(&files.input)
                        .map_err(|e| SiteError::Transfer(e.to_string()))?,
                )
            }
            None => Stdio::null(),
        };
        let out =
            std::fs::File::create(&files.output).map_err(|e| SiteError::Transfer(e.to_string()))?;
        let err =
            std::fs::File::create(&files.errors).map_err(|e| SiteError::Transfer(e.to_string()))?;
        let mut child = self
            .command(script)
            .stdin(input)
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn()
            .map_err(|e| SiteError::Unreachable(format!("the transport did not start: {e}")))?;
        let start = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if start.elapsed() > limit => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(SiteError::Unreachable(format!(
                        "no answer within {} s",
                        limit.as_secs()
                    )));
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                Err(e) => return Err(SiteError::Unreachable(e.to_string())),
            }
        };
        let stdout = std::fs::read(&files.output).unwrap_or_default();
        let stderr =
            String::from_utf8_lossy(&std::fs::read(&files.errors).unwrap_or_default()).into_owned();
        let code = status.code().unwrap_or(-1);
        if let Transport::Command {
            unreachable_exit, ..
        } = &self.profile.transport
        {
            let lower = stderr.to_ascii_lowercase();
            if code == *unreachable_exit {
                let said = one_line(&stderr);
                return Err(if AUTHENTICATION.iter().any(|w| lower.contains(w)) {
                    SiteError::Authentication(said)
                } else {
                    SiteError::Unreachable(said)
                });
            }
        }
        Ok(Output {
            code,
            stdout,
            stderr,
        })
    }

    /// Runs `script` and requires it to succeed.
    pub fn run_ok(&self, script: &str, stdin: Option<&[u8]>) -> Result<Output, SiteError> {
        let output = self.run(script, stdin)?;
        if output.code != 0 {
            return Err(SiteError::Command {
                code: output.code,
                stderr: one_line(&output.stderr),
            });
        }
        Ok(output)
    }

    /// Writes `bytes` to `path` at the site and checks they arrived whole.
    pub fn put(&self, path: &str, bytes: &[u8]) -> Result<(), SiteError> {
        let part = format!("{path}.part");
        let directory = match path.rfind('/') {
            Some(i) => &path[..i],
            None => ".",
        };
        self.run_ok(
            &format!(
                "mkdir -p {} && cat > {} && mv {} {}",
                quote(directory),
                quote(&part),
                quote(&part),
                quote(path)
            ),
            Some(bytes),
        )?;
        let sent = mantra_interop::bundle::compute_sha256(bytes);
        let there = self.sha256(path)?;
        if there != sent {
            return Err(SiteError::Transfer(format!(
                "{path} arrived as sha256 {there}, not the {sent} sent"
            )));
        }
        Ok(())
    }

    /// The SHA-256 of a file at the site.
    pub fn sha256(&self, path: &str) -> Result<String, SiteError> {
        let q = quote(path);
        let output = self.run_ok(
            &format!("sha256sum {q} 2>/dev/null || shasum -a 256 {q}"),
            None,
        )?;
        output
            .text()
            .split_whitespace()
            .next()
            .map(str::to_string)
            .filter(|h| h.len() == 64)
            .ok_or_else(|| SiteError::Transfer(format!("no digest of {path} at the site")))
    }

    /// A file at the site, checked against its digest there. The file is copied at the site
    /// first and the digest and the bytes are both of that copy, so a file still being
    /// appended to (a live feed, a log) arrives as one consistent snapshot.
    pub fn get(&self, path: &str) -> Result<Vec<u8>, SiteError> {
        let script = format!(
            "f={}; t=$(mktemp) && cp \"$f\" \"$t\" && (sha256sum \"$t\" 2>/dev/null || shasum -a 256 \"$t\") | cut -c1-64 && cat \"$t\"; s=$?; rm -f \"$t\"; exit $s",
            quote(path)
        );
        let output = self.run_ok(&script, None)?.stdout;
        let newline = output.iter().position(|b| *b == b'\n').filter(|i| *i == 64);
        let Some(split) = newline else {
            return Err(SiteError::Transfer(format!(
                "{path} arrived without its digest ({} bytes)",
                output.len()
            )));
        };
        let there = String::from_utf8_lossy(&output[..split]).into_owned();
        let bytes = output[split + 1..].to_vec();
        let got = mantra_interop::bundle::compute_sha256(&bytes);
        if got != there {
            return Err(SiteError::Transfer(format!(
                "{path} arrived short or changed ({} bytes, sha256 {got}; at the site {there})",
                bytes.len()
            )));
        }
        Ok(bytes)
    }
}

/// The three files one call's streams pass through, removed when it is done.
struct Exchange {
    directory: PathBuf,
    input: PathBuf,
    output: PathBuf,
    errors: PathBuf,
}

static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Exchange {
    fn new() -> std::io::Result<Self> {
        let directory = std::env::temp_dir().join(format!(
            "mantra-site-call-{}-{}",
            std::process::id(),
            CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&directory)?;
        Ok(Self {
            input: directory.join("stdin"),
            output: directory.join("stdout"),
            errors: directory.join("stderr"),
            directory,
        })
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// A message on one line.
pub fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
