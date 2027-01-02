//! `mantra dsl fit` (issue #503, `docs/model-text.md` "Fit a document"): a build, and then the
//! ordinary `mantra fit` of its files, in one command.
//!
//! The two steps are the two a person would take. The build is written to a directory with its
//! manifest, and what runs next is the manifest's own fit command, parsed and run as if it had been
//! typed: there is no second reading of the document and no second way into a fit. The run records
//! that command as its own, so its bundle says what fitted it.

use super::dsl_after_fit::{self, Ended, Places, Plan};
use super::dsl_build::{self, DocumentRecord, Origin, Runner};
use super::{
    attribution, bundle, dsl_cli, dsl_plot, outcome, progress, CheckpointArgs, Cli, Ctx,
    EntryLawArgs, Exit, FitArgs, FitFlags, Frontend, ZeroVarianceArgs,
};
use anyhow::{anyhow, bail, Context, Result};
use clap::parser::ValueSource;
use clap::{ArgMatches, CommandFactory, Parser};
use mantra_model_text::{analyze_in, BuildRequest, Built, Override, Setting};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Where a build goes that is given no directory, under the document's own.
const BUILDS: &str = "builds";

#[derive(Debug, clap::Args)]
pub struct DslFitArgs {
    /// The `.mantra` document, or `-` for standard input.
    pub(crate) file: PathBuf,
    /// The events to fit, in place of those `Data` names. What a recipe reads stays what the
    /// document says, where it says it.
    pub(crate) events: Option<PathBuf>,
    /// The build to fit: a `Build` section's name, or `base` for the model as written. Without
    /// it, the one `Default build` names, and `base` where the document names none.
    #[arg(long, value_name = "NAME")]
    pub(crate) build: Option<String>,
    /// The `Fit settings` in force over the common ones, or `default` for the common ones alone.
    /// Without it, the set the build names, then the one `Default settings` names.
    #[arg(long, value_name = "NAME")]
    pub(crate) settings: Option<String>,
    /// The directory the build is written to. Without it, `builds/BUILD` beside the document; the
    /// last build of the same name from the same document is replaced there, and nothing else is.
    #[arg(long, value_name = "DIR")]
    pub(crate) out_dir: Option<PathBuf>,
    /// Makes the build and prints its settings and the fit command, writes nothing and fits
    /// nothing.
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// The project that the build's `After fit` figures of a plotset are drawn from. The run
    /// becomes an attempt of it.
    #[arg(long, value_name = "DIR")]
    pub(crate) project: Option<PathBuf>,
    /// Where the build's `After fit` figures go. Without it, `RUN-figures` beside the run.
    #[arg(long, value_name = "DIR")]
    pub(crate) figures_dir: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) entry_law: EntryLawArgs,
    #[command(flatten)]
    pub(crate) zero_variance: ZeroVarianceArgs,
    #[command(flatten)]
    pub(crate) checkpoint: CheckpointArgs,
    #[command(flatten)]
    pub(crate) args: Box<FitArgs>,
}

/// What the command line gave beside the document.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Given {
    /// The settings, which stand over the document's.
    pub settings: Vec<Override>,
    /// What is about this run alone, as words for the fit.
    pub run: Vec<String>,
    /// The files a document's sections write, by their flags.
    pub sections: Vec<(String, String)>,
}

/// The flags of this command itself, which are not the fit's.
const OWN: &[&str] = &[
    "build",
    "settings",
    "out-dir",
    "dry-run",
    "project",
    "figures-dir",
    "trust-project",
];

/// The flags a document's sections write the file of.
const WRITTEN: &[(&str, &str)] = &[
    ("held-request", "Held parameters"),
    ("population-prior", "Population prior"),
    ("model-source", "Expand model"),
];

/// The flag that names the manifest of a build, which this command gives itself.
const RECORD: &str = "build-record";

impl Given {
    /// The flags of a `mantra dsl fit`.
    fn of(matches: &ArgMatches) -> Result<Self> {
        let mut root = Cli::command();
        root.build();
        let fit = root
            .find_subcommand("dsl")
            .and_then(|dsl| dsl.find_subcommand("fit"))
            .expect("the dsl group has a fit");
        let given = Self::of_fit(fit, matches)?;
        if let Some((flag, _)) = given.sections.first() {
            let section = WRITTEN.iter().find(|(f, _)| f == flag);
            let section = section.map_or("", |(_, section)| *section);
            bail!(
                "`--{flag}` is what the document's `{section}` section is for; write it there, or \
                 fit the package of `mantra dsl build` with `mantra fit`"
            );
        }
        if given.run.iter().any(|word| word == &format!("--{RECORD}")) {
            bail!("`--{RECORD}` is given by this command itself, which makes the build");
        }
        Ok(given)
    }

    /// Reads the flags a person wrote: a value the parser filled in is no choice of theirs. `fit` is
    /// `mantra fit`, or this command, which takes all of its flags.
    pub(super) fn of_fit(fit: &clap::Command, matches: &ArgMatches) -> Result<Self> {
        let mut out = Self::default();
        for argument in fit.get_arguments() {
            let id = argument.get_id().as_str();
            let Some(flag) = argument.get_long() else {
                continue;
            };
            let is_known = matches.try_contains_id(id).is_ok();
            let written = is_known && matches.value_source(id) == Some(ValueSource::CommandLine);
            if !written || OWN.contains(&flag) {
                continue;
            }
            let values: Vec<String> = matches
                .get_raw(id)
                .into_iter()
                .flatten()
                .map(|v| v.to_string_lossy().into_owned())
                .collect();
            if WRITTEN.iter().any(|(f, _)| *f == flag) {
                let named = values.into_iter().map(|value| (flag.to_string(), value));
                out.sections.extend(named);
                continue;
            }
            let takes_value = argument.get_action().takes_values();
            if flag == "no-retry-captured-subjects" {
                out.settings.push(Override {
                    flag: "retry-captured-subjects".into(),
                    values: vec!["false".into()],
                });
            } else if let Some(setting) = Setting::of_flag(flag) {
                out.settings.push(Override {
                    flag: setting.flag.into(),
                    values: if takes_value {
                        values
                    } else {
                        vec![String::new()]
                    },
                });
            } else if takes_value {
                for value in values {
                    out.run.extend([format!("--{flag}"), value]);
                }
            } else {
                out.run.push(format!("--{flag}"));
            }
        }
        Ok(out)
    }

    /// Those of this invocation, whose words the frontend has.
    fn of_invocation(words: &[String]) -> Result<Self> {
        let matches = Cli::command()
            .try_get_matches_from(words)
            .map_err(|error| anyhow!("{}", error.to_string().trim_end()))?;
        let leaf = matches
            .subcommand_matches("dsl")
            .and_then(|dsl| dsl.subcommand_matches("fit"))
            .ok_or_else(|| anyhow!("this invocation is not `mantra dsl fit`"))?;
        Self::of(leaf)
    }
}

/// What the parser says is wrong, without its usage.
pub(super) fn sentence(error: &clap::Error) -> String {
    let text = error.to_string();
    let first = text.split("\n\n").next().unwrap_or_default();
    let words: Vec<&str> = first.split_whitespace().collect();
    words.join(" ").trim_start_matches("error: ").to_string()
}

/// Whether `mantra fit` takes `words` together, as far as they can be read without a model.
pub(super) fn takes(words: &[String]) -> Result<(), String> {
    // A setting may go only with a bundle, which is said where the fit is run.
    let line = ["mantra", "fit", "MODEL", "EVENTS", "--bundle", "RUN"].map(String::from);
    let cli = Cli::try_parse_from(line.iter().chain(words)).map_err(|e| sentence(&e))?;
    let read = || -> Result<()> {
        super::runtime_policy_of(&cli)?;
        if let Some(flags) = FitFlags::of(&cli.command) {
            flags.resolve()?;
        }
        Ok(())
    };
    read().map_err(|e| format!("{e:#}"))
}

/// The directory of a build that is given none.
fn default_directory(runner: &Runner<'_>, build: &str) -> Result<PathBuf> {
    if !dsl_after_fit::is_file_name(build) {
        bail!("the build `{build}` has no name for a directory; give one with --out-dir");
    }
    Ok(runner.directory.join(BUILDS).join(build))
}

/// Makes and writes the build, and gives the words of its fit on standard output, as a JSON array.
/// A dry run writes nothing and prints them as a command.
pub(super) fn build(ctx: &Ctx<'_>, fit: &DslFitArgs, trusted: bool) -> Result<Exit> {
    let given = Given::of_invocation(&ctx.frontend.environment().cli_args)?;
    let (name, text) = dsl_cli::source(&fit.file)?;
    if mantra_model_text::syntax::is_plot(&text) {
        return Err(dsl_plot::refuse_command(&fit.file, "which nothing fits"));
    }
    let runner = Runner::new(ctx, &fit.file, fit.events.as_deref(), trusted);
    let analysis = analyze_in(&text, 1, &runner);
    let request = BuildRequest {
        build: fit.build.as_deref(),
        settings: fit.settings.as_deref(),
        flags: &given.settings,
    };
    let Some(built) = dsl_cli::make(ctx, &name, &text, &analysis, &request, &runner)? else {
        return Ok(Exit::Failure);
    };
    if runner.fit_events(&built).is_none() {
        bail!(
            "{name}: nothing says which events to fit; give them after the document, or add a \
             `Data` section with `Events = \"PATH\"`"
        );
    }
    let directory = match &fit.out_dir {
        Some(directory) => directory.clone(),
        None => default_directory(&runner, &built.target)?,
    };
    let mut run = given.run;
    let mut plan = figures(ctx, fit, &built, &name, &text, &runner, &run)?;
    if let Some(plan) = plan.as_mut().filter(|_| !fit.dry_run) {
        plan.reserve()?;
    }
    if let Some(plan) = plan.as_ref().filter(|plan| plan.managed) {
        if let Some(bundle) = &plan.bundle {
            run.extend(["--bundle".into(), bundle.display().to_string()]);
        }
        if !fit.dry_run && !run.iter().any(|word| word == "--output") {
            let printed = plan.printed();
            run.extend(["--output".into(), printed.display().to_string()]);
        }
    }
    let made = write(ctx, fit, &built, [&name, &text], &runner, (&directory, run));
    match made {
        Ok(None) => Ok(Exit::Success),
        Ok(Some(words)) => {
            let next = Next { words, plan };
            ctx.frontend.stdout(&serde_json::to_string(&next)?);
            Ok(Exit::Success)
        }
        Err(error) => {
            if let Some(plan) = plan.filter(|_| !fit.dry_run) {
                plan.release();
            }
            Err(error)
        }
    }
}

/// What the build gives the fit.
#[derive(Serialize, Deserialize)]
struct Next {
    words: Vec<String>,
    /// The figures that accompany the fit, where the build has any.
    plan: Option<Plan>,
}

/// The plan of the build's `After fit` figures, none where it has none.
fn figures(
    ctx: &Ctx<'_>,
    fit: &DslFitArgs,
    built: &Built,
    name: &str,
    text: &str,
    runner: &Runner<'_>,
    run: &[String],
) -> Result<Option<Plan>> {
    if built.after_fit.is_empty() {
        for (flag, given) in [
            ("--project", &fit.project),
            ("--figures-dir", &fit.figures_dir),
        ] {
            if given.is_some() {
                let build = &built.target;
                ctx.frontend.note(&format!(
                    "{flag} is for the figures after a fit, and the build `{build}` has none"
                ));
            }
        }
        return Ok(None);
    }
    let bundle = run.iter().position(|word| word == "--bundle");
    let bundle = bundle.and_then(|at| run.get(at + 1)).map(PathBuf::from);
    if let Some(there) = bundle.as_ref().filter(|there| there.exists()) {
        // `mantra fit` says so too, once it has fitted.
        if !run.iter().any(|word| word == "--overwrite") {
            bail!(
                "{} is there already; give another --bundle, or --overwrite to replace it",
                there.display()
            );
        }
    }
    let document = DocumentRecord {
        path: name.into(),
        sha256: bundle::compute_sha256(text.as_bytes()),
    };
    let places = Places {
        bundle: bundle.as_deref(),
        figures: fit.figures_dir.as_deref(),
        project: fit.project.as_deref(),
    };
    let rows = &built.after_fit;
    let plan = Plan::of(document, &runner.directory, &built.target, rows, places);
    let plan = plan.map_err(|error| error.context(format!("{name}, build `{}`", built.target)))?;
    for line in plan.lines() {
        ctx.frontend.note(&line);
    }
    Ok(Some(plan))
}

/// Writes the build, and gives the words of its fit; a dry run prints them and gives none.
fn write(
    ctx: &Ctx<'_>,
    fit: &DslFitArgs,
    built: &Built,
    [name, text]: [&str; 2],
    runner: &Runner<'_>,
    (directory, mut run): (&Path, Vec<String>),
) -> Result<Option<Vec<String>>> {
    if run.iter().any(|word| word == "--bundle") {
        let manifest = directory.join(dsl_build::MANIFEST);
        run.extend([format!("--{RECORD}"), manifest.display().to_string()]);
    } else if run.iter().any(|word| word == "--keep-source") {
        bail!("--keep-source keeps the document in the run's bundle; add `--bundle DIR`");
    }
    let mut words = dsl_build::fit_words(built, runner, directory)?;
    words.extend(run.iter().cloned());
    Cli::try_parse_from(&words).map_err(|e| anyhow!("{name}: {}", sentence(&e)))?;
    if fit.dry_run {
        ctx.frontend.stdout(&dsl_build::shell_line(&words));
        return Ok(None);
    }
    let origin = Origin {
        name,
        file: &fit.file,
        text,
    };
    dsl_build::is_this_builds(directory, &origin, built)?;
    let mut words = dsl_build::write_directory(built, &origin, runner, directory, true)?;
    ctx.frontend.note(&format!("wrote {}", directory.display()));
    words.extend(run);
    Ok(Some(words))
}

/// The frontend of one of the two steps.
struct Step<'a> {
    inner: &'a dyn Frontend,
    /// The fit's own words, which its bundle records. None in the build.
    words: Option<Vec<String>>,
    /// What the build says on standard output.
    said: Mutex<String>,
}

impl Frontend for Step<'_> {
    fn stdout(&self, text: &str) {
        if self.words.is_some() {
            return self.inner.stdout(text);
        }
        if let Ok(mut said) = self.said.lock() {
            *said = text.into();
        }
    }

    fn warning(&self, message: &str) {
        self.inner.warning(message);
    }

    fn note(&self, text: &str) {
        self.inner.note(text);
    }

    fn environment(&self) -> bundle::BundleEnvironment {
        let mut environment = self.inner.environment();
        if let Some(words) = &self.words {
            environment.cli_args = words.clone();
        }
        environment
    }

    fn streams(&self) -> progress::Streams {
        self.inner.streams()
    }

    fn progress_host(&self) -> Option<std::sync::mpsc::SyncSender<String>> {
        self.inner.progress_host()
    }

    fn owns_process(&self) -> bool {
        self.inner.owns_process()
    }

    fn launch_interactive(&self, program: &str, args: &[String]) -> Result<Exit> {
        self.inner.launch_interactive(program, args)
    }

    fn prompt_line(&self, prompt: &str) -> Result<Option<String>> {
        self.inner.prompt_line(prompt)
    }

    fn completed(&self, completion: &outcome::Completion) {
        self.inner.completed(completion);
    }

    fn device_ended(&self, device: &outcome::DeviceOutcome) {
        self.inner.device_ended(device);
    }
}

/// The build, its fit and the figures after it. Nothing is fitted where the build has an error.
pub(super) fn run(cli: Cli, frontend: &dyn Frontend, dry_run: bool) -> Result<Exit> {
    let first = Step {
        inner: frontend,
        words: None,
        said: Mutex::default(),
    };
    let off = progress::Reporter::off();
    let ended = super::run(cli, if dry_run { frontend } else { &first }, &off, None)?;
    if dry_run || ended == Exit::Failure {
        return Ok(ended);
    }
    let said = first.said.into_inner().unwrap_or_default();
    let Next { words, plan } = serde_json::from_str(&said).context("the build gave no command")?;
    frontend.note(&format!("running {}", dsl_build::shell_line(&words)));
    let cli = attribution::try_parse_from(&words)
        .map_err(|error| anyhow!("{}", error.to_string().trim_end()))?;
    let second = Step {
        inner: frontend,
        words: Some(words),
        said: Mutex::default(),
    };
    let Some(plan) = plan else {
        return super::execute(cli, &second);
    };
    let before = written_at(&plan);
    let ended = super::execute(cli, &second);
    let printed = plan.printed();
    if let Ok(text) = std::fs::read_to_string(&printed) {
        frontend.stdout(&text);
        std::fs::remove_file(&printed).with_context(|| format!("remove {}", printed.display()))?;
    }
    if let (Err(_), true) = (&ended, before.is_some() && written_at(&plan) == before) {
        let run = plan.bundle.clone().unwrap_or_default();
        frontend.note(&format!(
            "{} is still the earlier run, and its figures are left as they are",
            run.display()
        ));
        return ended;
    }
    let drawn = dsl_after_fit::draw(
        frontend,
        &plan,
        &Ended {
            has_run: plan.bundle.as_ref().is_some_and(|run| run.exists()),
            failure: ended.as_ref().err().map(|error| format!("{error:#}")),
            fresh: true,
        },
    );
    // The fit's own end is what a caller hears of first.
    match (ended?, drawn) {
        (Exit::Success, Ok(true)) => Ok(Exit::Success),
        (_, Ok(_)) => Ok(Exit::Failure),
        (_, Err(error)) => Err(error.context("the fit ended and its figures could not be drawn")),
    }
}

/// When the run at the plan's place was written.
fn written_at(plan: &Plan) -> Option<std::time::SystemTime> {
    let manifest = plan.bundle.as_ref()?.join("manifest.json");
    std::fs::metadata(manifest).ok()?.modified().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model_text::{Takes, NOT_SETTINGS, SETTINGS};
    use std::collections::BTreeSet;

    fn fit() -> clap::Command {
        let mut root = Cli::command();
        root.build();
        root.find_subcommand("fit").unwrap().clone()
    }

    /// Every flag of `mantra fit` is a setting or is said not to be one, and no other is either.
    #[test]
    fn every_flag_of_a_fit_is_a_setting_or_is_said_not_to_be() {
        let flags: BTreeSet<String> = fit()
            .get_arguments()
            // What a submission injects is hidden, and no person's to write.
            .filter(|a| !a.is_hide_set())
            .filter_map(|a| a.get_long().map(String::from))
            .filter(|flag| !matches!(flag.as_str(), "help" | "version"))
            .collect();
        let settings = SETTINGS.iter().map(|s| s.flag.to_string());
        let others = NOT_SETTINGS.iter().map(|(flag, _)| flag.to_string());
        let listed: Vec<String> = settings.chain(others).collect();
        let known: BTreeSet<String> = listed.iter().cloned().collect();
        assert_eq!(known.len(), listed.len(), "a flag is listed twice");
        let missing: Vec<_> = flags.difference(&known).collect();
        let gone: Vec<_> = known.difference(&flags).collect();
        assert!(missing.is_empty(), "in no list: {missing:?}");
        assert!(gone.is_empty(), "no flag of a fit: {gone:?}");
    }

    /// The table has the parser's own words, defaults and repeats.
    #[test]
    fn every_setting_is_what_its_flag_is() {
        let fit = fit();
        for setting in SETTINGS {
            let flag = setting.flag;
            let arg = fit.get_arguments().find(|a| a.get_long() == Some(flag));
            let arg = arg.unwrap();
            let bare = matches!(setting.takes, Takes::Switch | Takes::Only(_));
            assert_eq!(!arg.get_action().takes_values(), bare, "--{flag}");
            let repeats = matches!(arg.get_action(), clap::ArgAction::Append);
            assert_eq!(setting.repeats(), repeats, "--{flag} repeats");
            let words: BTreeSet<String> = arg
                .get_possible_values()
                .iter()
                .map(|v| v.get_name().to_string())
                .collect();
            if let (Takes::Word(ours), false) = (setting.takes, words.is_empty()) {
                let read = |word: &str| {
                    if flag == "optimizer" {
                        // The command keeps the word, and the catalog reads it.
                        let kind = word.parse::<mantra_api::fit::OptimizerKind>();
                        return kind.ok().map(|kind| format!("{kind:?}"));
                    }
                    let line = ["mantra", "fit", "M", "E", &format!("--{flag}"), word];
                    let cli = Cli::try_parse_from(line).ok()?;
                    Some(format!("{:?}", cli.command))
                };
                for word in ours {
                    assert!(words.contains(*word), "--{flag} {word}");
                }
                // Another word of the parser is a second spelling of one of ours.
                for word in words.iter().filter(|w| !ours.contains(&w.as_str())) {
                    let same = |ours: &&str| read(ours).is_some() && read(ours) == read(word);
                    assert!(ours.iter().any(same), "--{flag} {word} is in no row");
                }
            }
            let defaults = arg.get_default_values();
            if let ([default], false) = (defaults, bare) {
                let theirs = default.to_string_lossy();
                let number = |text: &str| text.parse::<f64>().ok();
                let ours = match (setting.takes, setting.default) {
                    (Takes::YesNo, Some(said)) => {
                        if said == "yes" {
                            "true"
                        } else {
                            "false"
                        }
                    }
                    (_, said) => said.unwrap_or_default(),
                };
                let same =
                    ours == theirs || (number(ours).is_some() && number(ours) == number(&theirs));
                assert!(same, "--{flag}: `{ours}` and `{theirs}`");
            }
        }
    }

    /// Each word and each default is one the fit's own reading takes, so none is only listed.
    #[test]
    fn the_fit_takes_every_word_of_the_table() {
        let mut tried = 0;
        for setting in SETTINGS {
            let words: Vec<&str> = match setting.takes {
                Takes::Word(words) | Takes::WordOrNumber(words) => words.to_vec(),
                Takes::Switch | Takes::Only(_) => continue,
                Takes::YesNo => vec!["true", "false"],
                _ => setting.default.into_iter().collect(),
            };
            for word in words {
                let line = ["mantra", "fit", "M", "E"].map(String::from);
                let flag = [format!("--{}", setting.flag), word.to_string()];
                let read = Cli::try_parse_from(line.iter().chain(&flag));
                // A flag that goes only with another is refused for that and not for its word.
                if let Err(error) = read {
                    let kind = error.kind();
                    let needs = clap::error::ErrorKind::MissingRequiredArgument;
                    assert_eq!(kind, needs, "--{} {word}: {error}", setting.flag);
                }
                tried += 1;
            }
        }
        assert!(tried > 120, "only {tried}");
    }

    fn given(words: &[&str]) -> Result<Given> {
        let line = ["mantra", "dsl", "fit", "one.mantra"];
        let words: Vec<String> = line.iter().chain(words).map(|w| w.to_string()).collect();
        Given::of_invocation(&words)
    }

    #[test]
    fn only_what_was_typed_stands_over_the_document() {
        assert_eq!(given(&[]).unwrap(), Given::default());
        // A value typed that is also the default is still a choice.
        let typed = given(&[
            "--max-iterations",
            "30",
            "--build",
            "a",
            "--output",
            "fit.json",
        ]);
        let typed = typed.unwrap();
        let of = |flag: &str, value: &str| Override {
            flag: flag.into(),
            values: vec![value.into()],
        };
        assert_eq!(typed.settings, [of("max-iterations", "30")]);
        assert_eq!(typed.run, ["--output", "fit.json"]);
        let retry = given(&["--no-retry-captured-subjects"]).unwrap();
        assert_eq!(retry.settings, [of("retry-captured-subjects", "false")]);
        let tolerance = given(&["--generic-ode-rtol", "1e-9"]).unwrap();
        assert_eq!(tolerance.settings, [of("generic-ode-rtol", "1e-9")]);
        let error = given(&["--held-request", "held.json"]).unwrap_err();
        assert!(error.to_string().contains("`Held parameters`"), "{error}");
    }

    #[test]
    fn arguments_a_fit_refuses_are_refused_before_it() {
        let words = |words: &[&str]| words.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        assert_eq!(
            takes(&words(&["--optimizer", "rtr", "--threads", "2"])),
            Ok(())
        );
        assert!(takes(&words(&["--optimizer", "nowhere"])).is_err());
        assert!(takes(&words(&["--generic-ode-rtol", "0.5"])).is_err());
    }
}
