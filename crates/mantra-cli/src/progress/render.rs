//! Text of a progress event (issue #76): one human line or one JSON line, from the same typed
//! event. Neither is parsed back; nothing here decides what is emitted.

use super::controller::format_seconds;
use super::event::{EventKind, ProgressEvent, Status};
use mantra_types::math;
use std::time::Duration;

/// Longest physical line written, in bytes, before its newline.
pub const MAX_LINE_BYTES: usize = 16 * 1024;

/// One rendered event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub text: String,
    /// A snapshot a terminal redraws in place, rather than a line it keeps.
    pub transient: bool,
}

/// The longest prefix of `text` within `max_bytes`, cut at a character boundary.
pub fn truncate_to(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// `text` with every control character (newlines, carriage returns, escapes) replaced by a space,
/// so a path or message cannot move the cursor or break a line.
pub fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// A JSON line of at most [`MAX_LINE_BYTES`]: free text is cut to fit and the event marked
/// `truncated`.
pub fn jsonl(event: &ProgressEvent) -> String {
    let line = serde_json::to_string(event).expect("a progress event serializes");
    if line.len() <= MAX_LINE_BYTES {
        return line;
    }
    let mut event = event.clone();
    event.truncated = Some(true);
    // Cut the free text, longest first, until the line fits.
    let mut budget = MAX_LINE_BYTES / 4;
    loop {
        let cut = |text: &mut Option<String>| {
            if let Some(value) = text.as_mut() {
                let (kept, _) = truncate_to(value, budget);
                *value = kept.to_string();
            }
        };
        cut(&mut event.message);
        cut(&mut event.path);
        if let Some(items) = event.representatives.as_mut() {
            let each = budget / items.len().max(1);
            for item in items.iter_mut() {
                let (kept, _) = truncate_to(item, each);
                *item = kept.to_string();
            }
        }
        if let Some(settings) = event.settings.as_mut() {
            for value in settings.values_mut() {
                let (kept, _) = truncate_to(value, 256);
                *value = kept.to_string();
            }
        }
        let line = serde_json::to_string(&event).expect("a progress event serializes");
        if line.len() <= MAX_LINE_BYTES || budget == 0 {
            return line;
        }
        budget /= 2;
    }
}

/// A number with about six significant digits, as a person reads it.
pub fn number(value: f64) -> String {
    let magnitude = value.abs();
    if value == 0.0 {
        "0".to_string()
    } else if (1e-3..1e6).contains(&magnitude) {
        let digits = (5 - math::log10(magnitude).floor() as i32).clamp(0, 9) as usize;
        let text = format!("{value:.digits$}");
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    } else {
        format!("{value:.4e}")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub color: bool,
    /// Cut a redrawn line to this width so it never wraps.
    pub columns: Option<usize>,
}

fn paint(style: Style, code: &str, text: &str) -> String {
    if style.color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// A human line. Every state has a word as well as a color.
pub fn human(event: &ProgressEvent, style: Style) -> Line {
    let phase = event
        .phase
        .as_deref()
        .map(sanitize)
        .unwrap_or_else(|| sanitize(&event.command));
    let count = || match (event.completed, event.total, event.unit.as_deref()) {
        (Some(completed), Some(total), Some(unit)) if total > 0 => format!(
            "{completed}/{total} {} ({}%)",
            sanitize(unit),
            completed.min(total) * 100 / total
        ),
        (Some(completed), _, Some(unit)) => format!("{completed} {}", sanitize(unit)),
        _ => String::new(),
    };
    let coalesced = || match event.coalesced {
        Some(skipped) => format!(" (+{skipped} coalesced)"),
        None => String::new(),
    };
    let (text, transient) = match event.event {
        EventKind::RunStarted => {
            let mut text = format!(
                "{} mantra {}",
                paint(style, "36", "start"),
                sanitize(&event.command)
            );
            if let Some(settings) = &event.settings {
                for (key, value) in settings {
                    text.push_str(&format!(" {}={}", sanitize(key), sanitize(value)));
                }
            }
            (text, false)
        }
        EventKind::PhaseStarted => {
            let mut text = format!("{} {phase}", paint(style, "36", "phase"));
            if let Some(kind) = &event.information_kind {
                text.push_str(&format!(" [{}]", sanitize(kind)));
            }
            if let Some(settings) = &event.settings {
                for (key, value) in settings {
                    text.push_str(&format!(" {}={}", sanitize(key), sanitize(value)));
                }
            }
            (text, false)
        }
        EventKind::PhaseCompleted => (
            format!(
                "{} {phase}{}",
                paint(style, "32", "done"),
                event
                    .message
                    .as_deref()
                    .map(|elapsed| format!(" in {}", sanitize(elapsed)))
                    .unwrap_or_default()
            ),
            false,
        ),
        EventKind::Progress => (
            format!(
                "{} {phase} {}{}",
                paint(style, "2", "....."),
                count(),
                coalesced()
            ),
            true,
        ),
        EventKind::FitIteration => {
            let mut text = format!(
                "{} {phase} {} {}",
                paint(style, "2", "....."),
                event.unit.as_deref().map(sanitize).unwrap_or_default(),
                event.completed.unwrap_or_default()
            );
            if let Some(metrics) = &event.metrics {
                for (name, value) in [
                    ("objective", metrics.objective),
                    ("gradient", metrics.gradient_norm),
                    ("step", metrics.step),
                    ("radius", metrics.trust_region_radius),
                ] {
                    if let Some(value) = value {
                        text.push_str(&format!(" {name} {}", number(value)));
                    }
                }
            }
            if let Some(rejection) = &event.rejection {
                text.push_str(&format!(" rejected: {}", sanitize(rejection)));
            }
            if let Some(detail) = &event.message {
                text.push_str(&format!(" ({})", sanitize(detail)));
            }
            text.push_str(&coalesced());
            (text, true)
        }
        EventKind::WarningSummary => {
            let counts = event.counts.clone().unwrap_or_default();
            let warnings = counts.get("warnings").copied().unwrap_or(0);
            let mut text = format!(
                "{} {warnings} warning{}",
                paint(style, "33", "warn "),
                if warnings == 1 { "" } else { "s" }
            );
            if let Some(representatives) = &event.representatives {
                for representative in representatives {
                    text.push_str(&format!("; {}", sanitize(representative)));
                }
            }
            if let Some(suppressed) = counts.get("suppressed").filter(|&&n| n > 0) {
                text.push_str(&format!("; {suppressed} more kinds"));
            }
            (text, false)
        }
        EventKind::ArtifactWritten => (
            format!(
                "{} {}",
                paint(style, "36", "wrote"),
                event.path.as_deref().map(sanitize).unwrap_or_default()
            ),
            false,
        ),
        EventKind::SearchGeneration => {
            let search = event.search.clone().unwrap_or_default();
            let mut text = format!("{} {phase}", paint(style, "2", "....."));
            if let Some(restart) = search.restart.filter(|&r| r > 0) {
                text.push_str(&format!(" restart {restart}"));
            }
            if let Some(generation) = search.generation {
                text.push_str(&format!(" generation {generation}"));
            }
            for (name, value) in [("best", search.best), ("best ever", search.best_ever)] {
                if let Some(value) = value {
                    text.push_str(&format!(" {name} {}", number(value)));
                }
            }
            if let (Some(finite), Some(failed)) = (search.finite, search.failed) {
                text.push_str(&format!(" ({finite} finite, {failed} failed)"));
            }
            text.push_str(&coalesced());
            (text, true)
        }
        EventKind::SearchStopped => {
            let restart = event.search.as_ref().and_then(|s| s.restart).unwrap_or(0);
            (
                format!(
                    "{} {phase} run {} stopped: {}",
                    paint(style, "36", "stop "),
                    restart + 1,
                    event.message.as_deref().map(sanitize).unwrap_or_default()
                ),
                false,
            )
        }
        EventKind::PolishStarted => {
            let search = event.search.clone().unwrap_or_default();
            (
                format!(
                    "{} {phase} polish {} of {}",
                    paint(style, "36", "fit  "),
                    search.polish.unwrap_or(0),
                    search.polishes.unwrap_or(0)
                ),
                false,
            )
        }
        EventKind::StageStarted => (
            format!(
                "{} {phase}: {}",
                paint(style, "36", "stage"),
                event.stage.as_deref().map(sanitize).unwrap_or_default()
            ),
            false,
        ),
        EventKind::RunCompleted | EventKind::RunPartial | EventKind::RunFailed => {
            let elapsed = format_seconds(Duration::from_millis(event.elapsed_ms));
            let (word, code) = match event.status {
                Status::Completed => ("ok   ", "32"),
                Status::Partial => ("part ", "33"),
                Status::Failed => ("fail ", "31"),
                Status::Running => ("     ", "0"),
            };
            let mut text = format!(
                "{} mantra {} {} after {elapsed}",
                paint(style, code, word),
                sanitize(&event.command),
                match event.status {
                    Status::Completed => "completed",
                    Status::Partial => "finished with captured failures",
                    Status::Failed => "failed",
                    Status::Running => "running",
                }
            );
            if let Some(counts) = &event.counts {
                let listed: Vec<String> = counts
                    .iter()
                    .map(|(kind, count)| format!("{count} {}", sanitize(&kind.replace('_', " "))))
                    .collect();
                text.push_str(&format!(": {}", listed.join(", ")));
            }
            if let Some(message) = &event.message {
                text.push_str(&format!(": {}", sanitize(message)));
            }
            (text, false)
        }
    };
    let (text, _) = truncate_to(&text, MAX_LINE_BYTES);
    let mut text = text.to_string();
    if transient {
        if let Some(columns) = style.columns {
            // A redrawn line that wraps cannot be erased, so it is cut a column short.
            text = cut_visible(&text, columns.saturating_sub(1));
        }
    }
    Line { text, transient }
}

/// `text` cut to `visible` characters, not counting the color escapes it carries; a cut line
/// ends with a reset.
fn cut_visible(text: &str, visible: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut shown = 0;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            out.push(c);
            for c in chars.by_ref() {
                out.push(c);
                if c == 'm' {
                    break;
                }
            }
            continue;
        }
        if shown == visible {
            if out.contains('\x1b') {
                out.push_str("\x1b[0m");
            }
            return out;
        }
        out.push(c);
        shown += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::event::{Level, Metrics};
    use std::collections::BTreeMap;

    fn event(kind: EventKind, status: Status) -> ProgressEvent {
        ProgressEvent::new(kind, Level::Normal, status, "fit")
    }

    const PLAIN: Style = Style {
        color: false,
        columns: None,
    };

    #[test]
    fn human_lines_name_their_state_in_words() {
        let mut started = event(EventKind::PhaseStarted, Status::Running);
        started.phase = Some("information".into());
        started.information_kind = Some("monte_carlo_expected_fim".into());
        assert_eq!(
            human(&started, PLAIN).text,
            "phase information [monte_carlo_expected_fim]"
        );

        let mut progress = event(EventKind::Progress, Status::Running);
        progress.phase = Some("simulation".into());
        progress.unit = Some("replicate".into());
        progress.completed = Some(3);
        progress.total = Some(8);
        let line = human(&progress, PLAIN);
        assert_eq!(line.text, "..... simulation 3/8 replicate (37%)");
        assert!(line.transient);
        // No total: no percentage.
        progress.total = None;
        progress.coalesced = Some(4);
        assert_eq!(
            human(&progress, PLAIN).text,
            "..... simulation 3 replicate (+4 coalesced)"
        );

        let mut iteration = event(EventKind::FitIteration, Status::Running);
        iteration.phase = Some("fit".into());
        iteration.unit = Some("outer_iteration".into());
        iteration.completed = Some(4);
        iteration.metrics = Some(Metrics {
            objective: Some(128.44),
            gradient_norm: Some(0.031),
            step: Some(0.25),
            trust_region_radius: None,
        });
        assert_eq!(
            human(&iteration, PLAIN).text,
            "..... fit outer_iteration 4 objective 128.44 gradient 0.031 step 0.25"
        );

        let mut partial = event(EventKind::RunPartial, Status::Partial);
        partial.elapsed_ms = 12_300;
        partial.counts = Some(BTreeMap::from([("failed_subjects".into(), 2)]));
        assert_eq!(
            human(&partial, PLAIN).text,
            "part  mantra fit finished with captured failures after 12.3s: 2 failed subjects"
        );
        let mut failed = event(EventKind::RunFailed, Status::Failed);
        failed.message = Some("read model.json".into());
        assert!(human(&failed, PLAIN)
            .text
            .starts_with("fail  mantra fit failed"));
        assert!(!human(&failed, PLAIN).transient);
    }

    #[test]
    fn color_is_added_to_the_word_never_in_its_place() {
        let completed = event(EventKind::RunCompleted, Status::Completed);
        let colored = human(
            &completed,
            Style {
                color: true,
                columns: None,
            },
        );
        assert!(colored.text.starts_with("\x1b[32mok   \x1b[0m"));
        assert_eq!(
            colored.text.replace("\x1b[32m", "").replace("\x1b[0m", ""),
            human(&completed, PLAIN).text
        );
    }

    #[test]
    fn control_characters_cannot_reach_the_terminal() {
        let mut artifact = event(EventKind::ArtifactWritten, Status::Running);
        artifact.path = Some("out\n\r\x1b[2Jdir/\u{7}r\u{e9}sultat \u{1F600}.json".into());
        let text = human(&artifact, PLAIN).text;
        assert!(!text.chars().any(char::is_control), "{text:?}");
        assert!(text.contains("résultat 😀.json"));
    }

    #[test]
    fn a_redrawn_line_fits_a_narrow_terminal() {
        let mut progress = event(EventKind::Progress, Status::Running);
        progress.phase = Some("ünïcödé-phase-with-a-long-name".into());
        progress.unit = Some("simulated_subject".into());
        progress.completed = Some(123_456);
        progress.total = Some(1_000_000);
        let narrow = Style {
            color: false,
            columns: Some(20),
        };
        let line = human(&progress, narrow);
        assert_eq!(line.text.chars().count(), 19);
        // Escapes are not columns.
        let colored = human(
            &progress,
            Style {
                color: true,
                columns: Some(20),
            },
        );
        let visible: String = colored.text.replace("\x1b[2m", "").replace("\x1b[0m", "");
        assert_eq!(visible, line.text);
        // A kept line is never cut to the terminal.
        let mut phase = event(EventKind::PhaseStarted, Status::Running);
        phase.phase = progress.phase.clone();
        assert!(human(&phase, narrow).text.chars().count() > 20);
    }

    #[test]
    fn a_long_line_is_bounded_and_marked() {
        let mut failed = event(EventKind::RunFailed, Status::Failed);
        failed.message = Some("é".repeat(40_000));
        let line = jsonl(&failed);
        assert!(line.len() <= MAX_LINE_BYTES, "{}", line.len());
        assert!(!line.contains('\n'));
        let parsed: ProgressEvent = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed.truncated, Some(true));
        assert!(parsed.message.unwrap().chars().all(|c| c == 'é'));
        // A human line is cut at a character boundary.
        let text = human(&failed, PLAIN).text;
        assert!(text.len() <= MAX_LINE_BYTES);
        // A short line is not marked.
        let short = jsonl(&event(EventKind::RunCompleted, Status::Completed));
        assert!(!short.contains("truncated"));
    }

    #[test]
    fn numbers_read_as_a_person_writes_them() {
        assert_eq!(number(128.44), "128.44");
        assert_eq!(number(0.031), "0.031");
        assert_eq!(number(1234567.0), "1.2346e6");
        assert_eq!(number(-2.5e-7), "-2.5000e-7");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(100.0), "100");
    }

    fn settings(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn a_start_line_lists_the_declared_settings_in_key_order() {
        let mut started = event(EventKind::RunStarted, Status::Running);
        assert_eq!(human(&started, PLAIN).text, "start mantra fit");
        started.settings = Some(settings(&[("threads", "4"), ("backend", "a\nb")]));
        let line = human(&started, PLAIN);
        assert_eq!(line.text, "start mantra fit backend=a b threads=4");
        assert!(!line.transient, "a start line is kept");
    }

    #[test]
    fn a_phase_line_names_its_phase_or_falls_back_to_the_command() {
        let mut started = event(EventKind::PhaseStarted, Status::Running);
        assert_eq!(human(&started, PLAIN).text, "phase fit");
        started.phase = Some("load".into());
        started.settings = Some(settings(&[("seed", "7")]));
        assert_eq!(human(&started, PLAIN).text, "phase load seed=7");

        let mut done = event(EventKind::PhaseCompleted, Status::Running);
        done.phase = Some("load".into());
        assert_eq!(human(&done, PLAIN).text, "done load");
        done.message = Some("1.5s".into());
        let line = human(&done, PLAIN);
        assert_eq!(line.text, "done load in 1.5s");
        assert!(!line.transient);
    }

    #[test]
    fn a_warning_summary_counts_with_the_right_plural_and_lists_what_it_kept() {
        let mut summary = event(EventKind::WarningSummary, Status::Running);
        assert_eq!(human(&summary, PLAIN).text, "warn  0 warnings");
        summary.counts = Some(BTreeMap::from([("warnings".into(), 1)]));
        assert_eq!(human(&summary, PLAIN).text, "warn  1 warning");

        summary.counts = Some(BTreeMap::from([
            ("warnings".into(), 5),
            ("suppressed".into(), 2),
        ]));
        summary.representatives = Some(vec!["first one".into(), "second\none".into()]);
        assert_eq!(
            human(&summary, PLAIN).text,
            "warn  5 warnings; first one; second one; 2 more kinds"
        );
        // A suppressed count of zero says nothing.
        summary.counts = Some(BTreeMap::from([
            ("warnings".into(), 2),
            ("suppressed".into(), 0),
        ]));
        assert_eq!(
            human(&summary, PLAIN).text,
            "warn  2 warnings; first one; second one"
        );
    }

    #[test]
    fn an_artifact_line_names_the_path_and_is_kept() {
        let mut written = event(EventKind::ArtifactWritten, Status::Running);
        written.path = Some("out/report.json".into());
        let line = human(&written, PLAIN);
        assert_eq!(line.text, "wrote out/report.json");
        assert!(!line.transient);
        written.path = None;
        assert_eq!(human(&written, PLAIN).text, "wrote ");
    }

    #[test]
    fn a_fit_iteration_line_carries_its_rejection_detail_and_every_finite_metric() {
        let mut iteration = event(EventKind::FitIteration, Status::Running);
        iteration.phase = Some("fit".into());
        iteration.unit = Some("outer_iteration".into());
        iteration.completed = Some(12);
        iteration.metrics = Some(Metrics {
            objective: Some(-3.5),
            gradient_norm: Some(1e-8),
            step: None,
            trust_region_radius: Some(0.5),
        });
        iteration.rejection = Some("armijo\tfailed".into());
        iteration.message = Some("restarted".into());
        iteration.coalesced = Some(3);
        let line = human(&iteration, PLAIN);
        assert_eq!(
            line.text,
            "..... fit outer_iteration 12 objective -3.5 gradient 1.0000e-8 radius 0.5 \
             rejected: armijo failed (restarted) (+3 coalesced)"
        );
        assert!(line.transient);
        // Without a unit or a count the line still reads, with the count as zero.
        iteration.unit = None;
        iteration.completed = None;
        iteration.metrics = None;
        iteration.rejection = None;
        iteration.message = None;
        iteration.coalesced = None;
        assert_eq!(human(&iteration, PLAIN).text, "..... fit  0");
    }

    #[test]
    fn a_count_without_a_total_or_a_unit_is_not_invented() {
        let mut progress = event(EventKind::Progress, Status::Running);
        progress.phase = Some("simulation".into());
        progress.completed = Some(3);
        progress.total = Some(8);
        // No unit: nothing to say a count of.
        assert_eq!(human(&progress, PLAIN).text, "..... simulation ");
        // A zero total has no percentage, and a count past its total is held at 100%.
        progress.unit = Some("replicate".into());
        progress.total = Some(0);
        assert_eq!(human(&progress, PLAIN).text, "..... simulation 3 replicate");
        progress.total = Some(2);
        assert_eq!(
            human(&progress, PLAIN).text,
            "..... simulation 3/2 replicate (100%)"
        );
    }

    #[test]
    fn a_finishing_line_gives_the_outcome_in_words_the_counts_and_the_message() {
        let mut completed = event(EventKind::RunCompleted, Status::Completed);
        completed.elapsed_ms = 75_000;
        completed.counts = Some(BTreeMap::from([
            ("failed_subjects".into(), 1),
            ("warnings".into(), 2),
        ]));
        completed.message = Some("see\nreport".into());
        assert_eq!(
            human(&completed, PLAIN).text,
            "ok    mantra fit completed after 1m 15s: 1 failed subjects, 2 warnings: see report"
        );
        // A run still running, named so rather than as an outcome.
        let running = event(EventKind::RunCompleted, Status::Running);
        assert_eq!(
            human(&running, PLAIN).text,
            "      mantra fit running after 0.0s"
        );
        let failed = event(EventKind::RunFailed, Status::Failed);
        let colored = Style {
            color: true,
            columns: None,
        };
        assert_eq!(
            human(&failed, colored).text,
            "\x1b[31mfail \x1b[0m mantra fit failed after 0.0s"
        );
    }

    #[test]
    fn a_json_line_over_its_bound_is_cut_in_every_free_text_field() {
        let mut failed = event(EventKind::RunFailed, Status::Failed);
        failed.message = Some("m".repeat(30_000));
        failed.path = Some("p".repeat(30_000));
        failed.representatives = Some(vec!["r".repeat(30_000), "s".repeat(30_000)]);
        failed.settings = Some(settings(&[("key", &"v".repeat(30_000))]));
        let line = jsonl(&failed);
        assert!(line.len() <= MAX_LINE_BYTES, "{}", line.len());
        let parsed: ProgressEvent = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed.truncated, Some(true));
        // Every field kept its prefix and lost only its tail.
        assert!(parsed.message.as_deref().unwrap().chars().all(|c| c == 'm'));
        assert!(parsed.path.as_deref().unwrap().chars().all(|c| c == 'p'));
        let reps = parsed.representatives.unwrap();
        assert_eq!(reps.len(), 2, "no representative is dropped");
        assert!(reps[0].chars().all(|c| c == 'r') && reps[0].len() < 30_000);
        assert!(reps[1].chars().all(|c| c == 's') && reps[1].len() < 30_000);
        assert!(parsed.settings.unwrap()["key"].len() <= 256);
    }

    #[test]
    fn a_json_line_that_cannot_be_made_to_fit_still_ends_and_says_it_was_cut() {
        let mut summary = event(EventKind::WarningSummary, Status::Running);
        summary.representatives = Some(vec!["x".into(); 20_000]);
        let line = jsonl(&summary);
        let parsed: ProgressEvent = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed.truncated, Some(true));
        assert_eq!(parsed.representatives.unwrap().len(), 20_000);
    }

    #[test]
    fn truncation_cuts_at_a_character_boundary() {
        assert_eq!(truncate_to("abc", 3), ("abc", false));
        assert_eq!(truncate_to("abcd", 3), ("abc", true));
        // "é" is two bytes: a cut inside it backs up to the boundary before.
        assert_eq!(truncate_to("aéb", 2), ("a", true));
        assert_eq!(truncate_to("aéb", 3), ("aé", true));
        assert_eq!(truncate_to("é", 1), ("", true));
    }

    #[test]
    fn a_cut_colored_line_ends_with_a_reset_and_an_uncolored_one_does_not() {
        assert_eq!(cut_visible("\x1b[2mabcdef\x1b[0m", 3), "\x1b[2mabc\x1b[0m");
        assert_eq!(cut_visible("abcdef", 3), "abc");
        assert_eq!(cut_visible("abc", 3), "abc");
        assert_eq!(cut_visible("\x1b[2mab\x1b[0m", 5), "\x1b[2mab\x1b[0m");
    }

    #[test]
    fn numbers_keep_six_significant_digits_across_their_decades() {
        assert_eq!(number(0.001), "0.001");
        assert_eq!(number(0.5), "0.5");
        assert_eq!(number(999999.0), "999999");
        assert_eq!(number(123456.789), "123457");
        assert_eq!(number(1.23456789), "1.23457");
        assert_eq!(number(0.000999), "9.9900e-4");
        assert_eq!(number(-42.0), "-42");
    }
}
