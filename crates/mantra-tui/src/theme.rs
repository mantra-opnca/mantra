//! Colour and glyph tokens (`docs/tui.md`): one accent, four state colours, a glyph and a word
//! for every state, and a fallback for terminals with no colour or no Unicode. No background is
//! painted: the terminal's own stays.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorDepth {
    None,
    Ansi16,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateKind {
    Ok,
    Warn,
    Fail,
    Running,
    Neutral,
}

#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub depth: ColorDepth,
    /// Unicode glyphs; off for a terminal that cannot show them.
    pub glyphs: bool,
}

impl Theme {
    /// From the environment: `NO_COLOR` or `TERM=dumb` gives no colour, a `TERM` without
    /// `256color`/`truecolor` gives 16 colours, and a locale without UTF-8 gives ASCII glyphs.
    pub fn detect(env: &dyn Fn(&str) -> Option<String>) -> Self {
        let term = env("TERM").unwrap_or_default();
        let depth = if env("NO_COLOR").is_some_and(|v| !v.is_empty())
            || term == "dumb"
            || term.is_empty()
        {
            ColorDepth::None
        } else if term.contains("256color") || env("COLORTERM").is_some() {
            ColorDepth::Full
        } else {
            ColorDepth::Ansi16
        };
        let locale = env("LC_ALL")
            .or_else(|| env("LC_CTYPE"))
            .or_else(|| env("LANG"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        let glyphs = locale.contains("utf-8") || locale.contains("utf8") || locale.is_empty();
        Self { depth, glyphs }
    }

    pub fn plain() -> Self {
        Self {
            depth: ColorDepth::None,
            glyphs: true,
        }
    }

    pub fn full() -> Self {
        Self {
            depth: ColorDepth::Full,
            glyphs: true,
        }
    }

    fn color(&self, full: Color, ansi: Color) -> Option<Color> {
        match self.depth {
            ColorDepth::None => None,
            ColorDepth::Ansi16 => Some(ansi),
            ColorDepth::Full => Some(full),
        }
    }

    pub fn accent(&self) -> Style {
        let mut style = Style::default().add_modifier(Modifier::BOLD);
        if let Some(color) = self.color(Color::Rgb(86, 196, 221), Color::Cyan) {
            style = style.fg(color);
        }
        style
    }

    pub fn dim(&self) -> Style {
        match self.color(Color::Rgb(120, 130, 140), Color::DarkGray) {
            Some(color) => Style::default().fg(color),
            None => Style::default().add_modifier(Modifier::DIM),
        }
    }

    pub fn border(&self, focused: bool) -> Style {
        if focused {
            self.accent()
        } else {
            self.dim()
        }
    }

    pub fn title(&self) -> Style {
        Style::default().add_modifier(Modifier::BOLD)
    }

    pub fn state(&self, kind: StateKind) -> Style {
        let color = match kind {
            StateKind::Ok => self.color(Color::Rgb(94, 201, 120), Color::Green),
            StateKind::Warn => self.color(Color::Rgb(232, 185, 72), Color::Yellow),
            StateKind::Fail => self.color(Color::Rgb(226, 86, 86), Color::Red),
            StateKind::Running => self.color(Color::Rgb(86, 156, 221), Color::Blue),
            StateKind::Neutral => None,
        };
        match color {
            Some(color) => Style::default().fg(color),
            None => Style::default(),
        }
    }

    /// The glyph of a state, or its ASCII stand-in.
    pub fn state_glyph(&self, kind: StateKind) -> &'static str {
        match (kind, self.glyphs) {
            (StateKind::Ok, true) => "✓",
            (StateKind::Ok, false) => "+",
            (StateKind::Warn, true) => "△",
            (StateKind::Warn, false) => "!",
            (StateKind::Fail, true) => "✕",
            (StateKind::Fail, false) => "x",
            (StateKind::Running, true) => "↻",
            (StateKind::Running, false) => "~",
            (StateKind::Neutral, true) => "·",
            (StateKind::Neutral, false) => "-",
        }
    }

    /// `glyph word`, coloured by state: a state is never a colour alone.
    pub fn state_span(&self, kind: StateKind, word: &str) -> Span<'static> {
        Span::styled(
            format!("{} {word}", self.state_glyph(kind)),
            self.state(kind),
        )
    }

    pub fn glyph<'a>(&self, unicode: &'a str, ascii: &'a str) -> &'a str {
        if self.glyphs {
            unicode
        } else {
            ascii
        }
    }
}

/// The state kind of a word the artifacts use.
pub fn kind_of_status(word: &str) -> StateKind {
    match word {
        "completed" | "success" | "converged" | "valid" | "ok" | "commensurate" | "compared" => {
            StateKind::Ok
        }
        "partial" | "warning" | "unknown" | "not converged" | "not qualified" | "indeterminate"
        | "unavailable" => StateKind::Warn,
        "failed" | "invalid" | "cancelled" | "error" | "incompatible" => StateKind::Fail,
        "running" | "submitted" | "cancelling" => StateKind::Running,
        _ => StateKind::Neutral,
    }
}
