//! What the user asked the workspace to do, independent of which key or terminal said it.

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Action {
    Quit,
    FocusNext,
    FocusPrev,
    FocusPalette,
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Home,
    End,
    Enter,
    Escape,
    Backspace,
    Delete,
    /// A printable character: typed into the palette, or a shortcut elsewhere.
    Char(char),
    /// A bracketed paste, one action however long.
    Paste(String),
    Resize(u16, u16),
    /// Time passed: the monitor reads its feed, nothing else moves.
    Tick,
    /// A script waits for the agent being asked to answer, fail or be stopped, at most this many
    /// seconds (default: the agent's own time limit), so `accept:N` can follow it (`wait-agent`,
    /// `wait-agent:SECONDS`; issue #430). No key produces it.
    WaitAgent(Option<u64>),
}

impl Action {
    /// The action as `--script` writes it, where it can be written: a comma separates the
    /// script's actions, so text holding one has no script form.
    pub fn script(&self) -> Option<String> {
        Some(match self {
            Self::Quit => "quit".into(),
            Self::FocusNext => "tab".into(),
            Self::FocusPrev => "backtab".into(),
            Self::FocusPalette => "palette".into(),
            Self::Up => "up".into(),
            Self::Down => "down".into(),
            Self::Left => "left".into(),
            Self::Right => "right".into(),
            Self::PageUp => "pageup".into(),
            Self::PageDown => "pagedown".into(),
            Self::Home => "home".into(),
            Self::End => "end".into(),
            Self::Enter => "enter".into(),
            Self::Escape => "escape".into(),
            Self::Backspace => "backspace".into(),
            Self::Delete => "delete".into(),
            Self::Tick => "tick".into(),
            Self::Char(',') => return None,
            Self::Char(c) => format!("char:{c}"),
            Self::Paste(text) if text.contains(',') => return None,
            Self::Paste(text) => format!("type:{text}"),
            Self::Resize(w, h) => format!("resize:{w}x{h}"),
            Self::WaitAgent(None) => "wait-agent".into(),
            Self::WaitAgent(Some(seconds)) => format!("wait-agent:{seconds}"),
        })
    }

    /// Parses a scripted action name (`--script tab,down,down,char:q`).
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "quit" => Self::Quit,
            "tab" => Self::FocusNext,
            "backtab" => Self::FocusPrev,
            "palette" => Self::FocusPalette,
            "up" => Self::Up,
            "down" => Self::Down,
            "left" => Self::Left,
            "right" => Self::Right,
            "pageup" => Self::PageUp,
            "pagedown" => Self::PageDown,
            "home" => Self::Home,
            "end" => Self::End,
            "enter" => Self::Enter,
            "escape" | "esc" => Self::Escape,
            "backspace" => Self::Backspace,
            "delete" => Self::Delete,
            "tick" => Self::Tick,
            "wait-agent" => Self::WaitAgent(None),
            other => {
                if let Some(rest) = other.strip_prefix("char:") {
                    Self::Char(rest.chars().next()?)
                } else if let Some(rest) = other.strip_prefix("wait-agent:") {
                    Self::WaitAgent(Some(rest.parse().ok()?))
                } else if let Some(rest) = other.strip_prefix("type:") {
                    Self::Paste(rest.to_string())
                } else {
                    let rest = other.strip_prefix("resize:")?;
                    let (w, h) = rest.split_once('x')?;
                    Self::Resize(w.parse().ok()?, h.parse().ok()?)
                }
            }
        })
    }
}
