//! Terminal events to actions. A release event is nothing; a paste is one action.

use crate::action::Action;
use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers};

pub fn action_for(event: Event) -> Option<Action> {
    match event {
        Event::Key(key) => {
            if key.kind == KeyEventKind::Release {
                return None;
            }
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
            Some(match key.code {
                KeyCode::Char('c') if ctrl => Action::Quit,
                KeyCode::Char('p') if ctrl => Action::FocusPalette,
                KeyCode::Tab => Action::FocusNext,
                KeyCode::BackTab => Action::FocusPrev,
                KeyCode::Up => Action::Up,
                KeyCode::Down => Action::Down,
                KeyCode::Left => Action::Left,
                KeyCode::Right => Action::Right,
                KeyCode::PageUp => Action::PageUp,
                KeyCode::PageDown => Action::PageDown,
                KeyCode::Home => Action::Home,
                KeyCode::End => Action::End,
                KeyCode::Enter => Action::Enter,
                KeyCode::Esc => Action::Escape,
                KeyCode::Backspace => Action::Backspace,
                KeyCode::Delete => Action::Delete,
                KeyCode::Char(c) if !ctrl => Action::Char(c),
                _ => return None,
            })
        }
        Event::Paste(text) => Some(Action::Paste(text)),
        Event::Resize(w, h) => Some(Action::Resize(w, h)),
        Event::FocusGained | Event::FocusLost | Event::Mouse(_) => None,
    }
}
