//! Command templates: `{name}` placeholders filled with values quoted for a POSIX shell.

use std::collections::BTreeMap;

/// The placeholders a template names, in order; a `{` that is not closed is refused. `{{` and
/// `}}` are a literal brace.
pub fn placeholders(template: &str) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
            }
            '{' => {
                let mut name = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) if c.is_ascii_alphanumeric() || c == '_' => name.push(c),
                        Some(c) => return Err(format!("`{template}`: `{c}` inside a placeholder")),
                        None => return Err(format!("`{template}`: a `{{` is not closed")),
                    }
                }
                names.push(name);
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
            }
            _ => {}
        }
    }
    Ok(names)
}

/// A word quoted for a POSIX shell.
pub fn quote(word: &str) -> String {
    if !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=@+,%".contains(c))
    {
        return word.to_string();
    }
    format!("'{}'", word.replace('\'', "'\\''"))
}

/// Fills a template; a placeholder with no value is refused by name.
pub fn fill(template: &str, values: &BTreeMap<&str, String>) -> Result<String, String> {
    let mut out = String::new();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '{' => {
                let mut name = String::new();
                for c in chars.by_ref() {
                    if c == '}' {
                        break;
                    }
                    name.push(c);
                }
                let value = values
                    .get(name.as_str())
                    .ok_or_else(|| format!("`{template}`: no value for `{{{name}}}` here"))?;
                out.push_str(&quote(value));
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_is_filled_with_quoted_values_and_refuses_what_it_cannot_fill() {
        let values = BTreeMap::from([
            ("script", "/stage/fit-1/run.sh".to_string()),
            ("job_id", "fit-20261116-120000-abcd".to_string()),
            ("remote_dir", "/stage/a b/it's".to_string()),
        ]);
        assert_eq!(
            fill("sbatch --parsable -J {job_id} {script}", &values).unwrap(),
            "sbatch --parsable -J fit-20261116-120000-abcd /stage/fit-1/run.sh"
        );
        assert_eq!(
            fill("cd {remote_dir} && echo {{x}}", &values).unwrap(),
            "cd '/stage/a b/it'\\''s' && echo {x}"
        );
        assert!(fill("scancel {manager_id}", &values)
            .unwrap_err()
            .contains("no value for `{manager_id}`"));
        assert_eq!(
            placeholders("squeue -j {manager_id} -n {job_id}").unwrap(),
            vec!["manager_id", "job_id"]
        );
        assert!(placeholders("echo {open")
            .unwrap_err()
            .contains("not closed"));
        assert!(placeholders("echo {a b}")
            .unwrap_err()
            .contains("inside a placeholder"));
        assert_eq!(quote(""), "''");
        assert_eq!(quote("$(rm -rf /)"), "'$(rm -rf /)'");
    }
}
