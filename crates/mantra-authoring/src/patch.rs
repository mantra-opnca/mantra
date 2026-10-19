//! RFC 6902 over the package document.

use serde_json::Value;

use crate::apply::Step;

// ---- RFC 6902 -------------------------------------------------------------------------------

fn pointer_tokens(path: &str) -> Step<Vec<String>> {
    if path.is_empty() {
        return Ok(Vec::new());
    }
    let rest = path
        .strip_prefix('/')
        .ok_or_else(|| format!("`{path}` is not a JSON pointer"))?;
    Ok(rest
        .split('/')
        .map(|t| t.replace("~1", "/").replace("~0", "~"))
        .collect())
}

fn parent_and_key<'a>(document: &'a mut Value, path: &str) -> Step<(&'a mut Value, String)> {
    let mut tokens = pointer_tokens(path)?;
    let key = tokens
        .pop()
        .ok_or_else(|| "the document root cannot be the target".to_string())?;
    let mut node = document;
    for token in &tokens {
        node = match node {
            Value::Object(map) => map
                .get_mut(token)
                .ok_or_else(|| format!("`{path}`: no member `{token}`"))?,
            Value::Array(items) => {
                let index: usize = token
                    .parse()
                    .map_err(|_| format!("`{path}`: `{token}` is not an index"))?;
                items
                    .get_mut(index)
                    .ok_or_else(|| format!("`{path}`: index {index} is out of range"))?
            }
            _ => return Err(format!("`{path}`: `{token}` is inside a scalar")),
        };
    }
    Ok((node, key))
}

fn pointer_add(document: &mut Value, path: &str, value: Value) -> Step<()> {
    let (parent, key) = parent_and_key(document, path)?;
    match parent {
        Value::Object(map) => {
            map.insert(key, value);
            Ok(())
        }
        Value::Array(items) => {
            if key == "-" {
                items.push(value);
                return Ok(());
            }
            let index: usize = key
                .parse()
                .map_err(|_| format!("`{path}`: `{key}` is not an index"))?;
            if index > items.len() {
                return Err(format!("`{path}`: index {index} is out of range"));
            }
            items.insert(index, value);
            Ok(())
        }
        _ => Err(format!("`{path}`: the parent is a scalar")),
    }
}

fn pointer_remove(document: &mut Value, path: &str) -> Step<Value> {
    let (parent, key) = parent_and_key(document, path)?;
    match parent {
        Value::Object(map) => map
            .remove(&key)
            .ok_or_else(|| format!("`{path}`: no member `{key}`")),
        Value::Array(items) => {
            let index: usize = key
                .parse()
                .map_err(|_| format!("`{path}`: `{key}` is not an index"))?;
            if index >= items.len() {
                return Err(format!("`{path}`: index {index} is out of range"));
            }
            Ok(items.remove(index))
        }
        _ => Err(format!("`{path}`: the parent is a scalar")),
    }
}

pub(crate) fn json_patch(document: &mut Value, patch: &[Value]) -> Step<()> {
    if patch.is_empty() {
        return Err("the patch is empty".into());
    }
    for (index, operation) in patch.iter().enumerate() {
        let op = operation["op"].as_str().unwrap_or("");
        let path = operation["path"]
            .as_str()
            .ok_or_else(|| format!("patch operation {index} has no path"))?;
        let value = || {
            operation
                .get("value")
                .cloned()
                .ok_or_else(|| format!("patch operation {index} ({op}) has no value"))
        };
        let from = || {
            operation["from"]
                .as_str()
                .ok_or_else(|| format!("patch operation {index} ({op}) has no from"))
        };
        match op {
            "add" => pointer_add(document, path, value()?)?,
            "remove" => {
                pointer_remove(document, path)?;
            }
            "replace" => {
                pointer_remove(document, path)?;
                pointer_add(document, path, value()?)?;
            }
            "move" => {
                let moved = pointer_remove(document, from()?)?;
                pointer_add(document, path, moved)?;
            }
            "copy" => {
                let copied = document
                    .pointer(from()?)
                    .cloned()
                    .ok_or_else(|| format!("patch operation {index}: nothing at from"))?;
                pointer_add(document, path, copied)?;
            }
            "test" => {
                if document.pointer(path) != Some(&value()?) {
                    return Err(format!("patch operation {index}: test at `{path}` failed"));
                }
            }
            other => return Err(format!("patch operation {index}: unknown op `{other}`")),
        }
    }
    Ok(())
}
