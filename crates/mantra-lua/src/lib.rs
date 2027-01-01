//! The one Lua sandbox: Lua 5.4 with the `table`, `string`, `math` and `utf8` libraries and
//! nothing else. No `io`, `os`, `package`, `require`, `debug`, `coroutine`, `load`, `dofile` or
//! `loadfile`, so a script reads no file, starts no process, sees no clock or environment and
//! reaches no network. Each call has a budget of instructions and the state a limit of memory.
//!
//! Two things read it: the execution sites (`mantra-sites`: a profile's hooks, or a whole profile
//! written in Lua) and the model macros (`mantra-macros`, issue #19). Both run a script before any
//! numerical work and check what it answers against a typed contract. No numerical crate may
//! depend on this one (`only_the_cli_reaches_the_execution_sites_and_their_lua` holds it), so a
//! script can never become a likelihood, a derivative or an optimizer callback.
//!
//! What a script answers crosses as JSON ([`Sandbox::json_of`]): a table is an array or an object,
//! never both, and a function, a number that is not finite or a table inside itself is refused by
//! its path.

use mlua::{HookTriggers, IntoLua, Lua, LuaOptions, StdLib, Table, VmState};
use serde_json::{Map, Number};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub use mlua::{IntoLuaMulti, Value};

/// How deep a table that crosses to JSON may nest.
const MAX_DEPTH: usize = 128;
/// The instruction count is read once in this many instructions.
const HOOK_EVERY: u32 = 1000;

/// What a script may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub memory_bytes: usize,
    /// Thousands of instructions one call may run.
    pub kilo_instructions: u64,
}

impl Limits {
    /// 8 MiB and ten million instructions a call.
    pub const HOOK: Self = Self {
        memory_bytes: 8 << 20,
        kilo_instructions: 10_000,
    };
}

/// Whether a script may see what differs between two runs of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Determinism {
    /// Version 1 hooks: `math.random` and Lua's own order of `pairs`.
    Unchecked,
    /// `pairs` visits a table's keys in a fixed order (integers, then strings, each ascending),
    /// there is no `next`, `math.random` or `math.randomseed`, and a table or a function is
    /// written as the word for it, never as its address.
    Ordered,
}

/// The crate's embedded Lua, recorded by whatever a script produced.
pub fn lua_version() -> String {
    Lua::new_with(StdLib::NONE, LuaOptions::default())
        .and_then(|lua| lua.globals().get::<String>("_VERSION"))
        .unwrap_or_else(|_| "Lua 5.4".into())
}

pub struct Sandbox {
    lua: Lua,
    spent: Arc<AtomicU64>,
    /// What the script returned as it loaded.
    returned: Value,
}

/// The standard functions replaced: a protected call that caught the budget's own error would let
/// a script run on past it.
const PROTECTED: &str = r#"
local exhausted, raw_pcall, raw_xpcall, pack, unpack, raise = ...
local function through(...)
  if exhausted() then raise("the script ran past its instruction budget", 0) end
  return ...
end
function pcall(...) return through(raw_pcall(...)) end
function xpcall(...) return through(raw_xpcall(...)) end
"#;

const ORDERED: &str = r#"
local raw_next, sort, kind, raise, raw_tostring, meta, text, pack, unpack = ...
local format, find, gsub = text.format, text.find, text.gsub
local unnamed = { table = true, ["function"] = true, userdata = true, thread = true }
-- Lua writes such a value as its address, which is another in the next run.
function tostring(v)
  local own = meta(v)
  if unnamed[kind(v)] and not (kind(own) == "table" and own.__tostring) then return kind(v) end
  return raw_tostring(v)
end
local written = tostring
function text.format(pattern, ...)
  if find(gsub(pattern, "%%%%", ""), "%%[^%a]*p") then
    raise("string.format: `%p` is an address, which differs between runs", 2)
  end
  local given = pack(...)
  for i = 1, given.n do
    if unnamed[kind(given[i])] then given[i] = written(given[i]) end
  end
  return format(pattern, unpack(given, 1, given.n))
end
local rank = { number = 1, string = 2 }
function pairs(t)
  local keys = {}
  for key in raw_next, t do
    if not rank[kind(key)] then
      raise("pairs: a key that is a " .. kind(key) .. " has no order", 2)
    end
    keys[#keys + 1] = key
  end
  sort(keys, function(a, b)
    local ra, rb = rank[kind(a)], rank[kind(b)]
    if ra ~= rb then return ra < rb end
    return a < b
  end)
  local at = 0
  return function()
    at = at + 1
    local key = keys[at]
    if key ~= nil then return key, t[key] end
  end
end
"#;

impl Sandbox {
    /// Runs `source` (named `name` in its errors) once; its global functions are then callable.
    pub fn load(
        source: &str,
        name: &str,
        limits: Limits,
        determinism: Determinism,
    ) -> Result<Self, String> {
        Self::load_after("", source, name, limits, determinism)
    }

    /// [`Self::load`] with the host's own functions, `prelude`, defined before the script runs.
    pub fn load_after(
        prelude: &str,
        source: &str,
        name: &str,
        limits: Limits,
        determinism: Determinism,
    ) -> Result<Self, String> {
        let error = |e: mlua::Error| format!("{name}: {e}");
        let lua = Lua::new_with(
            StdLib::TABLE | StdLib::STRING | StdLib::MATH | StdLib::UTF8,
            LuaOptions::default(),
        )
        .map_err(error)?;
        let globals = lua.globals();
        for removed in [
            "dofile",
            "loadfile",
            "load",
            "require",
            "collectgarbage",
            "print",
        ] {
            globals.set(removed, Value::Nil).map_err(error)?;
        }
        let spent = Arc::new(AtomicU64::new(0));
        let budget = limits.kilo_instructions;
        let table: Table = globals.get("table").map_err(error)?;
        let exhausted = {
            let spent = spent.clone();
            lua.create_function(move |_, ()| Ok(spent.load(Ordering::Relaxed) > budget))
                .map_err(error)?
        };
        let get = |table: &Table, key: &str| table.get::<Value>(key).map_err(error);
        lua.load(PROTECTED)
            .call::<()>((
                exhausted,
                get(&globals, "pcall")?,
                get(&globals, "xpcall")?,
                get(&table, "pack")?,
                get(&table, "unpack")?,
                get(&globals, "error")?,
            ))
            .map_err(error)?;
        if determinism == Determinism::Ordered {
            lua.load(ORDERED)
                .call::<()>((
                    get(&globals, "next")?,
                    get(&table, "sort")?,
                    get(&globals, "type")?,
                    get(&globals, "error")?,
                    get(&globals, "tostring")?,
                    get(&globals, "getmetatable")?,
                    get(&globals, "string")?,
                    get(&table, "pack")?,
                    get(&table, "unpack")?,
                ))
                .map_err(error)?;
            globals.set("next", Value::Nil).map_err(error)?;
            let math: Table = globals.get("math").map_err(error)?;
            for removed in ["random", "randomseed"] {
                math.set(removed, Value::Nil).map_err(error)?;
            }
        }
        let empty = lua
            .create_function(|lua, ()| object_table(lua))
            .map_err(error)?;
        globals.set("empty_object", empty).map_err(error)?;
        lua.set_memory_limit(limits.memory_bytes).map_err(error)?;
        let counter = spent.clone();
        lua.set_hook(
            HookTriggers::new().every_nth_instruction(HOOK_EVERY),
            move |_, _| {
                if counter.fetch_add(1, Ordering::Relaxed) + 1 > budget {
                    Err(mlua::Error::runtime(
                        "the script ran past its instruction budget",
                    ))
                } else {
                    Ok(VmState::Continue)
                }
            },
        )
        .map_err(error)?;
        lua.load(prelude)
            .set_name("prelude")
            .exec()
            .map_err(error)?;
        let returned = lua
            .load(source)
            .set_name(name)
            .call(())
            .map_err(|e| format!("{name} did not load: {e}"))?;
        Ok(Self {
            lua,
            spent,
            returned,
        })
    }

    /// What a script that is data returns, as JSON.
    pub fn answer(
        source: &str,
        name: &str,
        limits: Limits,
        determinism: Determinism,
    ) -> Result<serde_json::Value, String> {
        let sandbox = Self::load(source, name, limits, determinism)?;
        Self::json_of(&sandbox.returned, name)
    }

    /// A global of the script.
    pub fn global(&self, name: &str) -> Result<Value, String> {
        self.lua
            .globals()
            .get(name)
            .map_err(|e| format!("{name}: {e}"))
    }

    /// Whether the script defines `name` as a function; something else under that name is an
    /// error, so a misspelt declaration is not read as an absent one.
    pub fn defines(&self, name: &str) -> Result<bool, String> {
        match self.global(name)? {
            Value::Function(_) => Ok(true),
            Value::Nil => Ok(false),
            other => Err(format!(
                "`{name}` is a {}, not a function",
                other.type_name()
            )),
        }
    }

    /// Calls the script's `name` with a budget of its own.
    pub fn call(&self, name: &str, arguments: impl IntoLuaMulti) -> Result<Value, String> {
        self.spent.store(0, Ordering::Relaxed);
        let function: mlua::Function = self
            .lua
            .globals()
            .get(name)
            .map_err(|e| format!("{name}: {e}"))?;
        function
            .call(arguments)
            .map_err(|e| format!("{name} failed: {e}"))
    }

    /// A JSON value as the script sees it; `null` is an absent entry.
    pub fn lua_of(&self, value: &serde_json::Value) -> Result<Value, String> {
        self.build(value).map_err(|e| e.to_string())
    }

    fn build(&self, value: &serde_json::Value) -> mlua::Result<Value> {
        match value {
            serde_json::Value::Null => Ok(Value::Nil),
            serde_json::Value::Bool(b) => Ok(Value::Boolean(*b)),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(i) => Ok(Value::Integer(i)),
                None => Ok(Value::Number(n.as_f64().unwrap_or(f64::NAN))),
            },
            serde_json::Value::String(s) => s.as_str().into_lua(&self.lua),
            serde_json::Value::Array(items) => {
                let table = self.lua.create_table()?;
                for (index, item) in items.iter().enumerate() {
                    table.raw_set(index + 1, self.build(item)?)?;
                }
                Ok(Value::Table(table))
            }
            serde_json::Value::Object(fields) => {
                let table = object_table(&self.lua)?;
                for (key, item) in fields {
                    table.raw_set(key.as_str(), self.build(item)?)?;
                }
                Ok(Value::Table(table))
            }
        }
    }

    /// What a script answered, as JSON. An empty table is an empty array, unless it came from
    /// [`Self::lua_of`] as an object or from the script's `empty_object()`. `what` names the
    /// value in an error, which gives the path inside it.
    pub fn json_of(value: &Value, what: &str) -> Result<serde_json::Value, String> {
        json_at(value, what, 0)
    }
}

/// The field of a metatable that says an empty table is an object, not a list.
const OBJECT: &str = "__mantra_object";

fn object_table(lua: &Lua) -> mlua::Result<Table> {
    let marker = lua.create_table()?;
    marker.raw_set(OBJECT, true)?;
    let table = lua.create_table()?;
    table.set_metatable(Some(marker))?;
    Ok(table)
}

fn is_marked_object(table: &Table) -> bool {
    table
        .metatable()
        .and_then(|marker| marker.raw_get::<bool>(OBJECT).ok())
        .unwrap_or(false)
}

fn json_at(value: &Value, path: &str, depth: usize) -> Result<serde_json::Value, String> {
    if depth > MAX_DEPTH {
        return Err(format!(
            "{path}: tables nest past {MAX_DEPTH} levels (a table inside itself?)"
        ));
    }
    match value {
        Value::Nil => Ok(serde_json::Value::Null),
        Value::Boolean(b) => Ok(serde_json::Value::Bool(*b)),
        Value::Integer(i) => Ok(serde_json::Value::Number((*i).into())),
        Value::Number(n) => Number::from_f64(*n)
            .map(serde_json::Value::Number)
            .ok_or_else(|| format!("{path}: {n} is not a finite number")),
        Value::String(s) => s
            .to_str()
            .map(|s| serde_json::Value::String(s.to_string()))
            .map_err(|_| format!("{path}: a string that is not UTF-8")),
        Value::Table(table) => {
            let length = table.raw_len();
            let mut fields = Map::new();
            let mut numbered = 0usize;
            for pair in table.pairs::<Value, Value>() {
                let (key, item) = pair.map_err(|e| format!("{path}: {e}"))?;
                match key {
                    Value::Integer(i) if i >= 1 && i as usize <= length => numbered += 1,
                    Value::String(key) => {
                        let key = key
                            .to_str()
                            .map_err(|_| format!("{path}: a key that is not UTF-8"))?
                            .to_string();
                        let item = json_at(&item, &format!("{path}.{key}"), depth + 1)?;
                        fields.insert(key, item);
                    }
                    Value::Integer(i) => {
                        return Err(format!(
                            "{path}: a list with a gap (it has an entry {i} and no entry before it)"
                        ))
                    }
                    other => {
                        return Err(format!(
                            "{path}: a key that is a {}; keys are names, or 1, 2, 3 ... of a list",
                            other.type_name()
                        ))
                    }
                }
            }
            if numbered > 0 && !fields.is_empty() {
                return Err(format!(
                    "{path}: a table is a list or has named fields, never both"
                ));
            }
            if !fields.is_empty() || (length == 0 && is_marked_object(table)) {
                return Ok(serde_json::Value::Object(fields));
            }
            if numbered != length {
                return Err(format!("{path}: a list with a gap"));
            }
            (1..=length)
                .map(|index| {
                    let item: Value = table
                        .raw_get(index)
                        .map_err(|e| format!("{path}[{index}]: {e}"))?;
                    json_at(&item, &format!("{path}[{index}]"), depth + 1)
                })
                .collect::<Result<Vec<_>, _>>()
                .map(serde_json::Value::Array)
        }
        other => Err(format!("{path}: a {} is not data", other.type_name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ordered(source: &str) -> Result<Sandbox, String> {
        Sandbox::load(source, "script", Limits::HOOK, Determinism::Ordered)
    }

    fn answer(source: &str) -> Result<serde_json::Value, String> {
        let sandbox = ordered(source)?;
        Sandbox::json_of(&sandbox.call("f", ())?, "f")
    }

    #[test]
    fn a_script_has_no_way_out_and_nothing_that_varies() {
        for reached in [
            "io.open('/etc/passwd')",
            "os.time()",
            "os.getenv('HOME')",
            "require('socket')",
            "dofile('/tmp/x.lua')",
            "load('return 1')()",
            "debug.getinfo(1)",
            "coroutine.create(f)",
            "package.path()",
            "math.random()",
            "next({})",
        ] {
            let error = ordered(reached).err().expect(reached);
            assert!(error.contains("did not load"), "{reached}: {error}");
        }
    }

    #[test]
    fn no_address_is_written() {
        // Two states of one process may give a table one address, and two processes do not.
        for written in [
            "tostring({})",
            "string.format('%s', {})",
            "('%s'):format({})",
        ] {
            let script = format!("function f() return {written} end");
            assert_eq!(answer(&script).unwrap(), json!("table"), "{written}");
        }
        let refused = answer("function f() return ('%% %-20p'):format({}) end").unwrap_err();
        assert!(refused.contains("address"), "{refused}");
        // What a script names itself it still writes, and every other value as Lua does.
        let script = "function f() local own = setmetatable({}, { __tostring = function() return 'x' end }) \
                      return tostring(own) .. ('|%s|%5.2f|%d|%%p|%s'):format(own, 1.5, 3, nil) end";
        assert_eq!(answer(script).unwrap(), json!("x|x| 1.50|3|%p|nil"));
    }

    #[test]
    fn a_budget_cannot_be_caught() {
        // Under the plain `pcall` each of these runs for ever: the budget's error is raised inside
        // the protected call, which hands it to the script as a value.
        for spin in [
            "function f() while true do pcall(function() while true do end end) end end",
            "function f() while true do xpcall(function() while true do end end, function() end) end end",
        ] {
            let error = answer(spin).unwrap_err();
            assert!(error.contains("instruction budget"), "{error}");
        }
        // An error of the script's own is still caught, with its results.
        assert_eq!(
            answer("function f() local ok, why = pcall(error, 'no', 0) return { ok, why, select('#', pcall(function() return 1, nil, nil end)) } end")
                .unwrap(),
            json!([false, "no", 4])
        );
    }

    #[test]
    fn memory_is_limited() {
        let error = answer(
            "function f() local t = {} for i = 1, 1e8 do t[i] = string.rep('x', 1000) end end",
        )
        .unwrap_err();
        assert!(error.contains("memory"), "{error}");
    }

    #[test]
    fn pairs_has_one_order() {
        let source = "function f() local t = {} for _, k in ipairs({'q','b','z','a','m','c','x','d'}) do t[k] = 1 end t[2] = 1 t[1] = 1 local out = {} for k in pairs(t) do out[#out + 1] = k end return out end";
        for _ in 0..20 {
            assert_eq!(
                answer(source).unwrap(),
                json!([1, 2, "a", "b", "c", "d", "m", "q", "x", "z"])
            );
        }
    }

    #[test]
    fn a_value_crosses_both_ways_or_is_refused_at_its_path() {
        let value = json!({
            "list": [1, 2.5, "three", true, [4]],
            "nested": {"a": {"b": -7}, "none": {}, "empty": []},
            "text": "µg/L"
        });
        assert_eq!(
            answer("function f() return { a = {}, b = empty_object() } end").unwrap(),
            json!({"a": [], "b": {}})
        );
        let sandbox = ordered("function f(v) return v end").unwrap();
        let back = sandbox.call("f", sandbox.lua_of(&value).unwrap()).unwrap();
        assert_eq!(Sandbox::json_of(&back, "v").unwrap(), value);
        for (body, said) in [
            ("{ a = { g = function() end } }", "f.a.g: a function"),
            ("{ a = { 1, x = 2 } }", "f.a: a table is a list or"),
            ("{ a = 0 / 0 }", "f.a: "),
            ("{ [true] = 1 }", "a key that is a boolean"),
            ("{ [7] = 1 }", "gap"),
            ("{ '\\xff' }", "f[1]: a string that is not UTF-8"),
        ] {
            let error = answer(&format!("function f() return {body} end")).unwrap_err();
            assert!(error.contains(said), "{body}: {error}");
        }
        let error = answer("function f() local t = {} t.t = t return t end").unwrap_err();
        assert!(error.contains("inside itself"), "{error}");
    }

    #[test]
    fn a_name_that_is_not_a_function_is_not_an_absent_one() {
        let sandbox = ordered("a = 3\nfunction b() end").unwrap();
        assert!(sandbox.defines("a").unwrap_err().contains("not a function"));
        assert!(sandbox.defines("b").unwrap());
        assert!(!sandbox.defines("c").unwrap());
        assert!(lua_version().starts_with("Lua 5.4"));
    }
}
