-- What a language extension is written with (docs/model-text-extensions.md). It builds text: an
-- expression here is the words of one and how tightly its outermost operator binds.

local E = {}
E.__index = E

local function strength(text)
  local least, depth, quoted, before = 5, 0, false, nil
  for at = 1, #text do
    local c = text:sub(at, at)
    if quoted then
      quoted = c ~= '"'
    elseif c == '"' then
      quoted = true
    elseif c == "(" or c == "[" or c == "{" then
      depth = depth + 1
    elseif c == ")" or c == "]" or c == "}" then
      depth = depth - 1
    elseif depth == 0 then
      local exponent = (before == "e" or before == "E")
        and text:sub(1, at - 1):match("^[%d%.]+[eE]$") ~= nil
        or text:sub(1, at - 1):match("[^%w_%.][%d%.]+[eE]$") ~= nil
      if (c == "+" or c == "-") and not exponent then
        least = math.min(least, 1)
      elseif c == "*" or c == "/" then
        least = math.min(least, 2)
      elseif c == "^" then
        least = math.min(least, 4)
      end
    end
    before = c
  end
  return least
end

-- An expression from a name, a number or the words of one.
function expr(value)
  if getmetatable(value) == E then return value end
  if math.type(value) == "integer" then
    value = tostring(value)
  elseif type(value) == "number" then
    value = string.format("%.17g", value)
  elseif type(value) ~= "string" then
    error("expr: a " .. type(value) .. " is no expression", 2)
  end
  return setmetatable({ text = value, strength = strength(value) }, E)
end

local function inside(e, least)
  if e.strength < least then return "(" .. e.text .. ")" end
  return e.text
end

local function binary(sign, own, left, right)
  return function(a, b)
    a, b = expr(a), expr(b)
    local text = inside(a, left) .. " " .. sign .. " " .. inside(b, right)
    return setmetatable({ text = text, strength = own }, E)
  end
end

E.__add = binary("+", 1, 1, 2)
E.__sub = binary("-", 1, 1, 2)
E.__mul = binary("*", 2, 2, 3)
E.__div = binary("/", 2, 2, 3)
E.__pow = binary("^", 4, 5, 5)
E.__unm = function(a)
  return setmetatable({ text = "-" .. inside(expr(a), 3), strength = 1 }, E)
end
E.__tostring = function(a) return a.text end
E.__concat = function(a, b) return tostring(a) .. tostring(b) end

-- The lines a call writes, in order. `of` says what of the call a line comes from: a row's key,
-- or `cell(i, key)` for the i-th entry of its table.
local Out = {}
Out.__index = Out

function cell(entry, key) return { key = key, entry = entry } end

local function put(out, kind, text, of)
  if type(of) == "string" then of = { key = of } end
  out.lines[#out.lines + 1] = { kind = kind, text = text, of = of }
end

function Out:section(text, of) put(self, "section", tostring(text), of) end
function Out:group(text, of) put(self, "group", tostring(text), of) end
function Out:line(text, of) put(self, "row", tostring(text), of) end
function Out:row(key, value, of)
  put(self, "row", tostring(key) .. " = " .. tostring(value), of)
end

-- `NAME = VALUE [UNIT] DOMAIN`, a parameter's row.
function Out:parameter(name, value, unit, domain, of)
  self:row(name, tostring(value) .. " [" .. unit .. "] " .. domain, of)
end

-- What the program calls: `call` is the author's, its expressions and numbers made so.
function mantra_expand(call, kinds)
  local function read(values)
    for key, value in pairs(values) do
      if kinds[key] == "expression" or kinds[key] == "number" then values[key] = expr(value) end
    end
  end
  read(call.rows)
  for _, entry in ipairs(call.entries) do read(entry) end
  local out = setmetatable({ lines = {} }, Out)
  expand(out, call)
  return out.lines
end
