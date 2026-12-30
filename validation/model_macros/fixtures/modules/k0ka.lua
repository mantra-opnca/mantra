-- Parallel zero- and first-order absorption (K0KA) for a mammillary disposition.
--
-- A fraction of each dose enters the central compartment at a constant rate over a duration, the
-- rest first-order; both start after a lag. The module declares the four parameters, the
-- between-subject variances it is given, and the component's absorption submodel. It writes no
-- formula of the kernel: the closed form is MANTRA's own.
api_version = 1

module = {
  id = "k0ka",
  version = "1.0.0",
  description = "Parallel zero- and first-order absorption after a lag",
  component_kinds = { "mammillary_linear" },
  arguments = {
    { name = "component", type = "declaration", description = "The component to dose" },
    { name = "block", type = "declaration", description = "The random-effect block its effects join" },
    { name = "fraction", type = "number", unit = "1", description = "Zero-order share of the dose" },
    { name = "duration", type = "number", unit = "h", description = "Zero-order duration" },
    { name = "rate", type = "number", unit = "1/h", description = "First-order rate constant" },
    { name = "lag", type = "number", unit = "h", description = "Lag before both" },
    { name = "duration_variance", type = "number", unit = "1", default = 0,
      description = "Variance of the duration's log-normal effect; 0 for none" },
    { name = "rate_variance", type = "number", unit = "1", default = 0,
      description = "Variance of the rate's log-normal effect; 0 for none" },
  },
}

function expand(context, arguments)
  local ns = context.namespace
  local operations = {}
  local function add(operation) operations[#operations + 1] = operation end

  local function quantity(word, value, unit, domain, variance)
    local id = ns .. "_" .. word
    add { kind = "add_parameter", id = id, value = value, unit = unit, domain = domain,
          role = "structural" }
    local text = id
    if variance > 0 then
      local effect = ns .. "_ETA_" .. word
      add { kind = "add_random_effect", effect = effect, block = arguments.block, variance = variance }
      text = id .. " * exp(" .. effect .. ")"
    end
    add { kind = "add_individual", id = id .. "_i", unit = unit,
          expression = { expression_text = text } }
    return { source = "individual", id = id .. "_i" }
  end

  local fraction = quantity("FK0", arguments.fraction, "1",
    { bounded = { lower = 0, upper = 1 } }, 0)
  local duration = quantity("TK0", arguments.duration, "h", "positive", arguments.duration_variance)
  local rate = quantity("KA", arguments.rate, "1/h", "positive", arguments.rate_variance)
  local lag = quantity("TLAG", arguments.lag, "h", "positive", 0)

  local component = context.model.components[1]
  if component.id ~= arguments.component then
    error("the model's component is " .. component.id .. ", not " .. arguments.component, 0)
  end
  component.dosing = {
    mode = "absorption",
    model = {
      model = "k0ka",
      amount = { source = "event" },
      zero_order_fraction = fraction,
      duration = duration,
      rate = rate,
      lag = lag,
      bioavailability = { source = "literal", value = 1.0 },
    },
  }
  add { kind = "set_component", component = component }
  return operations
end
