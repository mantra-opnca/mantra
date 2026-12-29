-- One more peripheral compartment for a mammillary disposition.
api_version = 1

module = {
  id = "peripheral",
  version = "2.1.0",
  description = "One more peripheral compartment",
  component_kinds = { "mammillary_linear" },
  arguments = {
    { name = "clearance", type = "number", unit = "L/h", description = "Intercompartmental clearance" },
    { name = "volume", type = "number", unit = "L", description = "Peripheral volume" },
  },
}

function expand(context, arguments)
  local ns = context.namespace
  local operations = {}
  for _, declared in ipairs {
    { word = "Q", value = arguments.clearance, unit = "L/h" },
    { word = "V", value = arguments.volume, unit = "L" },
  } do
    local id = ns .. "_" .. declared.word
    operations[#operations + 1] = { kind = "add_parameter", id = id, value = declared.value,
      unit = declared.unit, domain = "positive", role = "structural" }
    operations[#operations + 1] = { kind = "add_individual", id = id .. "_i", unit = declared.unit,
      expression = { expression_text = id } }
  end
  local component = context.model.components[1]
  component.peripherals[#component.peripherals + 1] =
    { clearance = ns .. "_Q_i", volume = ns .. "_V_i" }
  operations[#operations + 1] = { kind = "set_component", component = component }
  return operations
end
