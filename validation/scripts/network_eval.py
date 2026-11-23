"""A declared network evaluated in NumPy from a model package's `scientific_model` (issue #103),
for drawing a fitted network's learned function. Written from `docs/neural-networks.md`, not from
MANTRA's evaluator; `neural_prediction_evidence.py` holds it to MANTRA's typical predictions."""

import numpy as np

ACTIVATIONS = {
    "identity": lambda z: z,
    "tanh": np.tanh,
    "expit": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "softplus": lambda z: np.logaddexp(0.0, z),
}


def evaluate(scientific_model, network_id, inputs):
    """The network's outputs, `(n, outputs)`, at `inputs` `(n, k)` in the inputs' declared units,
    with the parameter values `scientific_model` holds."""
    values = {p["id"]: p["value"] for p in scientific_model["parameters"]}
    network = next(n for n in scientific_model["networks"] if n["id"] == network_id)

    def slot(entry):
        return values[entry["parameter"]] if "parameter" in entry else entry["constant"]

    x = np.atleast_2d(np.asarray(inputs, dtype=float))
    centers = np.array([i["center"] for i in network["inputs"]])
    scales = np.array([i["scale"] for i in network["inputs"]])
    h = (x - centers) / scales
    for layer in network["layers"]:
        if layer.get("skip_from") is not None:
            raise NotImplementedError("skip connections are not drawn by this evaluator")
        width, fan_in = layer["width"], h.shape[1]
        weights = np.array([slot(s) for s in layer["weights"]]).reshape(width, fan_in)
        z = h @ weights.T
        if layer.get("bias"):
            z = z + np.array([slot(s) for s in layer["bias"]])
        h = ACTIVATIONS[layer["activation"]](z)
    outputs = []
    for k, output in enumerate(network["outputs"]):
        y = h[:, k] if output["transform"] == "identity" else np.logaddexp(0.0, h[:, k])
        outputs.append(output.get("offset", 0.0) + output["scale"] * y)
    return np.stack(outputs, axis=1)
