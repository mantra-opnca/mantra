"""The hybrid neural ODE of `fixtures/neural_hybrid_ode.model.json` with wider and deeper tanh layers.

The package's own two inputs and one output are kept; every weight is drawn once from a seeded
Glorot-uniform law, so a case is the same bytes wherever it is written.

    python3 validation/accelerator_g3/neural_case.py OUT_DIRECTORY --width 16 --layers 2
"""

import argparse
import json
import math
import pathlib
import random
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]


def widen(model, width, layers, seed=88):
    science = model["scientific_model"]
    network = science["networks"][0]
    network.pop("initialization", None)
    old = {slot["parameter"] for layer in network["layers"]
           for slot in layer["weights"] + layer["bias"] if "parameter" in slot}
    science["parameters"] = [p for p in science["parameters"] if p["id"] not in old]
    draws = random.Random(seed)
    sizes = [len(network["inputs"])] + [width] * layers + [len(network["outputs"])]
    network["layers"] = []
    for at, (into, out) in enumerate(zip(sizes, sizes[1:]), start=1):
        bound = math.sqrt(6.0 / (into + out))

        def slot(name, value):
            science["parameters"].append({"id": name, "domain": "real", "role": "structural",
                                          "unit": {"symbol": "1"}, "value": value})
            return {"parameter": name}

        network["layers"].append({
            "kind": "dense", "width": out,
            "activation": "tanh" if at <= layers else "identity",
            "weights": [slot(f"FLUX_L{at}_W{j}_{k}", round(draws.uniform(-bound, bound), 6))
                        for j in range(out) for k in range(into)],
            "bias": [slot(f"FLUX_L{at}_B{j}", 0.0) for j in range(out)]})
    return model


def write(directory, width, layers):
    directory.mkdir(parents=True, exist_ok=True)
    fixture = ROOT / "fixtures" / "neural_hybrid_ode.model.json"
    model = widen(json.loads(fixture.read_text()), width, layers)
    (directory / "model.json").write_bytes((json.dumps(model, indent=1) + "\n").encode())
    shutil.copy(ROOT / "fixtures" / "neural_hybrid_ode.events.json", directory / "events.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--layers", type=int, default=2)
    arguments = parser.parse_args()
    write(arguments.directory, arguments.width, arguments.layers)
