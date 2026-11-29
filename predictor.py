"""Input validation and standard-library model inference for the Streamlit app."""

import json
import math
import struct
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
MISSING = "Not recorded"
DEFAULT_MODEL = "Random Forest"


def load_bundle(path=SOURCE / "model_bundle.json"):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if bundle["schema"] != 1:
        raise ValueError("Unsupported model format. Regenerate the bundle with train_models.py.")
    return bundle


def form_options(bundle, field):
    values = bundle["categories"][field]
    return [*values, MISSING] if field in bundle["modes"] else values


def encode(bundle, record):
    vector = []
    for field in bundle["features"]:
        raw = record[field]
        if field in bundle["categories"]:
            if field in bundle["modes"] and raw in (None, MISSING, ""):
                raw = bundle["modes"][field]
            categories = bundle["categories"][field]
            if str(raw) not in categories:
                raise ValueError(f"Choose a supported value for {field}.")
            vector.append(float(categories.index(str(raw))))
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Enter a whole number for {field}.") from None
        lower, upper, _ = bundle["ranges"][field]
        if not value.is_integer() or not lower <= value <= upper:
            raise ValueError(f"{field} must be a whole number from {lower:,} to {upper:,}.")
        vector.append(value)
    return vector


def tree_score(tree, vector):
    node = 0
    while tree["left"][node] >= 0:
        feature = tree["feature"][node]
        branch = "left" if vector[feature] <= tree["threshold"][node] else "right"
        node = tree[branch][node]
    return tree["bad"][node]


def mlp_score(model, vector):
    layer = [(value - mean) / scale
             for value, mean, scale in zip(vector, model["mean"], model["scale"])]
    for weights, biases in zip(model["weights"][:-1], model["bias"][:-1]):
        layer = [max(0.0, sum(value * weight for value, weight in zip(layer, column)) + bias)
                 for column, bias in zip(zip(*weights), biases)]
    logit = sum(value * row[0] for value, row in zip(layer, model["weights"][-1]))
    logit += model["bias"][-1][0]
    exponential = math.exp(-abs(logit))
    return 1 / (1 + exponential) if logit >= 0 else exponential / (1 + exponential)


def predict(bundle, model_name, record, cost_rule=False):
    model = bundle["models"][model_name]
    vector = encode(bundle, record)
    if "trees" in model:
        # sklearn tree estimators compare float32 input against stored float64 thresholds.
        vector = struct.unpack(f"{len(vector)}f", struct.pack(f"{len(vector)}f", *vector))
        probability = sum(tree_score(tree, vector) for tree in model["trees"]) / len(model["trees"])
    else:
        probability = mlp_score(model, vector)
    if model_name == DEFAULT_MODEL and cost_rule:
        cutoff = bundle["forest_threshold"]
        flagged = probability >= cutoff
    else:
        cutoff = 0.5
        flagged = probability > cutoff
    return {"score": probability, "threshold": cutoff, "flagged": flagged}


def result_title(result):
    return "Higher risk · review flag" if result["flagged"] else "Lower risk · no flag"
