"""Train the CMP6010 benchmark and export metrics and portable inference models."""

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
TARGET = {"good": 0, "bad": 1}
FEATURES = (
    "Age", "Sex", "Job", "Housing", "Saving accounts", "Checking account",
    "Credit amount", "Duration", "Purpose",
)
ACCOUNTS = ("Saving accounts", "Checking account")
CATEGORIES = ("Sex", "Job", "Housing", *ACCOUNTS, "Purpose")
NUMBERS = ("Age", "Credit amount", "Duration")
DATA_REL = Path("data/german_credit_data.csv")
HERE = Path(__file__).resolve().parent
DEMO = {
    "Short term": dict(zip(FEATURES, (42, "female", "2", "own", "rich", "rich", 1200, 12, "radio/TV"))),
    "Long term": dict(zip(FEATURES, (23, "male", "2", "rent", "little", "little", 9000, 48, "car"))),
}


def find_dataset():
    return HERE / DATA_REL


def read_dataset(path):
    data = pd.read_csv(path).loc[:, lambda frame: ~frame.columns.str.match(r"^Unnamed:|^index$")]
    if set(data.columns) != {*FEATURES, "Risk"} or set(data["Risk"]) != set(TARGET):
        raise ValueError("Expected the German credit CSV with nine predictors and good/bad risk labels.")
    for column in NUMBERS:
        if not np.isfinite(data[column]).all() or (data[column] < 1).any():
            raise ValueError(f"{column} requires finite positive values.")
    for column in CATEGORIES:
        data[column] = data[column].astype("string")
    return data


def fit_preprocessing(raw):
    # Fit the vocabulary and fill values on the current training partition only.
    modes = {column: str(raw[column].mode().iloc[0]) for column in ACCOUNTS}
    encoders = {
        column: LabelEncoder().fit(raw[column].dropna().to_numpy(dtype=str))
        for column in CATEGORIES
    }
    return modes, encoders


def transform(raw, modes, encoders):
    encoded = raw.loc[:, list(FEATURES)].copy()
    for column, mode in modes.items():
        encoded[column] = encoded[column].fillna(mode)
    for column, encoder in encoders.items():
        # The benchmark contains no held-out categories absent from training.
        encoded[column] = encoder.transform(encoded[column].to_numpy(dtype=str))
    return encoded


def model_set():
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=SEED),
        ),
    }


def metrics(y, probability, predicted):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "brier": brier_score_loss(y, probability),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "cost_5_to_1": int(5 * fn + fp),
    }


def fit_recording_warnings(model, x, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    return [str(item.message) for item in caught]


def audit_groups(raw, y, predicted):
    groups = {
        **{str(sex): raw["Sex"].eq(sex) for sex in sorted(raw["Sex"].unique())},
        "Age under 25": raw["Age"].lt(25),
        "Age 25 and above": raw["Age"].ge(25),
    }
    audit = {}
    for group, mask in groups.items():
        tn, fp, fn, tp = confusion_matrix(y[mask], predicted[mask.to_numpy()], labels=[0, 1]).ravel()
        audit[group] = {
            "n": int(mask.sum()), "bad": int(tp + fn), "tp": int(tp), "fp": int(fp),
            "recall": float(tp / (tp + fn)) if tp + fn else None,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        }
    return audit


def export_tree(model):
    tree = model.tree_
    counts = tree.value[:, 0, :]
    return {
        "left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
        "bad": (counts[:, 1] / counts.sum(axis=1)).tolist(),
    }


def export_model(model):
    if isinstance(model, DecisionTreeClassifier):
        return {"trees": [export_tree(model)]}
    if isinstance(model, RandomForestClassifier):
        return {"trees": [export_tree(tree) for tree in model.estimators_]}
    scaler, mlp = model.steps[0][1], model.steps[1][1]
    return {
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "weights": [layer.tolist() for layer in mlp.coefs_],
        "bias": [layer.tolist() for layer in mlp.intercepts_],
    }


def benchmark(data, dataset_sha256):
    raw = data.loc[:, list(FEATURES)]
    target = data["Risk"].map(TARGET)
    raw_train, raw_test, y_train, y_test = train_test_split(
        raw, target, test_size=0.20, stratify=target, random_state=SEED,
    )
    modes, encoders = fit_preprocessing(raw_train)
    x_train = transform(raw_train, modes, encoders)
    x_test = transform(raw_test, modes, encoders)

    # Out-of-fold forest scores select one illustrative operating threshold.
    forest_oof = np.empty(len(raw_train))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {name: [] for name in model_set()}
    for train, valid in folds.split(raw_train, y_train):
        fold_train, fold_valid = raw_train.iloc[train], raw_train.iloc[valid]
        fold_y_train, fold_y_valid = y_train.iloc[train], y_train.iloc[valid]
        fold_modes, fold_encoders = fit_preprocessing(fold_train)
        fold_x_train = transform(fold_train, fold_modes, fold_encoders)
        fold_x_valid = transform(fold_valid, fold_modes, fold_encoders)
        for name, model in model_set().items():
            messages = fit_recording_warnings(model, fold_x_train, fold_y_train)
            score = model.predict_proba(fold_x_valid)[:, 1]
            cv[name].append({
                "roc_auc": roc_auc_score(fold_y_valid, score),
                "recall": recall_score(fold_y_valid, model.predict(fold_x_valid)),
                "warnings": messages,
            })
            if name == "Random Forest":
                forest_oof[valid] = score

    candidates = np.linspace(0, 1, 101)
    oof_cost = [5 * np.sum((y_train == 1) & (forest_oof < t))
                + np.sum((y_train == 0) & (forest_oof >= t)) for t in candidates]
    minimum = min(oof_cost)
    threshold = float(max(t for t, cost in zip(candidates, oof_cost) if cost == minimum))
    results = {
        "dataset_sha256": dataset_sha256,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "rows": len(data), "features": list(FEATURES),
        "class_counts": data["Risk"].value_counts().to_dict(),
        "missing": {column: int(raw[column].isna().sum()) for column in FEATURES},
        "duplicates_including_target": int(data.duplicated().sum()),
        "skew": raw[list(NUMBERS)].skew().to_dict(),
        "numeric_summary": raw[list(NUMBERS)].describe().to_dict(),
        "modes": modes, "partition": {"train": len(x_train), "test": len(x_test),
                                     "train_bad": int(y_train.sum()), "test_bad": int(y_test.sum())},
        "cv": cv, "models": {}, "roc": {}, "forest_threshold": threshold,
        "forest_oof_cost": int(minimum),
        "majority_baseline": metrics(y_test, np.zeros(len(y_test)), np.zeros(len(y_test))),
        "all_review_cost": int(len(y_test) - y_test.sum()),
    }
    artifact = {
        "schema": 1, "dataset_sha256": dataset_sha256, "features": list(FEATURES),
        "categories": {column: encoder.classes_.tolist() for column, encoder in encoders.items()},
        "ranges": {column: [int(raw_train[column].min()), int(raw_train[column].max()),
                            int(raw_train[column].median())] for column in NUMBERS},
        "modes": modes, "models": {}, "demo_profiles": DEMO, "forest_threshold": threshold,
    }
    for name, model in model_set().items():
        messages = fit_recording_warnings(model, x_train, y_train)
        scores = model.predict_proba(x_test)[:, 1]
        predicted = model.predict(x_test)
        results["models"][name] = {
            **metrics(y_test, scores, predicted), "warnings": messages,
            "train": metrics(y_train, model.predict_proba(x_train)[:, 1], model.predict(x_train)),
        }
        fpr, tpr, _ = roc_curve(y_test, scores)
        results["roc"][name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        artifact["models"][name] = export_model(model)
        if name == "Random Forest":
            cost_flags = (scores >= threshold).astype(int)
            results["forest_cost_rule"] = metrics(y_test, scores, cost_flags)
            results["fairness_default"] = audit_groups(raw_test, y_test, predicted)
            results["fairness_cost_rule"] = audit_groups(raw_test, y_test, cost_flags)
            importance = permutation_importance(
                model, x_test, y_test, scoring="roc_auc", n_repeats=30, random_state=SEED,
            )
            results["forest_importance"] = {
                col: {"impurity": float(mdi), "permutation_mean": float(mean),
                      "permutation_sd": float(sd)}
                for col, mdi, mean, sd in zip(FEATURES, model.feature_importances_,
                                              importance.importances_mean, importance.importances_std)
            }
    return results, artifact


def write_json(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as staged:
        json.dump(data, staged, indent=2 if path.name.startswith("benchmark") else None, allow_nan=False)
        staged.write("\n")
        temp = Path(staged.name)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=find_dataset())
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    data = read_dataset(args.data)
    results, artifact = benchmark(data, hashlib.sha256(args.data.read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "benchmark_results.json", results)
    write_json(args.output_dir / "model_bundle.json", artifact)
    print(f"Rows: {results['rows']} | Predictors: {len(FEATURES)} | Positive class: bad")
    print(f"Partition: {results['partition']} | Training modes: {results['modes']}")
    for name, score in results["models"].items():
        print(f"{name:14} Accuracy={score['accuracy']:.4f} Precision={score['precision']:.4f} "
              f"Recall={score['recall']:.4f} F1={score['f1']:.4f} ROC-AUC={score['roc_auc']:.4f}")
        print(f"  Confusion matrix [good, bad]: {score['confusion_matrix']} | 5:1 cost={score['cost_5_to_1']}")
        for message in score["warnings"]:
            print(f"  Fit warning: {message}")
    print(f"Forest cost rule at {results['forest_threshold']:.2f}: {results['forest_cost_rule']}")
    print(f"Artifacts written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
