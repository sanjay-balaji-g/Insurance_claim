"""Train and use insurance claim approval classification models.

This is an educational demonstration based on the supplied CSV. Predictions
must not be used as real insurance decisions.
"""
import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "insurance_claim_approval.csv"
MODEL_PATH = ROOT / "insurance_claim_model.joblib"
METRICS_PATH = ROOT / "model_metrics.json"

FEATURES = ["age", "claim_amount", "accident_type"]
TARGET = "approved"
NUMERIC_FEATURES = ["age", "claim_amount"]
CATEGORICAL_FEATURES = ["accident_type"]


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read, clean and validate the supplied CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"claim_id", *FEATURES, TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.drop_duplicates().drop_duplicates(subset=["claim_id"]).copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET])
    if df.empty:
        raise ValueError("No valid records remain after cleaning.")
    if not set(df[TARGET].unique()).issubset({0, 1}) or df[TARGET].nunique() != 2:
        raise ValueError("'approved' must contain both 0 and 1 only.")
    if (df["age"] <= 0).any():
        raise ValueError("Age must be greater than zero.")
    if (df["claim_amount"] < 0).any():
        raise ValueError("Claim amount cannot be negative.")
    df["accident_type"] = df["accident_type"].astype(str).str.strip().str.lower()
    if df["accident_type"].eq("").any():
        raise ValueError("Accident type cannot be blank.")
    return df


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def make_models() -> dict[str, Pipeline]:
    return {
        "Decision Tree": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                random_state=42, n_jobs=-1
            )),
        ]),
    }


def train_and_evaluate() -> dict[str, Any]:
    df = load_dataset()
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    results = {}
    fitted_models = {}
    for name, pipeline in make_models().items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_test, predictions, labels=[0, 1],
                target_names=["Rejected (0)", "Approved (1)"],
                output_dict=True, zero_division=0
            ),
        }
        fitted_models[name] = pipeline

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    joblib.dump({
        "model": fitted_models[best_name],
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
    }, MODEL_PATH)
    output = {
        "dataset_rows_after_cleaning": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "models": results,
        "selected_model_by_roc_auc": best_name,
        "warning": "Educational demonstration only. Not validated for real insurance decisions.",
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
    for name, metrics in results.items():
        print(f"{name}: accuracy={metrics['accuracy']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
    print(f"Selected model: {best_name}")
    print(f"Saved: {MODEL_PATH.name} and {METRICS_PATH.name}")
    print(output["warning"])
    return output


def predict_claim(age: float, claim_amount: float, accident_type: str) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 'python 1.py train' first.")
    if age <= 0 or claim_amount < 0 or not accident_type.strip():
        raise ValueError("Provide age > 0, claim amount >= 0, and an accident type.")
    saved = joblib.load(MODEL_PATH)
    model: Pipeline = saved["model"]
    sample = pd.DataFrame([{
        "age": age,
        "claim_amount": claim_amount,
        "accident_type": accident_type.strip().lower(),
    }])
    prediction = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities[list(model.classes_).index(prediction)])
    print(f"Model estimate: {'Approved' if prediction == 1 else 'Rejected'}")
    print(f"Model confidence: {confidence:.1%}")
    print("This is an educational estimate, not an actual claim decision.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Insurance claim ML demonstration")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Train and evaluate models")
    predict_parser = commands.add_parser("predict", help="Predict an example claim")
    predict_parser.add_argument("--age", type=float, required=True)
    predict_parser.add_argument("--claim-amount", type=float, required=True)
    predict_parser.add_argument("--accident-type", required=True)
    args = parser.parse_args()
    if args.command == "train":
        train_and_evaluate()
    else:
        predict_claim(args.age, args.claim_amount, args.accident_type)


if __name__ == "__main__":
    main()
