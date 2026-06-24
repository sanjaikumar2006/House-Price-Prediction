import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)


def download_data():
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / "housing.csv"
    if not file_path.exists():
        import requests

        print(f"Downloading dataset to {file_path}...")
        response = requests.get(DATA_URL, timeout=30)
        response.raise_for_status()
        file_path.write_bytes(response.content)

    return file_path


def train_and_evaluate():
    data_path = download_data()
    df = pd.read_csv(data_path)

    # Simple preprocessing for a starter model
    df = df.dropna()
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        "r2": round(float(r2_score(y_test, preds)), 4),
    }

    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(model, ARTIFACT_DIR / "house_price_model.joblib")
    with open(ARTIFACT_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(X.columns.tolist(), f, indent=2)

    feature_importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": model.named_steps["randomforestregressor"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.head(20).to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance.head(10)["feature"], feature_importance.head(10)["importance"])
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "feature_importance.png")
    plt.close()

    print("Training complete.")
    print(json.dumps(metrics, indent=2))


def main():
    train_and_evaluate()


if __name__ == "__main__":
    main()
