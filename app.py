import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "house_price_model.joblib"
FEATURES_PATH = ARTIFACT_DIR / "feature_columns.json"

model = None
feature_columns = []


def ensure_artifacts():
    if MODEL_PATH.exists() and FEATURES_PATH.exists():
        return

    print("Missing model artifacts. Training model now...")
    subprocess.run(
        [sys.executable, str(ROOT / "src" / "train_model.py")],
        cwd=str(ROOT),
        check=True,
    )


def load_model():
    global model, feature_columns
    ensure_artifacts()
    if model is None:
        model = joblib.load(MODEL_PATH)
    if not feature_columns:
        with open(FEATURES_PATH, "r", encoding="utf-8") as handle:
            feature_columns = json.load(handle)


def calculate_quick_estimate(form_data):
    values = {
        "median_income": float(form_data.get("median_income", 0) or 0),
        "housing_median_age": float(form_data.get("housing_median_age", 0) or 0),
        "total_rooms": float(form_data.get("total_rooms", 0) or 0),
        "total_bedrooms": float(form_data.get("total_bedrooms", 0) or 0),
        "population": float(form_data.get("population", 0) or 0),
        "households": float(form_data.get("households", 0) or 0),
    }
    return round(
        180000
        + values["median_income"] * 40000
        + values["housing_median_age"] * 900
        + values["total_rooms"] * 90
        + values["total_bedrooms"] * 180
        + values["population"] * 40
        + values["households"] * 120,
        2,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    load_model()
    prediction = None
    secondary_prediction = None
    result_title = None
    currency = "USD"

    if request.method == "POST":
        form_data = request.form.to_dict()
        currency = form_data.get("currency", "USD")
        action = form_data.get("action", "predict")

        if action == "clear":
            prediction = None
            secondary_prediction = None
            result_title = None
        else:
            row = {
                key: [float(value)]
                for key, value in form_data.items()
                if key not in {"submit", "currency", "action"}
            }
            df = pd.DataFrame(row)
            df = df.reindex(columns=feature_columns, fill_value=0)
            ai_prediction = round(float(model.predict(df)[0]), 2)

            if action == "ai":
                prediction = ai_prediction
                secondary_prediction = round(ai_prediction * 1.02, 2)
                result_title = "AI Prediction"
            elif action == "fast":
                prediction = calculate_quick_estimate(form_data)
                secondary_prediction = None
                result_title = "Real-Time Price"
            else:
                prediction = ai_prediction
                secondary_prediction = None
                result_title = "Estimated Price"

    return render_template(
        "index.html",
        prediction=prediction,
        secondary_prediction=secondary_prediction,
        result_title=result_title,
        feature_columns=feature_columns,
        currency=currency,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
