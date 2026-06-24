# House Price Prediction Project

This project trains a machine learning model to predict house prices using the California housing dataset.

## Structure
- `main.py` runs the full training workflow.
- `src/train_model.py` loads data, trains a regression model, evaluates it, and saves outputs.
- `artifacts/` stores the trained model and evaluation files.

## Setup
1. Create and activate a Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the training script:
   ```bash
   python main.py
   ```

## Outputs
The script creates:
- `artifacts/house_price_model.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.csv`
- `artifacts/feature_importance.png`
