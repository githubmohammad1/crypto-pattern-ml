# core/decision_engine.py
from pathlib import Path
import pandas as pd
import joblib

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def load_model():
    model_path = MODELS_DIR / "rf_direction.pkl"
    model = joblib.load(model_path)
    return model

def decide_action(latest_row, model):
    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal",
        "doji", "engulfing"
    ]

    X = pd.DataFrame([latest_row[features].values], columns=features)
    pred = model.predict(X)[0]

    if pred == 1:
        return "BUY"
    else:
        return "SELL"
