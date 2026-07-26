import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def plot_model_comparison(symbol="BTCUSDT", timeframe="15m", horizon=5, threshold=0.003):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv")

    # Recompute target (because processed file does NOT contain it)
    df["future_price"] = df["close"].shift(-horizon)
    df["return"] = (df["future_price"] - df["close"]) / df["close"]
    df["target"] = (df["return"] > threshold).astype(int)
    df.dropna(inplace=True)

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal",
        "doji", "engulfing"
    ]

    X = df[features]
    y = df["target"]

    # Load models
    rf = joblib.load(MODELS_DIR / "rf_direction.pkl")
    logreg = joblib.load(MODELS_DIR / "baseline_logreg.pkl")

    # Predictions
    y_pred_rf = rf.predict(X)
    y_pred_lr = logreg.predict(X)

    # Metrics
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

    rf_scores = [
        accuracy_score(y, y_pred_rf),
        precision_score(y, y_pred_rf),
        recall_score(y, y_pred_rf),
        f1_score(y, y_pred_rf)
    ]

    lr_scores = [
        accuracy_score(y, y_pred_lr),
        precision_score(y, y_pred_lr),
        recall_score(y, y_pred_lr),
        f1_score(y, y_pred_lr)
    ]

    # Plot
    x = range(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([p - width/2 for p in x], lr_scores, width=width, label="Logistic Regression", color="orange")
    plt.bar([p + width/2 for p in x], rf_scores, width=width, label="Random Forest", color="blue")

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("Model Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_model_comparison()
