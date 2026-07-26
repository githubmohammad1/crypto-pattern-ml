import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def plot_confusion(symbol="BTCUSDT", timeframe="15m", horizon=5, threshold=0.003):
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

    model = joblib.load(MODELS_DIR / "rf_direction.pkl")

    df["prediction"] = model.predict(df[features])

    cm = confusion_matrix(df["target"], df["prediction"])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_confusion()
