import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def plot_signals(symbol="BTCUSDT", timeframe="15m"):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv", parse_dates=["timestamp"])
    model = joblib.load(MODELS_DIR / "rf_direction.pkl")

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal"
    ]

    df["prediction"] = model.predict(df[features])

    plt.figure(figsize=(15, 8))
    plt.plot(df["timestamp"], df["close"], label="Close Price", color="black")

    # BUY signals
    buys = df[df["prediction"] == 1]
    plt.scatter(buys["timestamp"], buys["close"], marker="^", color="green", label="BUY", s=80)

    # SELL signals
    sells = df[df["prediction"] == 0]
    plt.scatter(sells["timestamp"], sells["close"], marker="v", color="red", label="SELL", s=80)

    plt.title("Price with BUY/SELL Signals")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_signals()
