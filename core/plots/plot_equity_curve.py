import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def plot_equity(symbol="BTCUSDT", timeframe="15m", fee=0.0005):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv", parse_dates=["timestamp"])
    model = joblib.load(MODELS_DIR / "rf_direction.pkl")

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal"
    ]

    df["prediction"] = model.predict(df[features])

    balance = 1000
    position = 0
    entry_price = 0
    size = 0
    equity_curve = []

    for i in range(len(df)):
        row = df.iloc[i]

        if position == 0:
            if row["prediction"] == 1:
                position = 1
                entry_price = row["close"]
                size = balance / entry_price
                balance -= balance * fee
        else:
            if row["prediction"] == 0:
                exit_price = row["close"]
                balance = size * exit_price
                balance -= balance * fee
                position = 0
                size = 0

        # حساب القيمة الحالية
        if position == 1:
            equity_curve.append(size * row["close"])
        else:
            equity_curve.append(balance)

    plt.figure(figsize=(14, 6))
    plt.plot(df["timestamp"], equity_curve, label="Equity Curve", color="blue")
    plt.title("Equity Curve Over Time")
    plt.xlabel("Time")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_equity()
