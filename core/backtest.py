from pathlib import Path
import pandas as pd
import joblib

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def backtest(symbol="BTCUSDT", timeframe="15m", horizon=5, fee=0.0005):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv", parse_dates=["timestamp"])

    model = joblib.load(MODELS_DIR / "rf_direction.pkl")

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal",
        "doji", "engulfing"
    ]

    df["prediction"] = model.predict(df[features])

    balance = 1000
    position = 0
    entry_price = 0
    size = 0

    equity_curve = []

    for i in range(len(df) - horizon):
        row = df.iloc[i]

        if position == 0:
            if row["prediction"] == 1:
                position = 1
                entry_price = row["close"]
                size = balance / entry_price
                balance -= balance * fee
        else:
            if row["prediction"] == 0:
                balance = size * row["close"]
                balance -= balance * fee
                position = 0
                size = 0

        if position == 1:
            equity_curve.append(size * row["close"])
        else:
            equity_curve.append(balance)

    print("Final balance:", balance)
    return equity_curve


if __name__ == "__main__":
    backtest()
