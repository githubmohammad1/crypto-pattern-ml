import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

def plot_ma(symbol="BTCUSDT", timeframe="15m"):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv")

    plt.figure(figsize=(12, 6))
    plt.plot(df["timestamp"], df["close"], label="Close Price", color="black")
    plt.plot(df["timestamp"], df["ma_fast"], label="MA20", color="blue")
    plt.plot(df["timestamp"], df["ma_slow"], label="MA50", color="red")
    plt.title("Price with Moving Averages")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_ma()
