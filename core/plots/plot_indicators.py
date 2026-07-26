import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

def plot_indicators(symbol="BTCUSDT", timeframe="15m"):
    file_path = PROC_DIR / f"{symbol}_{timeframe}_ind.csv"
    df = pd.read_csv(file_path, parse_dates=["timestamp"])

    plt.figure(figsize=(14, 8))

    # --- السعر ---
    plt.subplot(3, 1, 1)
    plt.plot(df["timestamp"], df["close"], label="Close Price", color="black")
    plt.plot(df["timestamp"], df["ma_fast"], label="MA Fast (20)", color="blue")
    plt.plot(df["timestamp"], df["ma_slow"], label="MA Slow (50)", color="red")
    plt.title("Price + Moving Averages")
    plt.legend()

    # --- RSI ---
    plt.subplot(3, 1, 2)
    plt.plot(df["timestamp"], df["rsi"], label="RSI", color="purple")
    plt.axhline(70, color="red", linestyle="--")
    plt.axhline(30, color="green", linestyle="--")
    plt.title("RSI Indicator")
    plt.legend()

    # --- MACD ---
    plt.subplot(3, 1, 3)
    plt.plot(df["timestamp"], df["macd"], label="MACD", color="blue")
    plt.plot(df["timestamp"], df["macd_signal"], label="Signal", color="orange")
    plt.title("MACD")
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_indicators()
