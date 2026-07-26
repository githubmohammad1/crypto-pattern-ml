import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

def plot_returns(symbol="BTCUSDT", timeframe="15m"):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv")
    df["returns"] = df["close"].pct_change()

    plt.figure(figsize=(10, 5))
    plt.hist(df["returns"].dropna(), bins=50, color="purple", alpha=0.7)
    plt.title("Distribution of Returns")
    plt.xlabel("Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_returns()
