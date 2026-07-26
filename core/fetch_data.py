# core/fetch_data.py
import ccxt
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def fetch_ohlcv(symbol="BTC/USDT", timeframe="15m", limit=500):
    exchange = ccxt.binance()
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(
        ohlcv,
        columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df

def save_ohlcv(df, symbol="BTCUSDT", timeframe="15m"):
    file_path = DATA_DIR / f"{symbol}_{timeframe}.csv"
    df.to_csv(file_path, index=False)
    print(f"Saved: {file_path}")

if __name__ == "__main__":
    df = fetch_ohlcv()
    save_ohlcv(df)
