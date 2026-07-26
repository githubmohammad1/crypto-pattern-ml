from pathlib import Path
import pandas as pd
import ta

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def is_doji(row):
    body = abs(row["close"] - row["open"])
    candle_range = row["high"] - row["low"]
    return 1 if candle_range > 0 and body <= 0.1 * candle_range else 0


def is_engulfing(prev, curr):
    if prev["close"] < prev["open"] and curr["close"] > curr["open"]:
        return 1 if curr["close"] > prev["open"] and curr["open"] < prev["close"] else 0
    if prev["close"] > prev["open"] and curr["close"] < curr["open"]:
        return 1 if curr["open"] > prev["close"] and curr["close"] < prev["open"] else 0
    return 0


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.set_index("timestamp", inplace=True)

    df["ma_fast"] = df["close"].rolling(window=20).mean()
    df["ma_slow"] = df["close"].rolling(window=50).mean()

    df["rsi"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()

    macd = ta.trend.MACD(close=df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    df["manual_signal"] = 0
    df.loc[(df["ma_fast"] > df["ma_slow"]) & (df["rsi"] < 60), "manual_signal"] = 1
    df.loc[(df["ma_fast"] < df["ma_slow"]) & (df["rsi"] > 40), "manual_signal"] = -1

    df.dropna(inplace=True)
    df.reset_index(inplace=True)

    # Candlestick patterns
    df["doji"] = df.apply(is_doji, axis=1)

    df["engulfing"] = 0
    for i in range(1, len(df)):
        df.loc[i, "engulfing"] = is_engulfing(df.iloc[i - 1], df.iloc[i])

    return df


def process_file(symbol="BTCUSDT", timeframe="15m"):
    file_path = RAW_DIR / f"{symbol}_{timeframe}.csv"
    df = pd.read_csv(file_path, parse_dates=["timestamp"])
    df = add_indicators(df)
    out_path = PROC_DIR / f"{symbol}_{timeframe}_ind.csv"
    df.to_csv(out_path, index=False)
    print(f"Processed & saved: {out_path}")


if __name__ == "__main__":
    process_file()
