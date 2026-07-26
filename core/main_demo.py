# main_demo.py
from fetch_data import fetch_ohlcv, save_ohlcv
from indicators import process_file
from train_model import train_model
from backtest import backtest

if __name__ == "__main__":
    # 1) جلب البيانات
    df = fetch_ohlcv(symbol="BTC/USDT", timeframe="15m", limit=1000)
    save_ohlcv(df, symbol="BTCUSDT", timeframe="15m")

    # 2) إضافة المؤشرات
    process_file(symbol="BTCUSDT", timeframe="15m")

    # 3) تدريب نموذج بسيط
    train_model()

    # 4) Backtest مبدئي
    backtest(symbol="BTCUSDT", timeframe="15m")
