from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
import joblib

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def prepare_dataset(symbol="BTCUSDT", timeframe="15m", horizon=5, threshold=0.003):
    file_path = PROC_DIR / f"{symbol}_{timeframe}_ind.csv"
    df = pd.read_csv(file_path, parse_dates=["timestamp"])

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

    X = df[features]
    y = df["target"]
    return X, y


def train_model():
    X, y = prepare_dataset()

    tscv = TimeSeriesSplit(n_splits=5)

    best_model = None
    best_score = 0

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Random Forest
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42
        )
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)

        # Baseline model
        baseline = LogisticRegression(max_iter=500)
        baseline.fit(X_train, y_train)
        baseline_score = baseline.score(X_test, y_test)

        print("RF score:", score, " | Baseline:", baseline_score)

        if score > best_score:
            best_score = score
            best_model = model

    # Save best models
    joblib.dump(best_model, MODELS_DIR / "rf_direction.pkl")
    joblib.dump(baseline, MODELS_DIR / "baseline_logreg.pkl")

    print("Best RF score:", best_score)
    print("Baseline saved.")


if __name__ == "__main__":
    train_model()
