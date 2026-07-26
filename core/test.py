import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from pathlib import Path

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def load_data(symbol="BTCUSDT", timeframe="15m", horizon=5, threshold=0.003):
    df = pd.read_csv(PROC_DIR / f"{symbol}_{timeframe}_ind.csv")

    df["future_price"] = df["close"].shift(-horizon)
    df["return"] = (df["future_price"] - df["close"]) / df["close"]
    df["target"] = (df["return"] > threshold).astype(int)
    df.dropna(inplace=True)

    return df


def plot_price_ma(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df["timestamp"], df["close"], label="Close Price", color="black")
    plt.plot(df["timestamp"], df["ma_fast"], label="MA20", color="blue")
    plt.plot(df["timestamp"], df["ma_slow"], label="MA50", color="red")
    plt.title("Price with Moving Averages")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_buy_sell(df, model, features):
    df["prediction"] = model.predict(df[features])

    plt.figure(figsize=(12, 5))
    plt.plot(df["timestamp"], df["close"], label="Close Price", color="black")

    buys = df[df["prediction"] == 1]
    sells = df[df["prediction"] == 0]

    plt.scatter(buys["timestamp"], buys["close"], color="green", label="BUY", marker="^")
    plt.scatter(sells["timestamp"], sells["close"], color="red", label="SELL", marker="v")

    plt.title("BUY/SELL Signals")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_equity_curve(df, model, features, horizon=5, fee=0.0005):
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

    plt.figure(figsize=(12, 5))
    plt.plot(equity_curve, color="purple")
    plt.title("Equity Curve")
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, features):
    importances = model.feature_importances_

    plt.figure(figsize=(10, 5))
    sns.barplot(x=importances, y=features, palette="viridis")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.show()


def plot_confusion(df, model, features):
    df["prediction"] = model.predict(df[features])
    cm = confusion_matrix(df["target"], df["prediction"])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()


def plot_model_comparison(df, rf, logreg, features):
    y = df["target"]
    y_pred_rf = rf.predict(df[features])
    y_pred_lr = logreg.predict(df[features])

    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

    rf_scores = [
        accuracy_score(y, y_pred_rf),
        precision_score(y, y_pred_rf),
        recall_score(y, y_pred_rf),
        f1_score(y, y_pred_rf)
    ]

    lr_scores = [
        accuracy_score(y, y_pred_lr),
        precision_score(y, y_pred_lr),
        recall_score(y, y_pred_lr),
        f1_score(y, y_pred_lr)
    ]

    x = range(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar([p - width/2 for p in x], lr_scores, width=width, label="Logistic Regression", color="orange")
    plt.bar([p + width/2 for p in x], rf_scores, width=width, label="Random Forest", color="blue")

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_returns_distribution(df):
    plt.figure(figsize=(10, 5))
    plt.hist(df["return"], bins=50, color="green", alpha=0.7)
    plt.title("Returns Distribution")
    plt.tight_layout()
    plt.show()


def plot_drawdown(df):
    df["equity"] = (1 + df["return"]).cumprod()
    df["peak"] = df["equity"].cummax()
    df["drawdown"] = (df["equity"] - df["peak"]) / df["peak"]

    plt.figure(figsize=(12, 5))
    plt.plot(df["drawdown"], color="red")
    plt.title("Drawdown Curve")
    plt.tight_layout()
    plt.show()


def plot_all():
    df = load_data()

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal",
        "doji", "engulfing"
    ]

    rf = joblib.load(MODELS_DIR / "rf_direction.pkl")
    logreg = joblib.load(MODELS_DIR / "baseline_logreg.pkl")

    plot_price_ma(df)
    plot_buy_sell(df, rf, features)
    plot_equity_curve(df, rf, features)
    plot_feature_importance(rf, features)
    plot_confusion(df, rf, features)
    plot_model_comparison(df, rf, logreg, features)
    plot_returns_distribution(df)
    plot_drawdown(df)


if __name__ == "__main__":
    plot_all()
