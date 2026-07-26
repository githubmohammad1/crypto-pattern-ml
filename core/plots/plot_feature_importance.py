import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def plot_feature_importance():
    model = joblib.load(MODELS_DIR / "rf_direction.pkl")

    features = [
        "close", "volume",
        "ma_fast", "ma_slow",
        "rsi", "macd", "macd_signal",
        "manual_signal"
    ]

    importances = model.feature_importances_
    df = pd.DataFrame({"Feature": features, "Importance": importances})
    df = df.sort_values("Importance", ascending=False)

    plt.figure(figsize=(10, 6))
    sns.heatmap(df.set_index("Feature"), annot=True, cmap="viridis")
    plt.title("Feature Importance Heatmap")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_feature_importance()
