"""Score customers with the saved model:  python predict.py data/telco_churn.csv

Writes outputs/churn_scores.csv with a churn probability and a risk tier for each customer.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.churn_utils import FEATURES, clean_raw, engineer_features

ROOT = Path(__file__).resolve().parent


def score(df: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(ROOT / "models" / "churn_model.joblib")
    X = engineer_features(clean_raw(df))[FEATURES]
    prob = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({"customerID": df.get("customerID", pd.Series(range(len(df)))), "churn_probability": prob.round(4)})
    out["risk_tier"] = pd.cut(prob, [-0.01, bundle["low"], bundle["high"], 1.0], labels=["Low", "Medium", "High"])
    return out.sort_values("churn_probability", ascending=False)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "telco_churn.csv"
    result = score(pd.read_csv(path))
    (ROOT / "outputs").mkdir(exist_ok=True)
    result.to_csv(ROOT / "outputs" / "churn_scores.csv", index=False)
    print(result.head(10).to_string(index=False)); print("\nRisk tiers:", result["risk_tier"].value_counts().to_dict())
