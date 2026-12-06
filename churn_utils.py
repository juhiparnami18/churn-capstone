"""Reusable data preparation and business-value helpers for the churn capstone.

Keeping this logic in one tested module guarantees that the notebook, the saved model
and predict.py all prepare the data in exactly the same way (no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
STREAM_COLS = ["StreamingTV", "StreamingMovies"]
BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "n_addons", "n_streaming", "Partner", "Dependents",
                    "PhoneService", "PaperlessBilling", "multiple_lines", "is_autopay"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Engineered or raw columns that were tested and REJECTED (redundant or collinear; see the ablation in the notebook):
REJECTED_FEATURES = ["TotalCharges", "avg_monthly_spend", "charge_gap", "family"]
# gender and customerID are deliberately NOT used as predictors (fairness and no information).


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data types and obvious problems in the raw IBM telco table. The input is not modified."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    # The only blank TotalCharges rows are brand-new customers (tenure 0) who have not been billed yet.
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    if "Churn" in out.columns:
        out["churn"] = (out["Churn"].astype(str).str.strip() == "Yes").astype(int)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from a cleaned table (raw 'Yes'/'No' text columns are expected)."""
    d = df.copy()
    yes = lambda col: (d[col].astype(str) == "Yes").astype(int)
    for c in BINARY_COLS:
        d[c] = yes(c)
    d["n_addons"] = sum(yes(c) for c in ADDON_COLS)
    d["n_streaming"] = sum(yes(c) for c in STREAM_COLS)
    d["multiple_lines"] = yes("MultipleLines")
    d["is_autopay"] = d["PaymentMethod"].astype(str).str.contains("automatic").astype(int)
    d["family"] = ((d["Partner"] == 1) | (d["Dependents"] == 1)).astype(int)
    d["avg_monthly_spend"] = np.where(d["tenure"] > 0, d["TotalCharges"] / d["tenure"].replace(0, np.nan), d["MonthlyCharges"])
    d["charge_gap"] = d["MonthlyCharges"] - d["avg_monthly_spend"]     # current price minus historical average
    return d


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical columns."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def expected_profit(y_true, scores, k: int, *, value_saved: float, contact_cost: float, offer_cost: float, success_rate: float) -> float:
    """Expected profit of contacting the k highest-risk customers with a retention offer.

    Business assumptions (all adjustable):
    - every contacted customer costs ``contact_cost`` (call or message);
    - each contacted customer accepts the offer with probability ``success_rate``;
    - a churner who accepts is kept: gain = ``value_saved`` - ``offer_cost``;
    - a non-churner who accepts still gets the discount: loss = ``offer_cost`` (the price of a false alarm).
    """
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    y = np.asarray(y_true)[order]
    churners, others = float(y.sum()), float(len(y) - y.sum())
    return churners * success_rate * (value_saved - offer_cost) - others * success_rate * offer_cost - k * contact_cost
