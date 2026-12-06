"""Run with:  python -m unittest discover tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.churn_utils import clean_raw, engineer_features, expected_profit  # noqa: E402


def sample():
    return pd.DataFrame({
        "customerID": ["A", "B"], "gender": ["Male", "Female"], "SeniorCitizen": [0, 1], "Partner": ["Yes", "No"], "Dependents": ["No", "No"],
        "tenure": [10, 0], "PhoneService": ["Yes", "Yes"], "MultipleLines": ["Yes", "No"], "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["Yes", "No"], "OnlineBackup": ["Yes", "No"], "DeviceProtection": ["No", "No"], "TechSupport": ["Yes", "No"],
        "StreamingTV": ["No", "Yes"], "StreamingMovies": ["No", "Yes"], "Contract": ["One year", "Month-to-month"], "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": ["Bank transfer (automatic)", "Electronic check"], "MonthlyCharges": [50.0, 80.0], "TotalCharges": ["500.0", " "], "Churn": ["No", "Yes"]})


class TestPreparation(unittest.TestCase):
    def test_blank_total_charges_for_new_customer_becomes_zero(self):
        c = clean_raw(sample())
        self.assertEqual(c.loc[1, "TotalCharges"], 0.0)
        self.assertEqual(c.loc[0, "TotalCharges"], 500.0)
        self.assertEqual(c["churn"].tolist(), [0, 1])

    def test_engineered_features(self):
        f = engineer_features(clean_raw(sample()))
        self.assertEqual(f.loc[0, "n_addons"], 3)
        self.assertEqual(f.loc[1, "n_streaming"], 2)
        self.assertEqual(f.loc[0, "is_autopay"], 1)
        self.assertEqual(f.loc[1, "is_autopay"], 0)
        self.assertEqual(f.loc[0, "family"], 1)
        self.assertAlmostEqual(f.loc[0, "avg_monthly_spend"], 50.0)
        self.assertAlmostEqual(f.loc[1, "avg_monthly_spend"], 80.0)   # tenure 0 falls back to the current charge

    def test_input_not_modified(self):
        raw = sample(); before = raw.copy(); clean_raw(raw)
        pd.testing.assert_frame_equal(raw, before)


class TestProfit(unittest.TestCase):
    def test_targeting_true_churners_beats_random(self):
        y = np.array([1] * 10 + [0] * 90); good = np.r_[np.ones(10), np.zeros(90)]
        kw = dict(value_saved=800, contact_cost=5, offer_cost=100, success_rate=0.3)
        self.assertGreater(expected_profit(y, good, 10, **kw), expected_profit(y, np.random.default_rng(0).random(100), 10, **kw))

    def test_contacting_nobody_costs_nothing(self):
        self.assertEqual(expected_profit(np.array([1, 0]), np.array([0.9, 0.1]), 0, value_saved=800, contact_cost=5, offer_cost=100, success_rate=0.3), 0.0)


if __name__ == "__main__":
    unittest.main()
