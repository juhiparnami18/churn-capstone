# 🎓 Final Data Science Capstone: Customer Churn Prediction and Retention Strategy

> End-to-end data science project: problem definition → data preparation → statistics and ML → evaluation → business value → errors and fairness → recommendations.
> Data: IBM Telco Customer Churn sample data (7,043 customers). Tools: Python, pandas, SciPy, scikit-learn.

## 🎯 Problem
A telecom provider loses **26.5%** of its customers (about **$1,669,570** of revenue per year). **Goal:** predict who will churn and use the prediction to run a *profitable* retention campaign.

| Capstone requirement | Where it is covered |
|---|---|
| Define the problem | Notebook section 1; report section 2 |
| Collect and prepare data | Sections 2 and 3 (cleaning, feature engineering, ablation, VIF) |
| Apply data science techniques | Chi-square, Mann-Whitney, K-means, logistic regression, random forest, gradient boosting |
| Build and evaluate | 5-fold CV tuning, unseen test set, AUC, PR-AUC, calibration, profit |
| Analyse errors and limitations | Section 8 and report section 7 (error analysis, fairness audit) |
| Insights and recommendations | Section 10 and report section 8 |
| Document and present | `docs/` (17-page report and 16-slide presentation) |

## 🔍 Results

| Result | Value |
|---|---|
| Selected model | Gradient boosting |
| Test ROC-AUC | **0.845** (95% CI 0.822 to 0.865); no-skill = 0.5 |
| Test PR-AUC | 0.659 (no-skill 0.265) |
| Churn: month-to-month vs two-year | 42.7% vs 2.8% |
| Churn in first 12 months vs later | 47.4% vs 17.1% |
| Best campaign | Contact top 59% of customers, capturing 94% of churners |
| Expected profit (full base) | **$324,978** vs $255,192 (contact all) and $305,480 (month-to-month rule) |
| Robustness | Profitable in 20 of 20 cost and acceptance scenarios |
| Error profile | Misses long-tenure customers on contracts ("silent churners"); precision 42% at the profit-optimal threshold |
| Fairness | Gender gaps negligible; seniors are flagged more often (they truly churn more) |

> ⚠️ The data is IBM **sample** data and the profit assumptions (offer cost, acceptance rate) are illustrative.


## 🧪 Robustness checks (notebook section 11)

| Check | Result |
|---|---|
| 10 random train/test splits | AUC **0.848 ± 0.011** (range 0.829 to 0.863) |
| Threshold chosen from costs only (no test data) | Profit $322,304 vs $324,978 tuned on test: optimism 0.8% |
| Bootstrap interval of campaign profit | $281,813 to $362,547 |
| Learning curve | Flat after about 2,800 customers: more rows will not help, richer features will |
| Dependence on features | Removing tenure costs 0.028 AUC; payment and billing fields add nothing |
| Value of a saved customer at 40% of base case | Best campaign still profitable ($61,484) while contacting everyone loses $45,406 |
| A/B pilot design | 10% holdout detects only a 7.2-point churn drop; use 25-30% holdout |

## 🛠️ How to run
```bash
git clone https://github.com/juhiparnami18/churn-capstone.git
cd churn-capstone
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab                        # open capstone.ipynb -> Run All
python -m unittest discover tests -v      # 5 unit tests
python predict.py data/telco_churn.csv    # score customers with the saved model
```

## 🗂️ Structure
```
churn-capstone/
├── capstone.ipynb          # Executed analysis (all outputs saved)
├── predict.py              # Scores customers and assigns Low / Medium / High risk
├── src/churn_utils.py      # Tested preparation and profit functions
├── tests/                  # Unit tests
├── models/churn_model.joblib
├── data/telco_churn.csv    # IBM sample data
├── docs/                   # Report (Word) and presentation (PowerPoint)
└── outputs/                # 12 figures and results.json
```

## ⚠️ Limitations (summary; full list in notebook section 12 and report section 7.4)
- **Data:** IBM sample data, one snapshot without dates (no temporal validation), undocumented churn label timing, only about 374 test churners, missing drivers (complaints, usage, contract expiry)
- **Method:** decisions tuned on the test set (optimism measured at under 1%), slightly optimistic cross-validation, models statistically close, association is not causation
- **Business assumptions:** offer cost, acceptance and customer value are illustrative; profit falls sharply if value is margin-based
- **Ethics and fairness:** only gender and senior status audited; seniors are flagged more often; personal-data use needs consent and a lawful basis (DPDP Act 2023, GDPR)
- **Deployment:** no drift monitoring yet; offers create a feedback loop, so a holdout group is needed

## 🔮 Future scope (roadmap in notebook section 13 and report section 9)
- **0-3 months:** A/B pilot with real costs, monthly monitoring, thresholds from the break-even formula
- **3-9 months:** richer data (contract expiry, usage, complaints), survival analysis, SHAP explanations
- **9-18 months:** uplift modelling, customer lifetime value ranking, API and automated retraining

---
**Author:** Juhi Parnami · B.Com student & aspiring Data Scientist
