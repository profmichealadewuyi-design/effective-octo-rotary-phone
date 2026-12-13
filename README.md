# Project 2: Predicting Liquidity Stress from Mobile-Money Behaviour

End-to-end machine learning project: predict whether a mobile-money customer will experience **liquidity stress in the next 30 days** (`liquidity_stress_next_30d`) from six months of transaction history.

## Contents
| File | Description |
|---|---|
| `Project2_Liquidity_Stress.ipynb` | Full analysis: EDA, feature engineering with ablation, model comparison, tuning, evaluation, business lift analysis, interpretation, conclusions |
| `predictions.csv` | Predictions for the 30,000 test customers (`ID`, 0/1 label at threshold 0.32, and `probability`) |
| `data/` | `Train.csv.gz`, `Test.csv.gz` (gzip-compressed; pandas reads them directly) and the data dictionary |

## Approach in brief
- **Validation:** an adversarial check shows train and test are statistically identical (AUC 0.50), so stratified 5-fold CV is used. The target is imbalanced (15% positive), so the headline metric is PR-AUC.
- **Key idea:** each transaction metric is a 6-month time series, so features describe *trends* (recent 3 months vs older 3 months, slope) and *cash flow* (money in vs money out, and how that changed).
- **Models compared:** class-prior baseline, logistic regression, random forest, histogram gradient boosting (tuned with randomised search).
- **Result:** ROC-AUC 0.916 and PR-AUC 0.732 (no-skill 0.15). F1 0.651 at threshold 0.32. Contacting the top 10% of customers by risk reaches 51% of stressed customers at 77% precision.
- **Main finding:** a shrinking balance with weakening inflows is the warning sign; customer profile (age, gender, region) carries almost no information.

## How to run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Project2_Liquidity_Stress.ipynb
```
Run all cells from the project folder so `data/` resolves. A full run takes roughly 10-15 minutes on a 2-core machine (the random forest and tuning steps are the slowest) and regenerates `predictions.csv`.
