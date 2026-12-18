# FairLens — EU AI Act Model Audit

Fairness and explainability audit of an AI credit-scoring model, by Namrata Kanal.

## What it does
Checks a credit model the way a tester checks software: Is the data clean? Is the model fair to different groups of people? Can it explain its decisions? What evidence would a bank need under the EU AI Act?

- Data-quality checks: missing values, duplicates, outliers, imbalance
- Two models trained and compared: Logistic Regression and Random Forest
- Fairness checks by sex, age group and foreign-worker status, with small-group warnings
- Explanations with SHAP (overall) and LIME (individual decisions)
- EU AI Act mapping: credit scoring is high-risk under Annex III 5(b); evidence for Articles 9-15 in plain language
- Reports: transparency report, model card and CSV evidence files, plus an editable dashboard

Educational project, not legal advice.

## Data
German Credit Data (Statlog), OpenML `credit-g`, originally UCI Machine Learning Repository. 1,000 loan applications, 20 features, good risk 700 / bad risk 300. Licence CC BY 4.0, DOI 10.24432/C5NC77.

## Results
- Random Forest: accuracy 0.755, ROC-AUC 0.786, F1 0.836
- Approval-rate gap female vs male: 0.064; age gap: 0.063
- Foreign-worker gap: 0.215, but only 9 people in the smaller group, so this result is not reliable — the tool flags it instead of hiding it

## Run
```bash
pip install -r requirements.txt
python -m src.run_audit
python -m pytest tests/ -q
```

## Files
- `src/` audit, data and model code
- `tests/` pytest tests
- `reports/` fairness, model and transparency evidence
- `data/` German Credit dataset
- `dashboard.html` editable results dashboard

Author: Namrata Kanal, MSc Data Science, Berlin. LinkedIn: linkedin.com/in/namratakanal
