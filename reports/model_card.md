# Model Card

- **Model:** Random Forest
- **Intended use (educational audit demo):** demonstrating an EU AI Act-style audit of a credit-scoring model
- **Out of scope:** real lending decisions; this is a portfolio / learning tool, not legal advice and not a production credit model.
- **Training data:** Statlog German Credit (UCI/OpenML credit-g), 1,000 historical applications, 700 good / 300 bad.
- **Known limitations:** 1990s-era data, sex conflated with marital status (no 'female single' category), foreign_worker group is tiny (37 'no'), protected/proxy attributes are included in the demo model precisely so the audit can surface their effect — a production model should exclude or legally justify them.

## Metrics (held-out test set)

- accuracy: 0.755
- roc_auc: 0.786
- precision_good: 0.7862
- recall_good_tpr: 0.8929
- f1_good: 0.8361

## Ethical considerations

Fairness gaps are reported in reports/fairness_gaps.csv; any gap above 0.10 is flagged for investigation, not automatically treated as proof of unlawful discrimination.
