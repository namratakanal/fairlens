# Transparency Report — German Credit Model Audit

> Educational EU AI Act-style audit by Namrata Kanal (MSc Data Science,
> QA/software background, Explainable AI thesis with SHAP/LIME).
> **Not legal advice.** Credit scoring is treated here as high-risk
> under EU AI Act Annex III point 5(b); see the risk mapping below.

## 1. Data
- Source: Statlog German Credit via OpenML `credit-g` v1; original UCI
  German Credit Data (DOI 10.24432/C5NC77, CC BY 4.0). Downloaded by
  `src/data.py`; raw data is not redistributed in this repo.
- Rows: 1000, columns: 21,
  target: good=700 (70.0%); bad=300 (30.0%).
- Missing cells: 0;
  duplicate rows: 0.
- Coding finding: `personal_status` conflates sex with marital status
  and has **no 'female single' category** — the audit can only compare
  female (divorced/dependent/married) vs male groups as recorded.
- `foreign_worker` is extremely imbalanced (963 yes / 37 no in the full
  data), so its test-set fairness numbers carry a small-group warning.

### Data quality (per column)
| column                 | dtype   | kind        |   missing |   missing_pct |   unique_values | constant   |   outliers_iqr | top_value     |   top_value_share_pct |
|:-----------------------|:--------|:------------|----------:|--------------:|----------------:|:-----------|---------------:|:--------------|----------------------:|
| checking_status        | str     | categorical |         0 |             0 |               4 | False      |            nan | no checking   |                  39.4 |
| duration               | int64   | numeric     |         0 |             0 |              33 | False      |             70 | 24            |                  18.4 |
| credit_history         | str     | categorical |         0 |             0 |               5 | False      |            nan | existing paid |                  53   |
| purpose                | str     | categorical |         0 |             0 |              10 | False      |            nan | radio/tv      |                  28   |
| credit_amount          | int64   | numeric     |         0 |             0 |             921 | False      |             72 | 1258          |                   0.3 |
| savings_status         | str     | categorical |         0 |             0 |               5 | False      |            nan | <100          |                  60.3 |
| employment             | str     | categorical |         0 |             0 |               5 | False      |            nan | 1<=X<4        |                  33.9 |
| installment_commitment | int64   | numeric     |         0 |             0 |               4 | False      |              0 | 4             |                  47.6 |
| personal_status        | str     | categorical |         0 |             0 |               4 | False      |            nan | male single   |                  54.8 |
| other_parties          | str     | categorical |         0 |             0 |               3 | False      |            nan | none          |                  90.7 |
| residence_since        | int64   | numeric     |         0 |             0 |               4 | False      |              0 | 4             |                  41.3 |
| property_magnitude     | str     | categorical |         0 |             0 |               4 | False      |            nan | car           |                  33.2 |
| age                    | int64   | numeric     |         0 |             0 |              53 | False      |             23 | 27            |                   5.1 |
| other_payment_plans    | str     | categorical |         0 |             0 |               3 | False      |            nan | none          |                  81.4 |
| housing                | str     | categorical |         0 |             0 |               3 | False      |            nan | own           |                  71.3 |
| existing_credits       | int64   | numeric     |         0 |             0 |               4 | False      |              6 | 1             |                  63.3 |
| job                    | str     | categorical |         0 |             0 |               4 | False      |            nan | skilled       |                  63   |
| num_dependents         | int64   | numeric     |         0 |             0 |               2 | False      |            155 | 1             |                  84.5 |
| own_telephone          | str     | categorical |         0 |             0 |               2 | False      |            nan | none          |                  59.6 |
| foreign_worker         | str     | categorical |         0 |             0 |               2 | False      |            nan | yes           |                  96.3 |
| class                  | str     | categorical |         0 |             0 |               2 | False      |            nan | good          |                  70   |

## 2. Models (80/20 stratified split, random_state=42)
| model               |   accuracy |   roc_auc |   precision_good |   recall_good_tpr |   f1_good |   approval_rate_pred |   tn |   fp |   fn |   tp |
|:--------------------|-----------:|----------:|-----------------:|------------------:|----------:|---------------------:|-----:|-----:|-----:|-----:|
| Logistic Regression |      0.71  |    0.7524 |           0.7808 |            0.8143 |    0.7972 |                0.73  |   28 |   32 |   26 |  114 |
| Random Forest       |      0.755 |    0.786  |           0.7862 |            0.8929 |    0.8361 |                0.795 |   26 |   34 |   15 |  125 |

Audited model (best ROC-AUC): **Random Forest** —
accuracy 0.755, ROC-AUC 0.786.

![ROC curves](../assets/roc_curves.png)

## 3. Fairness audit (test set, favourable outcome = predicted 'good')
| attribute      | group    |   n |   actual_good_rate |   approval_rate |    tpr |    fpr |   precision |   accuracy |   roc_auc | small_group_warning   |
|:---------------|:---------|----:|-------------------:|----------------:|-------:|-------:|------------:|-----------:|----------:|:----------------------|
| sex            | female   |  60 |             0.6667 |          0.75   | 0.875  | 0.5    |      0.7778 |     0.75   |    0.69   | False                 |
| sex            | male     | 140 |             0.7143 |          0.8143 | 0.9    | 0.6    |      0.7895 |     0.7571 |    0.8236 | False                 |
| age_under_30   | 30_plus  | 131 |             0.7252 |          0.8168 | 0.9158 | 0.5556 |      0.8131 |     0.7863 |    0.8077 | False                 |
| age_under_30   | under_30 |  69 |             0.6522 |          0.7536 | 0.8444 | 0.5833 |      0.7308 |     0.6957 |    0.7398 | False                 |
| foreign_worker | no       |   9 |             0.8889 |          1      | 1      | 1      |      0.8889 |     0.8889 |    1      | True                  |
| foreign_worker | yes      | 191 |             0.6911 |          0.7853 | 0.8864 | 0.5593 |      0.78   |     0.7487 |    0.7773 | False                 |

### Gaps (flagged if demographic-parity or equal-opportunity gap > 0.10)
| attribute      | groups_compared     |   demographic_parity_difference |   equal_opportunity_difference_tpr |   fpr_difference |   accuracy_difference |   min_group_n | flag_over_0_10   |
|:---------------|:--------------------|--------------------------------:|-----------------------------------:|-----------------:|----------------------:|--------------:|:-----------------|
| sex            | female vs male      |                          0.0643 |                             0.025  |           0.1    |                0.0071 |            60 | False            |
| age_under_30   | 30_plus vs under_30 |                          0.0632 |                             0.0714 |           0.0277 |                0.0906 |            69 | False            |
| foreign_worker | no vs yes           |                          0.2147 |                             0.1136 |           0.4407 |                0.1402 |             9 | True             |

Flagged attributes: foreign_worker.
A flag is a prompt to investigate (sample size, label bias, proxy
features), not proof of unlawful discrimination.

![Fairness by group](../assets/fairness_by_group.png)

### Subgroup performance
| attribute      | group    |   n |   accuracy |   roc_auc |   precision |    tpr |    fpr | small_group_warning   |
|:---------------|:---------|----:|-----------:|----------:|------------:|-------:|-------:|:----------------------|
| sex            | female   |  60 |     0.75   |    0.69   |      0.7778 | 0.875  | 0.5    | False                 |
| sex            | male     | 140 |     0.7571 |    0.8236 |      0.7895 | 0.9    | 0.6    | False                 |
| age_under_30   | 30_plus  | 131 |     0.7863 |    0.8077 |      0.8131 | 0.9158 | 0.5556 | False                 |
| age_under_30   | under_30 |  69 |     0.6957 |    0.7398 |      0.7308 | 0.8444 | 0.5833 | False                 |
| foreign_worker | no       |   9 |     0.8889 |    1      |      0.8889 | 1      | 1      | True                  |
| foreign_worker | yes      | 191 |     0.7487 |    0.7773 |      0.78   | 0.8864 | 0.5593 | False                 |

## 4. Explainability
### SHAP global importance (top 15)
| feature                                       |   mean_abs_shap |
|:----------------------------------------------|----------------:|
| credit_amount                                 |         0.11113 |
| duration                                      |         0.08813 |
| checking_status_no checking                   |         0.06997 |
| checking_status_<0                            |         0.03284 |
| credit_history_critical/other existing credit |         0.02468 |
| savings_status_<100                           |         0.02175 |
| num_dependents                                |         0.01461 |
| checking_status_0<=X<200                      |         0.01368 |
| age                                           |         0.01366 |
| savings_status_no known savings               |         0.01318 |
| installment_commitment                        |         0.01107 |
| property_magnitude_no known property          |         0.00929 |
| purpose_used car                              |         0.00859 |
| purpose_radio/tv                              |         0.00836 |
| property_magnitude_real estate                |         0.00821 |

![SHAP importance](../assets/shap_importance.png)

### LIME local explanations (3 sample cases)
| case                       |   row_index | feature                                       |   weight | method              |
|:---------------------------|------------:|:----------------------------------------------|---------:|:--------------------|
| confident_approval_p=1.00  |         654 | checking_status_no checking                   |  0.04878 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | checking_status_<0                            | -0.03697 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | duration                                      | -0.03411 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | credit_history_critical/other existing credit |  0.02178 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | savings_status_<100                           | -0.01821 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | installment_commitment                        | -0.01179 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | purpose_used car                              |  0.01077 | LIME (lime_tabular) |
| confident_approval_p=1.00  |         654 | employment_4<=X<7                             |  0.00502 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | checking_status_no checking                   |  0.04848 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | duration                                      | -0.03584 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | checking_status_<0                            | -0.03566 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | credit_history_critical/other existing credit |  0.02043 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | savings_status_<100                           | -0.02028 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | purpose_new car                               | -0.01438 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | checking_status_0<=X<200                      | -0.01387 | LIME (lime_tabular) |
| confident_rejection_p=0.26 |         320 | employment_unemployed                         | -0.00471 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | checking_status_no checking                   |  0.04644 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | checking_status_<0                            | -0.03722 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | age                                           |  0.02302 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | savings_status_<100                           | -0.01833 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | credit_history_critical/other existing credit |  0.01813 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | installment_commitment                        | -0.01107 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | employment_<1                                 | -0.00982 | LIME (lime_tabular) |
| borderline_p=0.50          |         475 | housing_rent                                  | -0.00591 | LIME (lime_tabular) |

![LIME example](../assets/lime_example.png)

## 5. EU AI Act risk classification
| use_case       | is_this_project   | eu_ai_act_category          | basis                                                                                                                | key_obligations                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|:---------------|:------------------|:----------------------------|:---------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| credit_scoring | True              | High-risk (Annex III)       | Annex III point 5(b): AI systems intended to evaluate creditworthiness / establish a credit score of natural persons | Art. 9 risk management system; Art. 10 data and data governance (bias examination); Art. 11 technical documentation; Art. 12 record-keeping / logging; Art. 13 transparency and information to deployers; Art. 14 human oversight; Art. 15 accuracy, robustness and cybersecurity; Art. 26 deployer duties; Art. 27 fundamental-rights impact assessment where applicable (e.g. certain public deployers / credit scoring deployers); EU GDPR Art. 22 safeguards for solely automated decisions with legal or similarly significant effect |
| chatbot        | False             | Limited risk (transparency) | Art. 50 transparency obligations for AI interacting with people                                                      | Art. 50 disclose AI interaction                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| spam_filter    | False             | Minimal risk                | No Annex III / Art. 50 trigger identified                                                                            | Voluntary codes of conduct (Art. 95)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| social_scoring | False             | Prohibited (Art. 5)         | Art. 5(1)(c) social scoring leading to detrimental treatment                                                         | Must not be placed on the market / used                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

For this use case the practical evidence pack is: risk management
(Art. 9), data governance incl. bias examination (Art. 10), technical
documentation (Art. 11), record-keeping (Art. 12), transparency
(Art. 13), human oversight (Art. 14) and accuracy/robustness (Art. 15).
This report is a miniature, educational version of that pack.
GDPR Art. 22 safeguards also matter for solely automated credit decisions.

## 6. Recommendations
1. Exclude or legally justify protected/proxy attributes
   (`personal_status`, `foreign_worker`, `age`) in any production model;
   here they are kept only so the audit can measure their effect.
2. Collect modern, representative data; 1990s German Credit data cannot
   support real lending decisions today.
3. Add human review for borderline cases (see the borderline LIME case)
   and monitor fairness gaps after deployment, not only before.
4. Validate on larger samples before drawing conclusions about the
   `foreign_worker` group (tiny 'no' group).
