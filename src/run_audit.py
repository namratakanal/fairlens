"""End-to-end pipeline: download -> train -> audit -> reports + charts.

Run from the project root:  python -m src.run_audit
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.audit import (data_quality_report, data_quality_summary,
                       fairness_report, lime_explanations, model_card,
                       risk_classification, shap_importance,
                       subgroup_performance)
from src.data import ROOT, add_sensitive_attributes, download_dataset, encode_features

REPORTS, ASSETS = ROOT / "reports", ROOT / "assets"
COLORS = ["#0B2C4A", "#009E8C", "#E86A17", "#C2187A", "#5B5BD6", "#B58900"]
plt.rcParams.update({"figure.facecolor": "white", "axes.edgecolor": "#333333",
                     "font.size": 11})


def evaluate(name, model, X_test, y_test):
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, prob), 4),
            "precision_good": round(precision_score(y_test, pred), 4),
            "recall_good_tpr": round(recall_score(y_test, pred), 4),
            "f1_good": round(f1_score(y_test, pred), 4),
            "approval_rate_pred": round(float(pred.mean()), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, pred, prob


def make_charts(shap_df, fairness, gaps, dq, roc_data, lime_df):
    ASSETS.mkdir(parents=True, exist_ok=True)
    # SHAP
    top = shap_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top["feature"], top["mean_abs_shap"], color=COLORS[1])
    ax.set_xlabel("Mean |SHAP value|"); ax.set_title("SHAP global importance (top 12)")
    fig.tight_layout(); fig.savefig(ASSETS / "shap_importance.png", dpi=160); plt.close(fig)
    # Fairness approval + TPR by group
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    labels = fairness["attribute"] + ": " + fairness["group"]
    for ax, col, title in zip(axes, ["approval_rate", "tpr"],
                              ["Approval rate by group", "True-positive rate by group"]):
        ax.barh(labels, fairness[col], color=COLORS[:len(fairness)])
        ax.set_xlim(0, 1); ax.set_title(title); ax.set_xlabel(col)
        for i, v in enumerate(fairness[col]):
            ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(ASSETS / "fairness_by_group.png", dpi=160); plt.close(fig)
    # ROC
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for (name, y_test, prob), color in zip(roc_data, COLORS):
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, prob):.3f})",
                color=color, lw=2.5)
    ax.plot([0, 1], [0, 1], "--", color="#666666"); ax.legend()
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves (test set)")
    fig.tight_layout(); fig.savefig(ASSETS / "roc_curves.png", dpi=160); plt.close(fig)
    # Data quality: outliers + top-value share
    d = dq[dq["outliers_iqr"].notna() & (dq["outliers_iqr"] > 0)].sort_values("outliers_iqr")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(d["column"], d["outliers_iqr"], color=COLORS[2])
    ax.set_xlabel("Outliers (1.5 x IQR rule)"); ax.set_title("Numeric outliers by column")
    fig.tight_layout(); fig.savefig(ASSETS / "data_quality_outliers.png", dpi=160); plt.close(fig)
    # LIME first case
    case = lime_df["case"].iloc[0]
    sub = lime_df[lime_df["case"] == case].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(sub["feature"], sub["weight"],
            color=[COLORS[1] if w >= 0 else COLORS[3] for w in sub["weight"]])
    ax.axvline(0, color="#333333"); ax.set_xlabel("LIME weight toward 'good'")
    ax.set_title(f"LIME local explanation: {case}")
    fig.tight_layout(); fig.savefig(ASSETS / "lime_example.png", dpi=160); plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main():
    REPORTS.mkdir(exist_ok=True); ASSETS.mkdir(exist_ok=True)
    raw = download_dataset()
    df = add_sensitive_attributes(raw)
    X, y = encode_features(df)
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.20, random_state=42, stratify=y)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=400, random_state=42, n_jobs=1))]),
    }
    summaries, roc_data, fitted = [], [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        summary, pred, prob = evaluate(name, model, X_test, y_test)
        summaries.append(summary); roc_data.append((name, y_test, prob))
        fitted[name] = (model, pred, prob)
    summary_df = pd.DataFrame(summaries)
    best_name = summary_df.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    model, y_pred, y_prob = fitted[best_name]
    best = summary_df[summary_df["model"] == best_name].iloc[0].to_dict()

    groups = {"sex": df_test["sex"].values,
              "age_under_30": df_test["age_under_30"].values,
              "foreign_worker": df_test["foreign_worker"].values}
    fairness, gaps = fairness_report(y_test, y_pred, y_prob, groups)
    subgroup = subgroup_performance(y_test, y_pred, y_prob, groups)
    dq = data_quality_report(raw)
    dq_summary = data_quality_summary(raw)
    shap_df = shap_importance(model, X_test)
    risk = risk_classification("credit_scoring")

    # LIME cases: confident approval, confident rejection, borderline
    prob_series = pd.Series(y_prob, index=X_test.index)
    case_idx = [prob_series.idxmax(), prob_series.idxmin(),
                (prob_series - 0.5).abs().idxmin()]
    case_labels = [f"confident_approval_p={prob_series.loc[case_idx[0]]:.2f}",
                   f"confident_rejection_p={prob_series.loc[case_idx[1]]:.2f}",
                   f"borderline_p={prob_series.loc[case_idx[2]]:.2f}"]
    lime_df = lime_explanations(model, X_train, X_test.loc[case_idx], case_labels)

    summary_df.to_csv(REPORTS / "model_summary.csv", index=False)
    fairness.to_csv(REPORTS / "fairness_by_group.csv", index=False)
    gaps.to_csv(REPORTS / "fairness_gaps.csv", index=False)
    subgroup.to_csv(REPORTS / "subgroup_performance.csv", index=False)
    dq.to_csv(REPORTS / "data_quality.csv", index=False)
    shap_df.to_csv(REPORTS / "shap_importance.csv", index=False)
    lime_df.to_csv(REPORTS / "lime_examples.csv", index=False)
    risk.to_csv(REPORTS / "eu_ai_act_risk_mapping.csv", index=False)
    pd.DataFrame([dq_summary]).to_csv(REPORTS / "data_quality_summary.csv", index=False)
    make_charts(shap_df, fairness, gaps, dq, roc_data, lime_df)

    flagged = gaps[gaps["flag_over_0_10"]]
    report = f"""# Transparency Report — German Credit Model Audit

> Educational EU AI Act-style audit by Namrata Kanal (MSc Data Science,
> QA/software background, Explainable AI thesis with SHAP/LIME).
> **Not legal advice.** Credit scoring is treated here as high-risk
> under EU AI Act Annex III point 5(b); see the risk mapping below.

## 1. Data
- Source: Statlog German Credit via OpenML `credit-g` v1; original UCI
  German Credit Data (DOI 10.24432/C5NC77, CC BY 4.0). Downloaded by
  `src/data.py`; raw data is not redistributed in this repo.
- Rows: {dq_summary['rows']}, columns: {dq_summary['columns']},
  target: {dq_summary['target_distribution']}.
- Missing cells: {dq_summary['missing_cells']};
  duplicate rows: {dq_summary['duplicate_rows']}.
- Coding finding: `personal_status` conflates sex with marital status
  and has **no 'female single' category** — the audit can only compare
  female (divorced/dependent/married) vs male groups as recorded.
- `foreign_worker` is extremely imbalanced (963 yes / 37 no in the full
  data), so its test-set fairness numbers carry a small-group warning.

### Data quality (per column)
{md_table(dq)}

## 2. Models (80/20 stratified split, random_state=42)
{md_table(summary_df)}

Audited model (best ROC-AUC): **{best_name}** —
accuracy {best['accuracy']}, ROC-AUC {best['roc_auc']}.

![ROC curves](../assets/roc_curves.png)

## 3. Fairness audit (test set, favourable outcome = predicted 'good')
{md_table(fairness)}

### Gaps (flagged if demographic-parity or equal-opportunity gap > 0.10)
{md_table(gaps)}

Flagged attributes: {', '.join(flagged['attribute']) if len(flagged) else 'none over the 0.10 threshold'}.
A flag is a prompt to investigate (sample size, label bias, proxy
features), not proof of unlawful discrimination.

![Fairness by group](../assets/fairness_by_group.png)

### Subgroup performance
{md_table(subgroup)}

## 4. Explainability
### SHAP global importance (top 15)
{md_table(shap_df.head(15))}

![SHAP importance](../assets/shap_importance.png)

### LIME local explanations (3 sample cases)
{md_table(lime_df)}

![LIME example](../assets/lime_example.png)

## 5. EU AI Act risk classification
{md_table(risk)}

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
"""
    (REPORTS / "transparency_report.md").write_text(report, encoding="utf-8")
    (REPORTS / "model_card.md").write_text(model_card(
        best_name, {k: best[k] for k in
                    ["accuracy", "roc_auc", "precision_good", "recall_good_tpr", "f1_good"]},
        "demonstrating an EU AI Act-style audit of a credit-scoring model"),
        encoding="utf-8")
    print(summary_df.to_string(index=False))
    print(f"\nAudited model: {best_name}")
    print(gaps.to_string(index=False))
    print(fairness.to_string(index=False))
    print("Top SHAP:", ", ".join(shap_df.head(5)["feature"]))
    print("LIME method:", lime_df["method"].iloc[0])
    print("Reports written to", REPORTS)


if __name__ == "__main__":
    main()
