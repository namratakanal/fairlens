"""EU AI Act-style model audit tool (educational, not legal advice).

Takes a trained model + data and produces transparency evidence:
data-quality checks, fairness metrics across groups, subgroup
performance, SHAP global importance, LIME local explanations,
an EU AI Act risk-classification mapping and a model card.
Reports are CSV + Markdown only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

# ---------------------------------------------------------------- fairness
def demographic_parity_difference(approval_rate_a: float,
                                  approval_rate_b: float) -> float:
    """Absolute gap in favourable-outcome (approval) rates."""
    return abs(approval_rate_a - approval_rate_b)


def equal_opportunity_difference(tpr_a: float, tpr_b: float) -> float:
    """Absolute gap in true-positive rates (equal opportunity)."""
    return abs(tpr_a - tpr_b)


def _group_stats(y_true, y_pred, y_prob, group_values, attribute):
    rows = []
    for value in sorted(pd.Series(group_values).dropna().unique()):
        mask = np.asarray(group_values) == value
        yt, yp = np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
        pos, neg = yt == 1, yt == 0
        rows.append({
            "attribute": attribute,
            "group": str(value),
            "n": int(mask.sum()),
            "actual_good_rate": round(float(yt.mean()), 4) if len(yt) else np.nan,
            "approval_rate": round(float(yp.mean()), 4) if len(yp) else np.nan,
            "tpr": round(float(yp[pos].mean()), 4) if pos.sum() else np.nan,
            "fpr": round(float(yp[neg].mean()), 4) if neg.sum() else np.nan,
            "precision": round(float(yt[yp == 1].mean()), 4) if (yp == 1).sum() else np.nan,
            "accuracy": round(float(accuracy_score(yt, yp)), 4) if len(yt) else np.nan,
            "roc_auc": (round(float(roc_auc_score(yt, np.asarray(y_prob)[mask])), 4)
                        if len(np.unique(yt)) == 2 else np.nan),
            "small_group_warning": bool(mask.sum() < 50),
        })
    return rows


def fairness_report(y_true, y_pred, y_prob, groups: dict):
    """groups: {attribute_name: array-like of group labels}.
    Returns (detail_df, gaps_df). Gaps compare max vs min group."""
    detail_rows, gap_rows = [], []
    for attribute, values in groups.items():
        rows = _group_stats(y_true, y_pred, y_prob, values, attribute)
        detail_rows.extend(rows)
        d = pd.DataFrame(rows)
        if len(d) > 1:
            gap_rows.append({
                "attribute": attribute,
                "groups_compared": " vs ".join(d["group"]),
                "demographic_parity_difference": round(
                    demographic_parity_difference(
                        d["approval_rate"].max(), d["approval_rate"].min()), 4),
                "equal_opportunity_difference_tpr": round(
                    equal_opportunity_difference(
                        d["tpr"].max(), d["tpr"].min()), 4),
                "fpr_difference": round(float(d["fpr"].max() - d["fpr"].min()), 4),
                "accuracy_difference": round(
                    float(d["accuracy"].max() - d["accuracy"].min()), 4),
                "min_group_n": int(d["n"].min()),
                "flag_over_0_10": bool(
                    demographic_parity_difference(
                        d["approval_rate"].max(), d["approval_rate"].min()) > 0.10
                    or equal_opportunity_difference(
                        d["tpr"].max(), d["tpr"].min()) > 0.10),
            })
    return pd.DataFrame(detail_rows), pd.DataFrame(gap_rows)


def subgroup_performance(y_true, y_pred, y_prob, groups: dict) -> pd.DataFrame:
    detail, _ = fairness_report(y_true, y_pred, y_prob, groups)
    return detail[["attribute", "group", "n", "accuracy", "roc_auc",
                   "precision", "tpr", "fpr", "small_group_warning"]]


# ------------------------------------------------------------ data quality
def data_quality_report(df: pd.DataFrame, target: str = "class") -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        outliers = np.nan
        if numeric and s.notna().sum() > 3:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "kind": "numeric" if numeric else "categorical",
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "unique_values": int(s.nunique(dropna=True)),
            "constant": bool(s.nunique(dropna=True) <= 1),
            "outliers_iqr": outliers,
            "top_value": str(s.mode(dropna=True).iloc[0]) if s.notna().any() else "",
            "top_value_share_pct": round(
                float(s.value_counts(normalize=True, dropna=True).iloc[0] * 100), 2)
            if s.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def data_quality_summary(df: pd.DataFrame, target: str = "class") -> dict:
    counts = df[target].value_counts(normalize=True)
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_majority_share_pct": round(float(counts.iloc[0] * 100), 2),
        "target_distribution": "; ".join(
            f"{k}={v} ({v / len(df) * 100:.1f}%)"
            for k, v in df[target].value_counts().items()),
    }


# ------------------------------------------------------------- explainability
def shap_importance(model, X: pd.DataFrame, max_rows: int = 200) -> pd.DataFrame:
    """Global SHAP importance (mean |SHAP|) for tree or linear pipelines."""
    import shap

    sample = X.head(max_rows)
    steps = getattr(model, "named_steps", {})
    if "model" in steps and hasattr(steps["model"], "feature_importances_"):
        explainer = shap.TreeExplainer(steps["model"])
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[1]
        elif getattr(values, "ndim", 2) == 3:
            values = values[:, :, 1]
    elif hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[1]
        elif getattr(values, "ndim", 2) == 3:
            values = values[:, :, 1]
    else:  # linear pipeline: explain in scaled space, map back to features
        scaler, linear = steps["scaler"], steps["model"]
        explainer = shap.LinearExplainer(
            linear, scaler.transform(X.head(max_rows)))
        values = explainer.shap_values(scaler.transform(sample))
    mean_abs = np.abs(np.asarray(values)).mean(axis=0)
    out = pd.DataFrame({"feature": X.columns,
                        "mean_abs_shap": np.round(mean_abs, 5)})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def lime_explanations(model, X_train: pd.DataFrame, X_samples: pd.DataFrame,
                      labels: list, num_features: int = 8) -> pd.DataFrame:
    """Local LIME explanations. If LIME is unavailable, falls back to a
    clearly labelled permutation/local-surrogate method."""
    rows = []
    try:
        from lime.lime_tabular import LimeTabularExplainer
        explainer = LimeTabularExplainer(
            X_train.values, feature_names=list(X_train.columns),
            class_names=["bad", "good"], discretize_continuous=False,
            random_state=42)
        def predict_proba(arr):
            return model.predict_proba(
                pd.DataFrame(arr, columns=X_train.columns))

        for (idx, row), label in zip(X_samples.iterrows(), labels):
            exp = explainer.explain_instance(
                row.values.astype(float), predict_proba,
                num_features=num_features)
            for feature, weight in exp.as_list(label=1):
                rows.append({"case": label, "row_index": int(idx),
                             "feature": feature, "weight": round(float(weight), 5),
                             "method": "LIME (lime_tabular)"})
    except Exception as exc:  # honest fallback, never silently relabelled
        rng = np.random.default_rng(42)
        baseline = X_train.median()
        for (idx, row), label in zip(X_samples.iterrows(), labels):
            base_p = model.predict_proba(row.values.reshape(1, -1))[0, 1]
            for feature in X_train.columns:
                perturbed = row.copy()
                perturbed[feature] = baseline[feature]
                p = model.predict_proba(perturbed.values.reshape(1, -1))[0, 1]
                rows.append({"case": label, "row_index": int(idx),
                             "feature": feature,
                             "weight": round(float(base_p - p), 5),
                             "method": f"fallback local surrogate (LIME failed: {exc})"})
        df = pd.DataFrame(rows)
        return (df.reindex(df["weight"].abs().sort_values(ascending=False).index)
                  .groupby("case", sort=False).head(num_features)
                  .reset_index(drop=True))
    return pd.DataFrame(rows)


# --------------------------------------------------------- EU AI Act mapping
RISK_MAP = {
    "credit_scoring": {
        "category": "High-risk (Annex III)",
        "basis": "Annex III point 5(b): AI systems intended to evaluate "
                 "creditworthiness / establish a credit score of natural persons",
        "obligations": [
            "Art. 9 risk management system",
            "Art. 10 data and data governance (bias examination)",
            "Art. 11 technical documentation",
            "Art. 12 record-keeping / logging",
            "Art. 13 transparency and information to deployers",
            "Art. 14 human oversight",
            "Art. 15 accuracy, robustness and cybersecurity",
            "Art. 26 deployer duties; Art. 27 fundamental-rights impact "
            "assessment where applicable (e.g. certain public deployers / "
            "credit scoring deployers)",
            "EU GDPR Art. 22 safeguards for solely automated decisions "
            "with legal or similarly significant effect",
        ],
    },
    "chatbot": {
        "category": "Limited risk (transparency)",
        "basis": "Art. 50 transparency obligations for AI interacting with people",
        "obligations": ["Art. 50 disclose AI interaction"],
    },
    "spam_filter": {
        "category": "Minimal risk",
        "basis": "No Annex III / Art. 50 trigger identified",
        "obligations": ["Voluntary codes of conduct (Art. 95)"],
    },
    "social_scoring": {
        "category": "Prohibited (Art. 5)",
        "basis": "Art. 5(1)(c) social scoring leading to detrimental treatment",
        "obligations": ["Must not be placed on the market / used"],
    },
}


def risk_classification(use_case: str = "credit_scoring") -> pd.DataFrame:
    rows = []
    for name, info in RISK_MAP.items():
        rows.append({
            "use_case": name,
            "is_this_project": name == use_case,
            "eu_ai_act_category": info["category"],
            "basis": info["basis"],
            "key_obligations": "; ".join(info["obligations"]),
        })
    return pd.DataFrame(rows)


def model_card(model_name: str, metrics: dict, intended_use: str) -> str:
    lines = [
        "# Model Card", "",
        f"- **Model:** {model_name}",
        f"- **Intended use (educational audit demo):** {intended_use}",
        "- **Out of scope:** real lending decisions; this is a portfolio / "
        "learning tool, not legal advice and not a production credit model.",
        "- **Training data:** Statlog German Credit (UCI/OpenML credit-g), "
        "1,000 historical applications, 700 good / 300 bad.",
        "- **Known limitations:** 1990s-era data, sex conflated with marital "
        "status (no 'female single' category), foreign_worker group is tiny "
        "(37 'no'), protected/proxy attributes are included in the demo model "
        "precisely so the audit can surface their effect — a production "
        "model should exclude or legally justify them.",
        "", "## Metrics (held-out test set)", "",
    ]
    lines += [f"- {k}: {v}" for k, v in metrics.items()]
    lines += ["", "## Ethical considerations", "",
              "Fairness gaps are reported in reports/fairness_gaps.csv; "
              "any gap above 0.10 is flagged for investigation, not "
              "automatically treated as proof of unlawful discrimination."]
    return "\n".join(lines) + "\n"
