import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.audit import (data_quality_report, data_quality_summary,
                       demographic_parity_difference,
                       equal_opportunity_difference, fairness_report,
                       model_card, risk_classification, shap_importance)


def test_fairness_metric_math():
    assert demographic_parity_difference(0.8, 0.6) == np.float64(0.2) or \
        abs(demographic_parity_difference(0.8, 0.6) - 0.2) < 1e-9
    assert abs(equal_opportunity_difference(0.9, 0.75) - 0.15) < 1e-9


def test_fairness_report_known_groups():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 1, 0, 0, 0])  # A approves 3/4, B approves 1/4
    y_prob = np.array([.9, .8, .2, .7, .6, .4, .3, .1])
    groups = {"grp": np.array(["A"] * 4 + ["B"] * 4)}
    detail, gaps = fairness_report(y_true, y_pred, y_prob, groups)
    a = detail[detail["group"] == "A"].iloc[0]
    assert a["approval_rate"] == 0.75 and a["tpr"] == 1.0
    assert gaps.iloc[0]["demographic_parity_difference"] == 0.5
    assert gaps.iloc[0]["equal_opportunity_difference_tpr"] == 0.5
    assert bool(gaps.iloc[0]["flag_over_0_10"]) is True


def test_data_quality_checks():
    df = pd.DataFrame({"x": [1, 2, 2, 100, None], "c": ["a", "a", "a", "b", "b"],
                       "class": ["good", "good", "bad", "bad", "good"]})
    dq = data_quality_report(df)
    x = dq[dq["column"] == "x"].iloc[0]
    assert x["missing"] == 1 and x["kind"] == "numeric"
    summary = data_quality_summary(df)
    assert summary["rows"] == 5 and summary["missing_cells"] == 1


def test_risk_classification_credit_is_high_risk():
    risk = risk_classification("credit_scoring")
    row = risk[risk["is_this_project"]].iloc[0]
    assert "High-risk" in row["eu_ai_act_category"]
    assert "Annex III" in row["basis"]


def test_report_generation_pieces(tmp_path):
    # SHAP importance + model card generation on a tiny synthetic model
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = (X["a"] + X["b"] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    shap_df = shap_importance(model, X)
    assert list(shap_df.columns) == ["feature", "mean_abs_shap"]
    assert shap_df["mean_abs_shap"].is_monotonic_decreasing
    card = model_card("Random Forest", {"accuracy": 0.8}, "demo")
    out = tmp_path / "model_card.md"
    out.write_text(card)
    assert "Not" in out.read_text() or "out of scope" in out.read_text().lower()
