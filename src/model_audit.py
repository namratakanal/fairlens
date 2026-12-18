"""Public entry point alias: `from src.model_audit import fairness_report`."""
from src.audit import *  # noqa: F401,F403
from src.audit import (  # noqa: F401
    data_quality_report, data_quality_summary, demographic_parity_difference,
    equal_opportunity_difference, fairness_report, lime_explanations,
    model_card, risk_classification, shap_importance, subgroup_performance,
)
