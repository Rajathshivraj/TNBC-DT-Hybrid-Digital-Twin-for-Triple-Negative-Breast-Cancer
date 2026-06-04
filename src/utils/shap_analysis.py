"""
shap_analysis.py
================
SHAP values for model interpretability.
"""

import os
import numpy as np
import pandas as pd

try:
    import shap
    import matplotlib.pyplot as plt
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def compute_shap(model, X, feature_names, output_dir="outputs/figures"):
    """Compute SHAP values and save beeswarm + bar plots."""
    if not HAS_SHAP:
        raise ImportError("shap and matplotlib required: pip install shap matplotlib")
    os.makedirs(output_dir, exist_ok=True)
    X = np.asarray(X, dtype=np.float64)
    try:
        explainer = shap.TreeExplainer(model)
    except ValueError as e:
        if "could not convert string" in str(e):
            # XGBoost 3.x: parse base_score from model, or use KernelExplainer
            raise ImportError(
                "SHAP + XGBoost 3.x incompatible. Use: pip install 'xgboost<2.1' for SHAP"
            ) from e
        raise
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap.summary_plot(shap_values, X, feature_names=feature_names, max_display=20, show=False)
    plt.savefig(os.path.join(output_dir, "shap_beeswarm.pdf"), bbox_inches="tight", dpi=300)
    plt.close()
    shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar",
                     max_display=20, show=False)
    plt.savefig(os.path.join(output_dir, "shap_importance.pdf"), bbox_inches="tight", dpi=300)
    plt.close()
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=feature_names).sort_values(
        ascending=False
    )
    return importance
