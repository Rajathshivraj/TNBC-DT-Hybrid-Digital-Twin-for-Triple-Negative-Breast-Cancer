"""
run_phase3.py
=============
Phase 3: ML ensemble, ablation study, DeLong test, SHAP.
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_phase3")


def main():
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    proc_dir = cfg["datasets"]["processed_dir"]
    seed = cfg.get("seed", 42)
    n_splits = cfg.get("models", {}).get("n_splits", 5)

    # Load data
    genomic = pd.read_parquet(os.path.join(proc_dir, "feature_selected_100gene.parquet"))
    mech = pd.read_parquet(os.path.join(proc_dir, "mechanistic_features.parquet"))
    labels = pd.read_csv(os.path.join(proc_dir, "labels_aligned.csv"), index_col=0).squeeze()
    subtypes = pd.read_csv(os.path.join(proc_dir, "lehmann_subtypes.csv"), index_col=0).squeeze()

    common = genomic.columns.intersection(labels.index).intersection(mech.index)
    genomic = genomic[common]
    mech = mech.loc[common]
    labels = labels[common]
    subtypes = subtypes.reindex(common).fillna("M")

    subtype_map = {"BL1": 0, "BL2": 1, "M": 2, "MSL": 3, "IM": 4, "LAR": 5}
    clinical = pd.DataFrame({
        "tnbc_subtype": subtypes.map(subtype_map).fillna(2).astype(int),
    }, index=common)

    X_genomic = genomic.T.values
    X_mech = mech.values
    X_clinical = clinical.values
    y = labels.values

    scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)

    from models.ensemble import evaluate_model, get_models

    ablation = {
        "genomic_only": X_genomic,
        "mechanistic_only": X_mech,
        "genomic_plus_mech": np.hstack([X_genomic, X_mech]),
        "full": np.hstack([X_genomic, X_mech, X_clinical]),
    }

    results = {}
    for name, X in ablation.items():
        logger.info(f"Evaluating {name}...")
        model = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            eval_metric="auc", random_state=seed,
        )
        results[name] = evaluate_model(model, X, y, n_splits=n_splits, seed=seed)
        logger.info(f"  {name}: AUC={results[name]['mean_auc']:.4f} "
                   f"(95% CI: {results[name]['ci_lower']:.4f}-{results[name]['ci_upper']:.4f}) "
                   f"Brier={results[name]['brier']:.4f}")

    # DeLong: full vs genomic_only
    from utils.statistical_tests import delong_test
    p_delong = delong_test(y, results["genomic_only"]["oof_probs"], results["full"]["oof_probs"])
    logger.info(f"\nDeLong test (full vs genomic_only): p={p_delong:.4f}")

    # Save results
    os.makedirs("outputs/results", exist_ok=True)
    out = {k: {kk: (float(vv) if isinstance(vv, (np.floating, np.integer)) else vv.tolist() if hasattr(vv, 'tolist') else vv)
               for kk, vv in v.items() if kk != "oof_probs"}
           for k, v in results.items()}
    out["delong_pvalue"] = p_delong
    with open("outputs/results/phase3_ablation.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez("outputs/results/phase3_oof_probs.npz", y=y, **{k: v["oof_probs"] for k, v in results.items()})

    # Train final XGBoost on full features for SHAP
    X_full = np.asarray(ablation["full"], dtype=np.float64)
    feature_names = list(genomic.index) + list(mech.columns) + list(clinical.columns)
    model = XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
        eval_metric="auc", random_state=seed,
    )
    model.fit(X_full, y)

    # SHAP
    try:
        from utils.shap_analysis import compute_shap
        os.makedirs("outputs/figures", exist_ok=True)
        imp = compute_shap(model, X_full, feature_names, "outputs/figures")
        logger.info("\nTop 15 by SHAP:")
        for g, v in imp.head(15).items():
            logger.info(f"  {g}: {v:.4f}")
    except Exception as e:
        logger.warning(f"SHAP failed: {e}")

    # Save best model
    import joblib
    joblib.dump(model, "outputs/results/best_model.pkl")
    logger.info("\nPhase 3 complete. Model saved to outputs/results/best_model.pkl")


if __name__ == "__main__":
    main()
