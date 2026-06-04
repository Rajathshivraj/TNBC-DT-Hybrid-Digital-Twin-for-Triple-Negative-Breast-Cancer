"""
run_phase2.py
=============
Phase 2: Mechanistic layer (Gompertzian ODE + AC-T PK/PD).
Simulates tumour trajectories for each patient, extracts mechanistic features.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_phase2")


def _score_genes(gene_expr_series, genes):
    """Mean expression of available genes (0 if none)."""
    available = [g for g in genes if g in gene_expr_series.index]
    if not available:
        return 0.0
    return float(gene_expr_series.loc[available].mean())


def main():
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    proc_dir = cfg["datasets"]["processed_dir"]
    kb = cfg.get("known_biology", {})
    proliferation = kb.get("proliferation_genes", ["MKI67", "TOP2A", "CCNB1", "ANLN"])
    dna_repair = kb.get("dna_repair_genes", ["BRCA1", "BRCA2", "RAD51"])
    immune = kb.get("immune_genes", ["STAT1", "STAT3", "CD8A", "FOXC1"])

    combat_path = os.path.join(proc_dir, "combat_corrected.parquet")
    labels_path = os.path.join(proc_dir, "labels_aligned.csv")

    if not os.path.exists(combat_path) or not os.path.exists(labels_path):
        logger.error("Run Phase 1 first. Missing combat_corrected.parquet or labels_aligned.csv")
        sys.exit(1)

    combat = pd.read_parquet(combat_path)
    labels = pd.read_csv(labels_path, index_col=0).squeeze()

    common = combat.columns.intersection(labels.index)
    combat = combat[common]
    labels = labels[common]

    # Z-score per gene across samples (for growth/drug sensitivity formulas)
    combat_z = combat.sub(combat.mean(axis=1), axis=0).div(combat.std(axis=1).replace(0, 1), axis=0)

    from mechanistic.tumor_growth import simulate_patient

    records = []
    for i, sample_id in enumerate(combat.columns):
        if (i + 1) % 20 == 0:
            logger.info(f"  Simulating patient {i+1}/{len(combat.columns)}...")
        gene_expr = combat_z[sample_id]
        res = simulate_patient(gene_expr, proliferation)
        prolif_score = _score_genes(gene_expr, proliferation)
        dna_score = _score_genes(gene_expr, dna_repair)
        imm_score = _score_genes(gene_expr, immune)

        records.append({
            "sample_id": sample_id,
            "simulated_pCR_probability": res["pCR_probability"],
            "V_at_cycle2": res["V_at_cycle2"],
            "V_at_cycle4": res["V_at_cycle4"],
            "growth_rate_r": res["growth_rate_r"],
            "ic50_patient": res["ic50"],
            "delta_max_patient": res["delta_max"],
            "proliferation_score": prolif_score,
            "dna_repair_score": dna_score,
            "immune_score": imm_score,
        })

    mech_df = pd.DataFrame(records).set_index("sample_id")
    out_path = os.path.join(proc_dir, "mechanistic_features.parquet")
    mech_df.to_parquet(out_path)
    logger.info(f"Saved mechanistic features -> {out_path}")

    # Check AUC of simulated_pCR_probability
    from sklearn.metrics import roc_auc_score
    y = labels[mech_df.index].values
    prob = mech_df["simulated_pCR_probability"].values
    auc = roc_auc_score(y, prob)
    logger.info(f"simulated_pCR_probability AUC (alone): {auc:.4f}")
    if auc < 0.55:
        logger.warning("AUC < 0.55 — mechanistic model has weak predictive signal")


if __name__ == "__main__":
    main()
