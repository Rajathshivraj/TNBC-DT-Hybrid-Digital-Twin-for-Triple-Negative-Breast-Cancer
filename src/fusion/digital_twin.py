"""
digital_twin.py
===============
TNBC Digital Twin: genomic ML + mechanistic ODE fusion.
"""

import numpy as np


def _clinical_recommendation(prob):
    if prob > 0.70:
        return "HIGH — Proceed with standard AC-T"
    if prob > 0.30:
        return "INTERMEDIATE — Proceed with enhanced monitoring"
    return "LOW — Consider alternative regimen / clinical trial"


class TNBCDigitalTwin:
    """Fusion of ML ensemble and mechanistic ODE for pCR prediction."""

    def __init__(self, ml_model, gene_names=None, proliferation_genes=None):
        self.ml_model = ml_model
        self.gene_names = gene_names
        self.proliferation_genes = proliferation_genes or [
            "MKI67", "TOP2A", "CCNB1", "ANLN", "BUB1B", "MCM6", "CDT1"
        ]

    def predict_baseline(self, gene_expression_vector, tnbc_subtype=2):
        """
        Pre-treatment prediction.
        gene_expression_vector: (n_genes,) matching gene_names, or full feature vector.
        tnbc_subtype: 0-5 for BL1,BL2,M,MSL,IM,LAR.
        """
        import pandas as pd
        from mechanistic.tumor_growth import simulate_patient

        vec = np.asarray(gene_expression_vector, dtype=np.float64).ravel()

        # If we have full feature vector (100 genomic + 9 mech + 1 clinical), use ML directly
        if len(vec) >= 109:
            prob = float(self.ml_model.predict_proba(vec.reshape(1, -1))[0, 1])
            return {
                "pCR_probability": prob,
                "ml_probability": prob,
                "mechanistic_probability": None,
                "tumour_trajectory": [],
                "growth_rate": None,
                "V_at_cycle2": None,
                "recommendation": _clinical_recommendation(prob),
            }

        # Otherwise: genomic vector + run mechanistic
        gene_expr = pd.Series(vec, index=self.gene_names) if self.gene_names else pd.Series(vec)
        sim = simulate_patient(gene_expr, self.proliferation_genes)
        prolif_genes = self.proliferation_genes
        dna_genes = ["BRCA1", "BRCA2", "RAD51"]
        immune_genes = ["STAT1", "STAT3", "CD8A", "FOXC1"]

        def _score(genes):
            avail = [g for g in genes if g in gene_expr.index]
            return float(gene_expr.loc[avail].mean()) if avail else 0.0

        mech_feats = [
            sim["pCR_probability"], sim["V_at_cycle2"], sim["V_at_cycle4"],
            sim["growth_rate_r"], sim["ic50"], sim["delta_max"],
            _score(prolif_genes), _score(dna_genes), _score(immune_genes),
        ]
        mech_arr = np.array(mech_feats, dtype=np.float64)
        X_full = np.hstack([vec, mech_arr, [tnbc_subtype]])
        genomic_prob = float(self.ml_model.predict_proba(X_full.reshape(1, -1))[0, 1])
        mech_prob = sim["pCR_probability"]
        fused_prob = 0.65 * genomic_prob + 0.35 * mech_prob

        return {
            "pCR_probability": fused_prob,
            "ml_probability": genomic_prob,
            "mechanistic_probability": mech_prob,
            "tumour_trajectory": sim["trajectory"],
            "growth_rate": sim["growth_rate_r"],
            "V_at_cycle2": sim["V_at_cycle2"],
            "recommendation": _clinical_recommendation(fused_prob),
        }
