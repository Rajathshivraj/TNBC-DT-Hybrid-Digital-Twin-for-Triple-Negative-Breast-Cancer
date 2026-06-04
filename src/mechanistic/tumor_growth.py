"""
tumor_growth.py
===============
Gompertzian tumour growth ODE with chemotherapy kill.
Patient-specific parameters from gene expression (MKI67/TOP2A, BRCA1).
"""

import numpy as np
from scipy.integrate import odeint

from .pk_pd_model import ac_t_concentration


def gompertz_ode(V, t, r, K, pk_func, ic50, delta_max):
    """dV/dt = r*V*ln(K/V) - delta(t)*V."""
    V = max(float(V), 1e-6)
    C_drug = pk_func(t)
    kill_rate = delta_max * C_drug / (ic50 + C_drug + 1e-9)
    growth = r * V * np.log(K / V)
    kill = kill_rate * V
    return growth - kill


def compute_growth_rate(gene_expression, proliferation_genes, r_baseline=0.015):
    """Map proliferation gene expression to growth rate r."""
    available = [g for g in proliferation_genes if g in gene_expression.index]
    if not available:
        return r_baseline
    prolif_score = float(gene_expression.loc[available].mean())
    r = r_baseline * np.exp(0.3 * prolif_score)
    return float(np.clip(r, 0.005, 0.08))


def compute_drug_sensitivity(gene_expression, ic50_population=0.5, delta_baseline=0.8):
    """Map BRCA1/TOP2A to IC50 and delta_max."""
    ic50 = ic50_population
    if "BRCA1" in gene_expression.index:
        brca1_z = float(gene_expression.loc["BRCA1"])
        ic50 = ic50_population * np.exp(0.25 * brca1_z)
    delta_max = delta_baseline
    if "TOP2A" in gene_expression.index:
        top2a_z = float(gene_expression.loc["TOP2A"])
        delta_max = delta_baseline * (1 + 0.4 * max(0, top2a_z))
    return float(np.clip(ic50, 0.1, 5.0)), float(np.clip(delta_max, 0.2, 3.0))


def simulate_patient(
    gene_expression,
    proliferation_genes,
    V0=5000.0,
    K=10000.0,
    seed=42,
):
    """Simulate 24-week AC-T for one patient. Returns dict with trajectory, pCR_prob, etc."""
    r = compute_growth_rate(gene_expression, proliferation_genes)
    ic50, delta_max = compute_drug_sensitivity(gene_expression)

    t = np.linspace(0, 168, 1000)
    V_trajectory = odeint(
        gompertz_ode, [V0], t,
        args=(r, K, ac_t_concentration, ic50, delta_max),
    ).flatten()

    V_final = float(V_trajectory[-1])
    response_ratio = 1 - (V_final / V0)
    pCR_prob = 1 / (1 + np.exp(-5 * (response_ratio - 0.85)))
    pCR_prob = float(np.clip(pCR_prob, 0.01, 0.99))

    return {
        "trajectory": list(zip(t[::10].tolist(), V_trajectory[::10].tolist())),
        "V_final": V_final,
        "V0": V0,
        "pCR_probability": pCR_prob,
        "predicted_pCR": int(V_final < 0.05 * V0),
        "growth_rate_r": r,
        "ic50": ic50,
        "delta_max": delta_max,
        "V_at_cycle2": float(V_trajectory[250]),
        "V_at_cycle4": float(V_trajectory[500]),
    }
