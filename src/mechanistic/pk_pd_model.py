"""
pk_pd_model.py
==============
AC-T (doxorubicin + cyclophosphamide, then paclitaxel) pharmacokinetic model.
Standard neoadjuvant regimen: 4 cycles AC q21d, then 4 cycles T q21d (or weekly).
"""

import numpy as np

DOXO_PARAMS = {
    "dose_per_cycle": 60,
    "alpha": 0.075,
    "beta": 0.0055,
    "A": 3.77,
    "B": 0.09,
    "cycle_interval": 21,
    "n_cycles_ac": 4,
}

PACLI_PARAMS = {
    "dose_per_cycle": 80,
    "k_el": 0.18,
    "Vd": 0.27,
    "n_cycles_t": 12,
}


def doxorubicin_concentration(t_days):
    """Plasma doxorubicin concentration at time t (days) during AC phase."""
    t_hr = t_days * 24
    C = 0.0
    D = DOXO_PARAMS["dose_per_cycle"]
    A, B = DOXO_PARAMS["A"], DOXO_PARAMS["B"]
    alpha, beta = DOXO_PARAMS["alpha"], DOXO_PARAMS["beta"]

    for cycle in range(DOXO_PARAMS["n_cycles_ac"]):
        t_dose = cycle * DOXO_PARAMS["cycle_interval"] * 24
        dt = t_hr - t_dose
        if dt < 0:
            continue
        C += D * (A * np.exp(-alpha * dt) + B * np.exp(-beta * dt))

    return max(C, 0.0)


def paclitaxel_concentration(t_days):
    """Plasma paclitaxel concentration during T phase (days 84-168)."""
    t_hr = t_days * 24
    t_start = 84 * 24
    C = 0.0
    D = PACLI_PARAMS["dose_per_cycle"]
    k_el = PACLI_PARAMS["k_el"]
    Vd = PACLI_PARAMS["Vd"] * 70

    for week in range(PACLI_PARAMS["n_cycles_t"]):
        t_dose = t_start + week * 7 * 24
        dt = t_hr - t_dose
        if dt < 0:
            continue
        C += (D / Vd) * np.exp(-k_el * dt)

    return max(C, 0.0)


def ac_t_concentration(t_days):
    """Combined AC-T drug concentration at time t."""
    if t_days <= 84:
        return doxorubicin_concentration(t_days)
    return paclitaxel_concentration(t_days)
