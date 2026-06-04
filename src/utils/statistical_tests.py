"""
statistical_tests.py
====================
DeLong test for comparing two AUCs on the same test set.
Adapted from yandexdataschool/roc_comparison.
"""

import numpy as np
import scipy.stats


def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _fast_deLong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(predictions_sorted_transposed[r, :m])
        ty[r, :] = _compute_midrank(predictions_sorted_transposed[r, m:])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, probs_A, probs_B):
    """
    DeLong et al. (1988) test for comparing two AUC values on the same samples.
    H0: AUC_A == AUC_B. Returns p-value.
    """
    y_true = np.asarray(y_true).ravel()
    probs_A = np.asarray(probs_A).ravel()
    probs_B = np.asarray(probs_B).ravel()
    order = (-y_true).argsort()
    label_1_count = int(y_true.sum())
    preds = np.vstack((probs_A, probs_B))[:, order]
    aucs, sigma = _fast_deLong(preds, label_1_count)
    L = np.array([[1, -1]])
    z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(L, sigma), L.T)).item()
    p_value = 2 * scipy.stats.norm.sf(z)
    return float(p_value)
