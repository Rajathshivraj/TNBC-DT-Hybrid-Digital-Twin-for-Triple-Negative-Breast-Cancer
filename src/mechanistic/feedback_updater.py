"""
feedback_updater.py
==================
Extended Kalman Filter for updating patient parameters with cycle measurements.
"""

import numpy as np

try:
    from filterpy.kalman import ExtendedKalmanFilter
    HAS_FILTERPY = True
except ImportError:
    HAS_FILTERPY = False


def create_patient_ekf(initial_r, initial_ic50, initial_delta_max):
    """Create EKF for state [r, ic50, delta_max]."""
    if not HAS_FILTERPY:
        raise ImportError("filterpy required: pip install filterpy")
    ekf = ExtendedKalmanFilter(dim_x=3, dim_z=1)
    ekf.x = np.array([[initial_r], [initial_ic50], [initial_delta_max]])
    ekf.P = np.diag([0.01, 0.1, 0.1])
    ekf.Q = np.diag([1e-6, 1e-4, 1e-4])
    ekf.R = np.array([[0.01]])
    return ekf


def update_with_cycle_measurement(ekf, V_measured, V_predicted):
    """Update parameters given measured vs predicted volume."""
    innovation = V_measured - V_predicted
    H = np.array([[1.0, 0.0, 0.0]])
    S = H @ ekf.P @ H.T + ekf.R
    K = ekf.P @ H.T @ np.linalg.inv(S)
    ekf.x = ekf.x + K * innovation
    ekf.P = (np.eye(3) - K @ H) @ ekf.P
    return {
        "updated_r": float(ekf.x[0]),
        "updated_ic50": float(ekf.x[1]),
        "updated_delta_max": float(ekf.x[2]),
        "kalman_gain": float(K[0, 0]),
    }
