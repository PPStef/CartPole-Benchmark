"""
LQG baseline: the LQR switching law acting on a steady-state Kalman filter
estimate instead of the raw (noisy) measurement.

Model used by the filter: the same numerical linearization as the LQR
(src/lqr_baseline.py), discretized exactly as Gymnasium integrates CartPole
(explicit Euler, tau = 0.02 s):

    x[k+1] = A_d x[k] + B_d u[k],   A_d = I + tau*A,  B_d = tau*B,  u = +/-10 N
    y[k]   = x[k] + v[k],           v ~ N(0, sigma^2 I)   (all four states measured)

Process noise stands for model error (linearization, parameter uncertainty):
an input-equivalent random force of standard deviation SIGMA_F, plus a tiny
diagonal term,  Q_w = SIGMA_F^2 B_d B_d^T + EPS*I.  Measurement noise is the
sensor specification, R_v = sigma_design^2 I.  The steady-state gain follows
from the discrete algebraic Riccati equation.

With sigma_design = 0 the filter trusts the measurement completely (gain = I)
and the controller is exactly the LQR-based switching law.
"""

import numpy as np
from scipy.linalg import solve_discrete_are

from src.lqr_baseline import linearize, FORCE_MAG

TAU = 0.02
SIGMA_F = 1.0     # N: input-equivalent model error, 10 % of the push (design choice)
EPS = 1e-8


def kalman_gain(sigma_design, sigma_f=SIGMA_F, eps=EPS):
    A, B = linearize()
    Ad, Bd = np.eye(4) + TAU * A, TAU * B.ravel()
    if sigma_design <= 0:
        return Ad, Bd, np.eye(4)
    Qw = sigma_f ** 2 * np.outer(Bd, Bd) + eps * np.eye(4)
    Rv = sigma_design ** 2 * np.eye(4)
    P = solve_discrete_are(Ad.T, np.eye(4), Qw, Rv)      # prior covariance
    L = P @ np.linalg.inv(P + Rv)                          # measurement-update gain
    return Ad, Bd, L


class LQGPolicy:
    """Stateful batched policy: call reset(n) at the start of a batch of n
    episodes, then policy(obs, idx) once per step for the live episodes idx."""

    stateful = True

    def __init__(self, K, sigma_design, sigma_f=SIGMA_F):
        self.K = np.asarray(K, dtype=float).ravel()
        self.Ad, self.Bd, self.L = kalman_gain(sigma_design, sigma_f)
        self.xhat = None

    def reset(self, n):
        self.xhat = np.zeros((n, 4))           # prior estimate: the upright equilibrium

    def __call__(self, obs, idx):
        obs = np.asarray(obs, dtype=float)
        prior = self.xhat[idx]
        post = prior + (obs - prior) @ self.L.T                 # measurement update
        act = ((-(post @ self.K)) >= 0).astype(int)             # LQR switching law
        u = np.where(act == 1, FORCE_MAG, -FORCE_MAG)
        self.xhat[idx] = post @ self.Ad.T + np.outer(u, self.Bd)  # time update
        return act
