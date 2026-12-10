"""
Classical control baseline: Linear-Quadratic Regulator (LQR) for CartPole.

This is the "control-theory" comparison point for the RL agents. Instead of
learning a policy from experience, we:

  1. Take the *exact* nonlinear dynamics used by Gymnasium's CartPole-v1.
  2. Linearize them around the upright equilibrium (all states = 0, force = 0)
     using a numerical Jacobian.
  3. Solve the continuous-time algebraic Riccati equation to get the optimal
     feedback gain K.
  4. Apply u = -K x. Because CartPole only accepts discrete actions
     (push-left / push-right), we take the *sign* of the LQR force.

Deriving the linear model numerically (rather than copying a textbook A, B
matrix) keeps it guaranteed-consistent with the environment and doubles as a
teaching moment on linearization. Nothing is learned here -- it's pure
model-based control.
"""

import numpy as np
from scipy.linalg import solve_continuous_are

# --- Physical constants (identical to Gymnasium CartPole-v1 source) ----------
GRAVITY = 9.8
MASSCART = 1.0
MASSPOLE = 0.1
TOTAL_MASS = MASSCART + MASSPOLE
LENGTH = 0.5                      # half the pole length (distance to CoM)
POLEMASS_LENGTH = MASSPOLE * LENGTH
FORCE_MAG = 10.0                 # magnitude of the discrete push


def continuous_dynamics(state, force):
    """Return the state derivative [x_dot, x_ddot, theta_dot, theta_ddot].

    This reproduces the acceleration equations Gymnasium uses internally,
    but as a continuous-time function of an arbitrary (continuous) force so
    that we can linearize it.

    state = [x, x_dot, theta, theta_dot], with theta measured from upright.
    """
    x, x_dot, theta, theta_dot = state
    costheta = np.cos(theta)
    sintheta = np.sin(theta)

    temp = (force + POLEMASS_LENGTH * theta_dot**2 * sintheta) / TOTAL_MASS
    theta_acc = (GRAVITY * sintheta - costheta * temp) / (
        LENGTH * (4.0 / 3.0 - MASSPOLE * costheta**2 / TOTAL_MASS)
    )
    x_acc = temp - POLEMASS_LENGTH * theta_acc * costheta / TOTAL_MASS
    return np.array([x_dot, x_acc, theta_dot, theta_acc])


def linearize(eps=1e-6):
    """Numerically linearize the dynamics around the upright equilibrium.

    Returns (A, B) such that  x_dot ~= A x + B u  near x = 0, u = 0.
    We build the Jacobians with central finite differences.
    """
    s0 = np.zeros(4)
    u0 = 0.0

    A = np.zeros((4, 4))
    for i in range(4):
        ds = np.zeros(4)
        ds[i] = eps
        A[:, i] = (
            continuous_dynamics(s0 + ds, u0) - continuous_dynamics(s0 - ds, u0)
        ) / (2 * eps)

    B = (
        (continuous_dynamics(s0, u0 + eps) - continuous_dynamics(s0, u0 - eps))
        / (2 * eps)
    ).reshape(4, 1)
    return A, B


def compute_lqr_gain(Q=None, R=None):
    """Solve the LQR problem for the linearized CartPole.

    Q penalizes state deviation, R penalizes control effort. The defaults
    weight pole angle and cart position heavily -- we mostly care about not
    falling over and not drifting off the track.
    """
    A, B = linearize()
    if Q is None:
        # [x, x_dot, theta, theta_dot]
        Q = np.diag([1.0, 1.0, 10.0, 1.0])
    if R is None:
        R = np.array([[0.1]])

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P     # optimal gain, u = -K x
    return K


class LQRController:
    """Wraps the LQR gain into a policy with the same interface as an RL agent."""

    def __init__(self, Q=None, R=None):
        self.K = compute_lqr_gain(Q, R)

    def predict(self, state, deterministic=True):
        """Return a discrete CartPole action (0 = left, 1 = right).

        The LQR outputs a continuous force u = -K x. Since the environment
        only allows a fixed-magnitude push in either direction, we apply the
        push in the direction the LQR wants -- a "bang-bang" projection.
        """
        u = float((-self.K @ np.asarray(state)).item())
        action = 1 if u >= 0 else 0
        return action, None


if __name__ == "__main__":
    K = compute_lqr_gain()
    print("LQR gain K =", np.round(K, 3))
