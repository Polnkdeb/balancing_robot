import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete
from analytical_model import linearize
from config import CONTROL_DT, TORQUE_MAX


A, B = linearize()
a, b = A[3, 2], -B[3, 0]
POLES = np.array([8.0, 8.0, 0.5])
KD = POLES.sum() / b
KP = (a + POLES[0]*POLES[1] + POLES[0]*POLES[2] + POLES[1]*POLES[2]) / b
KI = np.prod(POLES) / b


AD, BD, _, _, _ = cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), CONTROL_DT)
Q = np.diag([4.0, 2.0, 100.0, 2.0])
R = np.array([[10.0]])
P = solve_discrete_are(AD, BD, Q, R)
K = np.linalg.solve(R + BD.T @ P @ BD, BD.T @ P @ AD)


class PID:
    def __init__(self):
        self.integral = 0.0

    def __call__(self, state):
        _, _, theta, omega = state

        candidate = self.integral + theta*CONTROL_DT
        raw = KP*theta + KD*omega + KI*candidate

        if abs(raw) <= TORQUE_MAX or raw*theta < 0:
            self.integral = candidate
        return float(np.clip(KP*theta + KD*omega + KI*self.integral,
                             -TORQUE_MAX, TORQUE_MAX))


class LQR:
    def __call__(self, state):
        return float(np.clip((-K @ state).item(), -TORQUE_MAX, TORQUE_MAX))


def make_controller(name):
    if name == 'PID':
        return PID()
    if name == 'LQR':
        return LQR()
    if name == 'NONE':
        return lambda state: 0.0
    raise ValueError(f'Неизвестный регулятор: {name}')
