from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Physical:

    m: float = 2.0
    mw: float = 0.2
    r: float = 0.065
    l: float = 0.22
    ib: float = 2.0 / 3.0 * (0.075**2 + 0.16**2)
    iw: float = 0.5 * 0.2 * 0.065**2
    g: float = 9.81

    @property
    def M(self):

        return self.m + 2*self.mw + 2*self.iw/self.r**2

    @property
    def J(self):
        return self.ib + self.m*self.l**2

    @property
    def h(self):
        return self.m*self.l


def rhs(state, torque, p=Physical(), force=0.0):

    x, v, theta, omega = state
    c, s = np.cos(theta), np.sin(theta)
    H = np.array([[p.M, p.h*c], [p.h*c, p.J]])


    b = np.array([torque/p.r + p.h*s*omega**2 + force,
                  p.h*p.g*s - torque + force*p.l*c])
    a, alpha = np.linalg.solve(H, b)
    return np.array([v, a, omega, alpha])


def linearize(p=Physical()):

    H = np.array([[p.M, p.h], [p.h, p.J]])
    gravity = np.linalg.solve(H, [0.0, p.h*p.g])
    motor = np.linalg.solve(H, [1/p.r, -1.0])
    A = np.zeros((4, 4))
    A[0, 1] = A[2, 3] = 1.0
    A[[1, 3], 2] = gravity
    B = np.array([[0.0], [motor[0]], [0.0], [motor[1]]])
    return A, B
