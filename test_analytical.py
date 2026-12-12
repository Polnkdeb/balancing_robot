import unittest
import numpy as np
from analytical_model import rhs, linearize
from controllers import AD, BD, K, make_controller
from config import CONTROL_DT


class AnalyticalTests(unittest.TestCase):
    def test_equilibrium(self):
        np.testing.assert_allclose(rhs(np.zeros(4), 0.0), 0.0, atol=1e-12)

    def test_jacobian(self):
        A, B = linearize()
        eps = 1e-6
        An = np.column_stack([(rhs(e*eps, 0)-rhs(-e*eps, 0))/(2*eps) for e in np.eye(4)])
        Bn = (rhs(np.zeros(4), eps)-rhs(np.zeros(4), -eps))/(2*eps)
        np.testing.assert_allclose(A, An, atol=1e-8)
        np.testing.assert_allclose(B[:, 0], Bn, atol=1e-8)

    def test_controllable(self):
        A, B = linearize()
        C = np.hstack([np.linalg.matrix_power(A, n) @ B for n in range(4)])
        self.assertEqual(np.linalg.matrix_rank(C), 4)

    def test_lqr_poles(self):
        self.assertLess(np.max(np.abs(np.linalg.eigvals(AD-BD@K))), 1.0)

    def test_closed_loop_ideal(self):

        from scipy.integrate import solve_ivp
        for name in ['PID', 'LQR']:
            ctl = make_controller(name)
            state = np.array([0., 0., np.deg2rad(10.), 0.])
            for _ in range(round(8/CONTROL_DT)):
                u = ctl(state)
                self.assertLessEqual(abs(u), 3.0)
                state = solve_ivp(lambda t, s: rhs(s, u), [0, CONTROL_DT], state,
                                  rtol=1e-8, atol=1e-10).y[:, -1]
            self.assertLess(abs(np.rad2deg(state[2])), 1.0, name)
            if name == 'LQR':
                self.assertLess(abs(state[0]), 0.01)


if __name__ == '__main__':
    unittest.main()
