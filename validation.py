from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from config import Scenario, CONTROL_DT
from analytical_model import rhs, linearize
from simulation import run, COLUMNS


def verify(results):
    results.mkdir(parents=True, exist_ok=True)
    A, B = linearize()
    summaries = []

    for label, angle, amplitude in [('free', 0.5, 0.0), ('driven', 0.0, 0.04)]:
        s = replace(Scenario(), angle=angle, dt=0.0002, integrator='RK4', duration=0.3,
                    timeconst=0.004, d0=0.98, dwidth=0.99)
        def input_u(t):
            return amplitude if t < 0.1-1e-9 else 0.0
        data, meta = run(s, 'NONE', torque_function=input_u)
        t = data[:, 0]

        nonlinear = [data[0, 1:5].copy()]
        linear = [nonlinear[0].copy()]
        for t0, t1 in zip(t[:-1], t[1:]):
            u = input_u(t0)
            for states, fun in [(nonlinear, lambda _, x: rhs(x, u)),
                                (linear, lambda _, x: A @ x + B[:, 0]*u)]:
                sol = solve_ivp(fun, (t0, t1), states[-1], rtol=1e-10, atol=1e-12)
                states.append(sol.y[:, -1])
        frame = pd.DataFrame(data, columns=COLUMNS)
        for suffix, arr in [('nonlinear', nonlinear), ('linear', linear)]:
            arr = np.asarray(arr)
            for i, key in enumerate(['x', 'v', 'theta', 'omega']):
                frame[f'{key}_{suffix}'] = arr[:, i]
            summaries.append(dict(case=label, reference=suffix, failed=meta['failed'],
                rmse_x_m=float(np.sqrt(np.mean((data[:,1]-arr[:,0])**2))),
                rmse_theta_deg=float(np.rad2deg(np.sqrt(np.mean((data[:,3]-arr[:,2])**2))))))
        frame.to_csv(results/f'validation_{label}.csv', index=False)
    pd.DataFrame(summaries).to_csv(results/'validation_summary.csv', index=False)
    return pd.DataFrame(summaries)
