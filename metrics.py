import numpy as np


def calculate(data, meta, scenario):
    t, x, v, theta, omega, z, torque, force, slip = data.T
    theta = np.rad2deg(theta)
    omega = np.rad2deg(omega)


    event_end = scenario.push_start + scenario.push_duration if scenario.push else 0.0
    bad = (np.abs(theta) > 1.0) | (np.abs(omega) > 5.0)
    settle = np.nan
    if not meta['failed'] and not meta['interrupted']:
        good_tail = np.logical_and.accumulate((~bad)[::-1])[::-1]
        eligible = np.flatnonzero(good_tail & (t >= event_end-1e-9) & (t <= t[-1]-0.5+1e-9))
        if len(eligible):
            settle = max(0.0, float(t[eligible[0]]-event_end))
    return dict(**meta, stable=bool(np.isfinite(settle)), end_time_s=float(t[-1]),
                rmse_theta_deg=float(np.sqrt(np.mean(theta**2))),
                settling_s=settle, final_x_m=float(x[-1]-x[0]),
                max_abs_x_m=float(np.max(np.abs(x-x[0]))),
                final_theta_deg=float(theta[-1]), peak_torque_Nm=float(np.max(np.abs(torque))),
                rmse_slip_m_s=float(np.sqrt(np.mean(slip**2))))
