from dataclasses import replace, asdict
import json
import platform
import sys
import numpy as np
import pandas as pd
import scipy
import mujoco
from config import Scenario, RESULTS
from controllers import KP, KI, KD, K, Q, R
from simulation import run, COLUMNS
from metrics import calculate
from validation import verify
from additional_analysis import extra_metrics


def scenarios(mode):
    base = Scenario()
    if mode == 'smoke':
        return [('baseline', 'nominal', base), ('push', '5', replace(base, angle=0, push=5))]
    if mode == 'baseline':
        return [('baseline', 'nominal', base)]
    if mode == 'extended':


        cases = []
        for series, field, values, origin in [
            ('angle', 'angle', [35, 40, 45, 50, 55, 59], base),
            ('push', 'push', [30, 40, 50, 75, 100], replace(base, angle=0)),
            ('friction', 'friction', [0.01, 0.025, 0.05, 0.075], base),
            ('mass', 'mass_scale', [0.25, 2, 2.5, 3], base),
        ]:
            for val in values:
                cases.append((series, str(val), replace(origin, **{field: val})))
        return cases
    cases = [('baseline', 'nominal', base)]
    def add(series, values, field, origin=base):
        for val in values:
            cases.append((series, str(val), replace(origin, **{field: val})))
    add('angle', [2, 5, 10, 15, 20, 30], 'angle')
    add('push', [0, 1, 2, 5, 10, 20], 'push', replace(base, angle=0))
    add('mass', [0.5, 0.75, 1, 1.25, 1.5], 'mass_scale')
    add('friction', [0.1, 0.3, 0.5, 0.8, 1.0], 'friction')
    add('timeconst', [0.004, 0.01, 0.02, 0.04], 'timeconst')
    add('dampratio', [0.5, 1, 2], 'dampratio')

    add('d0', [0.5, 0.7, 0.9, 0.94], 'd0')
    add('dwidth', [0.9, 0.95, 0.99], 'dwidth')
    add('width', [0.0002, 0.001, 0.005], 'width')

    numerical = replace(base, push=5.0, timeconst=0.04)

    for integrator in ['Euler', 'RK4', 'implicit', 'implicitfast']:
        for dt in [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]:
            cases.append(('timestep', f'{integrator}_{dt:g}', replace(numerical, dt=dt, integrator=integrator)))
    return cases


def convergence(frame, directory):

    frame = frame.copy()
    frame['error_theta_deg'] = np.nan
    frame['error_x_m'] = np.nan
    for controller in ['PID', 'LQR']:
        mask = (frame.series == 'timestep') & (frame.controller == controller)
        group = frame[mask]
        ref = group[(group.integrator == 'RK4') & (group.dt == 0.0001)]
        if ref.empty or bool(ref.iloc[0].failed):
            continue
        reference = pd.read_csv(directory/ref.iloc[0].trajectory)
        for idx, row in group.iterrows():
            if row.failed:
                continue
            arr = pd.read_csv(directory/row.trajectory)
            if not np.isclose(arr.t.iloc[-1], reference.t.iloc[-1]):
                continue
            for key, out, scale in [('theta', 'error_theta_deg', 180/np.pi), ('x', 'error_x_m', 1)]:
                r = np.interp(arr.t, reference.t, reference[key])
                frame.loc[idx, out] = float(scale*np.sqrt(np.mean((arr[key]-r)**2)))
    return frame


def execute(mode, output=None):
    directory = output or RESULTS/mode
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'trajectories').mkdir(exist_ok=True)
    metadata = dict(python=sys.version, platform=platform.platform(), mujoco=mujoco.__version__,
                    numpy=np.__version__, scipy=scipy.__version__,
                    pid=dict(Kp=KP, Ki=KI, Kd=KD), lqr=dict(K=K.tolist(), Q=Q.tolist(), R=R.tolist()))
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    cases = scenarios(mode)
    records = []
    for i, (series, value, s) in enumerate(cases):
        for ctl in ['PID', 'LQR']:
            data, meta = run(s, ctl)
            filename = f'trajectories/{i:03d}_{series}_{ctl}.csv'
            trajectory = pd.DataFrame(data, columns=COLUMNS)
            trajectory.to_csv(directory/filename, index=False)
            row = dict(series=series, value=value, controller=ctl, trajectory=filename,
                       **asdict(s), **calculate(data, meta, s))
            row.update(extra_metrics(trajectory, row))
            records.append(row)
            print(f'[{i+1}/{len(cases)}] {series}={value}, {ctl}: '
                  f'падение={row["failed"]}, стабилизация={row["stable"]}, '
                  f'RMSE={row["rmse_theta_deg"]:.3f}°', flush=True)

            pd.DataFrame(records).to_csv(directory/'summary.csv', index=False)
    frame = convergence(pd.DataFrame(records), directory)
    frame.to_csv(directory/'summary.csv', index=False)
    if mode != "extended":
        verify(directory)
    return directory
