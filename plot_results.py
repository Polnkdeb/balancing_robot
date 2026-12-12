from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import FIGURES

LABELS = {'angle': 'Начальный наклон, °', 'push': 'Сила толчка, Н',
          'mass': 'Масса корпуса относительно номинальной', 'friction': 'Коэффициент трения',
          'timeconst': 'solref: постоянная времени, с', 'dampratio': 'solref: отношение демпфирования',
          'd0': 'solimp: d₀', 'dwidth': 'solimp: dwidth', 'width': 'solimp: ширина перехода, м'}
COLORS = {'PID': 'tab:blue', 'LQR': 'tab:orange'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.grid': True})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def trajectories(frame, directory, out, series, value, name):
    sub = frame[(frame.series == series) & (frame.value.astype(str) == str(value))]
    if sub.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for _, row in sub.iterrows():
        d = pd.read_csv(directory/row.trajectory)
        color = COLORS[row.controller]
        label = row.controller + (' (падение)' if row.failed else '')
        for ax, y in zip(axes, [np.rad2deg(d.theta), d.x, d.torque, d.slip]):
            ax.plot(d.t, y, color=color, label=label)
        if row.push:
            for ax in axes:
                ax.axvspan(row.push_start, row.push_start+row.push_duration, color='gray', alpha=0.12)
    for ax, label in zip(axes, ['Угол, °', 'Положение, м', 'Суммарный момент, Н·м', 'Скорость скольжения, м/с']):
        ax.set_ylabel(label)
        ax.legend(loc='best')
    axes[-1].set_xlabel('Время, с')
    fig.suptitle(name)
    save(fig, out/f'trajectory_{series}.png')


def sensitivity(frame, out):
    for series, xlabel in LABELS.items():
        sub = frame[frame.series == series].copy()
        if sub.empty:
            continue
        sub['parameter'] = sub.value.astype(float)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes = axes.ravel()
        specs = [('rmse_theta_deg', 'RMSE угла, °'), ('settling_s', 'Время стабилизации, с'),
                 ('max_abs_x_m', 'Максимальное смещение, м'), ('stable', 'Стабилизация (да/нет)')]
        for ctl, group in sub.groupby('controller'):
            group = group.sort_values('parameter')
            good = ~group.failed.astype(bool)
            for ax, (key, ylabel) in zip(axes, specs):
                values = group[key].astype(float)

                y = values if key == 'stable' else values.where(good)
                ax.plot(group.parameter, y, 'o-', color=COLORS[ctl], label=ctl)
                if key != 'stable':

                    ax.scatter(group.parameter[~good], values[~good], marker='x', color=COLORS[ctl])
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.legend()
            axes[-1].set_yticks([0, 1], ['Нет', 'Да'])
        fig.suptitle(f'{xlabel}. Крестики — прогоны, завершившиеся падением')
        save(fig, out/f'sensitivity_{series}.png')


def convergence(frame, out):
    sub = frame[frame.series == 'timestep']
    if sub.empty:
        return
    for ctl, group in sub.groupby('controller'):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        specs = [('error_theta_deg', 'RMSE относительно эталона, °'), ('error_x_m', 'RMSE положения, м'),
                 ('runtime_s', 'Время полного расчёта, с'), ('physics_runtime_s', 'Время шагов физики, с')]
        for method, g in group.groupby('integrator'):
            g = g.sort_values('dt')
            for ax, (col, title) in zip(axes.ravel(), specs):

                vals = g[col].where((g[col] > 0) & (~g.failed.astype(bool)))
                ax.loglog(g.dt, vals, 'o-', label=method)
                ax.set_xlabel('Шаг интегрирования, с')
                ax.set_ylabel(title)
                ax.legend()
        fig.suptitle(f'{ctl}: эталон RK4, шаг 0,0001 с; падения исключены')
        save(fig, out/f'convergence_{ctl}.png')


def validation(directory, out):
    for path in sorted(directory.glob('validation_*.csv')):
        if path.name == 'validation_summary.csv':
            continue
        d = pd.read_csv(path)
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for ax, key, label, factor in [(axes[0], 'theta', 'Угол, °', 180/np.pi), (axes[1], 'x', 'Положение, м', 1)]:
            ax.plot(d.t, factor*d[key], label='MuJoCo')
            ax.plot(d.t, factor*d[f'{key}_nonlinear'], '--', label='Нелинейная модель')
            ax.plot(d.t, factor*d[f'{key}_linear'], ':', label='Линеаризация')
            ax.set_ylabel(label)
            ax.legend()
        axes[1].set_xlabel('Время, с')
        fig.suptitle('Верификация: ' + ('с моментом двигателя' if 'driven' in path.stem else 'свободное движение'))
        save(fig, out/f'{path.stem}.png')


def make_plots(directory, out=None):
    directory = Path(directory)
    out = Path(out or FIGURES/directory.name)
    out.mkdir(parents=True, exist_ok=True)
    path = directory/'summary.csv'
    if path.exists():
        frame = pd.read_csv(path, dtype={'value': str})
        trajectories(frame, directory, out, 'baseline', 'nominal', 'Номинальная модель: начальный наклон 5°')
        trajectories(frame, directory, out, 'push', '5', 'Внешний толчок 5 Н в течение 0,12 с')
        sensitivity(frame, out)
        convergence(frame, out)
    validation(directory, out)
    return out
