from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from config import FIGURES, RESULTS, FALL_ANGLE, TORQUE_MAX
from plot_results import COLORS, LABELS, save
import matplotlib.pyplot as plt


POSITION_TOL = 0.02
VELOCITY_TOL = 0.02
ANGLE_TOL = 1.0
OMEGA_TOL = 5.0
HOLD_TIME = 0.5
WHEEL_RADIUS = 0.065


def as_bool(value):

    if isinstance(value, str):
        if value.strip().lower() in ('true', '1'):
            return True
        if value.strip().lower() in ('false', '0'):
            return False
        raise ValueError(f'Неизвестное логическое значение: {value}')
    if pd.isna(value):
        raise ValueError('Пропущено логическое значение')
    return bool(value)


def settling_time(t, good, event_end, complete):

    if not complete or not len(t):
        return np.nan
    tail = np.logical_and.accumulate(good[::-1])[::-1]
    indices = np.flatnonzero(tail & (t >= event_end-1e-9) &
                            (t <= t[-1]-HOLD_TIME+1e-9))
    return max(0., float(t[indices[0]]-event_end)) if len(indices) else np.nan


def extra_metrics(d, row):

    t, x, v, theta, omega, z, slip = (d[k].to_numpy(dtype=float) for k in
                                        ('t','x','v','theta','omega','z','slip'))
    complete = (not as_bool(row['failed']) and not as_bool(row['interrupted'])
                and np.isclose(t[-1], float(row['duration']), atol=1e-8, rtol=0)
                and np.all(np.isfinite(d[['t','x','v','theta','omega','z','slip']].to_numpy())))
    event_end = float(row['push_start'] + row['push_duration']) if row['push'] else 0.
    angle_ok = (np.abs(np.rad2deg(theta)) <= ANGLE_TOL) & (np.abs(np.rad2deg(omega)) <= OMEGA_TOL)

    full_ok = angle_ok & (np.abs(x-x[0]) <= POSITION_TOL) & (np.abs(v) <= VELOCITY_TOL)
    settle = settling_time(t, full_ok, event_end, complete)


    return dict(full_stable=bool(np.isfinite(settle)), full_settling_s=settle,
                final_v_m_s=float(v[-1]), max_abs_v_m_s=float(np.max(np.abs(v))),
                max_sink_mm=float(1000*max(0., -np.min(z))),
                max_vertical_change_mm=float(1000*np.max(np.abs(z-z[0]))),
                peak_slip_mm_s=float(1000*np.max(np.abs(slip))),
                rms_slip_mm_s=float(1000*np.sqrt(np.mean(slip**2))),
                completed=bool(complete))


def load_results(directory):
    directory = Path(directory).resolve()
    frame = pd.read_csv(directory/'summary.csv', dtype={'value':str})
    records = []
    for row in frame.to_dict('records'):
        d = pd.read_csv(directory/row['trajectory'])
        records.append(dict(row, **extra_metrics(d, row), source_directory=str(directory)))
    return pd.DataFrame(records)


def contact_plots(frame, out):
    for series in ('friction','timeconst','dampratio','d0','dwidth','width'):
        sub = frame[frame.series == series].copy()
        if sub.empty:
            continue
        sub['parameter'] = sub.value.astype(float)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        specs = [('max_sink_mm','Макс. проседание оси, мм'),
                 ('max_vertical_change_mm','Макс. изменение высоты, мм'),
                 ('rms_slip_mm_s','RMSE скорости скольжения, мм/с'),
                 ('peak_slip_mm_s','Макс. скорость скольжения, мм/с')]
        for ctl, group in sub.groupby('controller'):
            g = group.sort_values('parameter')
            good = g.completed.astype(bool)
            for ax, (key, label) in zip(axes.flat, specs):
                ax.plot(g.parameter, g[key].where(good), 'o-', color=COLORS[ctl], label=ctl)
                ax.scatter(g.parameter[~good], g.loc[~good,key], marker='x', color=COLORS[ctl])
                ax.set(xlabel=LABELS[series], ylabel=label)
                ax.legend()
        fig.suptitle('Контактная динамика: '+LABELS[series]+' (× — незавершённый опыт)')
        save(fig, out/f'contact_{series}.png')


def state_plots(frame, out):
    for series in ('angle','push','mass','friction'):
        sub = frame[frame.series == series].copy()
        if sub.empty:
            continue
        sub['parameter'] = sub.value.astype(float)
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        specs = [('stable','Стабилизация угла'), ('full_stable','Стабилизация полного состояния'),
                 ('full_settling_s','Время полной стабилизации, с'),
                 ('max_abs_x_m','Макс. смещение, м'), ('final_v_m_s','Конечная скорость, м/с'),
                 ('saturation_s','Время насыщения момента, с')]
        for ctl, group in sub.groupby('controller'):
            g = group.sort_values('parameter')
            good = g.completed.astype(bool)
            for ax, (key,label) in zip(axes.flat,specs):
                y = g[key].astype(float)
                boolean = key in ('stable','full_stable')
                ax.plot(g.parameter, y if boolean else y.where(good), 'o-', color=COLORS[ctl], label=ctl)
                ax.scatter(g.parameter[~good], y[~good], marker='x', color=COLORS[ctl], zorder=5)
                if boolean:
                    ax.set_yticks([0,1], ['Нет','Да'])
                    ax.set_ylim(-.12,1.12)
                ax.set(xlabel=LABELS[series],ylabel=label)
                ax.legend()
        fig.suptitle('Сравнение регуляторов: '+LABELS[series]+' (× — незавершённый опыт)')
        save(fig,out/f'full_state_{series}.png')


def velocity_plot(frame, out):
    sub = frame[frame.series=='push'].copy()
    if sub.empty:
        return
    sub['parameter'] = sub.value.astype(float)
    values = sorted(sub.parameter.unique())
    selected = [a for a in (5.,20.,50.,100.) if a in values]
    if not selected:
        selected = [values[-1]]
    fig, axes = plt.subplots(len(selected), 1, figsize=(9,3*len(selected)), squeeze=False)
    for ax, val in zip(axes[:,0],selected):
        for row in sub[sub.parameter==val].itertuples():
            d = pd.read_csv(Path(row.source_directory)/row.trajectory)
            ax.plot(d.t,d.v,label=row.controller + (' (прерван)' if not row.completed else ''), color=COLORS[row.controller])
        row = sub[sub.parameter==val].iloc[0]
        ax.axvspan(row.push_start,row.push_start+row.push_duration,color='gray',alpha=.15)
        ax.set(title=f'Толчок {val:g} Н',ylabel='Скорость, м/с',xlabel='Время, с')
        ax.legend()
    save(fig,out/'push_velocity.png')


def boundary_table(frame):


    records=[]
    for series in ('angle','push','mass','friction'):
        sub=frame[frame.series==series].copy()
        if sub.empty:
            continue
        sub['parameter']=sub.value.astype(float)
        for ctl,g in sub.groupby('controller'):
            g=g.sort_values('parameter')
            for criterion in ('completed','stable','full_stable'):
                vals=g.parameter.to_numpy(); ok=g[criterion].map(as_bool).to_numpy()
                transitions=[f'{a:g} ({"да" if p else "нет"}) → {b:g} ({"да" if q else "нет"})'
                             for a,b,p,q in zip(vals[:-1],vals[1:],ok[:-1],ok[1:]) if p!=q]
                records.append(dict(series=series,controller=ctl,criterion=criterion,
                                    tested_min=vals.min(),tested_max=vals.max(),
                                    successful_values='; '.join(f'{v:g}' for v in vals[ok]),
                                    unsuccessful_values='; '.join(f'{v:g}' for v in vals[~ok]),
                                    transitions='; '.join(transitions) or 'Нет перехода на проверенной сетке'))
    return pd.DataFrame(records)


def analyze(directories, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    frames=[load_results(p) for p in directories]
    frame=pd.concat(frames,ignore_index=True)

    physical=frame[frame.series!='timestep'].copy()
    physical['parameter_key']=pd.to_numeric(physical.value,errors='coerce')
    if physical.duplicated(['series','controller','parameter_key']).any():
        raise ValueError('Обнаружены повторяющиеся точки. Передайте исходную и расширенную серии по одному разу.')
    frame.to_csv(out/'summary_enriched.csv',index=False)
    boundary_table(frame).to_csv(out/'stability_boundaries.csv',index=False)
    contact_plots(frame,out); state_plots(frame,out); velocity_plot(frame,out)
    print(f'Обработано {len(frame)} прогонов. Дополнительные графики и таблицы: {out}')
    print(frame.groupby(['controller'])[['completed','stable','full_stable']].sum().to_string())
    return frame


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Анализ сохранённых результатов без повторной симуляции')
    parser.add_argument('directories', nargs='*', type=Path, help='Папки с summary.csv')
    parser.add_argument('--out',type=Path,default=FIGURES/'additional')
    args=parser.parse_args()
    analyze(args.directories or [RESULTS/'all'],args.out)
