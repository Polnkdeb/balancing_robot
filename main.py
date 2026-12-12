import argparse
from pathlib import Path
from dataclasses import replace
import time
import numpy as np
from config import Scenario, RESULTS, FIGURES
from controllers import KP, KI, KD, K


def main():
    p = argparse.ArgumentParser(description='Балансировка двухколёсного робота в MuJoCo')
    p.add_argument('mode', nargs='?', default='smoke', choices=['smoke', 'baseline', 'all', 'extended', 'view', 'validation', 'plots'])
    p.add_argument('--controller', choices=['PID', 'LQR', 'NONE'], default='LQR')
    p.add_argument('--angle', type=float, default=5.0, help='Начальный угол в градусах (для view)')
    p.add_argument('--push', type=float, default=0.0, help='Сила толчка в Н (для view)')
    p.add_argument('--output', type=Path, help='Папка результатов; для plots — папка уже рассчитанных CSV')
    args = p.parse_args()
    print(f'PID: Kp={KP:.6f}, Ki={KI:.6f}, Kd={KD:.6f}')
    print('LQR: K =', np.round(K, 6))
    if args.mode == 'view':

        import mujoco.viewer
        from simulation import run
        from config import XML


        from contextlib import ExitStack
        with ExitStack() as stack:
            handle = None
            begin = time.perf_counter()
            def show(robot, t):
                nonlocal handle, begin
                if handle is None:
                    handle = stack.enter_context(mujoco.viewer.launch_passive(robot.m, robot.d))
                    handle.cam.distance = 1.7
                    handle.cam.azimuth = 90
                    handle.cam.elevation = -15
                    begin = time.perf_counter()
                if not handle.is_running():
                    return False
                handle.cam.lookat[:] = [robot.state()[0], 0, 0.25]
                handle.sync()
                delay = begin+t-time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                return True
            _, meta = run(replace(Scenario(), angle=args.angle, push=args.push), args.controller, viewer=show)
            print('Падение:', meta['failed'])

            while handle is not None and handle.is_running():
                handle.sync()
                time.sleep(0.03)
        return
    from plot_results import make_plots
    if args.mode == 'plots':
        directory = args.output or RESULTS/'all'
        print('Графики:', make_plots(directory))
        return
    if args.mode == 'validation':
        from validation import verify
        directory = args.output or RESULTS/'validation'
        print(verify(directory).to_string(index=False))
    else:
        from experiments import execute
        directory = execute(args.mode, args.output)
    print('Результаты:', directory)
    print('Графики:', make_plots(directory))


if __name__ == '__main__':
    main()
