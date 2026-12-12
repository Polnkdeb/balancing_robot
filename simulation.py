import time
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from config import XML, CONTROL_DT, FALL_ANGLE, TORQUE_MAX, Scenario
from controllers import make_controller

INTEGRATORS = {
    'Euler': mujoco.mjtIntegrator.mjINT_EULER,
    'RK4': mujoco.mjtIntegrator.mjINT_RK4,
    'implicit': mujoco.mjtIntegrator.mjINT_IMPLICIT,
    'implicitfast': mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
COLUMNS = ['t', 'x', 'v', 'theta', 'omega', 'z', 'torque', 'force', 'slip']


def create_model(s):

    root = ET.parse(XML).getroot()
    root.find('.//geom[@name="chassis_geom"]').set('mass', str(2.0*s.mass_scale))
    for pair in root.findall('./contact/pair'):
        pair.set('friction', f'{s.friction} {s.friction} 0.005 0.0001 0.0001')
        pair.set('solref', f'{s.timeconst} {s.dampratio}')
        pair.set('solimp', f'{s.d0} {s.dwidth} {s.width} 0.5 2')
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(m)
    return m, d


class Robot:
    def __init__(self, scenario=Scenario()):
        self.s = scenario
        self.m, self.d = create_model(scenario)
        self.body = self.m.body('chassis').id
        self.q = {name: int(self.m.joint(name).qposadr[0]) for name in
                  ('slide_x', 'slide_z', 'pitch', 'left_hinge', 'right_hinge')}
        self.v = {name: int(self.m.joint(name).dofadr[0]) for name in self.q}
        self.motor = [self.m.actuator(name).id for name in ('left_motor', 'right_motor')]


        self.m.opt.timestep = 0.0005
        self.m.opt.integrator = INTEGRATORS['implicitfast']
        for _ in range(1000):
            mujoco.mj_step(self.m, self.d)
        z = float(self.d.qpos[self.q['slide_z']])
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q['slide_z']] = z
        theta = np.deg2rad(scenario.angle)
        self.d.qpos[self.q['pitch']] = theta

        self.d.qpos[self.q['left_hinge']] = -theta
        self.d.qpos[self.q['right_hinge']] = -theta
        self.m.opt.timestep = scenario.dt
        self.m.opt.integrator = INTEGRATORS[scenario.integrator]
        mujoco.mj_forward(self.m, self.d)

    def state(self):
        return np.array([self.d.qpos[self.q['slide_x']], self.d.qvel[self.v['slide_x']],
                         self.d.qpos[self.q['pitch']], self.d.qvel[self.v['pitch']]])

    def apply(self, u, force):

        self.d.ctrl[self.motor] = u/2
        self.d.xfrc_applied[:] = 0


        self.d.xfrc_applied[self.body, 0] = force

    def sample(self, t, u, force):
        x, v, theta, omega = self.state()
        wheel_rate = (self.d.qvel[self.v['left_hinge']] + self.d.qvel[self.v['right_hinge']])/2 + omega

        slip = v - 0.065*wheel_rate
        return [t, x, v, theta, omega, self.d.qpos[self.q['slide_z']], u, force, slip]

    def failed(self):
        state = self.state()
        bad_warnings = (mujoco.mjtWarning.mjWARN_BADQPOS,
                        mujoco.mjtWarning.mjWARN_BADQVEL,
                        mujoco.mjtWarning.mjWARN_BADQACC,
                        mujoco.mjtWarning.mjWARN_BADCTRL)
        numerical_failure = any(self.d.warning[int(w)].number > 0 for w in bad_warnings)
        return numerical_failure or not np.all(np.isfinite(state)) or abs(state[2]) >= np.deg2rad(FALL_ANGLE)


def push_at(s, t):
    return s.push if s.push_start - 1e-10 <= t < s.push_start+s.push_duration-1e-10 else 0.0


def run(s, controller, torque_function=None, viewer=None):


    ratio = CONTROL_DT/s.dt
    stride = round(ratio)
    if stride < 1 or not np.isclose(ratio, stride):
        raise ValueError('Шаг физики должен делить период регулятора 0.01 с')
    n_steps = round(s.duration/s.dt)
    if not np.isclose(n_steps*s.dt, s.duration):
        raise ValueError('Длительность должна быть кратна шагу физики')
    robot = Robot(s)
    ctl = make_controller(controller)
    rows = []
    u = force = 0.0
    peak = abs(robot.state()[2])
    effort = 0.0
    saturation = 0.0
    physics_time = 0.0
    failed = False
    interrupted = False
    start = time.perf_counter()
    for i in range(n_steps):
        t = i*s.dt
        if i % stride == 0:
            u = float(torque_function(t)) if torque_function else ctl(robot.state())
        force = push_at(s, t)
        robot.apply(u, force)
        if i % stride == 0:
            rows.append(robot.sample(t, u, force))
            if viewer is not None and not viewer(robot, t):
                interrupted = True
                break
        before = time.perf_counter()
        mujoco.mj_step(robot.m, robot.d)
        physics_time += time.perf_counter()-before
        effort += u*u*s.dt
        saturation += (abs(u) >= TORQUE_MAX-1e-9)*s.dt
        peak = max(peak, abs(robot.state()[2]))
        if robot.failed():
            failed = True
            rows.append(robot.sample((i+1)*s.dt, u, force))
            break
    else:
        rows.append(robot.sample(n_steps*s.dt, u, push_at(s, n_steps*s.dt)))
    wall = time.perf_counter()-start
    return np.asarray(rows), dict(failed=failed, interrupted=interrupted,
                                  peak_theta_deg=float(np.rad2deg(peak)),
                                  effort=float(effort), saturation_s=float(saturation),
                                  runtime_s=wall, physics_runtime_s=physics_time)
