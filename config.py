from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
XML = ROOT / 'robot.xml'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
CONTROL_DT = 0.01
TORQUE_MAX = 3.0
FALL_ANGLE = 60.0


@dataclass(frozen=True)
class Scenario:

    angle: float = 5.0
    mass_scale: float = 1.0
    friction: float = 0.8
    timeconst: float = 0.02
    dampratio: float = 1.0
    d0: float = 0.9
    dwidth: float = 0.95
    width: float = 0.001
    push: float = 0.0
    push_start: float = 2.0
    push_duration: float = 0.12
    dt: float = 0.001
    integrator: str = 'implicitfast'
    duration: float = 8.0
