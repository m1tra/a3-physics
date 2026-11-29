
from dataclasses import dataclass
import numpy as np


@dataclass
class StoneState:
    x: float
    y: float
    vx: float
    vy: float
    omega: float

    @property
    def position(self):
        return np.array([self.x, self.y])

    @property
    def velocity(self):
        return np.array([self.vx, self.vy])

    @property
    def speed(self):
        return np.linalg.norm(self.velocity)

    def to_array(self):
        return np.array([
            self.x,
            self.y,
            self.vx,
            self.vy,
            self.omega,
        ], dtype=float)
