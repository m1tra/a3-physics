
from dataclasses import dataclass
import numpy as np


@dataclass
class StoneState:
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    omega: float

    @property
    def position(self):
        return np.array([self.x, self.y])

    @property
    def velocity(self):
        return np.array([self.velocity_x, self.velocity_y])

    @property
    def speed(self):
        return np.linalg.norm(self.velocity)

    def to_array(self):
        return np.array([
            self.x,
            self.y,
            self.velocity_x,
            self.velocity_y,
            self.omega,
        ], dtype=float)
