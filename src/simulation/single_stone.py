from dataclasses import dataclass
import numpy as np

from physics.model import Model
from numerics.integrator import integrate_adaptive_rk4
from physics.stone import StoneState
from config import SimulationParams


@dataclass
class Trajectory:
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    speed_x: np.ndarray
    speed_y: np.ndarray
    omega: np.ndarray

    @property
    def final_position(self):
        return np.array([self.x[-1], self.y[-1]])

    @property
    def final_velocity(self):
        return np.array([self.speed_x[-1], self.speed_y[-1]])

    @property
    def speed(self):
        return np.sqrt(self.speed_x**2 + self.speed_y**2)

    @property
    def lateral_displacement(self):
        return self.y - self.y[0]


def derivatives(
                state: StoneState,
                params: SimulationParams,
                quadrature_method,
                n_steps: int) -> np.ndarray:
    x, y, speed_x, speed_y, omega = state

    velocity = np.array([speed_x, speed_y])
    
    distance = np.sqrt(x**2 + y**2)

    model = Model(
        mass_centre_velocity=velocity,
        ang_speed=omega,
        params=params,
        distance=distance
    )

    force, torque = model.calculate_friction(
        quadrature_method,
        n_steps
    )

    return np.array([
        speed_x,
        speed_y,
        force[0] / params.mass,  # accleration_x
        force[1] / params.mass,  # acceleration_y
        torque / params.inertia  # angular acceleration
    ])


def simulate_single_stone(
    initial_state: StoneState,
    params: SimulationParams,
    quadrature_method,
    n_steps: int = 100,
    step_init: float = 0.001,
    max_time: float = 60.0,
    velocity_tolerance: float = 1e-3,
    omega_tolerance: float = 1e-3,
    tol: float = 1e-5,   
):
    state = np.array(initial_state, dtype=float)

    def func(current_state):
        return derivatives(
            current_state,
            params,
            quadrature_method,
            n_steps
        )

    def stop_criterion(current_state):
        speed = np.linalg.norm(current_state[2:4])
        return (speed < velocity_tolerance) and (abs(current_state[4]) < omega_tolerance)

    times, states = integrate_adaptive_rk4(
        func=func,
        state_init=state,
        time_start=0.0,
        time_end=max_time,
        step_init=step_init,
        tol=tol,
        step_min=1e-6,      
        step_max=0.1,      
        stop_criterion=stop_criterion
    )

    return Trajectory(
        time=times,
        x=states[:, 0],
        y=states[:, 1],
        speed_x=states[:, 2],
        speed_y=states[:, 3],
        omega=states[:, 4]
    )
