import numpy as np

from config import SimulationParams
from physics.model import Model


def kinetic_energy(state, params: SimulationParams) -> float:
    state = np.asarray(state, dtype=float)
    if state.shape != (5,):
        raise ValueError("state must have five components")

    velocity = state[2:4]
    return float(
        0.5 * params.mass * np.dot(velocity, velocity)
        + 0.5 * params.inertia * state[4] ** 2
    )


def friction_power(
    state,
    params: SimulationParams,
    quadrature_method,
    n_steps: int,
) -> float:
    state = np.asarray(state, dtype=float)
    if state.shape != (5,):
        raise ValueError("state must have five components")

    model = Model(
        mass_centre_velocity=state[2:4],
        ang_speed=state[4],
        params=params,
        distance=float(np.linalg.norm(state[:2])),
    )
    force, torque = model.calculate_friction(quadrature_method, n_steps)
    return float(np.dot(force, state[2:4]) + torque * state[4])