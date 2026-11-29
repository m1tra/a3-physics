from dataclasses import dataclass
import numpy as np

from physics.model import Model
from numerics.integrator import rk4_step


@dataclass
class Trajectory:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    omega: np.ndarray

    @property
    def final_position(self):
        return np.array([self.x[-1], self.y[-1]])

    @property
    def final_velocity(self):
        return np.array([self.vx[-1], self.vy[-1]])
    
    @property
    def speed(self):
        return np.sqrt(self.vx**2 + self.vy**2)

    @property
    def lateral_displacement(self):
        return self.y - self.y[0]
    
    
def derivatives(t, state, params, inertia, quadrature_method, n_steps):
    x, y, vx, vy, omega = state

    velocity = np.array([vx, vy])

    model = Model(
        mass_centre_velocity=velocity,
        ang_speed=omega,
        params=params
    )

    force, torque = model.calculate_friction(
        quadrature_method,
        n_steps
    )

    return np.array([
        vx,
        vy,
        force[0] / params.mass,
        force[1] / params.mass,
        torque / inertia
    ])
    
def simulate_single_stone(
    initial_state,
    params,
    inertia,
    quadrature_method,
    n_steps=100,
    dt=0.001,
    max_time=60.0,
    velocity_tolerance=1e-3,
    omega_tolerance=1e-3
):
    state = np.array(initial_state, dtype=float)

    times = [0.0]
    states = [state.copy()]

    t = 0.0

    # Connect the physical parameters to the derivative function
    func = lambda t, state: derivatives(
        t,
        state,
        params,
        inertia,
        quadrature_method,
        n_steps
    )

    while t < max_time:

        speed = np.linalg.norm(state[2:4])

        if (
            speed < velocity_tolerance
            and abs(state[4]) < omega_tolerance
        ):
            break

        # Correct RK4 call
        state = rk4_step(func, t, state, dt)

        t += dt

        times.append(t)
        states.append(state.copy())

    states = np.array(states)

    return Trajectory(
        t=np.array(times),
        x=states[:, 0],
        y=states[:, 1],
        vx=states[:, 2],
        vy=states[:, 3],
        omega=states[:, 4]
    )