import numpy as np
import matplotlib.pyplot as plt

from visualization.animation import animate_trajectory
from visualization.plots import plot_trajectory_parameters

from simulation.single_stone import simulate_single_stone
from numerics.quadrature import integrate_simpson
from config import SimulationParams


# Physical parameters
params = SimulationParams()

# Moment of inertia
inertia = params.inertia  # Use your actual inertia parameter

# Initial conditions
v0 = 1
theta0 = np.deg2rad(5.0)
omega0 = 1.0

initial_state = np.array([
    0.0,                         # x
    0.0,                         # y
    v0 * np.cos(theta0),         # vx
    v0 * np.sin(theta0),         # vy
    omega0                       # omega
])


# Run simulation
trajectory = simulate_single_stone(
    initial_state=initial_state,
    params=params,
    inertia=inertia,
    quadrature_method=integrate_simpson,
    n_steps=100,
    dt=1,
    max_time=60.0
)


# Plot motion parameters
plot_trajectory_parameters(trajectory)


# Animate stone
fig, animation = animate_trajectory(
    trajectory=trajectory,
    stone_radius=params.outer_radius,
    house_center=(10.0, 0.0),
    house_radius=1.83,
    x_limits=(0.0, 12.0),
    y_limits=(-2.5, 2.5)
)

plt.show()