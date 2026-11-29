import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d # Понадобится для интерполяции

from visualization.animation import animate_trajectory
from visualization.plots import plot_trajectory_parameters
from simulation.single_stone import simulate_single_stone
from numerics.quadrature import integrate_trapezoidal, integrate_gauss_legendre, integrate_simpson
from config import SimulationParams

params = SimulationParams()

v0 = 1.55
theta0 = np.deg2rad(0)
omega0 = 1.0

initial_state = np.array([0.0, 0.0, v0 * np.cos(theta0), v0 * np.sin(theta0), omega0])

trajectory = simulate_single_stone(
    initial_state=initial_state,
    params=params,
    quadrature_method=integrate_gauss_legendre,
    n_steps=100,
    step_init=0.01,
    max_time=30.0
)

# --- РЕШЕНИЕ ПРОБЛЕМЫ С АНИМАЦИЕЙ ---

# 1. Создаем равномерную сетку времени для анимации (например, 60 FPS)
# Берем конечное время симуляции из траектории
t_end = trajectory.time[-1]
fps = 30
frames = int(t_end * fps)
t_uniform = np.linspace(0, t_end, frames)

# 2. Интерполируем данные физики на эту равномерную сетку
# fill_value="extrapolate" нужен на случай, если интегратор остановился чуть раньше t_end
interp_x = interp1d(trajectory.time, trajectory.x, fill_value="extrapolate")
interp_y = interp1d(trajectory.time, trajectory.y, fill_value="extrapolate")

x_uniform = interp_x(t_uniform)
y_uniform = interp_y(t_uniform)

# 3. Создаем "красивый" объект для анимации
# (Вам нужно будет передать эти равномерные массивы в вашу функцию animate_trajectory)
# Если ваша функция принимает объект Trajectory, создайте новый:
from dataclasses import dataclass

@dataclass
class UniformTrajectory:
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray

uniform_traj = UniformTrajectory(time=t_uniform, x=x_uniform, y=y_uniform)

# Теперь передаем в анимацию равномерную траекторию!
fig, animation = animate_trajectory(
    trajectory=uniform_traj, # <--- ИСПОЛЬЗУЕМ РАВНОМЕРНУЮ ТРАЕКТОРИЮ
    stone_radius=params.outer_radius,
    house_center=(10.0, 0.0),
    house_radius=1.83,
    x_limits=(0.0, 12.0),
    y_limits=(-2.5, 2.5)
)

# Для графиков можно оставить исходную (адаптивную) траекторию, 
# так как графики строятся по точкам, а не по времени воспроизведения.
plot_trajectory_parameters(trajectory)

plt.show()